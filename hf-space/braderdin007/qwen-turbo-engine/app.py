import base64
import ctypes
import gc
import io
import json
import os
import shutil
import stat
import subprocess
import tempfile
import threading
import time
import urllib.request
import zipfile
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import gradio as gr
import psutil
from huggingface_hub import hf_hub_download
from PIL import Image

try:
    import spaces
except ImportError:
    class _FallbackSpaces:
        @staticmethod
        def GPU(fn=None, **kwargs):
            return fn if fn is not None else (lambda f: f)
    spaces = _FallbackSpaces()

VAULT_REPO = os.getenv("HF_VAULT_REPO", "braderdin007/qwen-turbo-engine")
MODEL_CACHE_DIR = Path("/tmp/qwen_turbo_cache")
MODEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)

# Inventori 4 fail model Qwen-Image-2.1-Turbo + 1 binari sd-cli dari braderdin007/qwen-turbo-engine
MODEL_SPECS: List[Tuple[str, float]] = [
    ("qwen-image-2.1-turbo-Q4_K_M.gguf", 4000.0),
    ("Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf", 4900.0),
    ("qwen_image_2.1_vae_bf16.safetensors", 640.0),
    ("mmproj-F16.gguf", 1100.0),
]

DENOISER_FILE = "qwen-image-2.1-turbo-Q4_K_M.gguf"
LLM_ENCODER_FILE = "Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf"
VAE_FILE = "qwen_image_2.1_vae_bf16.safetensors"
MMPROJ_FILE = "mmproj-F16.gguf"

CONTAINER_RAM_CAP_GB = 16.0
SOFT_QUEUE_THRESHOLD_GB = 11.5
IDLE_UNLOAD_SECONDS = 120.0


# ==============================================================================
# 1. PEMANTAUAN MEMORI KONTENA (16GB RAM CGROUP) & PENGURUS GILIRAN FIFO
# ==============================================================================
def get_container_ram_stats() -> Dict[str, float]:
    limit_bytes = int(CONTAINER_RAM_CAP_GB * (1024 ** 3))
    used_bytes = psutil.virtual_memory().used
    cg2_max = Path("/sys/fs/cgroup/memory.max")
    cg2_cur = Path("/sys/fs/cgroup/memory.current")
    try:
        if cg2_max.exists() and cg2_cur.exists():
            raw_max = cg2_max.read_text().strip()
            if raw_max.isdigit() and int(raw_max) < (1 << 50):
                limit_bytes = int(raw_max)
            used_bytes = int(cg2_cur.read_text().strip())
    except Exception:
        pass

    limit_gb = round(limit_bytes / (1024 ** 3), 2)
    used_gb = round(used_bytes / (1024 ** 3), 2)
    free_gb = round(max(0.0, limit_gb - used_gb), 2)
    pct = round((used_gb / max(0.1, limit_gb)) * 100.0, 1)
    return {
        "ram_used_gb": used_gb,
        "ram_limit_gb": limit_gb,
        "ram_free_gb": free_gb,
        "ram_percent": pct,
    }


def _force_linux_malloc_trim() -> None:
    gc.collect()
    try:
        libc = ctypes.CDLL("libc.so.6")
        libc.malloc_trim(0)
    except Exception:
        pass


class SmartModelMemoryManager:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._waiting_queue: deque = deque()
        self._active_slot: Optional[str] = None
        self._last_used_ts: float = 0.0
        self._total_unloads: int = 0
        self._total_queued_jobs: int = 0

    def unload_all(self, reason: str = "manual") -> Dict[str, Any]:
        self._active_slot = None
        self._total_unloads += 1
        _force_linux_malloc_trim()
        return get_container_ram_stats()

    def acquire_slot(self, slot_name: str, job_tag: str = "task") -> Dict[str, Any]:
        ticket = f"{job_tag}:{int(time.time() * 1000)}"
        self._waiting_queue.append(ticket)
        if len(self._waiting_queue) > 1:
            self._total_queued_jobs += 1
        try:
            with self._lock:
                ram = get_container_ram_stats()
                if self._active_slot and self._active_slot != slot_name:
                    self.unload_all(reason=f"switch_{self._active_slot}_to_{slot_name}")
                elif ram["ram_used_gb"] >= SOFT_QUEUE_THRESHOLD_GB:
                    self.unload_all(reason=f"high_ram_{ram['ram_used_gb']}GB")
                self._active_slot = slot_name
                self._last_used_ts = time.time()
                return get_container_ram_stats()
        finally:
            try:
                self._waiting_queue.remove(ticket)
            except ValueError:
                pass

    def release_slot(self) -> Dict[str, Any]:
        with self._lock:
            self._last_used_ts = time.time()
            return self.unload_all(reason="post_job_cleanup")

    def check_idle_watchdog(self) -> None:
        if self._active_slot and (time.time() - self._last_used_ts) > IDLE_UNLOAD_SECONDS:
            if self._lock.acquire(blocking=False):
                try:
                    self.unload_all(reason="idle_timeout_120s")
                finally:
                    self._lock.release()

    def snapshot(self) -> Dict[str, Any]:
        ram = get_container_ram_stats()
        return {
            **ram,
            "active_model_slot": self._active_slot or "IDLE (0 MB loaded)",
            "queue_waiting_count": len(self._waiting_queue),
            "total_queued_jobs": self._total_queued_jobs,
            "total_auto_unloads": self._total_unloads,
        }


MEMORY_MANAGER = SmartModelMemoryManager()

BOOT_STATUS: Dict[str, Any] = {
    "ok": False,
    "hardware_mode": "CPU Basic (16GB RAM + vCPU Only — ZeroGPU Disabled) + Qwen-Image-2.1-Turbo",
    "vault_repo": VAULT_REPO,
    "cache_dir": str(MODEL_CACHE_DIR),
    "models_ready": [],
    "sd_cli_ready": False,
    "sd_cli_supports_vision": False,
    "sd_cli_variant": "",
    "last_error": "",
    "booted_at_utc": "",
}


# ==============================================================================
# 2. PENYEDIAAN BINARI SD-CLI & CACHE MODEL QWEN-IMAGE-2.1-TURBO
# ==============================================================================
def _sd_subprocess_env() -> Dict[str, str]:
    env = os.environ.copy()
    prev_ld = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = f"{MODEL_CACHE_DIR}:{prev_ld}" if prev_ld else str(MODEL_CACHE_DIR)
    return env


def _inspect_sd_cli(bin_path: Path) -> Tuple[bool, bool, str]:
    if not bin_path.exists() or bin_path.stat().st_size < 1024 * 1024:
        return False, False, ""
    try:
        bin_path.chmod(bin_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        proc = subprocess.run(
            [str(bin_path), "--help"],
            env=_sd_subprocess_env(),
            capture_output=True,
            text=True,
            timeout=10,
        )
        help_text = (proc.stdout or "") + (proc.stderr or "")
        ok = proc.returncode in (0, 1) and ("diffusion-model" in help_text or "usage" in help_text.lower())
        has_vision = "--llm_vision" in help_text
        return ok, has_vision, help_text
    except Exception:
        return False, False, ""


def _install_sd_cli_from_vault(dest_dir: Path, token: Optional[str] = None) -> Tuple[bool, bool, str]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_bin = dest_dir / "sd-cli"
    marker = dest_dir / ".sd_cli_variant.txt"

    ok, has_vision, _ = _inspect_sd_cli(dest_bin)
    if ok and marker.exists():
        return True, has_vision, marker.read_text(encoding="utf-8").strip()

    # 1. Cuba tarik sd-cli daripada repo vault dahulu
    try:
        cached_bin = hf_hub_download(repo_id=VAULT_REPO, filename="sd-cli", token=token)
        tmp_bin = dest_dir / ".tmp_sd-cli"
        shutil.copy2(cached_bin, tmp_bin)
        tmp_bin.replace(dest_bin)
        ok, has_vision, _ = _inspect_sd_cli(dest_bin)
        if ok:
            variant_label = f"{VAULT_REPO}/sd-cli (vision={has_vision})"
            marker.write_text(variant_label, encoding="utf-8")
            return True, has_vision, variant_label
    except Exception as vault_exc:
        print(f"[INFO] sd-cli vault fallback ke GitHub release: {vault_exc}", flush=True)

    # 2. Fallback kepada GitHub Release rasmi (mengekstrak sd-cli + semua *.so*)
    api_url = "https://api.github.com/repos/leejet/stable-diffusion.cpp/releases/latest"
    req = urllib.request.Request(api_url, headers={"Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        rel = json.loads(resp.read().decode("utf-8"))

    chosen = None
    for a in rel.get("assets", []):
        nl = a.get("name", "").lower()
        if ("ubuntu" in nl or "linux" in nl) and nl.endswith(".zip") and not any(
            g in nl for g in ("cuda", "rocm", "vulkan", "sycl", "opencl")
        ):
            chosen = a
            break
    if not chosen:
        raise RuntimeError("Tiada aset Linux CPU ditemui dalam keluaran stable-diffusion.cpp.")

    with urllib.request.urlopen(chosen["browser_download_url"], timeout=180) as dl:
        zbytes = dl.read()

    tmp_dir = Path(tempfile.mkdtemp(prefix="sdcli_cpu_"))
    try:
        with zipfile.ZipFile(io.BytesIO(zbytes)) as zf:
            zf.extractall(tmp_dir)
        found = next((p for p in tmp_dir.rglob("sd-cli") if p.is_file()), None) or next(
            (p for p in tmp_dir.rglob("sd") if p.is_file()), None
        )
        if not found:
            raise RuntimeError(f"Binari sd-cli tidak ditemui dalam {chosen['name']}")
        shutil.copy2(found, dest_bin)
        dest_bin.chmod(dest_bin.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        for so in found.parent.rglob("*.so*"):
            if so.is_file():
                shutil.copy2(so, dest_dir / so.name)
        ok, has_vision, _ = _inspect_sd_cli(dest_bin)
        if not ok:
            raise RuntimeError(f"Binari sd-cli dari {chosen['name']} gagal pengesahan.")
        variant_label = f"{chosen['name']} (vision={has_vision})"
        marker.write_text(variant_label, encoding="utf-8")
        return True, has_vision, variant_label
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def hydrate_hf_cache() -> dict:
    MEMORY_MANAGER.acquire_slot("CACHE_HYDRATOR", job_tag="hydrate")
    try:
        MODEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        token = os.getenv("HF_TOKEN", "").strip() or os.getenv("SSE_HF_TOKEN", "").strip() or None
        ready = []

        for fname, min_mb in MODEL_SPECS:
            target = MODEL_CACHE_DIR / fname
            min_bytes = int(min_mb * 1024 * 1024)
            if not (target.exists() and target.stat().st_size >= min_bytes):
                print(f"[CACHE] Memuat turun {fname} dari {VAULT_REPO}...", flush=True)
                cached = hf_hub_download(repo_id=VAULT_REPO, filename=fname, token=token)
                tmp_copy = MODEL_CACHE_DIR / f".tmp_{fname}"
                shutil.copy2(cached, tmp_copy)
                tmp_copy.replace(target)
            ready.append({"file": fname, "size_mb": round(target.stat().st_size / (1024 ** 2), 1)})

        sd_ok, has_vision, variant = _install_sd_cli_from_vault(MODEL_CACHE_DIR, token=token)
        if sd_ok and (MODEL_CACHE_DIR / "sd-cli").exists():
            ready.append({
                "file": "sd-cli",
                "size_mb": round((MODEL_CACHE_DIR / "sd-cli").stat().st_size / (1024 ** 2), 1),
            })

        BOOT_STATUS.update(
            {
                "ok": len(ready) >= (len(MODEL_SPECS) + 1) and sd_ok,
                "models_ready": ready,
                "sd_cli_ready": sd_ok,
                "sd_cli_supports_vision": has_vision,
                "sd_cli_variant": variant,
                "last_error": "",
                "booted_at_utc": datetime.now(timezone.utc).isoformat(),
            }
        )
    except Exception as exc:
        BOOT_STATUS["ok"] = False
        BOOT_STATUS["last_error"] = str(exc)
        print(f"[RALAT CACHE] {exc}", flush=True)
    finally:
        MEMORY_MANAGER.release_slot()
    return get_health_status()


def _ensure_ready_sync() -> None:
    if not BOOT_STATUS["ok"]:
        hydrate_hf_cache()
    if not BOOT_STATUS["ok"]:
        raise RuntimeError(f"Cache model / sd-cli belum sedia: {BOOT_STATUS.get('last_error')}")


def _get_effective_cpu_threads() -> str:
    try:
        cg2_cpu = Path("/sys/fs/cgroup/cpu.max")
        if cg2_cpu.exists():
            parts = cg2_cpu.read_text().strip().split()
            if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                quota = max(2, int(round(int(parts[0]) / int(parts[1]))))
                return str(min(8, quota))
    except Exception:
        pass
    return "4"


def _fit_to_target_dimensions(img_path: Path, target_w: Optional[int], target_h: Optional[int]) -> Tuple[int, int]:
    with Image.open(img_path) as im:
        rgb = im.convert("RGB")
        cur_w, cur_h = rgb.size
        if target_w and target_h and target_w > 0 and target_h > 0:
            if (cur_w, cur_h) != (int(target_w), int(target_h)):
                rgb = rgb.resize((int(target_w), int(target_h)), Image.Resampling.LANCZOS)
                rgb.save(img_path, format="PNG", optimize=True)
                return int(target_w), int(target_h)
        return cur_w, cur_h


# ==============================================================================
# 3. ENJIN INFERENS QWEN-IMAGE-2.1-TURBO (T2I & I2I / EDITING)
# ==============================================================================
def generate_qwen_turbo_on_space(payload_json: str) -> dict:
    """
    Menjana imej T2I dan I2I (Image Editing) menggunakan Qwen-Image-2.1-Turbo GGUF
    dan pengekod Qwen3-VL-8B + mmproj-F16 di atas vCPU + 16GB RAM sahaja.
    """
    req = json.loads(payload_json) if isinstance(payload_json, str) else payload_json
    mode = str(req.get("mode", "T2I")).upper().strip()
    if mode not in ("T2I", "I2I", "EDIT"):
        mode = "T2I"

    task_label = str(req.get("task", f"QWEN_TURBO_{mode}")).upper()
    MEMORY_MANAGER.acquire_slot(f"CPU_{task_label}", job_tag=task_label)
    work_dir = Path(tempfile.mkdtemp(prefix="hf_qwen_turbo_"))

    try:
        _ensure_ready_sync()
        t_total = time.perf_counter()

        prompt = str(req.get("prompt", "")).strip()
        if not prompt:
            raise ValueError("Parameter `prompt` kosong.")
        neg_prompt = str(req.get("negative_prompt", "")).strip()

        # Dimensi mesra 16GB RAM CPU (lalai 768x768; boleh dibesarkan 4x oleh RealESRGAN)
        width = int(req.get("width", 768))
        height = int(req.get("height", 768))
        # Qwen-Image-2.1-Turbo disuling khas untuk 8 langkah pada CFG 1.0
        steps = int(req.get("steps", 8))
        cfg_scale = float(req.get("cfg_scale", 1.0))
        strength = float(req.get("strength", 0.65))
        seed = int(req.get("seed", -1))
        sampling_method = str(req.get("sampling_method", "euler")).strip() or "euler"
        flow_shift = req.get("flow_shift", None)
        threads = _get_effective_cpu_threads()

        sd_bin = str(MODEL_CACHE_DIR / "sd-cli")
        denoiser = str(MODEL_CACHE_DIR / DENOISER_FILE)
        llm_te = str(MODEL_CACHE_DIR / LLM_ENCODER_FILE)
        vae_f = str(MODEL_CACHE_DIR / VAE_FILE)
        mmproj_f = str(MODEL_CACHE_DIR / MMPROJ_FILE)

        final_png = work_dir / "qwen_turbo_out.png"

        cmd: List[str] = [
            sd_bin,
            "--threads", threads,
            "--diffusion-model", denoiser,
            "--llm", llm_te,
            "--vae", vae_f,
            "--vae-tiling",
            "--cfg-scale", f"{cfg_scale:.2f}",
            "--sampling-method", sampling_method,
            "--steps", str(steps),
            "-W", str(width),
            "-H", str(height),
            "-s", str(seed),
            "-p", prompt,
            "-o", str(final_png),
        ]

        if flow_shift is not None:
            cmd.extend(["--flow-shift", f"{float(flow_shift):.2f}"])

        if neg_prompt:
            cmd.extend(["-n", neg_prompt])

        i2i_strategy = "none"
        if mode in ("I2I", "EDIT"):
            ref_b64 = str(req.get("reference_image_b64") or req.get("init_image_b64") or "").strip()
            if not ref_b64:
                raise ValueError("Mod I2I/EDIT memerlukan `reference_image_b64` atau `init_image_b64`.")

            raw_ref = ref_b64.split(",", 1)[1] if "," in ref_b64 else ref_b64
            ref_png = work_dir / "ref_input.png"
            ref_png.write_bytes(base64.b64decode(raw_ref))

            with Image.open(ref_png) as rim:
                rgb_ref = rim.convert("RGB")
                if bool(req.get("resize_ref_to_output", False)):
                    rgb_ref = rgb_ref.resize((width, height), Image.Resampling.LANCZOS)
                rgb_ref.save(ref_png, format="PNG")

            # Suntik projektor visual Qwen3-VL (--llm_vision) apabila disokong oleh sd-cli
            if BOOT_STATUS.get("sd_cli_supports_vision") and Path(mmproj_f).exists():
                cmd.extend(["--llm_vision", mmproj_f])

            use_init_img = bool(req.get("use_init_img", False))
            if use_init_img:
                cmd.extend(["--init-img", str(ref_png), "--strength", f"{strength:.2f}"])
                i2i_strategy = "init_img_denoise"
            else:
                # Lalai Qwen-Image-2.1 Edit: hantar gambar rujukan melalui bendera -r
                cmd.extend(["-r", str(ref_png)])
                i2i_strategy = "qwen_vl_ref_edit"

        t_gen = time.perf_counter()
        proc = subprocess.run(cmd, env=_sd_subprocess_env(), capture_output=True, text=True, timeout=600)
        gen_sec = round(time.perf_counter() - t_gen, 2)

        if proc.returncode != 0 or not final_png.exists():
            raise RuntimeError(f"sd-cli Qwen-Turbo {mode} gagal (rc={proc.returncode}): {proc.stderr[-800:]}")

        tgt_w = req.get("target_width")
        tgt_h = req.get("target_height")
        out_w, out_h = _fit_to_target_dimensions(
            final_png,
            int(tgt_w) if tgt_w else None,
            int(tgt_h) if tgt_h else None,
        )

        out_b64 = base64.b64encode(final_png.read_bytes()).decode("ascii")
        total_sec = round(time.perf_counter() - t_total, 2)

        return {
            "ok": True,
            "image_b64": out_b64,
            "metrics": {
                "backend": "HF Space CPU Basic (16GB RAM + vCPU Only)",
                "engine": "Qwen-Image-2.1-Turbo-GGUF (Q4_K_M) + Qwen3-VL-8B-UD-Q4_K_XL",
                "task": task_label,
                "mode": mode,
                "i2i_strategy": i2i_strategy,
                "steps": steps,
                "cfg_scale": cfg_scale,
                "output_dimensions": f"{out_w}x{out_h}",
                "gen_sec": gen_sec,
                "total_sec": total_sec,
                "sd_cli_variant": BOOT_STATUS.get("sd_cli_variant", ""),
                "ram_snapshot": MEMORY_MANAGER.snapshot(),
            },
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
        MEMORY_MANAGER.release_slot()


# ==============================================================================
# 4. STATUS KESIHATAN, PEMBERSIHAN MEMORI & ANTARA MUKA GRADIO API
# ==============================================================================
@spaces.GPU(duration=10)
def gpu_probe_slot() -> dict:
    """Penanda wajib untuk ZeroGPU startup; tidak dipanggil semasa render CPU."""
    return {"ok": True, "mode": "zero-probe-idle", "checked_at_utc": datetime.now(timezone.utc).isoformat()}


def force_unload_now() -> dict:
    MEMORY_MANAGER.unload_all(reason="manual_button")
    return get_health_status()


def get_health_status() -> dict:
    try:
        MODEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        disk = shutil.disk_usage(MODEL_CACHE_DIR)
        free_gb = round(disk.free / (1024 ** 3), 2)
    except Exception:
        free_gb = 0.0
    return {
        **BOOT_STATUS,
        "models_cached_count": len(BOOT_STATUS["models_ready"]),
        "disk_free_gb": free_gb,
        "memory_guard": MEMORY_MANAGER.snapshot(),
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def _background_boot() -> None:
    hydrate_hf_cache()
    while True:
        time.sleep(30)
        MEMORY_MANAGER.check_idle_watchdog()


threading.Thread(target=_background_boot, daemon=True).start()

with gr.Blocks(title="Qwen-Image-2.1-Turbo Engine (CPU Basic 16GB RAM + vCPU)") as demo:
    gr.Markdown(
        "## Qwen-Image-2.1-Turbo GGUF Engine — CPU Basic 16GB RAM + vCPU Only (No ZeroGPU)\n"
        "Menyokong penjanaan **T2I** (8 langkah) & **I2I / Image Editing** (`Qwen3-VL-8B` + `mmproj-F16`)."
    )
    status_box = gr.JSON(value=get_health_status, label="Status Cache 5 Fail Model & Telemetri RAM 16GB")
    api_in = gr.Textbox(
        label="API Payload JSON (T2I / I2I)",
        value='{"mode": "T2I", "prompt": "minimalist ceramic vase on warm travertine stone, soft studio sunlight", "width": 768, "height": 768, "steps": 8, "cfg_scale": 1.0}',
        lines=3,
    )
    api_out = gr.JSON(label="API Response JSON")

    with gr.Row():
        refresh_btn = gr.Button("Semak & Segerak 5 Fail Cache", variant="primary")
        gen_btn = gr.Button("Generate Qwen-Turbo (T2I / I2I)", variant="secondary")
        unload_btn = gr.Button("Unload Memori", variant="secondary")
        probe_btn = gr.Button("GPU Probe (Optional)", variant="secondary")

    refresh_btn.click(fn=hydrate_hf_cache, outputs=status_box, api_name="health")
    gen_btn.click(fn=generate_qwen_turbo_on_space, inputs=api_in, outputs=api_out, api_name="generate_qwen_turbo")
    unload_btn.click(fn=force_unload_now, outputs=status_box, api_name="unload")
    probe_btn.click(fn=gpu_probe_slot, outputs=api_out, api_name="gpu_probe")

demo.queue(default_concurrency_limit=1, max_size=64)
demo.launch(server_name="0.0.0.0", server_port=7860)
