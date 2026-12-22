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

# Inventori lengkap 16 fail model + 1 binari sd-cli (17 fail dari braderdin007/qwen-turbo-engine)
MODEL_SPECS: List[Tuple[str, float]] = [
    ("qwen-image-2.1-turbo-Q4_K_M.gguf", 4000.0),
    ("Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf", 4900.0),
    ("qwen_image_2.1_vae_bf16.safetensors", 640.0),
    ("mmproj-F16.gguf", 1100.0),
    ("RealESRGAN_x4plus.safetensors", 60.0),
    ("4x-UltraSharp.pth", 60.0),
    ("flymy_realism.safetensors", 85.0),
    ("qwenImage-2511-hyper-realistic-portrait-HRP_20.safetensors", 220.0),
    ("ISOMETRIC-REDMOND-QWENIMAGE.safetensors", 550.0),
    ("illustration-1.0-qwen-image.safetensors", 720.0),
    ("Qwen-Edit-Relight.safetensors", 220.0),
    ("qwenimage-2511-lora-relight-epoch-2.safetensors", 440.0),
    ("RMBG-2.0-ONNX-model_fp16.onnx", 480.0),
    ("RMBG-2.0-ONNX-model_int8.onnx", 340.0),
    ("BiRefNet-ONNX-model.onnx", 920.0),
    ("BiRefNet-ONNX-model_fp16.onnx", 460.0),
]

DENOISER_FILE = "qwen-image-2.1-turbo-Q4_K_M.gguf"
LLM_ENCODER_FILE = "Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf"
VAE_FILE = "qwen_image_2.1_vae_bf16.safetensors"
MMPROJ_FILE = "mmproj-F16.gguf"

DEFAULT_PHOTO_UPSCALER = "RealESRGAN_x4plus.safetensors"
ULTRASHARP_UPSCALER = "4x-UltraSharp.pth"
DEFAULT_BG_MODEL = "RMBG-2.0-ONNX-model_fp16.onnx"

QWEN_LORA_MAP: Dict[str, Dict[str, str]] = {
    "REALISM": {
        "filename": "flymy_realism.safetensors",
        "stem": "flymy_realism",
        "trigger": "realism",
    },
    "HYPER_PORTRAIT": {
        "filename": "qwenImage-2511-hyper-realistic-portrait-HRP_20.safetensors",
        "stem": "qwenImage-2511-hyper-realistic-portrait-HRP_20",
        "trigger": "hyper realistic portrait, natural skin texture, studio lighting",
    },
    "ISOMETRIC_3D": {
        "filename": "ISOMETRIC-REDMOND-QWENIMAGE.safetensors",
        "stem": "ISOMETRIC-REDMOND-QWENIMAGE",
        "trigger": "Isometric, IsometricRedm",
    },
    "FLAT_ILLUSTRATION": {
        "filename": "illustration-1.0-qwen-image.safetensors",
        "stem": "illustration-1.0-qwen-image",
        "trigger": "clean flat vector editorial illustration",
    },
    "RELIGHT_2509": {
        "filename": "Qwen-Edit-Relight.safetensors",
        "stem": "Qwen-Edit-Relight",
        "trigger": "relight scene with balanced directional lighting",
    },
    "RELIGHT_2511": {
        "filename": "qwenimage-2511-lora-relight-epoch-2.safetensors",
        "stem": "qwenimage-2511-lora-relight-epoch-2",
        "trigger": "cinematic relight, natural soft shadows",
    },
}

ONNX_BG_MODELS: Dict[str, str] = {
    "RMBG2_FP16": "RMBG-2.0-ONNX-model_fp16.onnx",
    "RMBG2_INT8": "RMBG-2.0-ONNX-model_int8.onnx",
    "BIREFNET_FP32": "BiRefNet-ONNX-model.onnx",
    "BIREFNET_FP16": "BiRefNet-ONNX-model_fp16.onnx",
}

CONTAINER_RAM_CAP_GB = 90.0
SOFT_QUEUE_THRESHOLD_GB = 82.0
IDLE_UNLOAD_SECONDS = 180.0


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


def get_container_cpu_stats() -> Dict[str, Any]:
    logical_cpus = os.cpu_count() or 4
    quota_vcpus: Optional[float] = None
    raw_cpu_max = "unknown"
    try:
        cg2_cpu = Path("/sys/fs/cgroup/cpu.max")
        if cg2_cpu.exists():
            raw_cpu_max = cg2_cpu.read_text().strip()
            parts = raw_cpu_max.split()
            if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                quota_vcpus = round(int(parts[0]) / int(parts[1]), 2)
    except Exception:
        pass

    if quota_vcpus is not None:
        eff_threads = max(2, min(16, int(round(quota_vcpus))))
    else:
        eff_threads = max(4, min(16, logical_cpus))

    return {
        "logical_vcpus_host": logical_cpus,
        "cgroup_cpu_max": raw_cpu_max,
        "cgroup_vcpu_quota": quota_vcpus if quota_vcpus is not None else float(logical_cpus),
        "effective_sd_threads": eff_threads,
    }


def _get_effective_cpu_threads() -> str:
    return str(get_container_cpu_stats()["effective_sd_threads"])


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

        raw_prompt = str(req.get("prompt", "")).strip()
        if not raw_prompt:
            raise ValueError("Parameter `prompt` kosong.")
        neg_prompt = str(req.get("negative_prompt", "")).strip()

        prompt = raw_prompt
        active_lora_file: Optional[str] = None
        if req.get("lora_enabled", True) is not False:
            lora_weight = float(req.get("lora_weight") or req.get("lora_strength") or 0.85)
            raw_lora_name = str(req.get("lora_name") or req.get("lora_filename") or "").strip()
            raw_lora_key = str(req.get("lora_key") or "").strip().upper()
            if raw_lora_name and (MODEL_CACHE_DIR / raw_lora_name).exists():
                cand_f = MODEL_CACHE_DIR / raw_lora_name
                if f"<lora:{cand_f.stem}" not in prompt:
                    prompt = f"{prompt}, <lora:{cand_f.stem}:{lora_weight:.2f}>"
                active_lora_file = cand_f.name
            elif raw_lora_key in QWEN_LORA_MAP:
                spec = QWEN_LORA_MAP[raw_lora_key]
                trig = spec.get("trigger", "").strip()
                if trig and trig.lower() not in prompt.lower():
                    prompt = f"{prompt}, {trig}"
                if f"<lora:{spec['stem']}" not in prompt:
                    prompt = f"{prompt}, <lora:{spec['stem']}:{lora_weight:.2f}>"
                active_lora_file = spec["filename"]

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
            *(["--vae-tiling"] if (int(width) * int(height)) >= 1048576 else []),
            "--lora-model-dir", str(MODEL_CACHE_DIR),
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
                "lora_used": active_lora_file,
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
# 4. STATUS KESIHATAN, UPSCALER 4X, ONNX BG REMOVER & ANTARA MUKA GRADIO API
# ==============================================================================
def upscale_qwen_on_space(payload_json: str) -> dict:
    """Membesarkan imej 4x menggunakan RealESRGAN_x4plus.safetensors atau 4x-UltraSharp.pth."""
    req = json.loads(payload_json) if isinstance(payload_json, str) else payload_json
    MEMORY_MANAGER.acquire_slot("CPU_QWEN_UPSCALE_4X", job_tag="upscale_qwen")
    work_dir = Path(tempfile.mkdtemp(prefix="hf_qwen_up_"))
    try:
        _ensure_ready_sync()
        t0 = time.perf_counter()
        img_b64 = str(req.get("image_b64") or req.get("input_image_b64") or "").strip()
        if not img_b64:
            raise ValueError("image_b64 kosong.")
        raw_img = img_b64.split(",", 1)[1] if "," in img_b64 else img_b64
        in_png = work_dir / "in.png"
        out_png = work_dir / "out.png"
        in_png.write_bytes(base64.b64decode(raw_img))

        with Image.open(in_png) as im_in:
            in_w, in_h = im_in.size

        tile_size = int(req.get("tile_size", 256))
        upscale_repeats = max(1, int(req.get("upscale_repeats", 1)))
        req_model = str(req.get("model") or DEFAULT_PHOTO_UPSCALER).strip()
        if req_model.upper() == "ULTRASHARP":
            req_model = ULTRASHARP_UPSCALER
        elif req_model.upper() == "REALESRGAN":
            req_model = DEFAULT_PHOTO_UPSCALER

        model_path = MODEL_CACHE_DIR / req_model
        if not model_path.exists():
            model_path = MODEL_CACHE_DIR / DEFAULT_PHOTO_UPSCALER

        scale_mult = 4 ** upscale_repeats
        target_w = int(req.get("target_width") or req.get("width") or (in_w * scale_mult))
        target_h = int(req.get("target_height") or req.get("height") or (in_h * scale_mult))
        threads = _get_effective_cpu_threads()

        cmd = [
            str(MODEL_CACHE_DIR / "sd-cli"),
            "-M", "upscale",
            "--threads", threads,
            "--upscale-model", str(model_path),
            "--upscale-repeats", str(upscale_repeats),
            "--upscale-tile-size", str(tile_size),
            "-i", str(in_png),
            "-o", str(out_png),
        ]
        proc = subprocess.run(cmd, env=_sd_subprocess_env(), capture_output=True, text=True, timeout=480)
        if proc.returncode != 0 or not out_png.exists():
            raise RuntimeError(f"sd-cli upscale gagal (rc={proc.returncode}): {proc.stderr[-700:]}")

        final_w, final_h = _fit_to_target_dimensions(out_png, target_w, target_h)
        out_b64 = base64.b64encode(out_png.read_bytes()).decode("ascii")
        return {
            "ok": True,
            "image_b64": out_b64,
            "metrics": {
                "backend": "HF Space CPU Basic (16GB RAM + vCPU Only)",
                "model_used": model_path.name,
                "input_dimensions": f"{in_w}x{in_h}",
                "target_dimensions": f"{final_w}x{final_h}",
                "elapsed_sec": round(time.perf_counter() - t0, 2),
                "ram_snapshot": MEMORY_MANAGER.snapshot(),
            },
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
        MEMORY_MANAGER.release_slot()


def remove_bg_on_space(payload_json: str) -> dict:
    """Membuang latar belakang imej di atas CPU menggunakan RMBG-2.0 atau BiRefNet ONNX."""
    import numpy as np
    import onnxruntime as ort

    req = json.loads(payload_json) if isinstance(payload_json, str) else payload_json
    MEMORY_MANAGER.acquire_slot("CPU_ONNX_RMBG", job_tag="remove_bg")
    work_dir = Path(tempfile.mkdtemp(prefix="hf_qwen_rmbg_"))
    try:
        _ensure_ready_sync()
        t0 = time.perf_counter()
        img_b64 = str(req.get("image_b64") or req.get("input_image_b64") or "").strip()
        if not img_b64:
            raise ValueError("image_b64 kosong.")
        raw_img = img_b64.split(",", 1)[1] if "," in img_b64 else img_b64
        in_png = work_dir / "in.png"
        out_png = work_dir / "cutout_rgba.png"
        in_png.write_bytes(base64.b64decode(raw_img))

        req_key = str(req.get("model_key") or "").strip().upper()
        req_model = str(req.get("model") or "").strip()
        if req_key in ONNX_BG_MODELS:
            model_fname = ONNX_BG_MODELS[req_key]
        elif req_model and (MODEL_CACHE_DIR / req_model).exists():
            model_fname = req_model
        else:
            model_fname = DEFAULT_BG_MODEL

        model_path = MODEL_CACHE_DIR / model_fname
        if not model_path.exists():
            raise FileNotFoundError(f"Model ONNX tidak ditemui dalam cache: {model_fname}")

        with Image.open(in_png) as im_orig:
            rgba_orig = im_orig.convert("RGBA")
            orig_w, orig_h = rgba_orig.size
            rgb_resized = rgba_orig.convert("RGB").resize((1024, 1024), Image.Resampling.BILINEAR)

        arr = np.asarray(rgb_resized, dtype=np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        arr = (arr - mean) / std
        chw = np.transpose(arr, (2, 0, 1))[None, ...]

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = int(_get_effective_cpu_threads())
        sess = ort.InferenceSession(str(model_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
        inp_meta = sess.get_inputs()[0]
        inp_tensor = chw.astype(np.float16) if "float16" in inp_meta.type else chw.astype(np.float32)

        outputs = sess.run(None, {inp_meta.name: inp_tensor})
        pred = outputs[-1].astype(np.float32)
        while pred.ndim > 2:
            pred = pred[0]

        if pred.min() < 0.0 or pred.max() > 1.0:
            pred = 1.0 / (1.0 + np.exp(-np.clip(pred, -30.0, 30.0)))
        p_min, p_max = float(pred.min()), float(pred.max())
        if p_max > p_min:
            pred = (pred - p_min) / (p_max - p_min)

        mask_u8 = (pred * 255.0).clip(0, 255).astype(np.uint8)
        mask_img = Image.fromarray(mask_u8, mode="L").resize((orig_w, orig_h), Image.Resampling.LANCZOS)
        rgba_orig.putalpha(mask_img)
        rgba_orig.save(out_png, format="PNG", optimize=True)

        del sess
        out_b64 = base64.b64encode(out_png.read_bytes()).decode("ascii")
        return {
            "ok": True,
            "image_b64": out_b64,
            "metrics": {
                "backend": "HF Space CPU ONNX Runtime",
                "model_used": model_fname,
                "output_dimensions": f"{orig_w}x{orig_h}",
                "color_mode": "RGBA",
                "elapsed_sec": round(time.perf_counter() - t0, 2),
                "ram_snapshot": MEMORY_MANAGER.snapshot(),
            },
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
        MEMORY_MANAGER.release_slot()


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
        "cpu_guard": get_container_cpu_stats(),
        "memory_guard": MEMORY_MANAGER.snapshot(),
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def check_android_env() -> dict:
    """Semakan baca-sahaja kesediaan kontena untuk Android (AVD/KVM, Redroid/Waydroid, atau Headless Browser)."""
    import platform

    def _dev_info(path_str: str) -> Dict[str, Any]:
        dev = Path(path_str)
        exists = dev.exists()
        info: Dict[str, Any] = {
            "exists": exists,
            "r_ok": os.access(path_str, os.R_OK) if exists else False,
            "w_ok": os.access(path_str, os.W_OK) if exists else False,
        }
        if exists:
            try:
                st = dev.stat()
                info["mode"] = oct(st.st_mode & 0o777)
            except Exception as exc:
                info["stat_err"] = str(exc)
        return info

    kvm_info = _dev_info("/dev/kvm")
    kvm_open_ok = False
    kvm_open_err = ""
    if kvm_info["exists"]:
        try:
            fd = os.open("/dev/kvm", os.O_RDWR)
            os.close(fd)
            kvm_open_ok = True
        except Exception as exc:
            kvm_open_err = str(exc)
    kvm_info["open_rw_ok"] = kvm_open_ok
    if kvm_open_err:
        kvm_info["open_rw_err"] = kvm_open_err

    devices = {
        "kvm": kvm_info,
        "binder": _dev_info("/dev/binder"),
        "hwbinder": _dev_info("/dev/hwbinder"),
        "vndbinder": _dev_info("/dev/vndbinder"),
        "binderfs": _dev_info("/dev/binderfs"),
        "ashmem": _dev_info("/dev/ashmem"),
        "fuse": _dev_info("/dev/fuse"),
        "net_tun": _dev_info("/dev/net/tun"),
    }

    fs_text = ""
    try:
        fs_text = Path("/proc/filesystems").read_text(encoding="utf-8", errors="ignore")
    except Exception:
        pass
    kernel_fs = {
        "binder_fs": "binder" in fs_text,
        "overlay_fs": "overlay" in fs_text,
        "squashfs": "squashfs" in fs_text,
    }

    cpu_flags = {"vmx_intel": False, "svm_amd": False, "hypervisor": False}
    try:
        cpuinfo = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore")
        for line in cpuinfo.splitlines():
            if line.lower().startswith("flags"):
                tokens = set(line.split(":", 1)[1].split())
                cpu_flags["vmx_intel"] = "vmx" in tokens
                cpu_flags["svm_amd"] = "svm" in tokens
                cpu_flags["hypervisor"] = "hypervisor" in tokens
                break
    except Exception:
        pass

    proc_caps: Dict[str, str] = {}
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith(("Uid:", "Gid:", "NoNewPrivs:", "CapEff:", "CapPrm:", "CapBnd:")):
                k, v = line.split(":", 1)
                proc_caps[k] = v.strip()
    except Exception:
        pass

    tools_list = [
        "qemu-system-x86_64", "docker", "podman", "lxc", "adb",
        "Xvfb", "chromium", "google-chrome", "ffmpeg", "java", "apt-get",
    ]
    tools = {t: (shutil.which(t) or None) for t in tools_list}

    try:
        disk_tmp_free = round(shutil.disk_usage("/tmp").free / (1024 ** 3), 2)
    except Exception:
        disk_tmp_free = 0.0
    try:
        disk_root_free = round(shutil.disk_usage("/").free / (1024 ** 3), 2)
    except Exception:
        disk_root_free = 0.0

    is_root = (os.geteuid() == 0) if hasattr(os, "geteuid") else False
    binder_any = any(devices[k]["exists"] for k in ("binder", "hwbinder", "vndbinder", "binderfs")) or kernel_fs["binder_fs"]
    avd_kvm_ready = bool(kvm_open_ok)
    redroid_ready = bool(binder_any and is_root)

    if avd_kvm_ready and redroid_ready:
        summary = "KVM dan Binder tersedia dengan akses penuh: AVD/QEMU dan Redroid/Waydroid boleh diuji."
    elif avd_kvm_ready:
        summary = "KVM R/W tersedia (AVD/QEMU boleh pecut perkakasan), tetapi Binder/root tiada (Redroid/Waydroid tak sesuai)."
    elif redroid_ready:
        summary = "Binder + root tersedia (Redroid/Waydroid boleh diuji), tetapi /dev/kvm tiada (AVD/QEMU akan sangat perlahan)."
    else:
        summary = "Tiada /dev/kvm R/W dan tiada Binder/root. Tidak sesuai untuk Android emulator; paling lancar guna Playwright/Camoufox/worker Python berat."

    return {
        "ok": True,
        "verdict": {
            "avd_kvm_ready": avd_kvm_ready,
            "redroid_waydroid_ready": redroid_ready,
            "is_root": is_root,
            "summary": summary,
        },
        "platform": {
            "uname": platform.uname()._asdict(),
            "euid": os.geteuid() if hasattr(os, "geteuid") else None,
            "proc_status": proc_caps,
        },
        "devices": devices,
        "kernel_filesystems": kernel_fs,
        "cpu_flags": cpu_flags,
        "resources": {
            "cpu": get_container_cpu_stats(),
            "ram": get_container_ram_stats(),
            "disk_tmp_free_gb": disk_tmp_free,
            "disk_root_free_gb": disk_root_free,
        },
        "tools": tools,
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def _background_boot() -> None:
    try:
        diag = check_android_env()
        print("[ANDROID_DIAG] " + json.dumps(diag["verdict"], ensure_ascii=False), flush=True)
        print("[ANDROID_DIAG_DETAIL] " + json.dumps({
            "kvm": diag["devices"]["kvm"],
            "binder_dev": diag["devices"]["binder"],
            "binderfs": diag["devices"]["binderfs"],
            "kernel_fs": diag["kernel_filesystems"],
            "cpu_flags": diag["cpu_flags"],
            "euid": diag["platform"]["euid"],
            "cap_eff": diag["platform"]["proc_status"].get("CapEff", ""),
        }, ensure_ascii=False), flush=True)
    except Exception as exc:
        print(f"[ANDROID_DIAG_ERR] {exc}", flush=True)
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
    status_box = gr.JSON(value=get_health_status, label="Status Cache 17 Fail Vault & Telemetri RAM")
    api_in = gr.Textbox(
        label="API Payload JSON (T2I / I2I / LoRA / Upscale / RemoveBG)",
        value='{"mode": "T2I", "prompt": "minimalist ceramic vase on warm travertine stone, soft studio sunlight", "width": 768, "height": 768, "steps": 8, "cfg_scale": 1.0}',
        lines=3,
    )
    api_out = gr.JSON(label="API Response JSON")

    with gr.Row():
        refresh_btn = gr.Button("Semak & Segerak 17 Fail Cache", variant="primary")
        gen_btn = gr.Button("Generate Qwen-Turbo (T2I / I2I / LoRA)", variant="secondary")
        up_btn = gr.Button("Upscale 4x (RealESRGAN / UltraSharp)", variant="secondary")
        rmbg_btn = gr.Button("Remove BG (RMBG-2.0 / BiRefNet)", variant="secondary")
        unload_btn = gr.Button("Unload Memori", variant="secondary")
        probe_btn = gr.Button("GPU Probe (Optional)", variant="secondary")
        android_btn = gr.Button("Semak Sokongan Android", variant="secondary")

    refresh_btn.click(fn=hydrate_hf_cache, outputs=status_box, api_name="health")
    gen_btn.click(fn=generate_qwen_turbo_on_space, inputs=api_in, outputs=api_out, api_name="generate_qwen_turbo")
    up_btn.click(fn=upscale_qwen_on_space, inputs=api_in, outputs=api_out, api_name="upscale_qwen")
    rmbg_btn.click(fn=remove_bg_on_space, inputs=api_in, outputs=api_out, api_name="remove_bg")
    unload_btn.click(fn=force_unload_now, outputs=status_box, api_name="unload")
    probe_btn.click(fn=gpu_probe_slot, outputs=api_out, api_name="gpu_probe")
    android_btn.click(fn=check_android_env, outputs=api_out, api_name="android_diag")

demo.queue(default_concurrency_limit=2, max_size=64)
demo.launch(server_name="0.0.0.0", server_port=7860)
