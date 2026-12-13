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

VAULT_REPO = os.getenv("HF_VAULT_REPO", "braderdin007/chibi-models-vault")
MODEL_CACHE_DIR = Path("/tmp/chibi_models_cache")
MODEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)

# Inventori lengkap 9 model + 1 binari sd-cli (10 fail dari braderdin007/chibi-models-vault)
MODEL_SPECS: List[Tuple[str, float]] = [
    ("Qwen3-4B-Q4_K_M.gguf", 2300.0),
    ("flux-2-klein-4b-Q4_K_M.gguf", 2400.0),
    ("flux2-vae.safetensors", 300.0),
    ("xocialize__f2k_4B_consist_20260314.safetensors", 350.0),
    ("ximso__RealESRGAN_x4plus_anime_6B.pth", 15.0),
    ("xocialize__refcontrol-pose-klein-4b.safetensors", 80.0),
    ("itslenoid__flux2-klein-4b__comic-illustration-lora.safetensors", 85.0),
    ("adirik__flux2-klein-4B__pixelart_lora.safetensors", 330.0),
    ("hlky__RealESRGAN_x4plus_anime_6B__diffusion_pytorch_model.safetensors", 15.0),
]

LORA_MAP: Dict[str, Dict[str, str]] = {
    "CONSISTENCY": {
        "filename": "xocialize__f2k_4B_consist_20260314.safetensors",
        "stem": "xocialize__f2k_4B_consist_20260314",
        "trigger": "consistent character identity and lighting from reference",
    },
    "CONSIST": {
        "filename": "xocialize__f2k_4B_consist_20260314.safetensors",
        "stem": "xocialize__f2k_4B_consist_20260314",
        "trigger": "consistent character identity and lighting from reference",
    },
    "POSE": {
        "filename": "xocialize__refcontrol-pose-klein-4b.safetensors",
        "stem": "xocialize__refcontrol-pose-klein-4b",
        "trigger": "",
    },
    "POSE_REFCONTROL": {
        "filename": "xocialize__refcontrol-pose-klein-4b.safetensors",
        "stem": "xocialize__refcontrol-pose-klein-4b",
        "trigger": "",
    },
    "COMIC": {
        "filename": "itslenoid__flux2-klein-4b__comic-illustration-lora.safetensors",
        "stem": "itslenoid__flux2-klein-4b__comic-illustration-lora",
        "trigger": "comic book illustration style, clean ink linework",
    },
    "PIXEL_ART": {
        "filename": "adirik__flux2-klein-4B__pixelart_lora.safetensors",
        "stem": "adirik__flux2-klein-4B__pixelart_lora",
        "trigger": "pixel art style, crisp retro pixel grid",
    },
}

DEFAULT_UPSCALE_MODEL = "hlky__RealESRGAN_x4plus_anime_6B__diffusion_pytorch_model.safetensors"
FALLBACK_UPSCALE_MODEL = "ximso__RealESRGAN_x4plus_anime_6B.pth"

CONTAINER_RAM_CAP_GB = 16.0
SOFT_QUEUE_THRESHOLD_GB = 11.5
IDLE_UNLOAD_SECONDS = 120.0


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
    "hardware_mode": "CPU Basic (16GB RAM) + 10-File Vault Cache (A07-A12 Ready) + FIFO Queue",
    "vault_repo": VAULT_REPO,
    "cache_dir": str(MODEL_CACHE_DIR),
    "models_ready": [],
    "sd_cli_ready": False,
    "sd_cli_variant": "",
    "last_error": "",
    "booted_at_utc": "",
}


def _sd_subprocess_env() -> Dict[str, str]:
    env = os.environ.copy()
    prev_ld = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = f"{MODEL_CACHE_DIR}:{prev_ld}" if prev_ld else str(MODEL_CACHE_DIR)
    return env


def _verify_sd_cli_executable(bin_path: Path) -> bool:
    if not bin_path.exists() or bin_path.stat().st_size < 1024 * 1024:
        return False
    try:
        bin_path.chmod(bin_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        proc = subprocess.run(
            [str(bin_path), "--help"],
            env=_sd_subprocess_env(),
            capture_output=True,
            text=True,
            timeout=10,
        )
        return proc.returncode in (0, 1) and ("diffusion-model" in (proc.stdout + proc.stderr) or "usage" in (proc.stdout + proc.stderr).lower())
    except Exception:
        return False


def _install_cpu_sd_cli(dest_dir: Path, token: Optional[str] = None) -> Tuple[bool, str]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_bin = dest_dir / "sd-cli"
    marker = dest_dir / ".sd_cli_variant.txt"

    if _verify_sd_cli_executable(dest_bin) and marker.exists():
        return True, marker.read_text(encoding="utf-8").strip()

    # 1. Cuba tarik `sd-cli` terus daripada private vault braderdin007/chibi-models-vault
    try:
        cached_bin = hf_hub_download(repo_id=VAULT_REPO, filename="sd-cli", token=token)
        tmp_bin = dest_dir / ".tmp_sd-cli"
        shutil.copy2(cached_bin, tmp_bin)
        tmp_bin.replace(dest_bin)
        if _verify_sd_cli_executable(dest_bin):
            variant_label = f"{VAULT_REPO}/sd-cli"
            marker.write_text(variant_label, encoding="utf-8")
            return True, variant_label
    except Exception as vault_exc:
        print(f"[INFO] sd-cli vault fallback ke GitHub release: {vault_exc}", flush=True)

    # 2. Fallback kepada GitHub Release jika binari vault memerlukan .so tambahan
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
        return False, "none"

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
            return False, chosen["name"]
        shutil.copy2(found, dest_bin)
        dest_bin.chmod(dest_bin.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        for so in found.parent.rglob("*.so*"):
            if so.is_file():
                shutil.copy2(so, dest_dir / so.name)
        marker.write_text(chosen["name"], encoding="utf-8")
        return True, chosen["name"]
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

        sd_ok, variant = _install_cpu_sd_cli(MODEL_CACHE_DIR, token=token)
        if sd_ok and (MODEL_CACHE_DIR / "sd-cli").exists():
            ready.append({
                "file": "sd-cli",
                "size_mb": round((MODEL_CACHE_DIR / "sd-cli").stat().st_size / (1024 ** 2), 1),
            })

        BOOT_STATUS.update(
            {
                "ok": len(ready) >= len(MODEL_SPECS) and sd_ok,
                "models_ready": ready,
                "sd_cli_ready": sd_ok,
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


def _resolve_lora_for_request(req: Dict[str, Any], prompt: str) -> Tuple[str, Optional[str]]:
    """Menyelesaikan LoRA secara pintar untuk A07 (tiada LoRA), A08 (Consist), A10 (Pose), A11 (Style)."""
    lora_enabled_raw = req.get("lora_enabled", None)
    if lora_enabled_raw is False:
        return prompt, None

    lora_weight = float(req.get("lora_weight") or req.get("lora_strength") or 0.85)
    raw_lora_name = str(req.get("lora_name") or req.get("lora_filename") or "").strip()
    raw_lora_key = str(req.get("lora_key") or "").strip().upper()

    # Jika pengguna hantar nama fail LoRA terus (cth: daripada A10 atau A11)
    if raw_lora_name:
        cand_file = MODEL_CACHE_DIR / raw_lora_name
        if cand_file.exists():
            stem = cand_file.stem
            if f"<lora:{stem}" not in prompt:
                prompt = f"{prompt}, <lora:{stem}:{lora_weight:.2f}>"
            return prompt, cand_file.name

    # Jika pengguna hantar lora_key (CONSISTENCY, POSE, COMIC, PIXEL_ART)
    if raw_lora_key in LORA_MAP:
        spec = LORA_MAP[raw_lora_key]
        trig = spec.get("trigger", "").strip()
        if trig and trig.lower() not in prompt.lower():
            prompt = f"{prompt}, {trig}"
        if f"<lora:{spec['stem']}" not in prompt:
            prompt = f"{prompt}, <lora:{spec['stem']}:{lora_weight:.2f}>"
        return prompt, spec["filename"]

    # Keserasian belakang untuk mod I2I lama jika lora_enabled tidak dinyatakan False
    mode = str(req.get("mode", "T2I")).upper()
    if mode == "I2I" and lora_enabled_raw is not False:
        spec = LORA_MAP["CONSISTENCY"]
        if f"<lora:{spec['stem']}" not in prompt:
            prompt = f"{prompt}, {spec['trigger']} <lora:{spec['stem']}:{lora_weight:.2f}>"
        return prompt, spec["filename"]

    return prompt, None


def _fit_to_target_dimensions(img_path: Path, target_w: Optional[int], target_h: Optional[int]) -> Tuple[int, int]:
    """Menyelaraskan dimensi akhir hanya jika dimensi sasaran diminta, sambil mengekalkan orientasi."""
    with Image.open(img_path) as im:
        rgb = im.convert("RGB")
        cur_w, cur_h = rgb.size
        if target_w and target_h and target_w > 0 and target_h > 0:
            if (cur_w, cur_h) != (int(target_w), int(target_h)):
                rgb = rgb.resize((int(target_w), int(target_h)), Image.Resampling.LANCZOS)
                rgb.save(img_path, format="PNG", optimize=True)
                return int(target_w), int(target_h)
        return cur_w, cur_h


def _resolve_upscale_model_path(requested_model: str) -> Path:
    req_clean = requested_model.strip()
    if req_clean:
        cand = MODEL_CACHE_DIR / req_clean
        if cand.exists() and cand.stat().st_size > 1024 * 1024:
            return cand
    st_path = MODEL_CACHE_DIR / DEFAULT_UPSCALE_MODEL
    if st_path.exists() and st_path.stat().st_size > 1024 * 1024:
        return st_path
    return MODEL_CACHE_DIR / FALLBACK_UPSCALE_MODEL


def _run_upscale_step(
    src_png: Path,
    dst_png: Path,
    tile_size: int = 256,
    upscale_repeats: int = 1,
    model_name: str = DEFAULT_UPSCALE_MODEL,
) -> Tuple[float, str]:
    t0 = time.perf_counter()
    sd_bin = str(MODEL_CACHE_DIR / "sd-cli")
    up_model_path = _resolve_upscale_model_path(model_name)
    threads = _get_effective_cpu_threads()
    cmd = [
        sd_bin,
        "-M", "upscale",
        "--threads", threads,
        "--upscale-model", str(up_model_path),
        "--upscale-repeats", str(max(1, int(upscale_repeats))),
        "--upscale-tile-size", str(tile_size),
        "-i", str(src_png),
        "-o", str(dst_png),
    ]
    proc = subprocess.run(cmd, env=_sd_subprocess_env(), capture_output=True, text=True, timeout=360)
    if proc.returncode != 0 or not dst_png.exists():
        raise RuntimeError(f"sd-cli upscale gagal (rc={proc.returncode}): {proc.stderr[-600:]}")
    return round(time.perf_counter() - t0, 2), up_model_path.name


def generate_flux_on_space(payload_json: str) -> dict:
    """Menjana imej T2I/I2I FLUX.2-klein-4B + Multi-LoRA (A07/A08/A10/A11) pada CPU 16GB RAM."""
    req = json.loads(payload_json) if isinstance(payload_json, str) else payload_json
    mode = str(req.get("mode", "T2I")).upper()
    task_label = str(req.get("task", f"FLUX_{mode}")).upper()
    MEMORY_MANAGER.acquire_slot(f"CPU_{task_label}", job_tag=task_label)
    work_dir = Path(tempfile.mkdtemp(prefix="hf_flux_"))
    try:
        _ensure_ready_sync()
        t_total = time.perf_counter()

        raw_prompt = str(req.get("prompt", "")).strip()
        if not raw_prompt:
            raise ValueError("Parameter `prompt` kosong.")
        neg_prompt = str(req.get("negative_prompt", "")).strip()
        prompt, active_lora_file = _resolve_lora_for_request(req, raw_prompt)

        width = int(req.get("width", 448))
        height = int(req.get("height", 768))
        steps = int(req.get("steps", 4))
        cfg_scale = float(req.get("cfg_scale", 1.0))
        strength = float(req.get("strength", 0.60))
        seed = int(req.get("seed", -1))
        # Hormati bendera upscale_4x (False apabila dipanggil oleh A07/A08/A10/A11)
        upscale_4x = bool(req.get("upscale_4x", False))
        threads = _get_effective_cpu_threads()

        sd_bin = str(MODEL_CACHE_DIR / "sd-cli")
        denoiser = str(MODEL_CACHE_DIR / "flux-2-klein-4b-Q4_K_M.gguf")
        llm_te = str(MODEL_CACHE_DIR / "Qwen3-4B-Q4_K_M.gguf")
        vae_f = str(MODEL_CACHE_DIR / "flux2-vae.safetensors")

        base_png = work_dir / "base_gen.png"
        final_png = work_dir / "final_out.png"

        cmd: List[str] = [
            sd_bin,
            "--threads", threads,
            "--diffusion-model", denoiser,
            "--llm", llm_te,
            "--vae", vae_f,
            "--vae-tiling",
            "--lora-model-dir", str(MODEL_CACHE_DIR),
            "--cfg-scale", f"{cfg_scale:.2f}",
            "--sampling-method", "euler",
            "--steps", str(steps),
            "-W", str(width),
            "-H", str(height),
            "-s", str(seed),
            "-p", prompt,
            "-o", str(base_png if upscale_4x else final_png),
        ]

        if neg_prompt:
            cmd.extend(["-n", neg_prompt])

        if mode == "I2I":
            ref_b64 = str(req.get("reference_image_b64") or req.get("init_image_b64") or "").strip()
            if not ref_b64:
                raise ValueError("Mod I2I memerlukan reference_image_b64.")
            raw_ref = ref_b64.split(",", 1)[1] if "," in ref_b64 else ref_b64
            ref_png = work_dir / "ref_input.png"
            ref_png.write_bytes(base64.b64decode(raw_ref))
            with Image.open(ref_png) as rim:
                rgb_ref = rim.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
                rgb_ref.save(ref_png, format="PNG")
            cmd.extend(["--init-img", str(ref_png), "--strength", f"{strength:.2f}"])

        t_gen = time.perf_counter()
        proc = subprocess.run(cmd, env=_sd_subprocess_env(), capture_output=True, text=True, timeout=420)
        gen_sec = round(time.perf_counter() - t_gen, 2)
        target_chk = base_png if upscale_4x else final_png
        if proc.returncode != 0 or not target_chk.exists():
            raise RuntimeError(f"sd-cli {mode} gagal (rc={proc.returncode}): {proc.stderr[-700:]}")

        up_sec = 0.0
        if upscale_4x:
            up_sec, _ = _run_upscale_step(base_png, final_png, tile_size=256, upscale_repeats=1)
            tgt_w = req.get("target_width")
            tgt_h = req.get("target_height")
            _fit_to_target_dimensions(
                final_png,
                int(tgt_w) if tgt_w else None,
                int(tgt_h) if tgt_h else None,
            )

        out_w, out_h = _fit_to_target_dimensions(final_png, None, None)
        out_b64 = base64.b64encode(final_png.read_bytes()).decode("ascii")
        total_sec = round(time.perf_counter() - t_total, 2)
        return {
            "ok": True,
            "image_b64": out_b64,
            "metrics": {
                "backend": "HF Space CPU Basic (16GB RAM)",
                "task": task_label,
                "mode": mode,
                "lora_used": active_lora_file,
                "output_dimensions": f"{out_w}x{out_h}",
                "gen_sec": gen_sec,
                "upscale_sec": up_sec,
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


def upscale_anime_on_space(payload_json: str) -> dict:
    """Menjalankan RealESRGAN 4x (.safetensors / .pth) untuk A09 & A12 sambil mengekalkan nisbah aspek."""
    req = json.loads(payload_json) if isinstance(payload_json, str) else payload_json
    MEMORY_MANAGER.acquire_slot("CPU_UPSCALER_4X", job_tag="upscale")
    work_dir = Path(tempfile.mkdtemp(prefix="hf_up_"))
    try:
        _ensure_ready_sync()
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
        req_model = str(req.get("model", DEFAULT_UPSCALE_MODEL)).strip()

        scale_mult = 4 ** upscale_repeats
        default_exp_w = in_w * scale_mult
        default_exp_h = in_h * scale_mult

        target_w = int(req.get("target_width") or req.get("width") or default_exp_w)
        target_h = int(req.get("target_height") or req.get("height") or default_exp_h)

        up_sec, used_model = _run_upscale_step(
            in_png,
            out_png,
            tile_size=tile_size,
            upscale_repeats=upscale_repeats,
            model_name=req_model,
        )
        final_w, final_h = _fit_to_target_dimensions(out_png, target_w, target_h)
        out_b64 = base64.b64encode(out_png.read_bytes()).decode("ascii")
        return {
            "ok": True,
            "image_b64": out_b64,
            "metrics": {
                "backend": "HF Space CPU Basic (16GB RAM)",
                "model_used": used_model,
                "upscale_sec": up_sec,
                "input_dimensions": f"{in_w}x{in_h}",
                "target_dimensions": f"{final_w}x{final_h}",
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
    return {"ok": True, "mode": "zero-a10g-probe", "checked_at_utc": datetime.now(timezone.utc).isoformat()}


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
        "lora_profiles_active": list(LORA_MAP.keys()),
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

with gr.Blocks(title="PS2N Mini-Engine (CPU Basic 16GB RAM + 10-File Vault Cache)") as demo:
    gr.Markdown("## PS2N Chibi 2D Mini-Engine — CPU Basic 16GB RAM + 10-File Vault Cache (A07-A12) + FIFO Queue")
    status_box = gr.JSON(value=get_health_status, label="Status Cache 10 Fail Vault & Telemetri Pelayan")
    api_in = gr.Textbox(label="API Payload JSON (A07 - A12)", value="{}", lines=2)
    api_out = gr.JSON(label="API Response JSON")

    with gr.Row():
        refresh_btn = gr.Button("Semak & Segerak 10 Fail Cache", variant="primary")
        flux_trigger = gr.Button("Generate FLUX (A07-A11)", variant="secondary")
        up_trigger = gr.Button("Upscale 4x (A09/A12)", variant="secondary")
        unload_btn = gr.Button("Unload Memori", variant="secondary")
        probe_btn = gr.Button("GPU Probe (Optional)", variant="secondary")

    refresh_btn.click(fn=hydrate_hf_cache, outputs=status_box, api_name="health")
    flux_trigger.click(fn=generate_flux_on_space, inputs=api_in, outputs=api_out, api_name="generate_flux")
    up_trigger.click(fn=upscale_anime_on_space, inputs=api_in, outputs=api_out, api_name="upscale_anime")
    unload_btn.click(fn=force_unload_now, outputs=status_box, api_name="unload")
    probe_btn.click(fn=gpu_probe_slot, outputs=api_out, api_name="gpu_probe")

demo.queue(default_concurrency_limit=1, max_size=64)
demo.launch(server_name="0.0.0.0", server_port=7860)
