import base64
import ctypes
import gc
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import gradio as gr
import psutil
from huggingface_hub import hf_hub_download
from llama_cpp import Llama, llama_chat_format
from PIL import Image

try:
    import spaces
except ImportError:
    class _FallbackSpaces:
        @staticmethod
        def GPU(fn=None, **kwargs):
            return fn if fn is not None else (lambda f: f)
    spaces = _FallbackSpaces()

MODEL_REPO = os.getenv("HF_MODEL_REPO", "braderdin007/qwen3.5-4b-vlm-gguf")
SD_CPP_LATEST_API = "https://api.github.com/repos/leejet/stable-diffusion.cpp/releases/latest"
_SD_CLI_CACHE: Dict[str, Any] = {"bin": None, "env": None, "help": ""}


def _ensure_compatible_sd_cli(vault_sd_cli: Path) -> tuple[Path, dict[str, str]]:
    """Mengesahkan binari sd-cli; guna arkib rasmi Linux CPU jika GLIBC tidak serasi."""
    if _SD_CLI_CACHE["bin"] is not None and Path(_SD_CLI_CACHE["bin"]).exists():
        return _SD_CLI_CACHE["bin"], _SD_CLI_CACHE["env"]

    fallback_dir = DISK_CACHE_DIR / "sd_cpp_ubuntu24"
    fallback_bin = fallback_dir / "sd-cli"

    for cand in (fallback_bin, vault_sd_cli):
        if cand.exists() and cand.is_file():
            try:
                cand.chmod(cand.stat().st_mode | 0o755)
                env_chk = os.environ.copy()
                prev_ld = env_chk.get("LD_LIBRARY_PATH", "")
                env_chk["LD_LIBRARY_PATH"] = f"{cand.parent}:{prev_ld}" if prev_ld else str(cand.parent)
                proc = subprocess.run([str(cand), "--help"], env=env_chk, capture_output=True, text=True, timeout=10)
                help_txt = f"{proc.stdout}\n{proc.stderr}"
                if proc.returncode in (0, 1) and (
                    "--diffusion-model" in proc.stdout
                    or "-m" in proc.stdout
                    or "--upscale-model" in proc.stdout
                ):
                    _SD_CLI_CACHE.update({"bin": cand, "env": env_chk, "help": help_txt})
                    return cand, env_chk
            except Exception:
                pass

    import io
    import stat
    import tempfile
    import urllib.request
    import zipfile

    fallback_dir.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(
        SD_CPP_LATEST_API,
        headers={"Accept": "application/vnd.github+json", "User-Agent": "MiniEngine-HF/1.0"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        rel_data = json.loads(resp.read().decode("utf-8"))

    chosen_asset = next(
        (
            a for a in rel_data.get("assets", [])
            if ("ubuntu" in a.get("name", "").lower() or "linux" in a.get("name", "").lower())
            and a.get("name", "").lower().endswith(".zip")
            and not any(g in a.get("name", "").lower() for g in ("cuda", "rocm", "vulkan", "sycl", "opencl", "hip"))
        ),
        None,
    )
    if not chosen_asset:
        raise RuntimeError("Tiada aset Linux CPU ditemui pada GitHub releases/latest stable-diffusion.cpp.")

    with urllib.request.urlopen(chosen_asset["browser_download_url"], timeout=180) as dl:
        zip_bytes = dl.read()

    tmp_extract = Path(tempfile.mkdtemp(prefix="sd_u24_"))
    try:
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
            zf.extractall(tmp_extract)
        found_cli = next((p for p in tmp_extract.rglob("sd-cli") if p.is_file()), None)
        if not found_cli:
            found_cli = next((p for p in tmp_extract.rglob("sd") if p.is_file()), None)
        if not found_cli:
            raise RuntimeError("Fail boleh laku sd-cli tidak ditemui selepas ekstrak arkib GitHub.")

        shutil.copy2(found_cli, fallback_bin)
        fallback_bin.chmod(fallback_bin.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        for so_file in found_cli.parent.rglob("*.so*"):
            if so_file.is_file():
                shutil.copy2(so_file, fallback_dir / so_file.name)
    finally:
        shutil.rmtree(tmp_extract, ignore_errors=True)

    env_ready = os.environ.copy()
    prev_ld = env_ready.get("LD_LIBRARY_PATH", "")
    env_ready["LD_LIBRARY_PATH"] = f"{fallback_dir}:{prev_ld}" if prev_ld else str(fallback_dir)
    try:
        _hp = subprocess.run([str(fallback_bin), "--help"], env=env_ready, capture_output=True, text=True, timeout=10)
        _h_txt = f"{_hp.stdout}\n{_hp.stderr}"
    except Exception:
        _h_txt = ""
    _SD_CLI_CACHE.update({"bin": fallback_bin, "env": env_ready, "help": _h_txt})
    return fallback_bin, env_ready
DISK_CACHE_DIR = Path("/tmp/mini_engine_cache")
DISK_CACHE_DIR.mkdir(parents=True, exist_ok=True)

LLM_FILE = "Qwen3.5-4B-UD-Q4_K_XL.gguf"
MMPROJ_FILE = "mmproj-F16.gguf"
FLUX_MODEL_FILE = "flux-2-klein-4b-Q8_0.gguf"
FLUX_TEXT_ENCODER_FILE = "Qwen3-4B-Q8_0.gguf"
FLUX_VAE_FILE = "flux2-vae.safetensors"
SD_CLI_FILE = "sd-cli"

LORA_REGISTRY: Dict[str, str] = {
    "pixelart": "flux2-klein-4B_pixelart_lora.safetensors",
    "comic": "flux2-klein-4b_comic-illustration-lora.safetensors",
    "comic-illustration": "flux2-klein-4b_comic-illustration-lora.safetensors",
    "consist": "flux2-klein-4b_consist_20260314.safetensors",
    "consist_20260314": "flux2-klein-4b_consist_20260314.safetensors",
    "pose": "flux2-klein-4b_refcontrol-pose.safetensors",
    "refcontrol-pose": "flux2-klein-4b_refcontrol-pose.safetensors",
    "outpaint": "flux2-klein-4B_outpaint-lora.safetensors",
    "object-remove": "flux2-klein-4B_object-remove-lora.safetensors",
    "object_remove": "flux2-klein-4B_object-remove-lora.safetensors",
    "red-zoom": "flux2-klein-4B_red-zoom-lora.safetensors",
    "zoom": "flux2-klein-4B_red-zoom-lora.safetensors",
    "koni_animestyle": "flux2-klein-4B_koni_animestyle-lora.safetensors",
    "anime_style": "flux2-klein-4B_koni_animestyle-lora.safetensors",
    "spritesheet": "flux2-klein-4B_spritesheet-lora.safetensors",
    "scribbly-doodle": "flux2-klein-4B_scribbly-doodle-lora.safetensors",
    "doodle": "flux2-klein-4B_scribbly-doodle-lora.safetensors",
}

UPSCALER_REGISTRY: Dict[str, str] = {
    "realesrgan_x4plus": "RealESRGAN_x4plus.safetensors",
    "photo": "RealESRGAN_x4plus.safetensors",
    "4x-ultrasharp": "4x-UltraSharp.pth",
    "ultrasharp": "4x-UltraSharp.pth",
    "anime_pth": "RealESRGAN_x4plus_anime_6B.pth",
    "anime": "RealESRGAN_x4plus_anime_6B.pth",
    "anime_safetensors": "RealESRGAN_x4plus_anime_6B_diffusion_pytorch_model.safetensors",
}

MODEL_SPECS: List[Tuple[str, float]] = [
    (LLM_FILE, 2700.0),
    (MMPROJ_FILE, 600.0),
    (FLUX_MODEL_FILE, 4000.0),
    (FLUX_TEXT_ENCODER_FILE, 4000.0),
    (FLUX_VAE_FILE, 300.0),
    (SD_CLI_FILE, 50.0),
    ("flux2-klein-4B_pixelart_lora.safetensors", 340.0),
    ("flux2-klein-4b_comic-illustration-lora.safetensors", 85.0),
    ("flux2-klein-4b_consist_20260314.safetensors", 350.0),
    ("flux2-klein-4b_refcontrol-pose.safetensors", 80.0),
    ("4x-UltraSharp.pth", 60.0),
    ("RealESRGAN_x4plus.safetensors", 60.0),
    ("RealESRGAN_x4plus_anime_6B.pth", 15.0),
    ("RealESRGAN_x4plus_anime_6B_diffusion_pytorch_model.safetensors", 15.0),
    ("RMBG-2.0-ONNX-model_int8.onnx", 340.0),
    ("BiRefNet-ONNX-model.onnx", 900.0),
    ("DWPose-yolox_l.onnx", 200.0),
    ("DWPose-dw-ll_ucoco_384.onnx", 125.0),
    ("depth-anything-v2-base-ONNX-model.onnx", 0.1),
    ("depth-anything-v2-base-ONNX-model.onnx_data", 360.0),
    ("flux2-klein-4B_outpaint-lora.safetensors", 70.0),
    ("flux2-klein-4B_object-remove-lora.safetensors", 50.0),
    ("flux2-klein-4B_red-zoom-lora.safetensors", 70.0),
    ("flux2-klein-4B_koni_animestyle-lora.safetensors", 170.0),
    ("flux2-klein-4B_spritesheet-lora.safetensors", 70.0),
    ("flux2-klein-4B_scribbly-doodle-lora.safetensors", 20.0),
]

MAX_LLM_CONCURRENT = 15
MAX_VLM_CONCURRENT = 15
MAX_FLUX_CONCURRENT = 1
MAX_UPSCALE_CONCURRENT = 1
MAX_ONNX_CONCURRENT = 2
MAX_TOTAL_WORKERS = MAX_LLM_CONCURRENT + MAX_VLM_CONCURRENT + MAX_FLUX_CONCURRENT + MAX_UPSCALE_CONCURRENT + MAX_ONNX_CONCURRENT

DEFAULT_N_CTX = 8192
DEFAULT_MAX_TOKENS = 6500
CONTAINER_RAM_CAP_GB = 98.0
SAFE_MIN_FREE_RAM_GB = 10.0
SOFT_RAM_UNLOAD_GB = CONTAINER_RAM_CAP_GB - SAFE_MIN_FREE_RAM_GB
IDLE_UNLOAD_SECONDS = 1800.0

ESTIMATED_RAM_GB: Dict[str, float] = {
    "LLM": 2.0,
    "VLM": 2.8,
    "FLUX": 14.5,
    "UPSCALE": 24.0,
    "ONNX": 1.5,
}

_THINK_BLOCK_RE = re.compile(r"<think>[\s\S]*?(?:</think>|$)", flags=re.IGNORECASE)

# ==============================================================================
# 0B. KONFIGURASI QWEN2.5-CODER ENGINE & EMBEDDING (REPO BERASINGAN)
# ==============================================================================
CODER_MODEL_REPO = os.getenv("HF_CODER_MODEL_REPO", "braderdin007/qwen2.5-coder-engine-gguf")
CODER_DATASET_REPO = os.getenv("HF_CODER_DATASET_REPO", "braderdin007/qwen2.5-coder-engine-dataset")
CODER_CACHE_DIR = DISK_CACHE_DIR / "coder_engine"

CODER_REGISTRY: Dict[str, str] = {
    "7b_q4": "qwen2.5-coder-7b-instruct-q4_k_m.gguf",
    "coder_7b_fast": "qwen2.5-coder-7b-instruct-q4_k_m.gguf",
    "7b_q8": "qwen2.5-coder-7b-instruct-q8_0.gguf",
    "coder_7b_pro": "qwen2.5-coder-7b-instruct-q8_0.gguf",
    "3b_q8": "qwen2.5-coder-3b-instruct-q8_0.gguf",
    "coder_3b": "qwen2.5-coder-3b-instruct-q8_0.gguf",
    "1.5b_q8": "qwen2.5-coder-1.5b-instruct-q8_0.gguf",
    "coder_1.5b": "qwen2.5-coder-1.5b-instruct-q8_0.gguf",
}

EMBED_REGISTRY: Dict[str, str] = {
    "qwen3_embed": "Qwen3-Embedding-0.6B-Q8_0.gguf",
    "qwen3_0.6b": "Qwen3-Embedding-0.6B-Q8_0.gguf",
    "nomic": "nomic-embed-text-v1.5.Q8_0.gguf",
    "nomic_v1.5": "nomic-embed-text-v1.5.Q8_0.gguf",
}

CODER_MODEL_SPECS: List[Tuple[str, float]] = [
    ("qwen2.5-coder-7b-instruct-q4_k_m.gguf", 4400.0),
    ("qwen2.5-coder-7b-instruct-q8_0.gguf", 7500.0),
    ("qwen2.5-coder-3b-instruct-q8_0.gguf", 3400.0),
    ("qwen2.5-coder-1.5b-instruct-q8_0.gguf", 1700.0),
    ("nomic-embed-text-v1.5.Q8_0.gguf", 135.0),
    ("Qwen3-Embedding-0.6B-Q8_0.gguf", 600.0),
]

CODER_ESTIMATED_RAM_GB: Dict[str, float] = {
    "qwen2.5-coder-7b-instruct-q4_k_m.gguf": 7.5,
    "qwen2.5-coder-7b-instruct-q8_0.gguf": 11.5,
    "qwen2.5-coder-3b-instruct-q8_0.gguf": 5.0,
    "qwen2.5-coder-1.5b-instruct-q8_0.gguf": 3.0,
    "nomic-embed-text-v1.5.Q8_0.gguf": 0.5,
    "Qwen3-Embedding-0.6B-Q8_0.gguf": 1.5,
}

MAX_CODER_CONCURRENT = 2
MAX_EMBED_CONCURRENT = 2
DEFAULT_CODER_N_CTX = 32768
DEFAULT_CODER_MAX_TOKENS = 6500
DEFAULT_EMBED_N_CTX = 8192

CODER_CACHE_STATUS: Dict[str, Any] = {
    "ok": False,
    "model_repo": CODER_MODEL_REPO,
    "dataset_repo": CODER_DATASET_REPO,
    "disk_cache_dir": str(CODER_CACHE_DIR),
    "files_cached": [],
    "total_models_cached": 0,
    "last_error": "",
    "hydrated_at_utc": "",
}
_CODER_CACHE_LOCK = threading.Lock()


def _resolve_coder_model_file(model_alias: str) -> str:
    key = (model_alias or "7b_q4").strip()
    if key in CODER_REGISTRY.values():
        return key
    mapped = CODER_REGISTRY.get(key.lower())
    if mapped:
        return mapped
    raise ValueError(
        f"Model coder tidak dikenali: '{model_alias}'. Pilihan sah: {sorted(CODER_REGISTRY.keys())}"
    )


def _resolve_embed_model_file(model_alias: str) -> str:
    key = (model_alias or "qwen3_embed").strip()
    if key in EMBED_REGISTRY.values():
        return key
    mapped = EMBED_REGISTRY.get(key.lower())
    if mapped:
        return mapped
    raise ValueError(
        f"Model embedding tidak dikenali: '{model_alias}'. Pilihan sah: {sorted(EMBED_REGISTRY.keys())}"
    )


def _ensure_single_coder_file(filename: str, force: bool = False) -> Path:
    spec_map = dict(CODER_MODEL_SPECS)
    if filename not in spec_map:
        raise ValueError(f"Fail coder/embed tidak tersenarai dalam CODER_MODEL_SPECS: {filename}")
    min_bytes = int(spec_map[filename] * 1024 * 1024)
    target = CODER_CACHE_DIR / filename
    with _CODER_CACHE_LOCK:
        CODER_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        if force or not (target.exists() and target.stat().st_size >= min_bytes):
            token = _resolve_hf_token()
            print(f"[CODER CACHE] Memuat turun {filename} dari {CODER_MODEL_REPO}...", flush=True)
            dl_path = hf_hub_download(repo_id=CODER_MODEL_REPO, filename=filename, token=token)
            tmp_path = CODER_CACHE_DIR / f".tmp_{filename}"
            shutil.copy2(dl_path, tmp_path)
            tmp_path.replace(target)
            try:
                Path(dl_path).unlink(missing_ok=True)
            except Exception:
                pass
            hf_hub_cache = Path.home() / ".cache" / "huggingface" / "hub"
            if hf_hub_cache.exists():
                shutil.rmtree(hf_hub_cache, ignore_errors=True)
            _force_linux_malloc_trim()
    return target


def hydrate_coder_cache(force: bool = False) -> Dict[str, Any]:
    try:
        CODER_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cached_list: List[Dict[str, Any]] = []
        for fname, _min_mb in CODER_MODEL_SPECS:
            target = _ensure_single_coder_file(fname, force=force)
            cached_list.append({
                "file": fname,
                "size_mb": round(target.stat().st_size / (1024 ** 2), 2),
                "cache_location": str(target),
            })
        CODER_CACHE_STATUS.update({
            "ok": len(cached_list) == len(CODER_MODEL_SPECS),
            "total_models_cached": len(cached_list),
            "files_cached": cached_list,
            "last_error": "",
            "hydrated_at_utc": datetime.now(timezone.utc).isoformat(),
        })
    except Exception as exc:
        CODER_CACHE_STATUS["ok"] = False
        CODER_CACHE_STATUS["last_error"] = str(exc)
        print(f"[RALAT CODER CACHE] {exc}", flush=True)
    return {
        **CODER_CACHE_STATUS,
        "pool_snapshot": CODER_POOL_MANAGER.snapshot(),
    }


def _scan_coder_cache_status() -> Dict[str, Any]:
    files_found: List[Dict[str, Any]] = []
    if CODER_CACHE_DIR.exists():
        for fname, min_mb in CODER_MODEL_SPECS:
            fp = CODER_CACHE_DIR / fname
            if fp.exists() and fp.stat().st_size >= int(min_mb * 1024 * 1024):
                files_found.append({
                    "file": fname,
                    "size_mb": round(fp.stat().st_size / (1024 ** 2), 2),
                    "cache_location": str(fp),
                })
    return {
        **CODER_CACHE_STATUS,
        "ok": len(files_found) == len(CODER_MODEL_SPECS),
        "total_models_cached": len(files_found),
        "files_cached": files_found,
        "pool_snapshot": CODER_POOL_MANAGER.snapshot(),
    }


class CoderWorkerSlot:
    def __init__(self, slot_id: int, kind: str, model_file: str, threads: int, n_ctx: int) -> None:
        self.slot_id = slot_id
        self.kind = kind  # "CODER" atau "EMBED"
        self.model_file = model_file
        self.threads = threads
        self.n_ctx = n_ctx
        self.in_use = True
        self.last_used = time.time()
        self.active_session_id: Optional[str] = None

        model_path = _ensure_single_coder_file(model_file, force=False)
        if kind == "EMBED":
            self.model = Llama(
                model_path=str(model_path),
                embedding=True,
                n_ctx=n_ctx,
                n_threads=threads,
                n_threads_batch=threads,
                n_batch=1024,
                use_mmap=False,
                verbose=False,
            )
        else:
            try:
                self.model = Llama(
                    model_path=str(model_path),
                    n_ctx=n_ctx,
                    n_threads=threads,
                    n_threads_batch=threads,
                    n_batch=1024,
                    n_ubatch=512,
                    type_k=8,
                    type_v=8,
                    flash_attn=True,
                    use_mmap=False,
                    verbose=False,
                )
            except TypeError:
                self.model = Llama(
                    model_path=str(model_path),
                    n_ctx=n_ctx,
                    n_threads=threads,
                    n_threads_batch=threads,
                    n_batch=1024,
                    use_mmap=False,
                    verbose=False,
                )

        self.ram_cache_enabled = False
        if kind != "EMBED":
            try:
                from llama_cpp import LlamaRAMCache
                if hasattr(self.model, "set_cache"):
                    self.model.set_cache(LlamaRAMCache(capacity_bytes=2 * 1024 * 1024 * 1024))
                    self.ram_cache_enabled = True
            except Exception:
                self.ram_cache_enabled = False

    def close(self) -> None:
        try:
            if getattr(self, "model", None) is not None:
                if hasattr(self.model, "set_cache"):
                    self.model.set_cache(None)
                del self.model
        except Exception:
            pass
        self.model = None
        self.active_session_id = None


class CoderPoolManager:
    def __init__(
        self,
        max_coder_concurrent: int = MAX_CODER_CONCURRENT,
        max_embed_concurrent: int = MAX_EMBED_CONCURRENT,
    ) -> None:
        self.max_coder_concurrent = max_coder_concurrent
        self.max_embed_concurrent = max_embed_concurrent
        self.max_total_workers = max_coder_concurrent + max_embed_concurrent
        self._sems: Dict[str, threading.BoundedSemaphore] = {
            "CODER": threading.BoundedSemaphore(max_coder_concurrent),
            "EMBED": threading.BoundedSemaphore(max_embed_concurrent),
        }
        self._lock = threading.Lock()
        self._workers: List[CoderWorkerSlot] = []
        self._active_by_kind: Dict[str, int] = {"CODER": 0, "EMBED": 0}
        self._next_slot_id = 1
        self._total_unloads = 0
        self._last_idle_ts = time.time()

    def _optimal_threads(self, kind: str) -> int:
        total_vcpus = get_container_cpu_stats()["total_usable_vcpus"]
        if kind == "EMBED":
            return max(2, min(8, total_vcpus // max(1, self._active_by_kind["EMBED"])))
        return max(4, min(16, total_vcpus // max(1, self._active_by_kind["CODER"])))

    def _evict_idle_locked(self, only_if_needed: bool = False) -> int:
        idle = [w for w in self._workers if not w.in_use]
        if not idle:
            return 0
        idle.sort(key=lambda x: x.last_used)
        targets = [idle[0]] if only_if_needed else idle
        for w in targets:
            self._workers.remove(w)
            w.close()
        self._total_unloads += 1
        _force_linux_malloc_trim()
        return len(targets)

    def acquire_worker(
        self,
        kind: str,
        model_file: str,
        n_ctx: int,
        session_id: Optional[str] = None,
    ) -> CoderWorkerSlot:
        norm = "EMBED" if str(kind).upper() == "EMBED" else "CODER"
        sem = self._sems[norm]
        sem.acquire()
        try:
            with self._lock:
                self._active_by_kind[norm] += 1
                # 1. Utamakan worker melahu yang mempunyai model_file, n_ctx & session_id sama (KV cache hit!)
                if session_id:
                    for w in self._workers:
                        if (
                            not w.in_use
                            and w.kind == norm
                            and w.model_file == model_file
                            and w.n_ctx == n_ctx
                            and w.active_session_id == session_id
                        ):
                            w.in_use = True
                            w.last_used = time.time()
                            return w

                # 2. Guna semula worker melahu dengan model_file & n_ctx sama
                for w in self._workers:
                    if not w.in_use and w.kind == norm and w.model_file == model_file and w.n_ctx == n_ctx:
                        w.in_use = True
                        w.last_used = time.time()
                        return w

                # 3. Buang worker melahu tertua jika had maksimum slot dicapai
                while len(self._workers) >= self.max_total_workers:
                    if self._evict_idle_locked(only_if_needed=True) == 0:
                        break

                slot_id = self._next_slot_id
                self._next_slot_id += 1
                threads = self._optimal_threads(norm)

            req_ram = CODER_ESTIMATED_RAM_GB.get(model_file, 8.0 if norm == "CODER" else 1.5)
            if "POOL_MANAGER" in globals():
                POOL_MANAGER.ensure_safe_ram_before_load(
                    required_ram_gb=req_ram,
                    task_label=f"{norm}:{model_file}",
                )

            new_worker = CoderWorkerSlot(
                slot_id=slot_id,
                kind=norm,
                model_file=model_file,
                threads=threads,
                n_ctx=n_ctx,
            )
            with self._lock:
                self._workers.append(new_worker)
            return new_worker
        except Exception:
            with self._lock:
                self._active_by_kind[norm] = max(0, self._active_by_kind[norm] - 1)
                if sum(self._active_by_kind.values()) == 0:
                    self._last_idle_ts = time.time()
            sem.release()
            raise

    def release_worker(self, worker: Optional[CoderWorkerSlot], kind: str = "CODER") -> None:
        norm = "EMBED" if (worker.kind if worker is not None else str(kind).upper()) == "EMBED" else "CODER"
        with self._lock:
            if worker is not None:
                worker.in_use = False
                worker.last_used = time.time()
            self._active_by_kind[norm] = max(0, self._active_by_kind[norm] - 1)
            if sum(self._active_by_kind.values()) == 0:
                self._last_idle_ts = time.time()
        self._sems[norm].release()

    def unload_idle_or_all(self, force: bool = False) -> Dict[str, Any]:
        with self._lock:
            active_sum = sum(self._active_by_kind.values())
            if active_sum > 0 and not force:
                return self.snapshot_locked()
            evicted = self._evict_idle_locked(only_if_needed=False)
            if evicted > 0:
                print(f"[CODER UNLOAD] {evicted} worker coder/embed dinyahmuat dari RAM.", flush=True)
            return self.snapshot_locked()

    def watchdog_tick(self) -> None:
        with self._lock:
            if sum(self._active_by_kind.values()) == 0 and self._workers:
                if (time.time() - self._last_idle_ts) >= IDLE_UNLOAD_SECONDS:
                    evicted = self._evict_idle_locked(only_if_needed=False)
                    if evicted > 0:
                        print(f"[CODER WATCHDOG] Melahu >{IDLE_UNLOAD_SECONDS}s — {evicted} worker dinyahmuat.", flush=True)

    def snapshot_locked(self) -> Dict[str, Any]:
        return {
            "max_coder_concurrent": self.max_coder_concurrent,
            "max_embed_concurrent": self.max_embed_concurrent,
            "active_coder_calls": self._active_by_kind["CODER"],
            "active_embed_calls": self._active_by_kind["EMBED"],
            "workers_in_ram": [
                {
                    "slot_id": w.slot_id,
                    "kind": w.kind,
                    "model_file": w.model_file,
                    "n_ctx": w.n_ctx,
                    "in_use": w.in_use,
                    "session_id": w.active_session_id or "",
                }
                for w in self._workers
            ],
            "total_unloads": self._total_unloads,
        }

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return self.snapshot_locked()


CODER_POOL_MANAGER = CoderPoolManager()


def run_coder_inference(payload_json: str) -> Dict[str, Any]:
    """Inferens Qwen2.5-Coder (7b_q4 / 7b_q8 / 3b_q8 / 1.5b_q8) dengan KV cache pintar ikut session_id."""
    t_wait = time.perf_counter()
    worker: Optional[CoderWorkerSlot] = None
    try:
        req = json.loads(payload_json) if isinstance(payload_json, str) else payload_json
        model_alias = str(req.get("model") or "7b_q4").strip()
        model_file = _resolve_coder_model_file(model_alias)

        prompt = str(req.get("prompt") or req.get("user_prompt") or "").strip()
        messages = req.get("messages")
        if not prompt and not messages:
            raise ValueError("Parameter `prompt` atau `messages` diperlukan.")

        system_prompt = str(req.get("system_prompt") or "").strip()
        temperature = float(req.get("temperature", 0.2))
        top_p = float(req.get("top_p", 0.9))
        top_k = int(req.get("top_k", 40))
        repeat_penalty = float(req.get("repeat_penalty", 1.05))
        n_ctx = max(2048, min(32768, int(req.get("n_ctx", DEFAULT_CODER_N_CTX))))
        max_tokens = max(64, min(n_ctx - 512, int(req.get("max_tokens", DEFAULT_CODER_MAX_TOKENS))))
        json_mode = bool(req.get("json_mode", False))
        session_id = str(req.get("session_id") or "").strip() or None
        reset_kv = bool(req.get("reset_kv", False))

        worker = CODER_POOL_MANAGER.acquire_worker(
            kind="CODER",
            model_file=model_file,
            n_ctx=n_ctx,
            session_id=session_id,
        )
        queue_wait_sec = round(time.perf_counter() - t_wait, 3)

        # Reset KV cache hanya jika diminta atau sesi/projek bertukar
        kv_was_reset = False
        if reset_kv or session_id is None or worker.active_session_id != session_id:
            if hasattr(worker.model, "reset"):
                worker.model.reset()
            kv_was_reset = True
        worker.active_session_id = session_id

        if isinstance(messages, list) and messages:
            chat_msgs = messages
        elif system_prompt:
            chat_msgs = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ]
        else:
            chat_msgs = [{"role": "user", "content": prompt}]

        kwargs: Dict[str, Any] = {
            "messages": chat_msgs,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "repeat_penalty": repeat_penalty,
            "max_tokens": max_tokens,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        t_inf = time.perf_counter()
        result = worker.model.create_chat_completion(**kwargs)
        infer_sec = round(time.perf_counter() - t_inf, 3)

        content = (result["choices"][0]["message"]["content"] or "").strip()
        return {
            "ok": True,
            "mode": "CODER",
            "model_alias": model_alias,
            "model": model_file,
            "session_id": session_id or "",
            "kv_was_reset": kv_was_reset,
            "text": content,
            "usage": result.get("usage", {}),
            "metrics": {
                "slot_id": worker.slot_id,
                "threads_allocated": worker.threads,
                "n_ctx": n_ctx,
                "max_tokens": max_tokens,
                "queue_wait_sec": queue_wait_sec,
                "infer_sec": infer_sec,
                "coder_pool": CODER_POOL_MANAGER.snapshot(),
            },
        }
    except Exception as exc:
        return {"ok": False, "mode": "CODER", "error": str(exc)}
    finally:
        CODER_POOL_MANAGER.release_worker(worker, kind="CODER")


def run_embed_inference(payload_json: str) -> Dict[str, Any]:
    """Penghasilan dense vector (Qwen3-Embedding-0.6B-Q8_0 / Nomic Embed Text v1.5 Q8_0)."""
    t_wait = time.perf_counter()
    worker: Optional[CoderWorkerSlot] = None
    try:
        req = json.loads(payload_json) if isinstance(payload_json, str) else payload_json
        model_alias = str(req.get("model") or "qwen3_embed").strip()
        model_file = _resolve_embed_model_file(model_alias)
        task_type = str(req.get("task_type") or "document").strip().lower()
        n_ctx = max(512, min(32768, int(req.get("n_ctx", DEFAULT_EMBED_N_CTX))))

        raw_input = req.get("texts") if req.get("texts") is not None else req.get("text")
        if isinstance(raw_input, str):
            texts = [raw_input]
        elif isinstance(raw_input, list):
            texts = [str(x) for x in raw_input if str(x).strip()]
        else:
            raise ValueError("Parameter `text` atau `texts` diperlukan.")
        if not texts:
            raise ValueError("Senarai teks embedding kosong.")

        # Auto-prefix khusus untuk nomic-embed-text-v1.5
        if "nomic-embed-text-v1.5" in model_file.lower():
            prefix = "search_query: " if task_type == "query" else "search_document: "
            prepared_texts = [
                t if t.startswith(("search_query:", "search_document:")) else f"{prefix}{t}"
                for t in texts
            ]
        else:
            prepared_texts = texts

        worker = CODER_POOL_MANAGER.acquire_worker(
            kind="EMBED",
            model_file=model_file,
            n_ctx=n_ctx,
            session_id=None,
        )
        queue_wait_sec = round(time.perf_counter() - t_wait, 3)

        t_inf = time.perf_counter()
        vectors: List[List[float]] = []
        for t in prepared_texts:
            resp = worker.model.create_embedding(t)
            vectors.append(resp["data"][0]["embedding"])
        infer_sec = round(time.perf_counter() - t_inf, 3)

        dim = len(vectors[0]) if vectors else 0
        return {
            "ok": True,
            "mode": "EMBED",
            "model_alias": model_alias,
            "model": model_file,
            "task_type": task_type,
            "count": len(vectors),
            "dimensions": dim,
            "embeddings": vectors,
            "metrics": {
                "slot_id": worker.slot_id,
                "threads_allocated": worker.threads,
                "queue_wait_sec": queue_wait_sec,
                "infer_sec": infer_sec,
                "coder_pool": CODER_POOL_MANAGER.snapshot(),
            },
        }
    except Exception as exc:
        return {"ok": False, "mode": "EMBED", "error": str(exc)}
    finally:
        CODER_POOL_MANAGER.release_worker(worker, kind="EMBED")


# ==============================================================================
# 1. TELEMETRI PERKAKASAN KONTENA (16 vCPU + ~98 GB RAM — TANPA ZEROGPU)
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


def get_container_cpu_stats() -> Dict[str, Any]:
    logical_cpus = os.cpu_count() or 16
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

    total_vcpus = max(2, min(16, int(round(quota_vcpus)))) if quota_vcpus is not None else max(4, min(16, logical_cpus))
    return {
        "logical_vcpus_host": logical_cpus,
        "cgroup_cpu_max": raw_cpu_max,
        "cgroup_vcpu_quota": quota_vcpus if quota_vcpus is not None else float(total_vcpus),
        "total_usable_vcpus": total_vcpus,
    }


def _force_linux_malloc_trim() -> None:
    gc.collect()
    try:
        libc = ctypes.CDLL("libc.so.6")
        libc.malloc_trim(0)
    except Exception:
        pass


# ==============================================================================
# 2. PENGURUS CACHE DISK KEKAL (2 MODEL GGUF)
# ==============================================================================
CACHE_STATUS: Dict[str, Any] = {
    "ok": False,
    "hardware_mode": "CPU Container Only (16 vCPU + 98 GB RAM — ZeroGPU Disabled)",
    "model_repo": MODEL_REPO,
    "disk_cache_dir": str(DISK_CACHE_DIR),
    "files_cached": [],
    "last_error": "",
    "hydrated_at_utc": "",
}
_CACHE_LOCK = threading.Lock()


def _resolve_hf_token() -> Optional[str]:
    for env_key in ("SSE_HF_TOKEN", "HF_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        val = os.getenv(env_key, "").strip()
        if val:
            return val
    return None


def hydrate_disk_cache(force: bool = False) -> Dict[str, Any]:
    with _CACHE_LOCK:
        try:
            DISK_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            token = _resolve_hf_token()
            cached_list: List[Dict[str, Any]] = []

            for fname, min_mb in MODEL_SPECS:
                target = DISK_CACHE_DIR / fname
                min_bytes = int(min_mb * 1024 * 1024)
                if force or not (target.exists() and target.stat().st_size >= min_bytes):
                    print(f"[DISK CACHE] Memuat turun {fname} dari {MODEL_REPO}...", flush=True)
                    dl_path = hf_hub_download(repo_id=MODEL_REPO, filename=fname, token=token)
                    tmp_path = DISK_CACHE_DIR / f".tmp_{fname}"
                    shutil.copy2(dl_path, tmp_path)
                    tmp_path.replace(target)
                    try:
                        Path(dl_path).unlink(missing_ok=True)
                    except Exception:
                        pass
                if fname == SD_CLI_FILE:
                    try:
                        os.chmod(target, 0o755)
                    except Exception:
                        pass
                cached_list.append({
                    "file": fname,
                    "size_mb": round(target.stat().st_size / (1024 ** 2), 2),
                    "cache_location": str(target),
                })

            # Sediakan symlink model.onnx_data bagi Depth Anything V2 untuk onnxruntime
            depth_dir = DISK_CACHE_DIR / "depth_v2"
            depth_src_g = DISK_CACHE_DIR / "depth-anything-v2-base-ONNX-model.onnx"
            depth_src_d = DISK_CACHE_DIR / "depth-anything-v2-base-ONNX-model.onnx_data"
            if depth_src_g.exists() and depth_src_d.exists():
                depth_dir.mkdir(parents=True, exist_ok=True)
                for link_name, target_f in (("model.onnx", depth_src_g), ("model.onnx_data", depth_src_d)):
                    lp = depth_dir / link_name
                    if lp.exists() or lp.is_symlink():
                        lp.unlink(missing_ok=True)
                    lp.symlink_to(target_f)

            hf_hub_cache = Path.home() / ".cache" / "huggingface" / "hub"
            if hf_hub_cache.exists():
                shutil.rmtree(hf_hub_cache, ignore_errors=True)
            _force_linux_malloc_trim()

            CACHE_STATUS.update({
                "ok": len(cached_list) == len(MODEL_SPECS),
                "total_models_cached": len(cached_list),
                "files_cached": cached_list,
                "last_error": "",
                "hydrated_at_utc": datetime.now(timezone.utc).isoformat(),
            })
        except Exception as exc:
            CACHE_STATUS["ok"] = False
            CACHE_STATUS["last_error"] = str(exc)
            print(f"[RALAT CACHE] {exc}", flush=True)
    return get_health_status()


def _ensure_disk_models_ready() -> Tuple[Path, Path]:
    if not CACHE_STATUS["ok"]:
        hydrate_disk_cache(force=False)
    if not CACHE_STATUS["ok"]:
        raise RuntimeError(f"Model GGUF belum sedia dalam cache disk: {CACHE_STATUS.get('last_error')}")
    return DISK_CACHE_DIR / LLM_FILE, DISK_CACHE_DIR / MMPROJ_FILE


def _ensure_sd_assets_ready() -> Dict[str, Path]:
    if not CACHE_STATUS["ok"]:
        hydrate_disk_cache(force=False)
    if not CACHE_STATUS["ok"]:
        raise RuntimeError(f"Aset FLUX/sd-cli belum sedia dalam cache disk: {CACHE_STATUS.get('last_error')}")
    sd_bin = DISK_CACHE_DIR / SD_CLI_FILE
    try:
        os.chmod(sd_bin, 0o755)
    except Exception:
        pass
    return {
        "sd_cli": sd_bin,
        "flux_model": DISK_CACHE_DIR / FLUX_MODEL_FILE,
        "text_encoder": DISK_CACHE_DIR / FLUX_TEXT_ENCODER_FILE,
        "vae": DISK_CACHE_DIR / FLUX_VAE_FILE,
    }


# ==============================================================================
# 3. KOLAM KONKURENSI 10 PANGGILAN SERENTAK + QUEUE 11+ + AUTO-UNLOAD RAM
# ==============================================================================
def _build_vlm_chat_handler(mmproj_path: str) -> Any:
    for cls_name in (
        "Qwen35VLChatHandler",
        "Qwen25VLChatHandler",
        "Llava16ChatHandler",
        "Llava15ChatHandler",
    ):
        handler_cls = getattr(llama_chat_format, cls_name, None)
        if handler_cls is not None:
            try:
                return handler_cls(clip_model_path=mmproj_path, verbose=False)
            except TypeError:
                return handler_cls(clip_model_path=mmproj_path)
    raise RuntimeError("Tiada handler multimodal VLM serasi ditemui dalam llama_cpp.")


class ModelWorkerSlot:
    def __init__(self, slot_id: int, kind: str, threads: int, n_ctx: int) -> None:
        self.slot_id = slot_id
        self.kind = kind  # "LLM" atau "VLM"
        self.threads = threads
        self.n_ctx = n_ctx
        self.in_use = True
        self.last_used = time.time()

        llm_path, mmproj_path = _ensure_disk_models_ready()
        if kind == "VLM":
            chat_handler = _build_vlm_chat_handler(str(mmproj_path))
            self.chat_handler = chat_handler
            try:
                self.model = Llama(
                    model_path=str(llm_path),
                    chat_handler=chat_handler,
                    n_ctx=n_ctx,
                    n_threads=threads,
                    n_threads_batch=threads,
                    n_batch=512,
                    type_k=8,
                    type_v=8,
                    flash_attn=True,
                    use_mmap=False,
                    verbose=False,
                )
            except TypeError:
                self.model = Llama(
                    model_path=str(llm_path),
                    chat_handler=chat_handler,
                    n_ctx=n_ctx,
                    n_threads=threads,
                    n_threads_batch=threads,
                    n_batch=512,
                    use_mmap=False,
                    verbose=False,
                )
        else:
            self.chat_handler = None
            try:
                self.model = Llama(
                    model_path=str(llm_path),
                    n_ctx=n_ctx,
                    n_threads=threads,
                    n_threads_batch=threads,
                    n_batch=512,
                    type_k=8,
                    type_v=8,
                    flash_attn=True,
                    use_mmap=False,
                    verbose=False,
                )
            except TypeError:
                self.model = Llama(
                    model_path=str(llm_path),
                    n_ctx=n_ctx,
                    n_threads=threads,
                    n_threads_batch=threads,
                    n_batch=512,
                    use_mmap=False,
                    verbose=False,
                )

    def close(self) -> None:
        try:
            if getattr(self, "chat_handler", None) is not None:
                del self.chat_handler
        except Exception:
            pass
        try:
            if getattr(self, "model", None) is not None:
                del self.model
        except Exception:
            pass
        self.chat_handler = None
        self.model = None


class ConcurrentModelPoolManager:
    def __init__(
        self,
        max_llm_concurrent: int = MAX_LLM_CONCURRENT,
        max_vlm_concurrent: int = MAX_VLM_CONCURRENT,
        max_flux_concurrent: int = MAX_FLUX_CONCURRENT,
        max_upscale_concurrent: int = MAX_UPSCALE_CONCURRENT,
    ) -> None:
        self.max_llm_concurrent = max_llm_concurrent
        self.max_vlm_concurrent = max_vlm_concurrent
        self.max_flux_concurrent = max_flux_concurrent
        self.max_upscale_concurrent = max_upscale_concurrent
        self.max_llm_vlm_workers = max_llm_concurrent + max_vlm_concurrent
        self.max_concurrent = self.max_llm_vlm_workers + max_flux_concurrent + max_upscale_concurrent + MAX_ONNX_CONCURRENT

        self._sems: Dict[str, threading.BoundedSemaphore] = {
            "LLM": threading.BoundedSemaphore(max_llm_concurrent),
            "VLM": threading.BoundedSemaphore(max_vlm_concurrent),
            "FLUX": threading.BoundedSemaphore(max_flux_concurrent),
            "UPSCALE": threading.BoundedSemaphore(max_upscale_concurrent),
        }
        self._pool_lock = threading.Lock()
        self._workers: List[ModelWorkerSlot] = []
        self._active_by_kind: Dict[str, int] = {"LLM": 0, "VLM": 0, "FLUX": 0, "UPSCALE": 0}
        self._queued_by_kind: Dict[str, int] = {"LLM": 0, "VLM": 0, "FLUX": 0, "UPSCALE": 0}
        self._active_calls = 0
        self._queued_waiting = 0
        self._total_queued_events = 0
        self._ram_guard_waits = 0
        self._total_unloads = 0
        self._next_slot_id = 1
        self._last_idle_ts = time.time()

    def _compute_optimal_threads(self, concurrent_count: int, kind: str = "LLM") -> int:
        total_vcpus = get_container_cpu_stats()["total_usable_vcpus"]
        norm = str(kind).upper()
        if norm in ("FLUX", "UPSCALE"):
            heavy_active = max(1, self._active_by_kind["FLUX"] + self._active_by_kind["UPSCALE"])
            return max(4, min(16, total_vcpus // heavy_active))
        return max(2, min(16, total_vcpus // max(1, concurrent_count)))

    def ensure_safe_ram_before_load(
        self,
        required_ram_gb: float,
        task_label: str = "MODEL",
        max_wait_sec: float = 900.0,
    ) -> Dict[str, float]:
        """
        Memastikan baki RAM bebas selepas memuatkan model sentiasa >= SAFE_MIN_FREE_RAM_GB (10 GB).
        Jika baki RAM tidak mencukupi:
          1) Nyahmuat pekerja LLM/VLM yang melahu terlebih dahulu.
          2) Jika masih tidak mencukupi kerana tugas aktif lain sedang berjalan, tunggu dalam barisan
             sehingga tugasan aktif selesai dan melepaskan RAM.
        """
        t_start = time.perf_counter()
        needed_free_gb = round(max(0.5, float(required_ram_gb)) + SAFE_MIN_FREE_RAM_GB, 2)
        counted_wait = False

        while True:
            with self._pool_lock:
                ram = get_container_ram_stats()
                if ram["ram_free_gb"] >= needed_free_gb:
                    return ram

                # Cuba kosongkan pekerja melahu (idle) dahulu
                evicted = self._evict_idle_workers_locked()
                if evicted > 0:
                    ram = get_container_ram_stats()
                    if ram["ram_free_gb"] >= needed_free_gb:
                        return ram

                # Jika tiada tugas lain langsung yang aktif, izinkan supaya tidak terhenti selamanya
                if self._active_calls <= 1:
                    return ram

                if not counted_wait:
                    self._ram_guard_waits += 1
                    counted_wait = True

            if (time.perf_counter() - t_start) >= max_wait_sec:
                raise RuntimeError(
                    f"RAM Guard Timeout ({max_wait_sec}s) bagi {task_label}: "
                    f"baki RAM bebas {ram['ram_free_gb']} GB < keperluan selamat {needed_free_gb} GB."
                )
            time.sleep(1.5)

    def acquire_sd_slot(
        self,
        kind: str,
        estimated_ram_gb: float,
        max_wait_sec: float = 900.0,
    ) -> Tuple[int, int]:
        """Mendapatkan slot serentak (maks 10) & mengesahkan penampan selamat 10 GB RAM untuk FLUX/Upscale."""
        norm_kind = "UPSCALE" if str(kind).upper() == "UPSCALE" else "FLUX"
        sem = self._sems[norm_kind]
        kind_limit = self.max_upscale_concurrent if norm_kind == "UPSCALE" else self.max_flux_concurrent

        with self._pool_lock:
            self._queued_waiting += 1
            self._queued_by_kind[norm_kind] += 1
            if self._active_by_kind[norm_kind] >= kind_limit:
                self._total_queued_events += 1

        sem.acquire()
        try:
            with self._pool_lock:
                self._queued_waiting = max(0, self._queued_waiting - 1)
                self._queued_by_kind[norm_kind] = max(0, self._queued_by_kind[norm_kind] - 1)
                self._active_calls += 1
                self._active_by_kind[norm_kind] += 1
                slot_id = self._next_slot_id
                self._next_slot_id += 1
                threads = self._compute_optimal_threads(self._active_calls, kind=norm_kind)

            self.ensure_safe_ram_before_load(
                required_ram_gb=estimated_ram_gb,
                task_label=norm_kind,
                max_wait_sec=max_wait_sec,
            )
            return slot_id, threads
        except Exception:
            with self._pool_lock:
                self._active_calls = max(0, self._active_calls - 1)
                self._active_by_kind[norm_kind] = max(0, self._active_by_kind[norm_kind] - 1)
                if self._active_calls == 0:
                    self._last_idle_ts = time.time()
            sem.release()
            raise

    def release_sd_slot(self, kind: str) -> None:
        norm_kind = "UPSCALE" if str(kind).upper() == "UPSCALE" else "FLUX"
        with self._pool_lock:
            self._active_calls = max(0, self._active_calls - 1)
            self._active_by_kind[norm_kind] = max(0, self._active_by_kind[norm_kind] - 1)
            if self._active_calls == 0:
                self._last_idle_ts = time.time()
        self._sems[norm_kind].release()
        _force_linux_malloc_trim()

    def acquire_worker(self, kind: str, n_ctx: int = DEFAULT_N_CTX) -> ModelWorkerSlot:
        norm_kind = "VLM" if str(kind).upper() == "VLM" else "LLM"
        sem = self._sems[norm_kind]
        kind_limit = self.max_vlm_concurrent if norm_kind == "VLM" else self.max_llm_concurrent
        with self._pool_lock:
            self._queued_waiting += 1
            self._queued_by_kind[norm_kind] += 1
            if self._active_by_kind[norm_kind] >= kind_limit:
                self._total_queued_events += 1

        sem.acquire()
        try:
            with self._pool_lock:
                self._queued_waiting = max(0, self._queued_waiting - 1)
                self._queued_by_kind[norm_kind] = max(0, self._queued_by_kind[norm_kind] - 1)
                self._active_calls += 1
                self._active_by_kind[norm_kind] += 1
                active_now = self._active_calls

                # 1. Cuba guna semula worker sedia ada yang melahu bagi jenis sama
                for w in self._workers:
                    if not w.in_use and w.kind == norm_kind and w.n_ctx == n_ctx:
                        w.in_use = True
                        w.last_used = time.time()
                        return w

                # 2. Pastikan jumlah keseluruhan worker RAM tidak melebihi had maksimum
                while len(self._workers) >= self.max_llm_vlm_workers:
                    if not self._evict_oldest_idle_worker_locked():
                        break

                slot_id = self._next_slot_id
                self._next_slot_id += 1
                threads = self._compute_optimal_threads(active_now, kind=norm_kind)

            # 3. Semak batas selamat 10 GB RAM sebelum memuatkan worker baharu
            self.ensure_safe_ram_before_load(
                required_ram_gb=ESTIMATED_RAM_GB[norm_kind],
                task_label=norm_kind,
            )

            # Cipta worker di luar kunci supaya tidak menyekat panggilan serentak lain
            new_worker = ModelWorkerSlot(slot_id=slot_id, kind=norm_kind, threads=threads, n_ctx=n_ctx)
            with self._pool_lock:
                self._workers.append(new_worker)
            return new_worker
        except Exception:
            with self._pool_lock:
                self._active_calls = max(0, self._active_calls - 1)
                self._active_by_kind[norm_kind] = max(0, self._active_by_kind[norm_kind] - 1)
                if self._active_calls == 0:
                    self._last_idle_ts = time.time()
            sem.release()
            raise

    def release_worker(self, worker: Optional[ModelWorkerSlot], kind: str = "LLM") -> None:
        norm_kind = "VLM" if (worker.kind if worker is not None else str(kind).upper()) == "VLM" else "LLM"
        with self._pool_lock:
            if worker is not None:
                worker.in_use = False
                worker.last_used = time.time()
            self._active_calls = max(0, self._active_calls - 1)
            self._active_by_kind[norm_kind] = max(0, self._active_by_kind[norm_kind] - 1)
            if self._active_calls == 0:
                self._last_idle_ts = time.time()
        self._sems[norm_kind].release()

    def _evict_oldest_idle_worker_locked(self) -> bool:
        idle_list = [w for w in self._workers if not w.in_use]
        if not idle_list:
            return False
        idle_list.sort(key=lambda item: item.last_used)
        victim = idle_list[0]
        self._workers.remove(victim)
        victim.close()
        _force_linux_malloc_trim()
        return True

    def _evict_idle_workers_locked(self) -> int:
        idle_list = [w for w in self._workers if not w.in_use]
        if not idle_list:
            return 0
        for w in idle_list:
            self._workers.remove(w)
            w.close()
        self._total_unloads += 1
        _force_linux_malloc_trim()
        return len(idle_list)

    def unload_idle_or_all(self, force: bool = False) -> Dict[str, Any]:
        with self._pool_lock:
            if self._active_calls > 0 and not force:
                return self.snapshot_locked()
            evicted = self._evict_idle_workers_locked()
            if evicted > 0:
                print(f"[RAM UNLOAD] {evicted} pekerja model dinyahmuat dari RAM (cache disk dikekalkan).", flush=True)
            return self.snapshot_locked()

    def watchdog_tick(self) -> None:
        with self._pool_lock:
            if self._active_calls == 0 and self._workers:
                if (time.time() - self._last_idle_ts) >= IDLE_UNLOAD_SECONDS:
                    evicted = self._evict_idle_workers_locked()
                    if evicted > 0:
                        print(f"[WATCHDOG] Melahu >{IDLE_UNLOAD_SECONDS}s — {evicted} worker dinyahmuat dari RAM.", flush=True)
        if "_unload_idle_onnx_sessions" in globals():
            _unload_idle_onnx_sessions(force=False)

    def snapshot_locked(self) -> Dict[str, Any]:
        ram = get_container_ram_stats()
        llm_loaded = sum(1 for w in self._workers if w.kind == "LLM")
        vlm_loaded = sum(1 for w in self._workers if w.kind == "VLM")
        return {
            **ram,
            "safe_min_free_ram_gb": SAFE_MIN_FREE_RAM_GB,
            "max_llm_concurrent": self.max_llm_concurrent,
            "max_vlm_concurrent": self.max_vlm_concurrent,
            "max_flux_concurrent": self.max_flux_concurrent,
            "max_upscale_concurrent": self.max_upscale_concurrent,
            "max_concurrent_limit": self.max_concurrent,
            "active_calls_now": self._active_calls,
            "active_llm_calls": self._active_by_kind["LLM"],
            "active_vlm_calls": self._active_by_kind["VLM"],
            "active_flux_calls": self._active_by_kind["FLUX"],
            "active_upscale_calls": self._active_by_kind["UPSCALE"],
            "queued_calls_waiting": self._queued_waiting,
            "queued_llm_waiting": self._queued_by_kind["LLM"],
            "queued_vlm_waiting": self._queued_by_kind["VLM"],
            "queued_flux_waiting": self._queued_by_kind["FLUX"],
            "queued_upscale_waiting": self._queued_by_kind["UPSCALE"],
            "total_queued_events": self._total_queued_events,
            "ram_guard_waits": self._ram_guard_waits,
            "workers_in_ram_total": len(self._workers),
            "llm_workers_in_ram": llm_loaded,
            "vlm_workers_in_ram": vlm_loaded,
            "max_onnx_concurrent": MAX_ONNX_CONCURRENT,
            "onnx_sessions_in_ram": len(globals().get("_ONNX_SESSIONS", {})),
            "flux_upscale_idle_ram_gb": 0.0,
            "total_ram_unloads": self._total_unloads,
            "disk_cache_retained": True,
        }

    def snapshot(self) -> Dict[str, Any]:
        with self._pool_lock:
            return self.snapshot_locked()


POOL_MANAGER = ConcurrentModelPoolManager(
    max_llm_concurrent=MAX_LLM_CONCURRENT,
    max_vlm_concurrent=MAX_VLM_CONCURRENT,
)


# ==============================================================================
# 4. FUNGSI INFERENS LLM & VLM + PEMBERSIHAN OUTPUT
# ==============================================================================
def _clean_output_text(raw_text: str, strip_think: bool = True) -> str:
    txt = raw_text or ""
    if strip_think:
        txt = _THINK_BLOCK_RE.sub("", txt)
    return txt.strip()


def _normalize_image_to_data_uri(image_input: str) -> str:
    val = (image_input or "").strip()
    if not val:
        raise ValueError("Data imej VLM kosong.")
    if val.startswith("http://") or val.startswith("https://") or val.startswith("data:image/"):
        return val
    raw_bytes = base64.b64decode(val)
    with Image.open(io.BytesIO(raw_bytes)) as im:
        rgb = im.convert("RGB")
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=92)
        b64_clean = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{b64_clean}"


def run_llm_inference(payload_json: str) -> Dict[str, Any]:
    """Inferens teks tulen menggunakan Qwen3.5-4B-UD-Q4_K_XL.gguf (maksimum 10 panggilan serentak)."""
    t_wait = time.perf_counter()
    worker: Optional[ModelWorkerSlot] = None
    try:
        req = json.loads(payload_json) if isinstance(payload_json, str) else payload_json
        prompt = str(req.get("prompt") or req.get("user_prompt") or "").strip()
        messages = req.get("messages")
        if not prompt and not messages:
            raise ValueError("Parameter `prompt` atau `messages` diperlukan.")

        system_prompt = str(req.get("system_prompt") or "").strip()
        temperature = float(req.get("temperature", 0.25))
        top_p = float(req.get("top_p", 0.85))
        top_k = int(req.get("top_k", 30))
        repeat_penalty = float(req.get("repeat_penalty", 1.12))
        max_tokens = int(req.get("max_tokens", DEFAULT_MAX_TOKENS))
        n_ctx = int(req.get("n_ctx", DEFAULT_N_CTX))
        strip_think = bool(req.get("strip_think", True))
        json_mode = bool(req.get("json_mode", False))
        enable_thinking = req.get("enable_thinking", None)

        worker = POOL_MANAGER.acquire_worker(kind="LLM", n_ctx=n_ctx)
        queue_wait_sec = round(time.perf_counter() - t_wait, 3)

        chat_msgs: List[Dict[str, Any]]
        if isinstance(messages, list) and messages:
            chat_msgs = messages
        elif system_prompt:
            chat_msgs = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ]
        else:
            chat_msgs = [{"role": "user", "content": prompt}]

        kwargs: Dict[str, Any] = {
            "messages": chat_msgs,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "repeat_penalty": repeat_penalty,
            "max_tokens": max_tokens,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        if hasattr(worker.model, "reset"):
            worker.model.reset()
        t_inf = time.perf_counter()
        if enable_thinking is not None:
            try:
                result = worker.model.create_chat_completion(
                    **kwargs,
                    chat_template_kwargs={"enable_thinking": bool(enable_thinking)},
                )
            except TypeError:
                result = worker.model.create_chat_completion(**kwargs)
        else:
            result = worker.model.create_chat_completion(**kwargs)
        infer_sec = round(time.perf_counter() - t_inf, 3)

        raw_content = result["choices"][0]["message"]["content"] or ""
        clean_content = _clean_output_text(raw_content, strip_think=strip_think)

        return {
            "ok": True,
            "mode": "LLM",
            "model": LLM_FILE,
            "text": clean_content,
            "usage": result.get("usage", {}),
            "metrics": {
                "slot_id": worker.slot_id,
                "threads_allocated": worker.threads,
                "queue_wait_sec": queue_wait_sec,
                "infer_sec": infer_sec,
                "pool_snapshot": POOL_MANAGER.snapshot(),
            },
        }
    except Exception as exc:
        return {"ok": False, "mode": "LLM", "error": str(exc)}
    finally:
        POOL_MANAGER.release_worker(worker, kind="LLM")


def run_vlm_inference(payload_json: str) -> Dict[str, Any]:
    """Inferens penglihatan-bahasa menggunakan Qwen3.5-4B-UD-Q4_K_XL.gguf + mmproj-F16.gguf."""
    t_wait = time.perf_counter()
    worker: Optional[ModelWorkerSlot] = None
    try:
        req = json.loads(payload_json) if isinstance(payload_json, str) else payload_json
        prompt = str(req.get("prompt") or req.get("user_prompt") or "").strip()
        if not prompt:
            raise ValueError("Parameter `prompt` diperlukan untuk VLM.")
        image_raw = str(req.get("image_b64") or req.get("image_url") or req.get("image") or "").strip()
        if not image_raw:
            raise ValueError("Parameter `image_b64` atau `image_url` diperlukan untuk VLM.")

        data_uri = _normalize_image_to_data_uri(image_raw)
        system_prompt = str(req.get("system_prompt") or "").strip()
        temperature = float(req.get("temperature", 0.2))
        top_p = float(req.get("top_p", 0.85))
        top_k = int(req.get("top_k", 30))
        repeat_penalty = float(req.get("repeat_penalty", 1.12))
        max_tokens = int(req.get("max_tokens", DEFAULT_MAX_TOKENS))
        n_ctx = int(req.get("n_ctx", DEFAULT_N_CTX))
        strip_think = bool(req.get("strip_think", True))
        json_mode = bool(req.get("json_mode", False))
        enable_thinking = req.get("enable_thinking", None)

        worker = POOL_MANAGER.acquire_worker(kind="VLM", n_ctx=n_ctx)
        queue_wait_sec = round(time.perf_counter() - t_wait, 3)

        user_msg = {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": data_uri}},
                {"type": "text", "text": prompt},
            ],
        }
        chat_msgs = [{"role": "system", "content": system_prompt}, user_msg] if system_prompt else [user_msg]

        kwargs: Dict[str, Any] = {
            "messages": chat_msgs,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "repeat_penalty": repeat_penalty,
            "max_tokens": max_tokens,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        if hasattr(worker.model, "reset"):
            worker.model.reset()
        t_inf = time.perf_counter()
        if enable_thinking is not None:
            try:
                result = worker.model.create_chat_completion(
                    **kwargs,
                    chat_template_kwargs={"enable_thinking": bool(enable_thinking)},
                )
            except TypeError:
                result = worker.model.create_chat_completion(**kwargs)
        else:
            result = worker.model.create_chat_completion(**kwargs)
        infer_sec = round(time.perf_counter() - t_inf, 3)

        raw_content = result["choices"][0]["message"]["content"] or ""
        clean_content = _clean_output_text(raw_content, strip_think=strip_think)

        return {
            "ok": True,
            "mode": "VLM",
            "model": f"{LLM_FILE} + {MMPROJ_FILE}",
            "text": clean_content,
            "usage": result.get("usage", {}),
            "metrics": {
                "slot_id": worker.slot_id,
                "threads_allocated": worker.threads,
                "queue_wait_sec": queue_wait_sec,
                "infer_sec": infer_sec,
                "pool_snapshot": POOL_MANAGER.snapshot(),
            },
        }
    except Exception as exc:
        return {"ok": False, "mode": "VLM", "error": str(exc)}
    finally:
        POOL_MANAGER.release_worker(worker, kind="VLM")


def run_unified_inference(payload_json: str) -> Dict[str, Any]:
    req = json.loads(payload_json) if isinstance(payload_json, str) else payload_json
    has_img = bool(str(req.get("image_b64") or req.get("image_url") or req.get("image") or "").strip())
    mode = str(req.get("mode") or ("VLM" if has_img else "LLM")).upper().strip()
    if mode == "VLM" or has_img:
        return run_vlm_inference(json.dumps(req))
    return run_llm_inference(json.dumps(req))


def _decode_b64_to_png_file(image_raw: str, target_path: Path) -> Path:
    val = (image_raw or "").strip()
    if not val:
        raise ValueError("Data imej kosong.")
    if val.startswith("data:image/") and "," in val:
        val = val.split(",", 1)[1]
    raw_bytes = base64.b64decode(val)
    with Image.open(io.BytesIO(raw_bytes)) as im:
        im.convert("RGB").save(target_path, format="PNG")
    return target_path


def _encode_image_file_b64(img_path: Path, out_format: str = "PNG", jpeg_quality: int = 95) -> Tuple[str, str]:
    fmt = "JPEG" if str(out_format).upper() in ("JPG", "JPEG") else "PNG"
    with Image.open(img_path) as im:
        w, h = im.size
        buf = io.BytesIO()
        if fmt == "JPEG":
            im.convert("RGB").save(buf, format="JPEG", quality=jpeg_quality, subsampling=0)
        else:
            im.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii"), f"{w}x{h}"


def _resolve_lora_filename(lora_name: str) -> Optional[str]:
    key = (lora_name or "").strip()
    if not key or key.lower() in ("none", "null", "false", "tiada"):
        return None
    if key in LORA_REGISTRY.values() and (DISK_CACHE_DIR / key).exists():
        return key
    mapped = LORA_REGISTRY.get(key.lower())
    if mapped and (DISK_CACHE_DIR / mapped).exists():
        return mapped
    raise ValueError(f"LoRA tidak dikenali: '{lora_name}'. Pilihan sah: {list(LORA_REGISTRY.keys())}")


def _resolve_upscaler_path(upscaler_name: str) -> Path:
    key = (upscaler_name or "RealESRGAN_x4plus.safetensors").strip()
    if key in UPSCALER_REGISTRY.values() and (DISK_CACHE_DIR / key).exists():
        return DISK_CACHE_DIR / key
    mapped = UPSCALER_REGISTRY.get(key.lower())
    if mapped and (DISK_CACHE_DIR / mapped).exists():
        return DISK_CACHE_DIR / mapped
    raise ValueError(f"Upscaler tidak dikenali: '{upscaler_name}'. Pilihan sah: {list(UPSCALER_REGISTRY.keys())}")


def run_flux_generate(payload_json: str) -> Dict[str, Any]:
    """
    Penjanaan T2I / I2I / RefControl menggunakan flux-2-klein-4b-Q8_0.gguf + Qwen3-4B-Q8_0.gguf.
    Subprocess sd-cli tamat serta-merta selepas siap (0 GB RAM semasa melahu, maks 10 serentak).
    """
    t_wait = time.perf_counter()
    slot_acquired = False
    tmp_dir: Optional[Path] = None
    try:
        req = json.loads(payload_json) if isinstance(payload_json, str) else payload_json
        prompt = str(req.get("prompt") or "").strip()
        if not prompt:
            raise ValueError("Parameter `prompt` diperlukan untuk /flux_generate.")

        assets = _ensure_sd_assets_ready()
        width = max(256, min(1536, int(req.get("width", 768))))
        height = max(256, min(1536, int(req.get("height", 512))))
        steps = max(1, min(30, int(req.get("steps", 4))))
        cfg_scale = float(req.get("cfg_scale", 1.0))
        seed = int(req.get("seed", -1))
        sampling_method = str(req.get("sampling_method") or "euler").strip()
        negative_prompt = str(req.get("negative_prompt") or "").strip()
        strength = float(req.get("strength", 0.65))
        out_format = str(req.get("output_format") or "PNG").upper()

        # Sokongan 1 atau senarai LoRA bersama pemberat
        loras_spec = req.get("loras")
        if loras_spec is None and req.get("lora_name"):
            loras_spec = [{"name": req["lora_name"], "weight": float(req.get("lora_weight", 0.75))}]

        lora_tags: List[str] = []
        used_loras: List[str] = []
        if isinstance(loras_spec, list):
            for entry in loras_spec:
                if isinstance(entry, str):
                    l_file = _resolve_lora_filename(entry)
                    w_val = 0.75
                elif isinstance(entry, dict):
                    l_file = _resolve_lora_filename(str(entry.get("name") or ""))
                    w_val = float(entry.get("weight", 0.75))
                else:
                    continue
                if l_file:
                    stem = Path(l_file).stem
                    lora_tags.append(f"<lora:{stem}:{w_val:.2f}>")
                    used_loras.append(f"{l_file}:{w_val:.2f}")

        effective_prompt = f"{prompt} {' '.join(lora_tags)}".strip() if lora_tags else prompt

        slot_id, threads = POOL_MANAGER.acquire_sd_slot(
            kind="FLUX",
            estimated_ram_gb=ESTIMATED_RAM_GB["FLUX"],
        )
        slot_acquired = True
        queue_wait_sec = round(time.perf_counter() - t_wait, 3)

        tmp_dir = Path(tempfile.mkdtemp(prefix=f"mini_flux_s{slot_id}_"))
        out_png = tmp_dir / "flux_out.png"

        sd_bin_exec, sd_env = _ensure_compatible_sd_cli(Path(assets["sd_cli"]))
        help_txt = _SD_CLI_CACHE.get("help", "")

        model_flag = "--diffusion-model" if "--diffusion-model" in help_txt else "-m"
        llm_flag = "--llm" if "--llm" in help_txt else "--t5xxl"
        init_flag = "--init-img" if "--init-img" in help_txt else "-i"

        cmd: List[str] = [
            str(sd_bin_exec),
            model_flag, str(assets["flux_model"]),
            llm_flag, str(assets["text_encoder"]),
            "--vae", str(assets["vae"]),
            "-p", effective_prompt,
            "-W", str(width),
            "-H", str(height),
            "--steps", str(steps),
            "--cfg-scale", str(cfg_scale),
            "-s", str(seed),
            "-t", str(threads),
            "-o", str(out_png),
        ]
        if "--lora-model-dir" in help_txt:
            cmd.extend(["--lora-model-dir", str(DISK_CACHE_DIR)])
        if "--sampling-method" in help_txt and sampling_method:
            cmd.extend(["--sampling-method", sampling_method])
        if "--diffusion-fa" in help_txt:
            cmd.append("--diffusion-fa")
        if negative_prompt:
            cmd.extend(["-n", negative_prompt])

        init_b64 = str(req.get("init_image_b64") or "").strip()
        if init_b64:
            init_png = _decode_b64_to_png_file(init_b64, tmp_dir / "init_img.png")
            cmd.extend([init_flag, str(init_png), "--strength", str(strength)])

        ref_list = req.get("ref_images_b64") or []
        if isinstance(ref_list, list):
            for idx, r_b64 in enumerate(ref_list[:4], start=1):
                if str(r_b64).strip():
                    ref_png = _decode_b64_to_png_file(str(r_b64), tmp_dir / f"ref_{idx}.png")
                    cmd.extend(["-r", str(ref_png)])

        t_inf = time.perf_counter()
        proc = subprocess.run(cmd, env=sd_env, capture_output=True, text=True, timeout=600)
        infer_sec = round(time.perf_counter() - t_inf, 3)

        if proc.returncode != 0 or not out_png.exists():
            err_tail = (proc.stderr or proc.stdout or "")[-600:]
            raise RuntimeError(f"sd-cli FLUX gagal (rc={proc.returncode}): {err_tail}")

        b64_out, actual_dims = _encode_image_file_b64(out_png, out_format=out_format)
        return {
            "ok": True,
            "mode": "FLUX",
            "model": FLUX_MODEL_FILE,
            "text_encoder": FLUX_TEXT_ENCODER_FILE,
            "loras_used": used_loras,
            "dimensions": actual_dims,
            "output_format": out_format,
            "image_b64": b64_out,
            "metrics": {
                "slot_id": slot_id,
                "threads_allocated": threads,
                "queue_wait_sec": queue_wait_sec,
                "infer_sec": infer_sec,
                "pool_snapshot": POOL_MANAGER.snapshot(),
            },
        }
    except Exception as exc:
        return {"ok": False, "mode": "FLUX", "error": str(exc)}
    finally:
        if tmp_dir is not None:
            shutil.rmtree(tmp_dir, ignore_errors=True)
        if slot_acquired:
            POOL_MANAGER.release_sd_slot("FLUX")


def run_upscale_image(payload_json: str) -> Dict[str, Any]:
    """
    Pembesaran resolusi 4x menggunakan sd-cli --mode upscale (RealESRGAN_x4plus / 4x-UltraSharp / Anime 6B).
    Subprocess tamat serta-merta selepas siap (0 GB RAM semasa melahu, maks 10 serentak).
    """
    t_wait = time.perf_counter()
    slot_acquired = False
    tmp_dir: Optional[Path] = None
    try:
        req = json.loads(payload_json) if isinstance(payload_json, str) else payload_json
        img_b64 = str(req.get("image_b64") or "").strip()
        if not img_b64:
            raise ValueError("Parameter `image_b64` diperlukan untuk /upscale_image.")

        assets = _ensure_sd_assets_ready()
        upscaler_name = str(req.get("upscaler_model") or "RealESRGAN_x4plus.safetensors").strip()
        upscaler_path = _resolve_upscaler_path(upscaler_name)
        tile_size = max(128, min(1024, int(req.get("tile_size", 512))))
        repeats = max(1, min(2, int(req.get("repeats", 1))))
        out_format = str(req.get("output_format") or "PNG").upper()

        slot_id, threads = POOL_MANAGER.acquire_sd_slot(
            kind="UPSCALE",
            estimated_ram_gb=ESTIMATED_RAM_GB["UPSCALE"],
        )
        slot_acquired = True
        queue_wait_sec = round(time.perf_counter() - t_wait, 3)

        tmp_dir = Path(tempfile.mkdtemp(prefix=f"mini_up_s{slot_id}_"))
        in_png = _decode_b64_to_png_file(img_b64, tmp_dir / "up_in.png")
        out_png = tmp_dir / "up_out.png"

        sd_bin_exec, sd_env = _ensure_compatible_sd_cli(Path(assets["sd_cli"]))
        cmd: List[str] = [
            str(sd_bin_exec),
            "--mode", "upscale",
            "--upscale-model", str(upscaler_path),
            "--upscale-repeats", str(repeats),
            "--upscale-tile-size", str(tile_size),
            "-i", str(in_png),
            "-o", str(out_png),
            "-t", str(threads),
        ]

        t_inf = time.perf_counter()
        proc = subprocess.run(cmd, env=sd_env, capture_output=True, text=True, timeout=600)
        infer_sec = round(time.perf_counter() - t_inf, 3)

        if proc.returncode != 0 or not out_png.exists():
            err_tail = (proc.stderr or proc.stdout or "")[-600:]
            raise RuntimeError(f"sd-cli Upscale gagal (rc={proc.returncode}): {err_tail}")

        b64_out, actual_dims = _encode_image_file_b64(out_png, out_format=out_format)
        return {
            "ok": True,
            "mode": "UPSCALE",
            "upscaler_model": upscaler_path.name,
            "dimensions": actual_dims,
            "output_format": out_format,
            "image_b64": b64_out,
            "metrics": {
                "slot_id": slot_id,
                "threads_allocated": threads,
                "queue_wait_sec": queue_wait_sec,
                "infer_sec": infer_sec,
                "pool_snapshot": POOL_MANAGER.snapshot(),
            },
        }
    except Exception as exc:
        return {"ok": False, "mode": "UPSCALE", "error": str(exc)}
    finally:
        if tmp_dir is not None:
            shutil.rmtree(tmp_dir, ignore_errors=True)
        if slot_acquired:
            POOL_MANAGER.release_sd_slot("UPSCALE")


def run_flux_and_upscale(payload_json: str) -> Dict[str, Any]:
    """Menjana imej melalui FLUX.2-klein-4B-Q8_0 (melepaskan RAM FLUX dahulu) kemudian upscale 4x."""
    req = json.loads(payload_json) if isinstance(payload_json, str) else payload_json
    gen_res = run_flux_generate(json.dumps(req))
    if not gen_res.get("ok"):
        return gen_res

    up_req = {
        "image_b64": gen_res["image_b64"],
        "upscaler_model": req.get("upscaler_model", "RealESRGAN_x4plus.safetensors"),
        "tile_size": int(req.get("tile_size", 512)),
        "repeats": int(req.get("repeats", 1)),
        "output_format": req.get("output_format", "PNG"),
    }
    up_res = run_upscale_image(json.dumps(up_req))
    if not up_res.get("ok"):
        return up_res

    return {
        "ok": True,
        "mode": "FLUX_AND_UPSCALE",
        "model": gen_res["model"],
        "upscaler_model": up_res["upscaler_model"],
        "base_dimensions": gen_res["dimensions"],
        "dimensions": up_res["dimensions"],
        "loras_used": gen_res["loras_used"],
        "output_format": up_res["output_format"],
        "image_b64": up_res["image_b64"],
        "metrics": {
            "flux_metrics": gen_res["metrics"],
            "upscale_metrics": up_res["metrics"],
            "pool_snapshot": POOL_MANAGER.snapshot(),
        },
    }



# ==============================================================================
# 5. PENGURUS ONNX LAZY-LOAD + AUTO-UNLOAD (RMBG-2.0 / BiRefNet / DWPose / Depth)
# ==============================================================================
_ONNX_LOCK = threading.Lock()
_ONNX_SEM = threading.BoundedSemaphore(MAX_ONNX_CONCURRENT)
_ONNX_SESSIONS: Dict[str, Any] = {}
_ONNX_LAST_USED: Dict[str, float] = {}
_ONNX_ACTIVE_COUNT = 0
ONNX_INTRA_THREADS = 4


def _get_onnx_session(cache_key: str, model_path: Path) -> Any:
    import onnxruntime as ort

    if not model_path.exists():
        _ensure_sd_assets_ready()
    if not model_path.exists():
        raise FileNotFoundError(f"Fail ONNX tidak ditemui: {model_path}")

    with _ONNX_LOCK:
        sess = _ONNX_SESSIONS.get(cache_key)
        if sess is not None:
            _ONNX_LAST_USED[cache_key] = time.time()
            return sess

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = ONNX_INTRA_THREADS
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess = ort.InferenceSession(
            str(model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        _ONNX_SESSIONS[cache_key] = sess
        _ONNX_LAST_USED[cache_key] = time.time()
        return sess


def _unload_idle_onnx_sessions(force: bool = False) -> int:
    now = time.time()
    removed = 0
    with _ONNX_LOCK:
        if _ONNX_ACTIVE_COUNT > 0 and not force:
            return 0
        for key in list(_ONNX_SESSIONS.keys()):
            last_ts = _ONNX_LAST_USED.get(key, 0.0)
            if force or (now - last_ts) >= IDLE_UNLOAD_SECONDS:
                obj = _ONNX_SESSIONS.pop(key, None)
                _ONNX_LAST_USED.pop(key, None)
                try:
                    del obj
                except Exception:
                    pass
                removed += 1
    if removed > 0:
        _force_linux_malloc_trim()
        print(f"[ONNX UNLOAD] {removed} sesi ONNX dinyahmuat dari RAM.", flush=True)
    return removed


def _b64_to_pil_rgb(image_raw: str) -> Image.Image:
    val = (image_raw or "").strip()
    if not val:
        raise ValueError("Data `image_b64` kosong.")
    if val.startswith("data:image/") and "," in val[:80]:
        val = val.split(",", 1)[1]
    raw_bytes = base64.b64decode(val)
    with Image.open(io.BytesIO(raw_bytes)) as im:
        return im.convert("RGB").copy()


def _pil_to_b64(img: Image.Image, out_format: str = "PNG", jpeg_quality: int = 95) -> Tuple[str, str]:
    fmt = "JPEG" if str(out_format).upper() in ("JPG", "JPEG") else "PNG"
    buf = io.BytesIO()
    if fmt == "JPEG":
        img.convert("RGB").save(buf, format="JPEG", quality=jpeg_quality, subsampling=0)
    else:
        img.save(buf, format="PNG")
    w, h = img.size
    return base64.b64encode(buf.getvalue()).decode("ascii"), f"{w}x{h}"


def _run_matte_bg_removal(
    payload_json: str,
    *,
    cache_key: str,
    model_filename: str,
    mode_label: str,
    input_size: int = 1024,
) -> Dict[str, Any]:
    global _ONNX_ACTIVE_COUNT
    import numpy as np

    t_wait = time.perf_counter()
    _ONNX_SEM.acquire()
    with _ONNX_LOCK:
        _ONNX_ACTIVE_COUNT += 1
    try:
        req = json.loads(payload_json) if isinstance(payload_json, str) else payload_json
        img_b64 = str(req.get("image_b64") or req.get("image") or "").strip()
        bg_mode = str(req.get("background_mode") or "transparent").strip().lower()
        out_format = str(req.get("output_format") or ("PNG" if bg_mode == "transparent" else "PNG")).upper()

        pil_rgb = _b64_to_pil_rgb(img_b64)
        orig_w, orig_h = pil_rgb.size
        queue_wait_sec = round(time.perf_counter() - t_wait, 3)

        t_inf = time.perf_counter()
        sess = _get_onnx_session(cache_key, DISK_CACHE_DIR / model_filename)
        in_name = sess.get_inputs()[0].name

        resized = pil_rgb.resize((input_size, input_size), Image.Resampling.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        arr = (arr - mean) / std
        inp = np.transpose(arr, (2, 0, 1))[None, ...]

        preds = sess.run(None, {in_name: inp})
        raw_mask = np.squeeze(preds[-1]).astype(np.float32)
        if raw_mask.min() < 0.0 or raw_mask.max() > 1.0:
            raw_mask = 1.0 / (1.0 + np.exp(-np.clip(raw_mask, -50.0, 50.0)))
        denom = float(raw_mask.max() - raw_mask.min())
        if denom > 1e-6:
            raw_mask = (raw_mask - float(raw_mask.min())) / denom
        mask_u8 = np.clip(raw_mask * 255.0, 0, 255).astype(np.uint8)
        alpha_img = Image.fromarray(mask_u8, mode="L").resize((orig_w, orig_h), Image.Resampling.BILINEAR)

        if bg_mode == "white":
            bg = Image.new("RGB", (orig_w, orig_h), (255, 255, 255))
            bg.paste(pil_rgb, mask=alpha_img)
            out_img = bg
        else:
            out_img = pil_rgb.convert("RGBA")
            out_img.putalpha(alpha_img)

        b64_out, actual_dims = _pil_to_b64(out_img, out_format=out_format)
        infer_sec = round(time.perf_counter() - t_inf, 3)

        return {
            "ok": True,
            "mode": mode_label,
            "model": model_filename,
            "background_mode": bg_mode,
            "dimensions": actual_dims,
            "output_format": out_format,
            "image_b64": b64_out,
            "metrics": {
                "queue_wait_sec": queue_wait_sec,
                "infer_sec": infer_sec,
                "intra_op_threads": ONNX_INTRA_THREADS,
                "pool_snapshot": POOL_MANAGER.snapshot(),
            },
        }
    except Exception as exc:
        return {"ok": False, "mode": mode_label, "error": str(exc)}
    finally:
        with _ONNX_LOCK:
            _ONNX_ACTIVE_COUNT = max(0, _ONNX_ACTIVE_COUNT - 1)
            _ONNX_LAST_USED[cache_key] = time.time()
        _ONNX_SEM.release()


def run_rmbg2_remove(payload_json: str) -> Dict[str, Any]:
    """Buang latar belakang pantas menggunakan RMBG-2.0-ONNX-model_int8.onnx (CPU ONNX)."""
    return _run_matte_bg_removal(
        payload_json,
        cache_key="rmbg2_int8",
        model_filename="RMBG-2.0-ONNX-model_int8.onnx",
        mode_label="RMBG2",
        input_size=1024,
    )


def run_birefnet_cutout(payload_json: str) -> Dict[str, Any]:
    """Pemotong subjek berketepatan tinggi menggunakan BiRefNet-ONNX-model.onnx (CPU ONNX)."""
    return _run_matte_bg_removal(
        payload_json,
        cache_key="birefnet_fp32",
        model_filename="BiRefNet-ONNX-model.onnx",
        mode_label="BIREFNET",
        input_size=1024,
    )


def run_depth_extract(payload_json: str) -> Dict[str, Any]:
    """Penghasilan peta kedalaman menggunakan depth-anything-v2-base-ONNX (CPU ONNX)."""
    global _ONNX_ACTIVE_COUNT
    import cv2
    import numpy as np

    t_wait = time.perf_counter()
    _ONNX_SEM.acquire()
    with _ONNX_LOCK:
        _ONNX_ACTIVE_COUNT += 1
    try:
        req = json.loads(payload_json) if isinstance(payload_json, str) else payload_json
        img_b64 = str(req.get("image_b64") or req.get("image") or "").strip()
        colormap = str(req.get("colormap") or "gray").strip().lower()
        out_format = str(req.get("output_format") or "PNG").upper()

        pil_rgb = _b64_to_pil_rgb(img_b64)
        orig_w, orig_h = pil_rgb.size
        queue_wait_sec = round(time.perf_counter() - t_wait, 3)

        # Pastikan symlink model.onnx_data wujud dalam subfolder depth_v2
        depth_dir = DISK_CACHE_DIR / "depth_v2"
        depth_graph = depth_dir / "model.onnx"
        if not depth_graph.exists():
            src_g = DISK_CACHE_DIR / "depth-anything-v2-base-ONNX-model.onnx"
            src_d = DISK_CACHE_DIR / "depth-anything-v2-base-ONNX-model.onnx_data"
            if src_g.exists() and src_d.exists():
                depth_dir.mkdir(parents=True, exist_ok=True)
                for link_name, target_f in (("model.onnx", src_g), ("model.onnx_data", src_d)):
                    lp = depth_dir / link_name
                    if lp.exists() or lp.is_symlink():
                        lp.unlink(missing_ok=True)
                    lp.symlink_to(target_f)

        t_inf = time.perf_counter()
        sess = _get_onnx_session("depth_v2_base", depth_graph)
        in_name = sess.get_inputs()[0].name

        # Dimensi input mesti gandaan 14 bagi Depth Anything V2 (518x518 ialah piawai)
        inp_size = 518
        arr = np.asarray(pil_rgb.resize((inp_size, inp_size), Image.Resampling.BICUBIC), dtype=np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        arr = (arr - mean) / std
        inp = np.transpose(arr, (2, 0, 1))[None, ...]

        pred = np.squeeze(sess.run(None, {in_name: inp})[0]).astype(np.float32)
        denom = float(pred.max() - pred.min())
        norm = (pred - float(pred.min())) / denom if denom > 1e-6 else np.zeros_like(pred)
        depth_u8 = np.clip(norm * 255.0, 0, 255).astype(np.uint8)
        depth_resized = cv2.resize(depth_u8, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC)

        if colormap in ("inferno", "magma", "turbo", "viridis"):
            cmap_id = {
                "inferno": cv2.COLORMAP_INFERNO,
                "magma": cv2.COLORMAP_MAGMA,
                "turbo": cv2.COLORMAP_TURBO,
                "viridis": cv2.COLORMAP_VIRIDIS,
            }[colormap]
            colored_bgr = cv2.applyColorMap(depth_resized, cmap_id)
            out_img = Image.fromarray(cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB))
        else:
            out_img = Image.fromarray(depth_resized, mode="L").convert("RGB")

        b64_out, actual_dims = _pil_to_b64(out_img, out_format=out_format)
        infer_sec = round(time.perf_counter() - t_inf, 3)

        return {
            "ok": True,
            "mode": "DEPTH_ANYTHING_V2",
            "model": "depth-anything-v2-base-ONNX-model.onnx",
            "colormap": colormap,
            "dimensions": actual_dims,
            "output_format": out_format,
            "image_b64": b64_out,
            "metrics": {
                "queue_wait_sec": queue_wait_sec,
                "infer_sec": infer_sec,
                "intra_op_threads": ONNX_INTRA_THREADS,
                "pool_snapshot": POOL_MANAGER.snapshot(),
            },
        }
    except Exception as exc:
        return {"ok": False, "mode": "DEPTH_ANYTHING_V2", "error": str(exc)}
    finally:
        with _ONNX_LOCK:
            _ONNX_ACTIVE_COUNT = max(0, _ONNX_ACTIVE_COUNT - 1)
            _ONNX_LAST_USED["depth_v2_base"] = time.time()
        _ONNX_SEM.release()


def _dwpose_draw_skeleton(canvas_bgr: Any, keypoints: Any, scores: Any, thr: float = 0.3) -> Any:
    import cv2

    limb_pairs = [
        (0, 1), (1, 2), (2, 3), (3, 4),
        (1, 5), (5, 6), (6, 7),
        (1, 8), (8, 9), (9, 10),
        (1, 11), (11, 12), (12, 13),
        (0, 14), (14, 16), (0, 15), (15, 17),
    ]
    colors = [
        (255, 0, 0), (255, 85, 0), (255, 170, 0), (255, 255, 0),
        (170, 255, 0), (85, 255, 0), (0, 255, 0), (0, 255, 85),
        (0, 255, 170), (0, 255, 255), (0, 170, 255), (0, 85, 255),
        (0, 0, 255), (85, 0, 255), (170, 0, 255), (255, 0, 255),
        (255, 0, 170),
    ]
    for idx, (a, b) in enumerate(limb_pairs):
        if a < len(keypoints) and b < len(keypoints) and scores[a] > thr and scores[b] > thr:
            p1 = (int(keypoints[a][0]), int(keypoints[a][1]))
            p2 = (int(keypoints[b][0]), int(keypoints[b][1]))
            cv2.line(canvas_bgr, p1, p2, colors[idx % len(colors)], 3, cv2.LINE_AA)
    for k_idx, (pt, sc) in enumerate(zip(keypoints, scores)):
        if k_idx < 18 and sc > thr:
            cv2.circle(canvas_bgr, (int(pt[0]), int(pt[1])), 4, (255, 255, 255), -1, cv2.LINE_AA)
    return canvas_bgr


def run_dwpose_extract(payload_json: str) -> Dict[str, Any]:
    """Pengekstrak rangka pose menggunakan DWPose-yolox_l.onnx + DWPose-dw-ll_ucoco_384.onnx."""
    global _ONNX_ACTIVE_COUNT
    import cv2
    import numpy as np

    t_wait = time.perf_counter()
    _ONNX_SEM.acquire()
    with _ONNX_LOCK:
        _ONNX_ACTIVE_COUNT += 1
    try:
        req = json.loads(payload_json) if isinstance(payload_json, str) else payload_json
        img_b64 = str(req.get("image_b64") or req.get("image") or "").strip()
        score_thr = float(req.get("score_threshold", 0.3))
        out_format = str(req.get("output_format") or "PNG").upper()

        pil_rgb = _b64_to_pil_rgb(img_b64)
        orig_w, orig_h = pil_rgb.size
        img_bgr = cv2.cvtColor(np.asarray(pil_rgb), cv2.COLOR_RGB2BGR)
        queue_wait_sec = round(time.perf_counter() - t_wait, 3)

        t_inf = time.perf_counter()
        det_sess = _get_onnx_session("dwpose_yolox", DISK_CACHE_DIR / "DWPose-yolox_l.onnx")
        pose_sess = _get_onnx_session("dwpose_rtmpose", DISK_CACHE_DIR / "DWPose-dw-ll_ucoco_384.onnx")

        # 1. Pengesanan kotak subjek (YOLOX-L 640x640)
        det_size = 640
        ratio = min(det_size / max(1, orig_h), det_size / max(1, orig_w))
        new_w, new_h = int(orig_w * ratio), int(orig_h * ratio)
        padded = np.full((det_size, det_size, 3), 114, dtype=np.uint8)
        padded[:new_h, :new_w] = cv2.resize(img_bgr, (new_w, new_h))
        det_inp = np.transpose(padded.astype(np.float32), (2, 0, 1))[None, ...]
        det_out = det_sess.run(None, {det_sess.get_inputs()[0].name: det_inp})[0]

        # Decode grid YOLOX asas (strides 8, 16, 32)
        grids, expanded_strides = [], []
        for st in (8, 16, 32):
            hs, ws = det_size // st, det_size // st
            xv, yv = np.meshgrid(np.arange(ws), np.arange(hs))
            g = np.stack((xv, yv), 2).reshape(1, -1, 2)
            grids.append(g)
            expanded_strides.append(np.full((*g.shape[:2], 1), st))
        grids = np.concatenate(grids, 1)
        expanded_strides = np.concatenate(expanded_strides, 1)
        pred = det_out.copy()
        pred[..., :2] = (pred[..., :2] + grids) * expanded_strides
        pred[..., 2:4] = np.exp(pred[..., 2:4]) * expanded_strides
        pred = pred[0]

        obj_conf = pred[:, 4:5] * pred[:, 5:]
        cls_ids = obj_conf.argmax(axis=1)
        cls_scores = obj_conf.max(axis=1)
        keep = (cls_ids == 0) & (cls_scores >= 0.3)
        boxes: List[List[float]] = []
        if np.any(keep):
            cand = pred[keep]
            sc = cls_scores[keep]
            cx, cy, bw, bh = cand[:, 0], cand[:, 1], cand[:, 2], cand[:, 3]
            x1 = np.clip((cx - bw / 2.0) / ratio, 0, orig_w)
            y1 = np.clip((cy - bh / 2.0) / ratio, 0, orig_h)
            x2 = np.clip((cx + bw / 2.0) / ratio, 0, orig_w)
            y2 = np.clip((cy + bh / 2.0) / ratio, 0, orig_h)
            order = cv2.dnn.NMSBoxes(
                bboxes=np.stack([x1, y1, x2 - x1, y2 - y1], axis=1).tolist(),
                scores=sc.tolist(),
                score_threshold=0.3,
                nms_threshold=0.45,
            )
            if len(order) > 0:
                for i in np.array(order).flatten()[:6]:
                    boxes.append([float(x1[i]), float(y1[i]), float(x2[i]), float(y2[i])])

        if not boxes:
            boxes = [[0.0, 0.0, float(orig_w), float(orig_h)]]

        # 2. Anggaran titik sendi SimCC (RTMPose 288x384)
        canvas = np.zeros((orig_h, orig_w, 3), dtype=np.uint8)
        in_w, in_h = 288, 384
        mean = np.array([123.675, 116.28, 103.53], dtype=np.float32)
        std = np.array([58.395, 57.12, 57.375], dtype=np.float32)
        detected_subjects = 0

        for bx1, by1, bx2, by2 in boxes:
            bw_f = max(1.0, bx2 - bx1)
            bh_f = max(1.0, by2 - by1)
            cx_f = bx1 + bw_f / 2.0
            cy_f = by1 + bh_f / 2.0
            scale_x, scale_y = bw_f * 1.25, bh_f * 1.25
            ar = in_w / float(in_h)
            if scale_x > ar * scale_y:
                scale_y = scale_x / ar
            else:
                scale_x = scale_y * ar

            src_pts = np.array([
                [cx_f - scale_x / 2, cy_f - scale_y / 2],
                [cx_f + scale_x / 2, cy_f - scale_y / 2],
                [cx_f - scale_x / 2, cy_f + scale_y / 2],
            ], dtype=np.float32)
            dst_pts = np.array([[0, 0], [in_w, 0], [0, in_h]], dtype=np.float32)
            warp_m = cv2.getAffineTransform(src_pts, dst_pts)
            inv_m = cv2.getAffineTransform(dst_pts, src_pts)
            crop = cv2.warpAffine(img_bgr, warp_m, (in_w, in_h))
            crop_norm = (crop.astype(np.float32) - mean) / std
            pose_inp = np.transpose(crop_norm, (2, 0, 1))[None, ...]

            simcc_x, simcc_y = pose_sess.run(None, {pose_sess.get_inputs()[0].name: pose_inp})
            sx_locs = np.argmax(simcc_x[0], axis=-1) / 2.0
            sy_locs = np.argmax(simcc_y[0], axis=-1) / 2.0
            sx_val = np.max(simcc_x[0], axis=-1)
            sy_val = np.max(simcc_y[0], axis=-1)
            kpt_scores = np.minimum(sx_val, sy_val)

            pts_crop = np.stack([sx_locs, sy_locs, np.ones_like(sx_locs)], axis=1)
            pts_orig = (inv_m @ pts_crop.T).T
            _dwpose_draw_skeleton(canvas, pts_orig, kpt_scores, thr=score_thr)
            detected_subjects += 1

        out_img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        b64_out, actual_dims = _pil_to_b64(out_img, out_format=out_format)
        infer_sec = round(time.perf_counter() - t_inf, 3)

        return {
            "ok": True,
            "mode": "DWPOSE",
            "models": ["DWPose-yolox_l.onnx", "DWPose-dw-ll_ucoco_384.onnx"],
            "detected_subjects": detected_subjects,
            "dimensions": actual_dims,
            "output_format": out_format,
            "image_b64": b64_out,
            "metrics": {
                "queue_wait_sec": queue_wait_sec,
                "infer_sec": infer_sec,
                "intra_op_threads": ONNX_INTRA_THREADS,
                "pool_snapshot": POOL_MANAGER.snapshot(),
            },
        }
    except Exception as exc:
        return {"ok": False, "mode": "DWPOSE", "error": str(exc)}
    finally:
        with _ONNX_LOCK:
            _ONNX_ACTIVE_COUNT = max(0, _ONNX_ACTIVE_COUNT - 1)
            now_ts = time.time()
            _ONNX_LAST_USED["dwpose_yolox"] = now_ts
            _ONNX_LAST_USED["dwpose_rtmpose"] = now_ts
        _ONNX_SEM.release()


@spaces.GPU(duration=10)
def gpu_probe_slot() -> Dict[str, Any]:
    """Penanda syarat startup platform [wajib]; tidak pernah dipanggil dalam aliran CPU utama."""
    return {"ok": True, "mode": "zero-probe-idle", "checked_at_utc": datetime.now(timezone.utc).isoformat()}


def force_unload_ram() -> Dict[str, Any]:
    POOL_MANAGER.unload_idle_or_all(force=False)
    CODER_POOL_MANAGER.unload_idle_or_all(force=False)
    _unload_idle_onnx_sessions(force=False)
    return get_health_status()


def get_health_status() -> Dict[str, Any]:
    try:
        DISK_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        disk = shutil.disk_usage(DISK_CACHE_DIR)
        disk_free_gb = round(disk.free / (1024 ** 3), 2)
    except Exception:
        disk_free_gb = 0.0
    return {
        **CACHE_STATUS,
        "disk_free_gb": disk_free_gb,
        "cpu_guard": get_container_cpu_stats(),
        "concurrency_and_ram": POOL_MANAGER.snapshot(),
        "coder_engine": _scan_coder_cache_status(),
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def _background_supervisor() -> None:
    hydrate_disk_cache(force=False)
    hydrate_coder_cache(force=False)
    while True:
        time.sleep(15)
        POOL_MANAGER.watchdog_tick()
        CODER_POOL_MANAGER.watchdog_tick()


threading.Thread(target=_background_supervisor, daemon=True).start()

with gr.Blocks(title="Mini-Engine Primary — Qwen3.5-4B + FLUX.2-klein-4B-Q8_0 + Upscalers (16 vCPU + 98 GB RAM)") as demo:
    gr.Markdown(
        "## Mini-Engine Primary — 26 Model Cache (16 vCPU + 98 GB RAM | Penampan Selamat 10 GB RAM)\n"
        "- **LLM & VLM (`Qwen3.5-4B-UD-Q4_K_XL` + `mmproj-F16`):** Maksimum **15 serentak** dengan Auto-Unload semasa melahu.\n"
        "- **FLUX.2-klein-4B-Q8_0 (+10 LoRA) & 4x Upscalers:** Maksimum **1 serentak** + Auto-Queue & **0 GB RAM melahu**."
    )
    status_box = gr.JSON(value=get_health_status, label="Status Cache Disk 26 Model, Konkurensi & Penampan Selamat 10 GB RAM")
    api_in = gr.Textbox(
        label="API Payload JSON (LLM / VLM / FLUX / Upscale)",
        value='{"mode": "LLM", "prompt": "List 3 concise photography composition tips.", "temperature": 0.2, "max_tokens": 256}',
        lines=3,
    )
    api_out = gr.JSON(label="API Response JSON")

    with gr.Row():
        health_btn = gr.Button("Semak & Segerak Cache 26 Model", variant="primary")
        llm_btn = gr.Button("LLM (Teks)", variant="secondary")
        vlm_btn = gr.Button("VLM (Imej + Teks)", variant="secondary")
        flux_btn = gr.Button("FLUX.2-klein-4B Q8_0", variant="secondary")
        up_btn = gr.Button("Upscale 4x", variant="secondary")
        flux_up_btn = gr.Button("FLUX + Upscale 4x", variant="secondary")
        unload_btn = gr.Button("Unload RAM Melahu", variant="secondary")
        probe_btn = gr.Button("GPU Probe (Optional)", variant="secondary")

    health_btn.click(fn=hydrate_disk_cache, outputs=status_box, api_name="health")
    llm_btn.click(fn=run_llm_inference, inputs=api_in, outputs=api_out, api_name="llm_chat")
    vlm_btn.click(fn=run_vlm_inference, inputs=api_in, outputs=api_out, api_name="vlm_chat")
    unified_btn = gr.Button("Unified Auto (LLM/VLM)", visible=False)
    unified_btn.click(fn=run_unified_inference, inputs=api_in, outputs=api_out, api_name="generate")
    flux_btn.click(fn=run_flux_generate, inputs=api_in, outputs=api_out, api_name="flux_generate")
    up_btn.click(fn=run_upscale_image, inputs=api_in, outputs=api_out, api_name="upscale_image")
    flux_up_btn.click(fn=run_flux_and_upscale, inputs=api_in, outputs=api_out, api_name="flux_and_upscale")
    unload_btn.click(fn=force_unload_ram, outputs=status_box, api_name="unload")
    probe_btn.click(fn=gpu_probe_slot, outputs=api_out, api_name="gpu_probe")

    with gr.Row():
        rmbg2_btn = gr.Button("RMBG-2.0 Remove BG", variant="secondary")
        birefnet_btn = gr.Button("BiRefNet Cutout", variant="secondary")
        dwpose_btn = gr.Button("DWPose Extract", variant="secondary")
        depth_btn = gr.Button("Depth Anything V2", variant="secondary")

    rmbg2_btn.click(fn=run_rmbg2_remove, inputs=api_in, outputs=api_out, api_name="rmbg2_remove")
    birefnet_btn.click(fn=run_birefnet_cutout, inputs=api_in, outputs=api_out, api_name="birefnet_cutout")
    dwpose_btn.click(fn=run_dwpose_extract, inputs=api_in, outputs=api_out, api_name="dwpose_extract")
    depth_btn.click(fn=run_depth_extract, inputs=api_in, outputs=api_out, api_name="depth_extract")

    with gr.Row():
        coder_health_btn = gr.Button("Segerak Cache Coder (6 GGUF)", variant="secondary")
        coder_btn = gr.Button("Qwen2.5-Coder Chat", variant="secondary")
        embed_btn = gr.Button("Embed Text (Qwen3/Nomic)", variant="secondary")

    coder_health_btn.click(fn=hydrate_coder_cache, outputs=api_out, api_name="coder_health")
    coder_btn.click(fn=run_coder_inference, inputs=api_in, outputs=api_out, api_name="coder_chat")
    embed_btn.click(fn=run_embed_inference, inputs=api_in, outputs=api_out, api_name="embed_text")

demo.queue(default_concurrency_limit=MAX_TOTAL_WORKERS, max_size=256)
demo.launch(server_name="0.0.0.0", server_port=7860)
