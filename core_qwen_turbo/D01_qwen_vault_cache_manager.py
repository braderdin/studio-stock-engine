#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE - PENGURUS VAULT 17 FAIL & RAM QUEUE QWEN (D01)
# LOKASI: /home/braderdin/studio-stock-engine/core_qwen_turbo/D01_qwen_vault_cache_manager.py
#
# RUJUKAN INVENTORI 17 FAIL & POLISI TANPA KUOTA (ZERO-QUOTA):
# - Vault Repositori   : braderdin007/qwen-turbo-engine (Public, ~15.4 GB)
# - HF Space Worker    : braderdin007/qwen-turbo-engine (96.86 GB nod RAM + FIFO)
# - Polisi Perkakasan  : Inferens 100% CPU via `sd-cli` & `onnxruntime` tanpa
#                        menggunakan kuota 5 minit ZeroGPU.
# ==============================================================================

import argparse
import ctypes
import fcntl
import gc
import importlib
import inspect
import io
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Tuple

from dotenv import dotenv_values

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ENV_LOCAL = PROJECT_ROOT / ".env.local"
QUEUE_LOCK_DIR = Path("/tmp/sse_qwen_ram_locks")

# [PENANDA FUNGSI: D01_01_INVENTORI_17_FAIL_QWEN_VAULT]
DEFAULT_QWEN_VAULT_REPO = "braderdin007/qwen-turbo-engine"
DEFAULT_QWEN_SPACE_ID = "braderdin007/qwen-turbo-engine"

SAFE_MIN_FREE_RAM_GB: float = float(os.getenv("SSE_QWEN_MIN_FREE_RAM_GB", "4.5"))
LIGHT_FASTTRACK_MIN_FREE_RAM_GB: float = float(os.getenv("SSE_QWEN_LIGHT_FREE_RAM_GB", "5.0"))
QUEUE_POLL_INTERVAL_SEC: float = 1.5
DEFAULT_QUEUE_TIMEOUT_SEC: float = 1800.0

QWEN_VAULT_SPECS: Dict[str, Dict[str, Any]] = {
    "denoiser_qwen": {
        "filename": "qwen-image-2.1-turbo-Q4_K_M.gguf",
        "min_bytes": 3_500 * 1024 * 1024,
        "approx_mb": 4005.0,
        "ram_lane": "HEAVY",
        "role": "Model difusi utama Qwen-Image-2.1-Turbo (T2I 8 langkah & I2I)",
    },
    "llm_qwen3_vl": {
        "filename": "Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf",
        "min_bytes": 4_200 * 1024 * 1024,
        "approx_mb": 4910.2,
        "ram_lane": "HEAVY",
        "role": "Pengekod teks & penglihatan wajib Qwen3-VL-8B-Instruct",
    },
    "vae_qwen21": {
        "filename": "qwen_image_2.1_vae_bf16.safetensors",
        "min_bytes": 550 * 1024 * 1024,
        "approx_mb": 644.2,
        "ram_lane": "HEAVY",
        "role": "Variational Autoencoder (VAE) BF16 untuk Qwen-Image-2.1",
    },
    "mmproj_qwen_vl": {
        "filename": "mmproj-F16.gguf",
        "min_bytes": 950 * 1024 * 1024,
        "approx_mb": 1105.3,
        "ram_lane": "HEAVY",
        "role": "Projektor multimodal penglihatan Qwen3-VL untuk suntingan I2I",
    },
    "upscale_realesrgan_photo": {
        "filename": "RealESRGAN_x4plus.safetensors",
        "min_bytes": 50 * 1024 * 1024,
        "approx_mb": 63.8,
        "ram_lane": "LIGHT",
        "role": "Pembesar resolusi 4x foto realistik & pemandangan",
    },
    "upscale_ultrasharp": {
        "filename": "4x-UltraSharp.pth",
        "min_bytes": 50 * 1024 * 1024,
        "approx_mb": 63.9,
        "ram_lane": "LIGHT",
        "role": "Pembesar resolusi 4x ketajaman tinggi tekstur mikro & produk",
    },
    "lora_realism": {
        "filename": "flymy_realism.safetensors",
        "min_bytes": 75 * 1024 * 1024,
        "approx_mb": 90.1,
        "ram_lane": "HEAVY",
        "role": "LoRA fotografi komersial semula jadi (flymy_realism)",
    },
    "lora_hyper_portrait": {
        "filename": "qwenImage-2511-hyper-realistic-portrait-HRP_20.safetensors",
        "min_bytes": 190 * 1024 * 1024,
        "approx_mb": 225.2,
        "ram_lane": "HEAVY",
        "role": "LoRA potret hiper-realistik & pencahayaan studio",
    },
    "lora_isometric_3d": {
        "filename": "ISOMETRIC-REDMOND-QWENIMAGE.safetensors",
        "min_bytes": 480 * 1024 * 1024,
        "approx_mb": 562.7,
        "ram_lane": "HEAVY",
        "role": "LoRA ikon 3D & ilustrasi isometrik bersih",
    },
    "lora_flat_illustration": {
        "filename": "illustration-1.0-qwen-image.safetensors",
        "min_bytes": 620 * 1024 * 1024,
        "approx_mb": 738.5,
        "ram_lane": "HEAVY",
        "role": "LoRA grafik vektor rata & ilustrasi editorial",
    },
    "lora_relight_2509": {
        "filename": "Qwen-Edit-Relight.safetensors",
        "min_bytes": 190 * 1024 * 1024,
        "approx_mb": 225.2,
        "ram_lane": "HEAVY",
        "role": "LoRA penukaran pencahayaan I2I (Qwen-Edit-Relight)",
    },
    "lora_relight_2511": {
        "filename": "qwenimage-2511-lora-relight-epoch-2.safetensors",
        "min_bytes": 380 * 1024 * 1024,
        "approx_mb": 450.2,
        "ram_lane": "HEAVY",
        "role": "LoRA pencahayaan sinematik & bayang lembut (2511)",
    },
    "bg_rmbg2_fp16": {
        "filename": "RMBG-2.0-ONNX-model_fp16.onnx",
        "min_bytes": 420 * 1024 * 1024,
        "approx_mb": 488.8,
        "ram_lane": "LIGHT",
        "role": "Pembuang latar belakang CPU ONNX RMBG-2.0 (FP16)",
    },
    "bg_rmbg2_int8": {
        "filename": "RMBG-2.0-ONNX-model_int8.onnx",
        "min_bytes": 300 * 1024 * 1024,
        "approx_mb": 348.1,
        "ram_lane": "LIGHT",
        "role": "Pembuang latar belakang CPU ONNX RMBG-2.0 (INT8 pantas)",
    },
    "bg_birefnet_fp32": {
        "filename": "BiRefNet-ONNX-model.onnx",
        "min_bytes": 800 * 1024 * 1024,
        "approx_mb": 927.6,
        "ram_lane": "LIGHT",
        "role": "Pemotong subjek bertepi halus CPU ONNX BiRefNet (FP32)",
    },
    "bg_birefnet_fp16": {
        "filename": "BiRefNet-ONNX-model_fp16.onnx",
        "min_bytes": 400 * 1024 * 1024,
        "approx_mb": 467.0,
        "ram_lane": "LIGHT",
        "role": "Pemotong subjek bertepi halus CPU ONNX BiRefNet (FP16)",
    },
    "sd_cli_bin": {
        "filename": "sd-cli",
        "min_bytes": 3 * 1024 * 1024,
        "approx_mb": 7.3,
        "ram_lane": "LIGHT",
        "role": "Binari C++ stable-diffusion.cpp Linux x86_64",
    },
}

QWEN_LORA_REGISTRY: Dict[str, Dict[str, Any]] = {
    "REALISM": {
        "model_key": "lora_realism",
        "filename": "flymy_realism.safetensors",
        "trigger": "realism",
        "default_weight": 0.85,
    },
    "HYPER_PORTRAIT": {
        "model_key": "lora_hyper_portrait",
        "filename": "qwenImage-2511-hyper-realistic-portrait-HRP_20.safetensors",
        "trigger": "hyper realistic portrait, natural skin texture, studio lighting",
        "default_weight": 0.85,
    },
    "ISOMETRIC_3D": {
        "model_key": "lora_isometric_3d",
        "filename": "ISOMETRIC-REDMOND-QWENIMAGE.safetensors",
        "trigger": "Isometric, IsometricRedm",
        "default_weight": 0.85,
    },
    "FLAT_ILLUSTRATION": {
        "model_key": "lora_flat_illustration",
        "filename": "illustration-1.0-qwen-image.safetensors",
        "trigger": "clean flat vector editorial illustration",
        "default_weight": 0.85,
    },
    "RELIGHT_2509": {
        "model_key": "lora_relight_2509",
        "filename": "Qwen-Edit-Relight.safetensors",
        "trigger": "relight scene with balanced directional lighting",
        "default_weight": 0.85,
    },
    "RELIGHT_2511": {
        "model_key": "lora_relight_2511",
        "filename": "qwenimage-2511-lora-relight-epoch-2.safetensors",
        "trigger": "cinematic relight, natural soft shadows",
        "default_weight": 0.85,
    },
}


def _read_local_env(env_path: Path = DEFAULT_ENV_LOCAL) -> Dict[str, str]:
    if not env_path.exists():
        return {}
    raw = dotenv_values(env_path)
    return {str(k).strip(): str(v).strip() for k, v in raw.items() if k and v is not None}


def _get_cfg(key: str, env_cache: Dict[str, str], default: str = "") -> str:
    val = os.getenv(key, "").strip()
    return val if val else env_cache.get(key, default).strip()


# [PENANDA FUNGSI: D01_02_TELEMETRI_RAM_CAKERA_DAN_PEMBERSIH_MEMORI]
def get_qwen_resource_telemetry(cache_dir: Optional[Path] = None) -> Dict[str, Any]:
    mem_total_kb = 0
    mem_avail_kb = 0
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if len(parts) < 2:
                    continue
                k = parts[0].rstrip(":")
                if k == "MemTotal":
                    mem_total_kb = int(parts[1])
                elif k == "MemAvailable":
                    mem_avail_kb = int(parts[1])
    except Exception:
        pass

    total_gb = round(mem_total_kb / (1024 * 1024), 2)
    avail_gb = round(mem_avail_kb / (1024 * 1024), 2)
    used_gb = round(max(0.0, total_gb - avail_gb), 2)

    target_disk = cache_dir if (cache_dir and cache_dir.exists()) else Path("/tmp")
    disk_free_gb = 0.0
    try:
        disk_free_gb = round(shutil.disk_usage(str(target_disk)).free / (1024**3), 2)
    except Exception:
        pass

    return {
        "ram_total_gb": total_gb,
        "ram_used_gb": used_gb,
        "ram_available_gb": avail_gb,
        "ram_safe_min_free_gb": SAFE_MIN_FREE_RAM_GB,
        "ram_within_safe_limit": avail_gb >= SAFE_MIN_FREE_RAM_GB,
        "disk_mount": str(target_disk),
        "disk_free_gb": disk_free_gb,
    }


def reclaim_qwen_idle_memory() -> Dict[str, Any]:
    unloaded: List[str] = []
    for mod_name, attr_name in (
        ("core.A04_llm_stateless_engine", "a04_llm_engine"),
        ("core.A05_vlm_ocr_engine", "a05_vlm_ocr"),
    ):
        mod = sys.modules.get(mod_name)
        if mod is not None:
            inst = getattr(mod, attr_name, None)
            if inst is not None and getattr(inst, "_llm", None) is not None and hasattr(inst, "unload"):
                try:
                    inst.unload()
                    unloaded.append(mod_name)
                except Exception:
                    pass
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass
    tel = get_qwen_resource_telemetry()
    return {"unloaded_modules": unloaded, "ram_available_gb_after": tel["ram_available_gb"]}


# [PENANDA FUNGSI: D01_03_KELAS_PENGURUS_VAULT_17_FAIL_DAN_QUEUE]
class QwenVaultCacheManager:
    """Pengurus inventori 17 fail Qwen-Turbo, klien Gradio & RAM Dual-Lane Queue."""

    def __init__(self, env_local_path: Path = DEFAULT_ENV_LOCAL) -> None:
        self.env_local_path = env_local_path
        self._env_cache = _read_local_env(env_local_path)
        self.vault_repo: str = _get_cfg("SSE_QWEN_VAULT_REPO", self._env_cache, DEFAULT_QWEN_VAULT_REPO)
        self.space_id: str = _get_cfg("SSE_QWEN_SPACE_ID", self._env_cache, DEFAULT_QWEN_SPACE_ID)
        self.hf_token: str = (
            _get_cfg("SSE_HF_TOKEN", self._env_cache)
            or _get_cfg("HF_TOKEN", self._env_cache)
        )
        self.primary_cache_dir: Path = self._resolve_cache_dir()
        QUEUE_LOCK_DIR.mkdir(parents=True, exist_ok=True)

    def _resolve_cache_dir(self) -> Path:
        custom = _get_cfg("SSE_QWEN_CACHE_DIR", self._env_cache)
        if custom:
            p = Path(custom)
            p.mkdir(parents=True, exist_ok=True)
            return p
        if os.getenv("SPACE_ID", "").strip():
            p_space = Path("/tmp/qwen_turbo_cache")
            p_space.mkdir(parents=True, exist_ok=True)
            return p_space
        if os.getenv("GITHUB_ACTIONS", "").lower() == "true":
            p_gh = Path.home() / ".cache" / "huggingface" / "qwen_turbo_engine"
            p_gh.mkdir(parents=True, exist_ok=True)
            return p_gh
        wsl_dir = Path("/home/braderdin/X-HF-qwen-turbo")
        if wsl_dir.exists():
            return wsl_dir
        p_local = Path.home() / ".cache" / "huggingface" / "qwen_turbo_engine"
        p_local.mkdir(parents=True, exist_ok=True)
        return p_local

    def _candidate_search_dirs(self) -> List[Path]:
        raw_dirs = [
            self.primary_cache_dir,
            Path("/tmp/qwen_turbo_cache"),
            Path("/home/braderdin/X-HF-qwen-turbo"),
            Path("/home/braderdin/X-HF-model-gguf"),
            Path.home() / ".cache" / "huggingface" / "qwen_turbo_engine",
            Path.home() / ".cache" / "huggingface",
        ]
        seen: set[str] = set()
        out: List[Path] = []
        for d in raw_dirs:
            s = str(d)
            if s not in seen:
                seen.add(s)
                out.append(d)
        return out

    def find_local_model(self, model_key: str) -> Optional[Path]:
        if model_key not in QWEN_VAULT_SPECS:
            raise KeyError(f"Kunci model tidak dikenali: '{model_key}'. Pilihan: {list(QWEN_VAULT_SPECS.keys())}")
        spec = QWEN_VAULT_SPECS[model_key]
        fname = str(spec["filename"])
        min_bytes = int(spec["min_bytes"])

        for folder in self._candidate_search_dirs():
            if not folder.exists():
                continue
            direct = folder / fname
            if direct.exists() and direct.is_file() and direct.stat().st_size >= min_bytes:
                return direct
            for sub in folder.rglob(fname):
                if sub.is_file() and sub.stat().st_size >= min_bytes:
                    return sub
        return None

    def ensure_model(self, model_key: str, auto_download: bool = True) -> Dict[str, Any]:
        if model_key not in QWEN_VAULT_SPECS:
            raise KeyError(f"Kunci model tidak dikenali: '{model_key}'.")
        spec = QWEN_VAULT_SPECS[model_key]
        fname = str(spec["filename"])

        existing = self.find_local_model(model_key)
        if existing is not None:
            if model_key == "sd_cli_bin":
                try:
                    existing.chmod(existing.stat().st_mode | stat.S_IEXEC)
                except Exception:
                    pass
            return {
                "ok": True,
                "model_key": model_key,
                "filename": fname,
                "path": str(existing),
                "size_mb": round(existing.stat().st_size / (1024 * 1024), 2),
                "source": "CACHE_HIT",
                "error": None,
            }

        if not auto_download:
            return {
                "ok": False,
                "model_key": model_key,
                "filename": fname,
                "path": None,
                "size_mb": 0.0,
                "source": "MISSING_NO_DOWNLOAD",
                "error": f"Fail {fname} tiada dalam cache dan auto_download=False.",
            }

        dl_lock = QUEUE_LOCK_DIR / f"dl_{fname}.lock"
        with open(dl_lock, "w", encoding="utf-8") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                recheck = self.find_local_model(model_key)
                if recheck is not None:
                    return {
                        "ok": True,
                        "model_key": model_key,
                        "filename": fname,
                        "path": str(recheck),
                        "size_mb": round(recheck.stat().st_size / (1024 * 1024), 2),
                        "source": "CACHE_HIT_AFTER_WAIT",
                        "error": None,
                    }

                hf_hub: Any = importlib.import_module("huggingface_hub")
                hf_hub_download: Any = getattr(hf_hub, "hf_hub_download")
                self.primary_cache_dir.mkdir(parents=True, exist_ok=True)
                dl_str = str(
                    hf_hub_download(
                        repo_id=self.vault_repo,
                        filename=fname,
                        token=self.hf_token or None,
                        local_dir=str(self.primary_cache_dir),
                    )
                )
                dl_path = Path(dl_str)
                if model_key == "sd_cli_bin":
                    dl_path.chmod(dl_path.stat().st_mode | stat.S_IEXEC)
                return {
                    "ok": True,
                    "model_key": model_key,
                    "filename": fname,
                    "path": str(dl_path),
                    "size_mb": round(dl_path.stat().st_size / (1024 * 1024), 2),
                    "source": "VAULT_DOWNLOADED",
                    "error": None,
                }
            except Exception as exc:
                return {
                    "ok": False,
                    "model_key": model_key,
                    "filename": fname,
                    "path": None,
                    "size_mb": 0.0,
                    "source": "DOWNLOAD_ERROR",
                    "error": str(exc),
                }
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

    def find_sd_cli_binary(self) -> Optional[Path]:
        env_bin = _get_cfg("SSE_SD_CLI_BIN", self._env_cache)
        if env_bin and Path(env_bin).is_file():
            return Path(env_bin)

        vault_bin = self.find_local_model("sd_cli_bin")
        if vault_bin is not None:
            return vault_bin

        for cmd in ("sd-cli", "sd_cli", "sd"):
            found = shutil.which(cmd)
            if found:
                return Path(found)

        for root in (
            PROJECT_ROOT / "bin",
            Path("/home/braderdin/bin"),
            Path("/tmp/qwen_turbo_cache"),
            Path.home() / ".local" / "bin",
        ):
            if not root.exists():
                continue
            for name in ("sd-cli", "sd_cli"):
                cand = root / name
                if cand.is_file():
                    return cand
                for sub in root.rglob(name):
                    if sub.is_file():
                        return sub
        return None

    def ensure_sd_cli_binary(self, auto_install: bool = True) -> Dict[str, Any]:
        existing = self.find_sd_cli_binary()
        if existing is not None:
            try:
                existing.chmod(existing.stat().st_mode | stat.S_IEXEC)
                proc = subprocess.run([str(existing), "--help"], capture_output=True, text=True, timeout=8)
                if proc.returncode in (0, 1):
                    return {"ok": True, "binary_path": str(existing), "source": "FOUND_LOCAL", "error": None}
            except Exception:
                pass

        if not auto_install:
            return {"ok": False, "binary_path": None, "source": "NOT_INSTALLED", "error": "Binari sd-cli tiada."}

        install_dir = self.primary_cache_dir / "sd_cpp_bin"
        install_dir.mkdir(parents=True, exist_ok=True)
        try:
            api_url = "https://api.github.com/repos/leejet/stable-diffusion.cpp/releases/latest"
            req = urllib.request.Request(api_url, headers={"Accept": "application/vnd.github+json"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                rel = json.loads(resp.read().decode("utf-8"))
            chosen = next(
                (
                    a
                    for a in rel.get("assets", [])
                    if ("ubuntu" in a.get("name", "").lower() or "linux" in a.get("name", "").lower())
                    and a.get("name", "").lower().endswith(".zip")
                    and not any(g in a.get("name", "").lower() for g in ("cuda", "rocm", "vulkan", "sycl", "opencl"))
                ),
                None,
            )
            if not chosen:
                return {"ok": False, "binary_path": None, "source": "NO_ASSET", "error": "Tiada zip Linux CPU."}

            with urllib.request.urlopen(chosen["browser_download_url"], timeout=180) as dl:
                zbytes = dl.read()
            tmp_dir = Path(tempfile.mkdtemp(prefix="qwen_sdcli_"))
            try:
                with zipfile.ZipFile(io.BytesIO(zbytes)) as zf:
                    zf.extractall(tmp_dir)
                found = next((p for p in tmp_dir.rglob("sd-cli") if p.is_file()), None)
                if not found:
                    return {"ok": False, "binary_path": None, "source": "EXTRACT_FAIL", "error": "sd-cli tiada."}
                dest_bin = install_dir / "sd-cli"
                shutil.copy2(found, dest_bin)
                dest_bin.chmod(dest_bin.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
                for so in found.parent.rglob("*.so*"):
                    if so.is_file():
                        shutil.copy2(so, install_dir / so.name)
                return {"ok": True, "binary_path": str(dest_bin), "source": "GITHUB_RELEASE", "error": None}
            finally:
                shutil.rmtree(tmp_dir, ignore_errors=True)
        except Exception as exc:
            return {"ok": False, "binary_path": None, "source": "INSTALL_ERROR", "error": str(exc)}

    # [PENANDA FUNGSI: D01_04_PENGURUS_GILIRAN_RAM_DUAL_LANE]
    @contextmanager
    def acquire_inference_slot(
        self,
        *,
        lane: str = "HEAVY",
        model_tag: str = "qwen_turbo",
        min_free_ram_gb: Optional[float] = None,
        timeout_sec: float = DEFAULT_QUEUE_TIMEOUT_SEC,
    ) -> Generator[Dict[str, Any], None, None]:
        norm_lane = lane.strip().upper()
        req_free_gb = (
            float(min_free_ram_gb)
            if min_free_ram_gb is not None
            else (SAFE_MIN_FREE_RAM_GB if norm_lane == "HEAVY" else LIGHT_FASTTRACK_MIN_FREE_RAM_GB)
        )

        QUEUE_LOCK_DIR.mkdir(parents=True, exist_ok=True)
        lock_file = QUEUE_LOCK_DIR / (
            "qwen_lane_heavy.lock" if norm_lane == "HEAVY" else f"qwen_lane_light_{model_tag}.lock"
        )
        t_wait = time.perf_counter()
        fh = open(lock_file, "w", encoding="utf-8")
        locked = False

        try:
            while True:
                try:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    locked = True
                    break
                except BlockingIOError:
                    if (time.perf_counter() - t_wait) >= timeout_sec:
                        raise TimeoutError(f"Tamat masa giliran {norm_lane} ({model_tag}).")
                    time.sleep(QUEUE_POLL_INTERVAL_SEC)

            while True:
                tel = get_qwen_resource_telemetry(self.primary_cache_dir)
                if tel["ram_available_gb"] >= req_free_gb or tel["ram_total_gb"] <= 0:
                    break
                reclaim_qwen_idle_memory()
                tel_after = get_qwen_resource_telemetry(self.primary_cache_dir)
                if tel_after["ram_available_gb"] >= req_free_gb:
                    break
                if (time.perf_counter() - t_wait) >= timeout_sec:
                    raise MemoryError(
                        f"Baki RAM tidak mencukupi ({tel_after['ram_available_gb']} GB < {req_free_gb} GB)."
                    )
                time.sleep(QUEUE_POLL_INTERVAL_SEC)

            tel_ok = get_qwen_resource_telemetry(self.primary_cache_dir)
            yield {
                "lane": norm_lane,
                "model_tag": model_tag,
                "queue_wait_sec": round(time.perf_counter() - t_wait, 2),
                "ram_available_gb": tel_ok["ram_available_gb"],
                "ram_used_gb": tel_ok["ram_used_gb"],
            }
        finally:
            if locked:
                try:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                except Exception:
                    pass
            fh.close()
            gc.collect()

    def create_space_client(self) -> Any:
        gc_mod: Any = importlib.import_module("gradio_client")
        Client: Any = getattr(gc_mod, "Client")
        sig = inspect.signature(Client.__init__).parameters
        tok = self.hf_token or None
        if "token" in sig:
            return Client(self.space_id, token=tok)
        if "hf_token" in sig:
            return Client(self.space_id, hf_token=tok)
        return Client(self.space_id)

    def check_space_health(self) -> Dict[str, Any]:
        try:
            client = self.create_space_client()
            raw = client.predict(api_name="/health")
            if isinstance(raw, str):
                try:
                    raw = json.loads(raw)
                except Exception:
                    pass
            return {"ok": True, "space_id": self.space_id, "telemetry": raw, "error": None}
        except Exception as exc:
            return {"ok": False, "space_id": self.space_id, "telemetry": None, "error": str(exc)}

    def get_inventory_status(self) -> Dict[str, Any]:
        items: List[Dict[str, Any]] = []
        total_mb = 0.0
        for m_key, spec in QWEN_VAULT_SPECS.items():
            found = self.find_local_model(m_key)
            act_mb = round(found.stat().st_size / (1024 * 1024), 2) if found else 0.0
            total_mb += act_mb
            items.append({
                "model_key": m_key,
                "filename": spec["filename"],
                "ram_lane": spec["ram_lane"],
                "approx_mb": spec["approx_mb"],
                "cached": found is not None,
                "local_path": str(found) if found else None,
                "actual_mb": act_mb,
            })

        sd_bin = self.find_sd_cli_binary()
        return {
            "module": "D01_qwen_vault_cache_manager",
            "vault_repo": self.vault_repo,
            "total_vault_items": len(QWEN_VAULT_SPECS),
            "cached_items_count": sum(1 for x in items if x["cached"]),
            "total_cached_gb": round(total_mb / 1024.0, 2),
            "hf_space_id": self.space_id,
            "hf_token_configured": bool(self.hf_token),
            "primary_cache_dir": str(self.primary_cache_dir),
            "sd_cli_binary": str(sd_bin) if sd_bin else None,
            "lora_registry_keys": list(QWEN_LORA_REGISTRY.keys()),
            "resource_telemetry": get_qwen_resource_telemetry(self.primary_cache_dir),
            "models": items,
        }


# [PENANDA FUNGSI: D01_05_SINGLETON_DAN_HELPER_IMPORT]
_DEFAULT_QWEN_VAULT: Optional[QwenVaultCacheManager] = None


def get_qwen_vault_manager() -> QwenVaultCacheManager:
    global _DEFAULT_QWEN_VAULT
    if _DEFAULT_QWEN_VAULT is None:
        _DEFAULT_QWEN_VAULT = QwenVaultCacheManager()
    return _DEFAULT_QWEN_VAULT


def resolve_qwen_model_path(model_key: str, auto_download: bool = True) -> str:
    res = get_qwen_vault_manager().ensure_model(model_key=model_key, auto_download=auto_download)
    if not res["ok"] or not res.get("path"):
        raise RuntimeError(f"Gagal mendapatkan fail '{model_key}': {res.get('error')}")
    return str(res["path"])


def create_qwen_space_client() -> Any:
    return get_qwen_vault_manager().create_space_client()


def check_qwen_space_health() -> Dict[str, Any]:
    return get_qwen_vault_manager().check_space_health()



# [PENANDA FUNGSI: D_TELEMETRY_TIMESTAMP_WRAPPER]
def _wrap_timed_step(fn, tag: str):
    import functools, time as _t
    from datetime import datetime as _dt
    if getattr(fn, "_has_timer_wrap", False):
        return fn
    @functools.wraps(fn)
    def _wrapped(*args, **kwargs):
        ts0 = _dt.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"[{ts0}] [{tag}] Mula proses...", flush=True)
        t0 = _t.perf_counter()
        res = fn(*args, **kwargs)
        dt_sec = _t.perf_counter() - t0
        ts1 = _dt.now().strftime("%Y-%m-%d %H:%M:%S")
        ok_flag = res.get("ok", True) if isinstance(res, dict) else True
        print(f"[{ts1}] [{tag}] Selesai (ok={ok_flag} | {dt_sec:.2f}s)", flush=True)
        return res
    setattr(_wrapped, "_has_timer_wrap", True)
    return _wrapped

QwenVaultCacheManager.check_space_health = _wrap_timed_step(QwenVaultCacheManager.check_space_health, "D01-VAULT")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="D01: Pengurus Vault 17 Fail Qwen-Image-2.1-Turbo & RAM Queue")
    parser.add_argument("--dry-run", action="store_true", help="Semak status inventori 17 fail & telemetri RAM.")
    args = parser.parse_args()
    print(json.dumps(get_qwen_vault_manager().get_inventory_status(), indent=2, ensure_ascii=False))
