#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE - MODUL TERAS VAULT, CACHE & RAM QUEUE (A06)
# LOKASI: /home/braderdin/studio-stock-engine/core/A06_hf_vault_cache_manager.py
#
# RUJUKAN INVENTORI 10 FAIL VAULT & POLISI TANPA KUOTA (ZERO-QUOTA):
# - Vault Repositori   : braderdin007/chibi-models-vault (Private, ~6.48 GB)
# - HF Space Worker    : braderdin007/mini-engine (CPU Basic 16 GB RAM + FIFO)
# - Polisi Perkakasan  : Sifar @spaces.GPU (ZeroGPU). Semua inferens berjalan di
#                        CPU melalui binari C++ `sd-cli` & `llama-cpp-python`.
#
# INVENTORI 10 FAIL DALAM VAULT (`VAULT_MODEL_SPECS`):
#   1. llm_qwen3                  -> Qwen3-4B-Q4_K_M.gguf (~2,301.6 MB)
#   2. diffusion_flux             -> flux-2-klein-4b-Q4_K_M.gguf (~2,483.7 MB)
#   3. vae_flux2                  -> flux2-vae.safetensors (~320.6 MB)
#   4. lora_consist               -> xocialize__f2k_4B_consist_20260314.safetensors (~367.5 MB)
#   5. upscale_esrgan             -> ximso__RealESRGAN_x4plus_anime_6B.pth (~17.9 MB)
#   6. lora_pose_refcontrol       -> xocialize__refcontrol-pose-klein-4b.safetensors (~88.15 MB)
#   7. lora_comic                 -> itslenoid__flux2-klein-4b__comic-illustration-lora.safetensors (~92.66 MB)
#   8. lora_pixelart              -> adirik__flux2-klein-4B__pixelart_lora.safetensors (~352.52 MB)
#   9. upscale_esrgan_safetensors -> hlky__RealESRGAN_x4plus_anime_6B__diffusion_pytorch_model.safetensors (~17.06 MB)
#  10. sd_cli_bin                 -> sd-cli (~58.02 MB, binari C++ Linux x86_64)
#
# SISTEM RAM-AWARE DUAL-LANE QUEUE (< 16 GB RAM SAFE LIMIT):
# - Lorong `HEAVY` (Flux.2 Klein 4B ~8.5-9.5 GB puncak RAM): Kunci eksklusif
#   (`fcntl.flock` + Redis lock A01 jika tersedia) supaya tidak memuatkan 2
#   tugas difusi serentak; permintaan lain menunggu secara FIFO.
# - Lorong `LIGHT` (Upscaler 4x, VLM OCR, LLM): Jika model berbeza sedang aktif
#   dan `MemAvailable >= 5.0 GB` (penggunaan RAM kekal di bawah batas selamat
#   11.0 GB / 16 GB), tugasan ringan dibenarkan berjalan terus; jika tidak,
#   menunggu di dalam baris gilir sehingga RAM bebas mencukupi.
# - RAM Guardrail: Jika baki RAM bebas < 4.5 GB, memanggil `unload()` pada
#   modul LLM/VLM melahu dan melaksanakan `gc.collect()` + `malloc_trim(0)`.
# ==============================================================================

import argparse
import ctypes
import fcntl
import gc
import importlib
import json
import os
import shutil
import stat
import sys
import time
import urllib.request
import zipfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Tuple

from dotenv import dotenv_values

PROJECT_ROOT = Path("/home/braderdin/studio-stock-engine")
DEFAULT_ENV_LOCAL = PROJECT_ROOT / ".env.local"
QUEUE_LOCK_DIR = Path("/tmp/sse_ram_queue_locks")

# [PENANDA FUNGSI: A06_01_INVENTORI_10_FAIL_VAULT_DAN_HAD_RAM]
DEFAULT_HF_VAULT_REPO = "braderdin007/chibi-models-vault"
DEFAULT_HF_SPACE_ID = "braderdin007/mini-engine"

SD_CPP_RELEASE_ZIP_URL = (
    "https://github.com/leejet/stable-diffusion.cpp/releases/download/"
    "master-571e42f/sd-master-571e42f-bin-Linux-Ubuntu-24.04-x86_64.zip"
)

# Had keselamatan memori (16 GB RAM pelayan)
SAFE_MIN_FREE_RAM_GB: float = float(os.getenv("SSE_SAFE_MIN_FREE_RAM_GB", "4.5"))
LIGHT_FASTTRACK_MIN_FREE_RAM_GB: float = float(os.getenv("SSE_LIGHT_FASTTRACK_RAM_GB", "5.0"))
QUEUE_POLL_INTERVAL_SEC: float = 1.5
DEFAULT_QUEUE_TIMEOUT_SEC: float = 1800.0

VAULT_MODEL_SPECS: Dict[str, Dict[str, Any]] = {
    "llm_qwen3": {
        "filename": "Qwen3-4B-Q4_K_M.gguf",
        "min_bytes": 1_800 * 1024 * 1024,
        "approx_mb": 2301.6,
        "ram_lane": "LIGHT",
        "est_ram_gb": 3.2,
        "role": "LLM 4B GGUF & Text Encoder wajib Flux.2 Klein 4B",
    },
    "diffusion_flux": {
        "filename": "flux-2-klein-4b-Q4_K_M.gguf",
        "min_bytes": 2_000 * 1024 * 1024,
        "approx_mb": 2483.7,
        "ram_lane": "HEAVY",
        "est_ram_gb": 8.8,
        "role": "Model difusi utama Flux.2 Klein 4B (T2I & I2I)",
    },
    "vae_flux2": {
        "filename": "flux2-vae.safetensors",
        "min_bytes": 250 * 1024 * 1024,
        "approx_mb": 320.6,
        "ram_lane": "HEAVY",
        "est_ram_gb": 0.6,
        "role": "Variational Autoencoder (VAE) untuk Flux.2 Klein 4B",
    },
    "lora_consist": {
        "filename": "xocialize__f2k_4B_consist_20260314.safetensors",
        "min_bytes": 250 * 1024 * 1024,
        "approx_mb": 367.5,
        "ram_lane": "HEAVY",
        "est_ram_gb": 0.5,
        "role": "Consistency LoRA untuk pengekalan identiti/gaya I2I",
    },
    "upscale_esrgan": {
        "filename": "ximso__RealESRGAN_x4plus_anime_6B.pth",
        "min_bytes": 10 * 1024 * 1024,
        "approx_mb": 17.9,
        "ram_lane": "LIGHT",
        "est_ram_gb": 1.2,
        "role": "RealESRGAN x4plus 6B upscaler 4x (.pth)",
    },
    "lora_pose_refcontrol": {
        "filename": "xocialize__refcontrol-pose-klein-4b.safetensors",
        "min_bytes": 50 * 1024 * 1024,
        "approx_mb": 88.15,
        "ram_lane": "HEAVY",
        "est_ram_gb": 0.3,
        "role": "LoRA kawalan pose & rujukan subjek Flux.2 Klein 4B",
    },
    "lora_comic": {
        "filename": "itslenoid__flux2-klein-4b__comic-illustration-lora.safetensors",
        "min_bytes": 50 * 1024 * 1024,
        "approx_mb": 92.66,
        "ram_lane": "HEAVY",
        "est_ram_gb": 0.3,
        "role": "LoRA gaya ilustrasi komik & editorial Flux.2 Klein 4B",
    },
    "lora_pixelart": {
        "filename": "adirik__flux2-klein-4B__pixelart_lora.safetensors",
        "min_bytes": 200 * 1024 * 1024,
        "approx_mb": 352.52,
        "ram_lane": "HEAVY",
        "est_ram_gb": 0.5,
        "role": "LoRA gaya retro pixel art Flux.2 Klein 4B",
    },
    "upscale_esrgan_safetensors": {
        "filename": "hlky__RealESRGAN_x4plus_anime_6B__diffusion_pytorch_model.safetensors",
        "min_bytes": 10 * 1024 * 1024,
        "approx_mb": 17.06,
        "ram_lane": "LIGHT",
        "est_ram_gb": 1.2,
        "role": "RealESRGAN x4plus 6B upscaler 4x format safetensors",
    },
    "sd_cli_bin": {
        "filename": "sd-cli",
        "min_bytes": 20 * 1024 * 1024,
        "approx_mb": 58.02,
        "ram_lane": "LIGHT",
        "est_ram_gb": 0.1,
        "role": "Binari C++ terkompil stable-diffusion.cpp (Linux x86_64)",
    },
}

LORA_REGISTRY: Dict[str, Dict[str, Any]] = {
    "consist": {
        "model_key": "lora_consist",
        "filename": "xocialize__f2k_4B_consist_20260314.safetensors",
        "default_weight": 0.85,
        "description": "Consistency LoRA untuk mengekalkan rupa subjek & pencahayaan",
    },
    "pose_refcontrol": {
        "model_key": "lora_pose_refcontrol",
        "filename": "xocialize__refcontrol-pose-klein-4b.safetensors",
        "default_weight": 0.85,
        "description": "Reference Control Pose LoRA untuk variasi sudut & posisi subjek",
    },
    "comic": {
        "model_key": "lora_comic",
        "filename": "itslenoid__flux2-klein-4b__comic-illustration-lora.safetensors",
        "default_weight": 0.85,
        "description": "Comic Illustration LoRA untuk gaya lukisan komik/editorial",
    },
    "pixelart": {
        "model_key": "lora_pixelart",
        "filename": "adirik__flux2-klein-4B__pixelart_lora.safetensors",
        "default_weight": 0.85,
        "description": "Pixel Art LoRA untuk gaya retro 16-bit/32-bit",
    },
}


def _read_local_env_fallback(env_local_path: Path = DEFAULT_ENV_LOCAL) -> Dict[str, str]:
    """Membaca .env.local secara ringan tanpa mengubah os.environ global."""
    if not env_local_path.exists():
        return {}
    raw = dotenv_values(env_local_path)
    return {str(k).strip(): str(v).strip() for k, v in raw.items() if k and v is not None}


def _get_config_value(key: str, env_cache: Dict[str, str], default: str = "") -> str:
    val = os.getenv(key, "").strip()
    if val:
        return val
    return env_cache.get(key, default).strip()


# [PENANDA FUNGSI: A06_02_TELEMETRI_RAM_CAKERA_DAN_PEMBERSIH_MEMORI]
def get_system_resource_telemetry(cache_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Membaca status RAM sebenar (/proc/meminfo) dan baki storan cakera cache."""
    mem_total_kb = 0
    mem_avail_kb = 0
    swap_total_kb = 0
    swap_free_kb = 0

    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if len(parts) < 2:
                    continue
                k = parts[0].rstrip(":")
                v = int(parts[1])
                if k == "MemTotal":
                    mem_total_kb = v
                elif k == "MemAvailable":
                    mem_avail_kb = v
                elif k == "SwapTotal":
                    swap_total_kb = v
                elif k == "SwapFree":
                    swap_free_kb = v
    except Exception:
        pass

    total_ram_gb = round(mem_total_kb / (1024 * 1024), 2)
    avail_ram_gb = round(mem_avail_kb / (1024 * 1024), 2)
    used_ram_gb = round(max(0.0, total_ram_gb - avail_ram_gb), 2)
    swap_total_gb = round(swap_total_kb / (1024 * 1024), 2)
    swap_free_gb = round(swap_free_kb / (1024 * 1024), 2)

    target_disk = cache_dir if (cache_dir and cache_dir.exists()) else Path("/tmp")
    disk_total_gb = 0.0
    disk_free_gb = 0.0
    try:
        du = shutil.disk_usage(str(target_disk))
        disk_total_gb = round(du.total / (1024**3), 2)
        disk_free_gb = round(du.free / (1024**3), 2)
    except Exception:
        pass

    return {
        "ram_total_gb": total_ram_gb,
        "ram_used_gb": used_ram_gb,
        "ram_available_gb": avail_ram_gb,
        "ram_safe_min_free_gb": SAFE_MIN_FREE_RAM_GB,
        "ram_within_safe_limit": avail_ram_gb >= SAFE_MIN_FREE_RAM_GB,
        "swap_total_gb": swap_total_gb,
        "swap_free_gb": swap_free_gb,
        "disk_mount": str(target_disk),
        "disk_total_gb": disk_total_gb,
        "disk_free_gb": disk_free_gb,
    }


def reclaim_idle_ai_memory() -> Dict[str, Any]:
    """Menyahmuat modul LLM/VLM melahu (A04/A05) dan memaksa pelepasan heap RAM."""
    unloaded: List[str] = []
    for mod_name, attr_name in (
        ("core.A04_llm_stateless_engine", "a04_llm_engine"),
        ("A04_llm_stateless_engine", "a04_llm_engine"),
        ("core.A05_vlm_ocr_engine", "a05_vlm_ocr"),
        ("A05_vlm_ocr_engine", "a05_vlm_ocr"),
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
        libc = ctypes.CDLL("libc.so.6")
        libc.malloc_trim(0)
    except Exception:
        pass

    tel = get_system_resource_telemetry()
    return {
        "unloaded_modules": unloaded,
        "ram_available_gb_after": tel["ram_available_gb"],
    }


# [PENANDA FUNGSI: A06_03_KELAS_PENGURUS_VAULT_CACHE_DAN_QUEUE]
class HFVaultCacheManager:
    """Pengurus pintar cache 10 fail Hugging Face, binari sd-cli & RAM-Aware Queue."""

    def __init__(self, env_local_path: Path = DEFAULT_ENV_LOCAL) -> None:
        self.env_local_path = env_local_path
        self._env_cache = _read_local_env_fallback(env_local_path)

        self.vault_repo: str = _get_config_value("SSE_HF_VAULT_REPO", self._env_cache, DEFAULT_HF_VAULT_REPO)
        self.space_id: str = _get_config_value("SSE_HF_SPACE_ID", self._env_cache, DEFAULT_HF_SPACE_ID)
        self.hf_token: str = (
            _get_config_value("SSE_HF_TOKEN", self._env_cache)
            or _get_config_value("HF_TOKEN", self._env_cache)
        )
        self.primary_cache_dir: Path = self._resolve_primary_cache_dir()
        QUEUE_LOCK_DIR.mkdir(parents=True, exist_ok=True)

    def _resolve_primary_cache_dir(self) -> Path:
        """Menentukan direktori simpanan cache utama mengikut persekitaran aktif."""
        custom_dir = _get_config_value("SSE_VAULT_CACHE_DIR", self._env_cache)
        if custom_dir:
            p = Path(custom_dir)
            p.mkdir(parents=True, exist_ok=True)
            return p

        if os.getenv("SPACE_ID", "").strip():
            p_space = Path("/tmp/chibi_models_cache")
            p_space.mkdir(parents=True, exist_ok=True)
            return p_space

        if os.getenv("GITHUB_ACTIONS", "").lower() == "true":
            p_gh = Path.home() / ".cache" / "huggingface" / "chibi_models_vault"
            p_gh.mkdir(parents=True, exist_ok=True)
            return p_gh

        wsl_vault = Path("/home/braderdin/X-HF-model-gguf")
        if wsl_vault.exists():
            return wsl_vault

        p_local = Path.home() / ".cache" / "huggingface" / "chibi_models_vault"
        p_local.mkdir(parents=True, exist_ok=True)
        return p_local

    def _candidate_search_dirs(self) -> List[Path]:
        """Senarai direktori tempatan yang diperiksa sebelum memuat turun dari HF Hub."""
        dirs: List[Path] = [
            self.primary_cache_dir,
            Path("/tmp/chibi_models_cache"),
            Path("/home/braderdin/X-HF-model-gguf"),
            Path("/home/braderdin/X-HF-vault-models"),
            Path.home() / ".cache" / "huggingface" / "chibi_models_vault",
            Path.home() / ".cache" / "huggingface",
        ]
        unique_dirs: List[Path] = []
        seen: set[str] = set()
        for d in dirs:
            key = str(d)
            if key not in seen:
                seen.add(key)
                unique_dirs.append(d)
        return unique_dirs

    def find_local_model(self, model_key: str) -> Optional[Path]:
        """Mencari fail model/binari yang sah dalam mana-mana direktori cache tempatan."""
        if model_key not in VAULT_MODEL_SPECS:
            raise KeyError(f"Kunci model tidak dikenali: '{model_key}'. Pilihan: {list(VAULT_MODEL_SPECS.keys())}")

        spec = VAULT_MODEL_SPECS[model_key]
        filename = str(spec["filename"])
        min_bytes = int(spec["min_bytes"])

        for folder in self._candidate_search_dirs():
            if not folder.exists():
                continue
            direct = folder / filename
            if direct.exists() and direct.is_file() and direct.stat().st_size >= min_bytes:
                return direct

            for found in folder.rglob(filename):
                if found.is_file() and found.stat().st_size >= min_bytes:
                    return found

        return None

    def ensure_model(self, model_key: str, auto_download: bool = True) -> Dict[str, Any]:
        """
        Memastikan 1 fail tersedia secara tempatan; memuat turun dari
        `braderdin007/chibi-models-vault` jika tiada dalam cache.
        """
        if model_key not in VAULT_MODEL_SPECS:
            raise KeyError(f"Kunci model tidak dikenali: '{model_key}'.")

        spec = VAULT_MODEL_SPECS[model_key]
        filename = str(spec["filename"])
        existing = self.find_local_model(model_key)
        if existing is not None:
            if model_key == "sd_cli_bin":
                try:
                    existing.chmod(existing.stat().st_mode | stat.S_IEXEC)
                except Exception:
                    pass
            size_mb = round(existing.stat().st_size / (1024 * 1024), 2)
            return {
                "ok": True,
                "model_key": model_key,
                "filename": filename,
                "path": str(existing),
                "size_mb": size_mb,
                "source": "CACHE_HIT",
                "error": None,
            }

        if not auto_download:
            return {
                "ok": False,
                "model_key": model_key,
                "filename": filename,
                "path": None,
                "size_mb": 0.0,
                "source": "MISSING_NO_DOWNLOAD",
                "error": f"Fail {filename} tiada dalam cache dan auto_download=False.",
            }

        if not self.hf_token:
            return {
                "ok": False,
                "model_key": model_key,
                "filename": filename,
                "path": None,
                "size_mb": 0.0,
                "source": "AUTH_MISSING",
                "error": "SSE_HF_TOKEN / HF_TOKEN diperlukan untuk menarik fail daripada vault peribadi.",
            }

        # Kunci muat turun per-fail supaya 2 proses tidak memuat turun fail yang sama serentak
        dl_lock_path = QUEUE_LOCK_DIR / f"dl_{filename}.lock"
        with open(dl_lock_path, "w", encoding="utf-8") as lock_f:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
            try:
                # Semak semula selepas mendapat kunci (mungkin proses lain baru selesai muat turun)
                recheck = self.find_local_model(model_key)
                if recheck is not None:
                    return {
                        "ok": True,
                        "model_key": model_key,
                        "filename": filename,
                        "path": str(recheck),
                        "size_mb": round(recheck.stat().st_size / (1024 * 1024), 2),
                        "source": "CACHE_HIT_AFTER_WAIT",
                        "error": None,
                    }

                hf_hub: Any = importlib.import_module("huggingface_hub")
                hf_hub_download: Any = getattr(hf_hub, "hf_hub_download")
                self.primary_cache_dir.mkdir(parents=True, exist_ok=True)
                dl_path_str = str(
                    hf_hub_download(
                        repo_id=self.vault_repo,
                        filename=filename,
                        token=self.hf_token,
                        local_dir=str(self.primary_cache_dir),
                    )
                )
                dl_path = Path(dl_path_str)
                if model_key == "sd_cli_bin":
                    dl_path.chmod(dl_path.stat().st_mode | stat.S_IEXEC)
                size_mb = round(dl_path.stat().st_size / (1024 * 1024), 2)
                return {
                    "ok": True,
                    "model_key": model_key,
                    "filename": filename,
                    "path": str(dl_path),
                    "size_mb": size_mb,
                    "source": "VAULT_DOWNLOADED",
                    "error": None,
                }
            except Exception as exc:
                return {
                    "ok": False,
                    "model_key": model_key,
                    "filename": filename,
                    "path": None,
                    "size_mb": 0.0,
                    "source": "DOWNLOAD_ERROR",
                    "error": str(exc),
                }
            finally:
                fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)

    def sync_models(
        self,
        model_keys: Optional[List[str]] = None,
        auto_download: bool = True,
    ) -> Dict[str, Any]:
        """Menyegerakkan senarai fail tertentu (atau kesemua 10 fail vault)."""
        targets = model_keys if model_keys is not None else list(VAULT_MODEL_SPECS.keys())
        results: Dict[str, Dict[str, Any]] = {}
        all_ok = True
        for key in targets:
            res = self.ensure_model(key, auto_download=auto_download)
            results[key] = res
            if not res["ok"]:
                all_ok = False
        return {
            "ok": all_ok,
            "vault_repo": self.vault_repo,
            "cache_dir": str(self.primary_cache_dir),
            "resource_telemetry": get_system_resource_telemetry(self.primary_cache_dir),
            "models": results,
        }

    def find_sd_cli_binary(self) -> Optional[Path]:
        """Mengesan binari C++ `sd-cli` / `sd_cli` dalam vault cache atau PATH."""
        env_bin = _get_config_value("SSE_SD_CLI_BIN", self._env_cache)
        if env_bin:
            p = Path(env_bin)
            if p.exists() and p.is_file():
                return p

        # Semak terus dalam 10 fail vault cache dahulu
        vault_bin = self.find_local_model("sd_cli_bin")
        if vault_bin is not None:
            return vault_bin

        for cmd_name in ("sd-cli", "sd_cli", "sd"):
            found_in_path = shutil.which(cmd_name)
            if found_in_path:
                return Path(found_in_path)

        search_roots = [
            PROJECT_ROOT / "bin",
            PROJECT_ROOT / "tools" / "bin",
            Path("/home/braderdin/bin"),
            Path("/home/braderdin/sd-bin"),
            Path("/tmp/sd_cli_bin"),
            Path.home() / ".local" / "bin",
        ]
        for root in search_roots:
            if not root.exists():
                continue
            for cand_name in ("sd-cli", "sd_cli", "sd"):
                cand = root / cand_name
                if cand.exists() and cand.is_file():
                    return cand
                for sub in root.rglob(cand_name):
                    if sub.is_file():
                        return sub
        return None

    def ensure_sd_cli_binary(self, auto_install: bool = True) -> Dict[str, Any]:
        """
        Mengesahkan binari `sd-cli`:
        1. Semak cache tempatan (`find_sd_cli_binary`)
        2. Tarik terus `sd-cli` daripada `braderdin007/chibi-models-vault`
        3. Fallback terakhir: arkib GitHub Release jika vault tidak tersedia
        """
        existing = self.find_sd_cli_binary()
        if existing is not None:
            try:
                existing.chmod(existing.stat().st_mode | stat.S_IEXEC)
            except Exception:
                pass
            return {
                "ok": True,
                "binary_path": str(existing),
                "source": "FOUND_LOCAL",
                "error": None,
            }

        if auto_install and self.hf_token:
            vault_res = self.ensure_model("sd_cli_bin", auto_download=True)
            if vault_res["ok"] and vault_res.get("path"):
                return {
                    "ok": True,
                    "binary_path": str(vault_res["path"]),
                    "source": "VAULT_SD_CLI",
                    "error": None,
                }

        if not auto_install:
            return {
                "ok": False,
                "binary_path": None,
                "source": "NOT_INSTALLED",
                "error": "Binari `sd-cli` tidak ditemui secara tempatan.",
            }

        install_dir = PROJECT_ROOT / "bin" / "sd-cpp"
        install_dir.mkdir(parents=True, exist_ok=True)
        zip_path = install_dir / "sd_cli_release.zip"

        try:
            urllib.request.urlretrieve(SD_CPP_RELEASE_ZIP_URL, str(zip_path))
            with zipfile.ZipFile(str(zip_path), "r") as zf:
                zf.extractall(str(install_dir))
            zip_path.unlink(missing_ok=True)

            installed_bin = self.find_sd_cli_binary()
            if installed_bin is None:
                return {
                    "ok": False,
                    "binary_path": None,
                    "source": "EXTRACT_ERROR",
                    "error": "Arkib diekstrak tetapi fail boleh laku `sd-cli` tidak ditemui.",
                }

            st = installed_bin.stat()
            installed_bin.chmod(st.st_mode | stat.S_IEXEC)
            return {
                "ok": True,
                "binary_path": str(installed_bin),
                "source": "DOWNLOADED_RELEASE",
                "error": None,
            }
        except Exception as exc:
            return {
                "ok": False,
                "binary_path": None,
                "source": "INSTALL_ERROR",
                "error": str(exc),
            }

    # [PENANDA FUNGSI: A06_04_RAM_AWARE_DUAL_LANE_QUEUE]
    def _try_acquire_redis_dist_lock(self, lock_name: str, ttl_seconds: int = 600) -> Tuple[Any, Optional[str]]:
        """Cuba memperoleh kunci teragih Upstash Redis (A01) jika dikonfigurasi."""
        try:
            r_mod = sys.modules.get("core.A01_redis_shard_manager") or importlib.import_module(
                "core.A01_redis_shard_manager"
            )
            get_rm: Any = getattr(r_mod, "get_redis_manager", None)
            if callable(get_rm):
                rm: Any = get_rm()
                tok = rm.acquire_lock(lock_name=lock_name, ttl_seconds=ttl_seconds)
                return rm, tok
        except Exception:
            pass
        return None, None

    @contextmanager
    def acquire_inference_slot(
        self,
        *,
        lane: str = "HEAVY",
        model_tag: str = "flux2_klein",
        min_free_ram_gb: Optional[float] = None,
        timeout_sec: float = DEFAULT_QUEUE_TIMEOUT_SEC,
        use_distributed_lock: bool = False,
    ) -> Generator[Dict[str, Any], None, None]:
        """
        Pengurus Giliran Dwi-Lorong Berasaskan RAM (< 16 GB Safe Limit):
        - `lane="HEAVY"`: Kunci eksklusif tunggal supaya tidak memuatkan 2 model difusi
          berat serentak (permintaan ke-2 menunggu FIFO sehingga permintaan ke-1 tamat).
        - `lane="LIGHT"`: Membenarkan pelaksanaan serentak jika model berbeza & baki
          `MemAvailable >= 5.0 GB`; jika RAM sempit, menunggu giliran dan melepaskan
          modul melahu secara automatik.
        """
        norm_lane = lane.strip().upper()
        req_free_gb = (
            float(min_free_ram_gb)
            if min_free_ram_gb is not None
            else (SAFE_MIN_FREE_RAM_GB if norm_lane == "HEAVY" else LIGHT_FASTTRACK_MIN_FREE_RAM_GB)
        )

        QUEUE_LOCK_DIR.mkdir(parents=True, exist_ok=True)
        lock_file_path = QUEUE_LOCK_DIR / (
            "lane_heavy_diffusion.lock" if norm_lane == "HEAVY" else f"lane_light_{model_tag}.lock"
        )

        t_wait_start = time.perf_counter()
        lock_fh = open(lock_file_path, "w", encoding="utf-8")
        acquired_local = False
        redis_mgr: Any = None
        redis_tok: Optional[str] = None

        try:
            # 1. Tunggu giliran kunci fail setempat (FIFO polling tanpa hang)
            while True:
                try:
                    fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    acquired_local = True
                    break
                except BlockingIOError:
                    if (time.perf_counter() - t_wait_start) >= timeout_sec:
                        raise TimeoutError(
                            f"Tamat masa menunggu baris gilir ({timeout_sec:.0f}s) untuk lorong {norm_lane} ({model_tag})."
                        )
                    time.sleep(QUEUE_POLL_INTERVAL_SEC)

            # 2. Tunggu kunci teragih Redis (jika diminta untuk selaras merentasi runner/Space)
            if use_distributed_lock:
                dist_key = f"sse:queue:{norm_lane.lower()}:active"
                while True:
                    redis_mgr, redis_tok = self._try_acquire_redis_dist_lock(dist_key, ttl_seconds=900)
                    if redis_tok:
                        break
                    if (time.perf_counter() - t_wait_start) >= timeout_sec:
                        raise TimeoutError(
                            f"Tamat masa menunggu kunci teragih Redis ({timeout_sec:.0f}s) untuk {dist_key}."
                        )
                    time.sleep(QUEUE_POLL_INTERVAL_SEC * 2)

            # 3. Pengawal Had Selamat RAM (< 16 GB): pastikan baki RAM bebas >= req_free_gb
            while True:
                tel = get_system_resource_telemetry(self.primary_cache_dir)
                if tel["ram_available_gb"] >= req_free_gb or tel["ram_total_gb"] <= 0:
                    break

                # Cuba bebaskan memori daripada modul LLM/VLM melahu dahulu
                reclaim_idle_ai_memory()
                tel_after = get_system_resource_telemetry(self.primary_cache_dir)
                if tel_after["ram_available_gb"] >= req_free_gb:
                    break

                if (time.perf_counter() - t_wait_start) >= timeout_sec:
                    raise MemoryError(
                        f"Baki RAM tidak mencukupi ({tel_after['ram_available_gb']} GB bebas < "
                        f"{req_free_gb} GB had selamat) selepas menunggu {timeout_sec:.0f}s."
                    )
                time.sleep(QUEUE_POLL_INTERVAL_SEC)

            wait_sec = round(time.perf_counter() - t_wait_start, 2)
            tel_ready = get_system_resource_telemetry(self.primary_cache_dir)
            yield {
                "lane": norm_lane,
                "model_tag": model_tag,
                "queue_wait_sec": wait_sec,
                "ram_available_gb": tel_ready["ram_available_gb"],
                "ram_used_gb": tel_ready["ram_used_gb"],
                "ram_total_gb": tel_ready["ram_total_gb"],
            }
        finally:
            if redis_mgr is not None and redis_tok:
                try:
                    dist_key = f"sse:queue:{norm_lane.lower()}:active"
                    redis_mgr.release_lock(lock_name=dist_key, token=redis_tok)
                except Exception:
                    pass
            if acquired_local:
                try:
                    fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
                except Exception:
                    pass
            lock_fh.close()
            gc.collect()

    def create_space_client(self) -> Any:
        """Membina gradio_client.Client serasi semua versi (token vs hf_token)."""
        import inspect as _inspect
        gc_mod: Any = importlib.import_module("gradio_client")
        Client: Any = getattr(gc_mod, "Client")
        sig_params = _inspect.signature(Client.__init__).parameters
        tok = self.hf_token or None
        if "token" in sig_params:
            return Client(self.space_id, token=tok)
        if "hf_token" in sig_params:
            return Client(self.space_id, hf_token=tok)
        return Client(self.space_id)

    def check_space_health(self) -> Dict[str, Any]:
        """Menyemak status kesihatan & cache model pada HF Space (`mini-engine`)."""
        try:
            client = self.create_space_client()
            try:
                raw = client.predict(api_name="/health")
            except Exception:
                raw = client.predict(api_name="/get_health_status")
            if isinstance(raw, str):
                try:
                    raw = json.loads(raw)
                except Exception:
                    pass
            return {
                "ok": True,
                "space_id": self.space_id,
                "telemetry": raw,
                "error": None,
            }
        except Exception as exc:
            return {
                "ok": False,
                "space_id": self.space_id,
                "telemetry": None,
                "error": str(exc),
            }

    def get_inventory_status(self) -> Dict[str, Any]:
        """Memulangkan status penuh kesemua 10 fail vault, binari sd-cli & telemetri RAM."""
        models_status: List[Dict[str, Any]] = []
        total_cached_mb = 0.0
        for m_key, spec in VAULT_MODEL_SPECS.items():
            found = self.find_local_model(m_key)
            actual_mb = round(found.stat().st_size / (1024 * 1024), 2) if found else 0.0
            total_cached_mb += actual_mb
            models_status.append({
                "model_key": m_key,
                "filename": spec["filename"],
                "ram_lane": spec["ram_lane"],
                "approx_mb": spec["approx_mb"],
                "cached": found is not None,
                "local_path": str(found) if found else None,
                "actual_mb": actual_mb,
            })

        sd_bin = self.find_sd_cli_binary()
        return {
            "module": "A06_hf_vault_cache_manager",
            "vault_repo": self.vault_repo,
            "total_vault_items": len(VAULT_MODEL_SPECS),
            "cached_items_count": sum(1 for m in models_status if m["cached"]),
            "total_cached_gb": round(total_cached_mb / 1024.0, 2),
            "hf_space_id": self.space_id,
            "hf_token_configured": bool(self.hf_token),
            "primary_cache_dir": str(self.primary_cache_dir),
            "sd_cli_binary": str(sd_bin) if sd_bin else None,
            "lora_registry_keys": list(LORA_REGISTRY.keys()),
            "resource_telemetry": get_system_resource_telemetry(self.primary_cache_dir),
            "models": models_status,
        }


# [PENANDA FUNGSI: A06_05_SINGLETON_DAN_HELPER_IMPORT]
_DEFAULT_VAULT_MGR: Optional[HFVaultCacheManager] = None


def get_vault_manager() -> HFVaultCacheManager:
    """Memulangkan instance singleton HFVaultCacheManager untuk import pantas."""
    global _DEFAULT_VAULT_MGR
    if _DEFAULT_VAULT_MGR is None:
        _DEFAULT_VAULT_MGR = HFVaultCacheManager()
    return _DEFAULT_VAULT_MGR


def resolve_vault_model_path(model_key: str, auto_download: bool = True) -> str:
    """Memulangkan laluan fail model sah daripada cache atau muat turun dari vault."""
    res = get_vault_manager().ensure_model(model_key=model_key, auto_download=auto_download)
    if not res["ok"] or not res.get("path"):
        raise RuntimeError(f"Gagal mendapatkan fail '{model_key}': {res.get('error')}")
    return str(res["path"])


def create_gradio_space_client() -> Any:
    """Helper terus untuk membina gradio_client.Client bagi braderdin007/mini-engine."""
    return get_vault_manager().create_space_client()


def check_hf_space_health() -> Dict[str, Any]:
    """Helper terus untuk menyemak status cache model pada HF Space."""
    return get_vault_manager().check_space_health()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="A06: Pengurus Cache 10 Fail HF Vault, sd-cli & RAM Queue")
    parser.add_argument("--dry-run", action="store_true", help="Semak status cache tempatan & RAM tanpa muat turun.")
    parser.add_argument("--sync-all", action="store_true", help="Muat turun & sahkan kesemua 10 fail dari vault.")
    args = parser.parse_args()

    mgr = get_vault_manager()
    if args.sync_all:
        print(json.dumps(mgr.sync_models(auto_download=True), indent=2, ensure_ascii=False))
    else:
        print(json.dumps(mgr.get_inventory_status(), indent=2, ensure_ascii=False))
