#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE - MODUL TERAS PENGURUS VAULT & CACHE HF (A06)
# LOKASI: /home/braderdin/studio-stock-engine/core/A06_hf_vault_cache_manager.py
#
# RUJUKAN INVENTORI 5 MODEL & POLISI TANPA KUOTA (ZERO-QUOTA):
# - Vault Repositori   : braderdin007/chibi-models-vault (Private)
# - HF Space Worker    : braderdin007/mini-engine (CPU Basic 16 GB RAM + FIFO)
# - Polisi Perkakasan  : Sifar @spaces.GPU (ZeroGPU 5 minit/hari). Semua pemaparan
#                        imej berjalan di CPU melalui binari C++ `sd_cli`.
# - 5 Model Teras Vault:
#   1. llm_qwen3       -> Qwen3-4B-Q4_K_M.gguf (~2,301.6 MB)
#   2. diffusion_flux  -> flux-2-klein-4b-Q4_K_M.gguf (~2,483.7 MB)
#   3. vae_flux2       -> flux2-vae.safetensors (~320.6 MB)
#   4. lora_consist    -> xocialize__f2k_4B_consist_20260314.safetensors (~367.5 MB)
#   5. upscale_esrgan  -> ximso__RealESRGAN_x4plus_anime_6B.pth (~17.9 MB)
# - Kontrak API Space (`braderdin007/mini-engine`):
#   * Endpoint Utama   : `/health`, `/get_health_status`, `/generate_flux`
#                        (1 argumen `payload_json`), `/upscale_anime` (1 argumen
#                        `payload_json`), `/unload`
#   * Format Respons   : JSON dict `{"ok": True, "image_b64": "..."}`
#   * Kunci Wajib I2I  : `reference_image_b64` dalam `payload_json`
#   * gradio_client    : Guna helper `create_gradio_space_client()` (auto-kesan
#                        parameter `token=` vs `hf_token=`)
#
# FUNGSI MODUL:
# 1. Membaca `SSE_HF_TOKEN` daripada ENV (GitHub Actions / HF Space) atau
#    fallback automatik ke `.env.local` (WSL lokal).
# 2. Mengesan laluan cache pintar merentasi WSL lokal, `/tmp/chibi_models_cache`,
#    dan `~/.cache/huggingface` tanpa muat turun berulang.
# 3. Mengesan atau memasang binari C++ `sd_cli` (Ubuntu 24.04 x86_64) secara
#    automatik supaya modul A07, A08, dan A09 boleh terus mengimport laluan model
#    dan binari yang sah.
# ==============================================================================

import argparse
import importlib
import json
import os
import shutil
import stat
import subprocess
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from dotenv import dotenv_values

PROJECT_ROOT = Path("/home/braderdin/studio-stock-engine")
DEFAULT_ENV_LOCAL = PROJECT_ROOT / ".env.local"

# [PENANDA FUNGSI: A06_01_INVENTORI_5_MODEL_VAULT]
DEFAULT_HF_VAULT_REPO = "braderdin007/chibi-models-vault"
DEFAULT_HF_SPACE_ID = "braderdin007/mini-engine"

SD_CPP_RELEASE_ZIP_URL = (
    "https://github.com/leejet/stable-diffusion.cpp/releases/download/"
    "master-571e42f/sd-master-571e42f-bin-Linux-Ubuntu-24.04-x86_64.zip"
)

VAULT_MODEL_SPECS: Dict[str, Dict[str, Any]] = {
    "llm_qwen3": {
        "filename": "Qwen3-4B-Q4_K_M.gguf",
        "min_bytes": 1_800 * 1024 * 1024,
        "approx_mb": 2301.6,
        "role": "LLM 4B GGUF untuk idea & penjanaan prompt JSON",
    },
    "diffusion_flux": {
        "filename": "flux-2-klein-4b-Q4_K_M.gguf",
        "min_bytes": 2_000 * 1024 * 1024,
        "approx_mb": 2483.7,
        "role": "Model difusi utama Flux.2 Klein 4B (T2I & I2I)",
    },
    "vae_flux2": {
        "filename": "flux2-vae.safetensors",
        "min_bytes": 250 * 1024 * 1024,
        "approx_mb": 320.6,
        "role": "Variational Autoencoder (VAE) untuk Flux.2 Klein 4B",
    },
    "lora_consist": {
        "filename": "xocialize__f2k_4B_consist_20260314.safetensors",
        "min_bytes": 250 * 1024 * 1024,
        "approx_mb": 367.5,
        "role": "Consistency LoRA untuk pengekalan identiti/gaya I2I",
    },
    "upscale_esrgan": {
        "filename": "ximso__RealESRGAN_x4plus_anime_6B.pth",
        "min_bytes": 10 * 1024 * 1024,
        "approx_mb": 17.9,
        "role": "RealESRGAN x4plus 6B upscaler 4x kendiri",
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


# [PENANDA FUNGSI: A06_02_KELAS_PENGURUS_VAULT_DAN_CACHE]
class HFVaultCacheManager:
    """Pengurus pintar cache 5 model Hugging Face & binari C++ sd_cli."""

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

    def _resolve_primary_cache_dir(self) -> Path:
        """Menentukan direktori simpanan cache utama mengikut persekitaran aktif."""
        custom_dir = _get_config_value("SSE_VAULT_CACHE_DIR", self._env_cache)
        if custom_dir:
            p = Path(custom_dir)
            p.mkdir(parents=True, exist_ok=True)
            return p

        # Jika berjalan di dalam HF Space
        if os.getenv("SPACE_ID", "").strip():
            p_space = Path("/tmp/chibi_models_cache")
            p_space.mkdir(parents=True, exist_ok=True)
            return p_space

        # Jika berjalan di GitHub Actions
        if os.getenv("GITHUB_ACTIONS", "").lower() == "true":
            p_gh = Path.home() / ".cache" / "huggingface" / "chibi_models_vault"
            p_gh.mkdir(parents=True, exist_ok=True)
            return p_gh

        # Persekitaran WSL / Lokal
        wsl_vault = Path("/home/braderdin/X-HF-vault-models")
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
            Path("/home/braderdin/X-HF-vault-models"),
            Path("/home/braderdin/X-HF-model-gguf"),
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
        """Mencari fail model yang sah dalam mana-mana direktori cache tempatan."""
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

            # Semak struktur cache standard huggingface_hub (snapshots/*/<filename>)
            for found in folder.rglob(filename):
                if found.is_file() and found.stat().st_size >= min_bytes:
                    return found

        return None

    def ensure_model(self, model_key: str, auto_download: bool = True) -> Dict[str, Any]:
        """
        Memastikan 1 model tersedia secara tempatan; memuat turun dari
        `braderdin007/chibi-models-vault` jika tiada dalam cache.
        """
        if model_key not in VAULT_MODEL_SPECS:
            raise KeyError(f"Kunci model tidak dikenali: '{model_key}'.")

        spec = VAULT_MODEL_SPECS[model_key]
        filename = str(spec["filename"])
        existing = self.find_local_model(model_key)
        if existing is not None:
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
                "error": "SSE_HF_TOKEN / HF_TOKEN diperlukan untuk menarik model daripada vault peribadi.",
            }

        try:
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

    def sync_models(
        self,
        model_keys: Optional[List[str]] = None,
        auto_download: bool = True,
    ) -> Dict[str, Any]:
        """Menyegerakkan senarai model tertentu (atau kesemua 5 model vault)."""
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
            "models": results,
        }

    def find_sd_cli_binary(self) -> Optional[Path]:
        """Mengesan binari C++ `sd_cli` (atau `sd`) dalam persekitaran semasa."""
        env_bin = _get_config_value("SSE_SD_CLI_BIN", self._env_cache)
        if env_bin:
            p = Path(env_bin)
            if p.exists() and p.is_file():
                return p

        for cmd_name in ("sd_cli", "sd"):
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
            for cand_name in ("sd_cli", "sd"):
                cand = root / cand_name
                if cand.exists() and cand.is_file():
                    return cand
                for sub in root.rglob(cand_name):
                    if sub.is_file():
                        return sub
        return None

    def ensure_sd_cli_binary(self, auto_install: bool = False) -> Dict[str, Any]:
        """Mengesahkan binari `sd_cli` atau memuat turun pakej Ubuntu 24.04 x86_64 jika diminta."""
        existing = self.find_sd_cli_binary()
        if existing is not None:
            return {
                "ok": True,
                "binary_path": str(existing),
                "source": "FOUND_LOCAL",
                "error": None,
            }

        if not auto_install:
            return {
                "ok": False,
                "binary_path": None,
                "source": "NOT_INSTALLED",
                "error": "Binari `sd_cli` tidak ditemui secara tempatan (boleh guna HF Space API atau auto_install=True).",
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
                    "error": "Arkib diekstrak tetapi fail boleh laku `sd_cli` tidak ditemui.",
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

    def get_inventory_status(self) -> Dict[str, Any]:
        """Memulangkan status penuh kesemua 5 model vault & binari `sd_cli` tanpa muat turun."""
        models_status: List[Dict[str, Any]] = []
        for m_key, spec in VAULT_MODEL_SPECS.items():
            found = self.find_local_model(m_key)
            models_status.append({
                "model_key": m_key,
                "filename": spec["filename"],
                "approx_mb": spec["approx_mb"],
                "cached": found is not None,
                "local_path": str(found) if found else None,
                "actual_mb": round(found.stat().st_size / (1024 * 1024), 2) if found else 0.0,
            })

        sd_bin = self.find_sd_cli_binary()
        return {
            "module": "A06_hf_vault_cache_manager",
            "vault_repo": self.vault_repo,
            "hf_space_id": self.space_id,
            "hf_token_configured": bool(self.hf_token),
            "primary_cache_dir": str(self.primary_cache_dir),
            "sd_cli_binary": str(sd_bin) if sd_bin else None,
            "models": models_status,
        }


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
        """Menyemak status kesihatan & cache 5 model pada HF Space (`mini-engine`)."""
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


# [PENANDA FUNGSI: A06_03_SINGLETON_DAN_HELPER_IMPORT]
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
        raise RuntimeError(f"Gagal mendapatkan model '{model_key}': {res.get('error')}")
    return str(res["path"])


def create_gradio_space_client() -> Any:
    """Helper terus untuk membina gradio_client.Client bagi braderdin007/mini-engine."""
    return get_vault_manager().create_space_client()


def check_hf_space_health() -> Dict[str, Any]:
    """Helper terus untuk menyemak status cache 5 model pada HF Space."""
    return get_vault_manager().check_space_health()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="A06: Pengurus Cache 5 Model HF Vault & Binari sd_cli")
    parser.add_argument("--dry-run", action="store_true", help="Semak status cache tempatan tanpa muat turun.")
    parser.add_argument("--sync-all", action="store_true", help="Muat turun & sahkan kesemua 5 model dari vault.")
    args = parser.parse_args()

    mgr = get_vault_manager()
    if args.sync_all:
        print(json.dumps(mgr.sync_models(auto_download=True), indent=2, ensure_ascii=False))
    else:
        print(json.dumps(mgr.get_inventory_status(), indent=2, ensure_ascii=False))
