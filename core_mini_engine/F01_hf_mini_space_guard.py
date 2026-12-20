#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE - PENGURUS SPACE MINI-ENGINE & 14 MODEL (F01)
# LOKASI: /home/braderdin/studio-stock-engine/core_mini_engine/F01_hf_mini_space_guard.py
# SPACE : braderdin007/mini-engine (16 vCPU + 98 GB RAM — ZeroGPU Disabled)
# VAULT : braderdin007/qwen3.5-4b-vlm-gguf (14 Aset Bersepadu)
#
# FUNGSI TERAS:
# 1. Mengurus sambungan Gradio Client ke `braderdin007/mini-engine` menggunakan
#    `SSE_HF_TOKEN` daripada `.env.local` atau persekitaran CI/CD.
# 2. Menyimpan daftar lengkap 14 aset gudang (`MINI_VAULT_14_ASSETS`), alias
#    LoRA & Upscaler, serta had konkurensi pelayan (15 LLM / 15 VLM / 10 FLUX /
#    10 Upscale) dan batas penampan selamat 10.0 GB RAM.
# 3. Menyediakan semakan kesihatan (`/health`), nyahmuat RAM melahu (`/unload`),
#    pengesahan kesediaan cache 14 model, pencetus Cloudflare Worker keepalive
#    (`SSE_HF_CF_TRIGGER`), serta utiliti penyahkodan imej `image_b64` & SHA-256.
# ==============================================================================

from __future__ import annotations

import argparse
import base64
import hashlib
import importlib
import inspect
import json
import os
import shutil
import threading
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ENV_LOCAL = PROJECT_ROOT / ".env.local"

# [PENANDA FUNGSI: F01_01_KONFIGURASI_SPACE_DAN_INVENTORI_14_ASET]
DEFAULT_MINI_SPACE_ID = "braderdin007/mini-engine"
DEFAULT_MINI_VAULT_REPO = "braderdin007/qwen3.5-4b-vlm-gguf"
DEFAULT_CF_KEEPALIVE_URL = "https://hf-mini-engine-keepalive.salwaweng.workers.dev"

SAFE_MIN_FREE_RAM_GB: float = 10.0
SERVER_CONCURRENCY_LIMITS: Dict[str, int] = {
    "LLM": 15,
    "VLM": 15,
    "FLUX": 2,
    "UPSCALE": 2,
    "ONNX": 2,
    "TOTAL": 36,
}

MINI_VAULT_14_ASSETS: Dict[str, Dict[str, Any]] = {
    "llm_qwen35": {
        "filename": "Qwen3.5-4B-UD-Q4_K_XL.gguf",
        "approx_mb": 2777.2,
        "endpoint": "/llm_chat",
        "role": "Model utama LLM 4B (Thinking & No-Thinking, 16K ctx)",
    },
    "vlm_mmproj": {
        "filename": "mmproj-F16.gguf",
        "approx_mb": 641.27,
        "endpoint": "/vlm_chat",
        "role": "Projektor penglihatan F16 untuk VLM OCR & audit imej",
    },
    "flux_q8": {
        "filename": "flux-2-klein-4b-Q8_0.gguf",
        "approx_mb": 4101.41,
        "endpoint": "/flux_generate",
        "role": "Model difusi komersial FLUX.2-klein-4B Q8_0 (Apache 2.0)",
    },
    "flux_text_encoder": {
        "filename": "Qwen3-4B-Q8_0.gguf",
        "approx_mb": 4082.11,
        "endpoint": "/flux_generate",
        "role": "Text Encoder 8-bit wajib untuk FLUX.2-klein-4B Q8_0",
    },
    "flux_vae": {
        "filename": "flux2-vae.safetensors",
        "approx_mb": 320.64,
        "endpoint": "/flux_generate",
        "role": "Variational Autoencoder (VAE) FLUX.2",
    },
    "sd_cli": {
        "filename": "sd-cli",
        "approx_mb": 58.02,
        "endpoint": "/flux_generate",
        "role": "Binari C++ stable-diffusion.cpp Linux x86_64",
    },
    "lora_pixelart": {
        "filename": "flux2-klein-4B_pixelart_lora.safetensors",
        "approx_mb": 352.52,
        "endpoint": "/flux_generate",
        "role": "LoRA gaya retro Pixel Art FLUX.2-klein-4B",
    },
    "lora_comic": {
        "filename": "flux2-klein-4b_comic-illustration-lora.safetensors",
        "approx_mb": 92.66,
        "endpoint": "/flux_generate",
        "role": "LoRA gaya ilustrasi komik & dakwat FLUX.2-klein-4B",
    },
    "lora_consist": {
        "filename": "flux2-klein-4b_consist_20260314.safetensors",
        "approx_mb": 367.53,
        "endpoint": "/flux_generate",
        "role": "Consistency LoRA untuk pengekalan identiti subjek",
    },
    "lora_pose": {
        "filename": "flux2-klein-4b_refcontrol-pose.safetensors",
        "approx_mb": 88.15,
        "endpoint": "/flux_generate",
        "role": "RefControl Pose LoRA untuk kawalan postur & rujukan",
    },
    "upscale_ultrasharp": {
        "filename": "4x-UltraSharp.pth",
        "approx_mb": 63.86,
        "endpoint": "/upscale_image",
        "role": "Upscaler 4x ketajaman maksimum (produk, seni bina, tekstur)",
    },
    "upscale_photo": {
        "filename": "RealESRGAN_x4plus.safetensors",
        "approx_mb": 63.76,
        "endpoint": "/upscale_image",
        "role": "Upscaler 4x fotografi semula jadi & landskap",
    },
    "upscale_anime_pth": {
        "filename": "RealESRGAN_x4plus_anime_6B.pth",
        "approx_mb": 17.11,
        "endpoint": "/upscale_image",
        "role": "Upscaler 4x ilustrasi, komik & pixel art (.pth)",
    },
    "upscale_anime_safetensors": {
        "filename": "RealESRGAN_x4plus_anime_6B_diffusion_pytorch_model.safetensors",
        "approx_mb": 17.06,
        "endpoint": "/upscale_image",
        "role": "Upscaler 4x ilustrasi, komik & pixel art (.safetensors)",
    },
    "onnx_rmbg2": {
        "filename": "RMBG-2.0-ONNX-model_int8.onnx",
        "approx_mb": 348.12,
        "endpoint": "/rmbg2_remove",
        "role": "Pembuang latar belakang pantas CPU ONNX (INT8)",
    },
    "onnx_birefnet": {
        "filename": "BiRefNet-ONNX-model.onnx",
        "approx_mb": 927.61,
        "endpoint": "/birefnet_cutout",
        "role": "Pemotong subjek berketepatan tinggi CPU ONNX (FP32)",
    },
    "onnx_dwpose_yolox": {
        "filename": "DWPose-yolox_l.onnx",
        "approx_mb": 206.71,
        "endpoint": "/dwpose_extract",
        "role": "Pengesan kotak subjek YOLOX-L untuk DWPose",
    },
    "onnx_dwpose_rtmpose": {
        "filename": "DWPose-dw-ll_ucoco_384.onnx",
        "approx_mb": 128.17,
        "endpoint": "/dwpose_extract",
        "role": "Pengekstrak titik sendi/rangka DWPose",
    },
    "onnx_depth_v2_graph": {
        "filename": "depth-anything-v2-base-ONNX-model.onnx",
        "approx_mb": 0.13,
        "endpoint": "/depth_extract",
        "role": "Graf ONNX Depth Anything V2 Base",
    },
    "onnx_depth_v2_data": {
        "filename": "depth-anything-v2-base-ONNX-model.onnx_data",
        "approx_mb": 370.61,
        "endpoint": "/depth_extract",
        "role": "Berat ONNX FP32 Depth Anything V2 Base",
    },
    "lora_outpaint": {
        "filename": "flux2-klein-4B_outpaint-lora.safetensors",
        "approx_mb": 72.52,
        "endpoint": "/flux_generate",
        "role": "Outpaint LoRA (luaskan sempadan hijau #00FF00)",
    },
    "lora_object_remove": {
        "filename": "flux2-klein-4B_object-remove-lora.safetensors",
        "approx_mb": 55.73,
        "endpoint": "/flux_generate",
        "role": "Object Remove LoRA (padam objek bertanda)",
    },
    "lora_red_zoom": {
        "filename": "flux2-klein-4B_red-zoom-lora.safetensors",
        "approx_mb": 72.52,
        "endpoint": "/flux_generate",
        "role": "Red Zoom LoRA (perincian kawasan bertanda merah)",
    },
    "lora_koni_animestyle": {
        "filename": "flux2-klein-4B_koni_animestyle-lora.safetensors",
        "approx_mb": 176.27,
        "endpoint": "/flux_generate",
        "role": "Anime Style LoRA (ilustrasi anime moden)",
    },
    "lora_spritesheet": {
        "filename": "flux2-klein-4B_spritesheet-lora.safetensors",
        "approx_mb": 72.52,
        "endpoint": "/flux_generate",
        "role": "Spritesheet LoRA (2x2 multi-view asset sheet)",
    },
    "lora_scribbly_doodle": {
        "filename": "flux2-klein-4B_scribbly-doodle-lora.safetensors",
        "approx_mb": 22.05,
        "endpoint": "/flux_generate",
        "role": "Scribbly Doodle LoRA (gaya lakaran ringkas)",
    },
}

MINI_VAULT_26_ASSETS = MINI_VAULT_14_ASSETS

DEFAULT_CODER_VAULT_REPO = "braderdin007/qwen2.5-coder-engine-gguf"
DEFAULT_CODER_DATASET_REPO = "braderdin007/qwen2.5-coder-engine-dataset"

CODER_VAULT_6_ASSETS: Dict[str, Dict[str, Any]] = {
    "coder_7b_q4": {
        "filename": "qwen2.5-coder-7b-instruct-q4_k_m.gguf",
        "approx_mb": 4466.13,
        "endpoint": "/coder_chat",
        "role": "Qwen2.5-Coder 7B Q4_K_M (laju untuk coding & debug harian)",
    },
    "coder_7b_q8": {
        "filename": "qwen2.5-coder-7b-instruct-q8_0.gguf",
        "approx_mb": 7723.36,
        "endpoint": "/coder_chat",
        "role": "Qwen2.5-Coder 7B Q8_0 (ketepatan maksimum untuk refactor akhir)",
    },
    "coder_3b_q8": {
        "filename": "qwen2.5-coder-3b-instruct-q8_0.gguf",
        "approx_mb": 3448.57,
        "endpoint": "/coder_chat",
        "role": "Qwen2.5-Coder 3B Q8_0 (pembantu pantas & ringkasan log)",
    },
    "coder_15b_q8": {
        "filename": "qwen2.5-coder-1.5b-instruct-q8_0.gguf",
        "approx_mb": 1806.77,
        "endpoint": "/coder_chat",
        "role": "Qwen2.5-Coder 1.5B Q8_0 (mikro routing & klasifikasi pantas)",
    },
    "embed_nomic_q8": {
        "filename": "nomic-embed-text-v1.5.Q8_0.gguf",
        "approx_mb": 139.38,
        "endpoint": "/embed_text",
        "role": "Embedding Nomic v1.5 Q8_0 (768 dim, 8K ctx, ringan di CPU)",
    },
    "embed_qwen3_q8": {
        "filename": "Qwen3-Embedding-0.6B-Q8_0.gguf",
        "approx_mb": 609.54,
        "endpoint": "/embed_text",
        "role": "Embedding Qwen3 0.6B Q8_0 (1024 dim, 32K ctx, multilingual + kod)",
    },
}


# [PENANDA FUNGSI: F01_02_PENGESANAN_KONFIGURASI_ENV_LOCAL]
def _read_env_local(env_path: Path = DEFAULT_ENV_LOCAL) -> Dict[str, str]:
    if not env_path.exists():
        return {}
    out: Dict[str, str] = {}
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        key = k.strip()
        val = v.strip().strip('"').strip("'")
        if key:
            out[key] = val
    return out


def _get_cfg(key: str, fallback_map: Dict[str, str], default: str = "") -> str:
    env_val = os.getenv(key, "").strip()
    if env_val:
        return env_val
    return fallback_map.get(key, default).strip()


# [PENANDA FUNGSI: F01_03_KELAS_PENGURUS_MINI_ENGINE_SPACE]
class MiniEngineSpaceGuard:
    """Pengurus klien, telemetri 14 model & penjaga keselamatan RAM braderdin007/mini-engine."""

    def __init__(self, env_local_path: Path = DEFAULT_ENV_LOCAL) -> None:
        self.env_local_path = env_local_path
        self._env_map = _read_env_local(env_local_path)

        self.space_id: str = _get_cfg("SSE_HF_SPACE_ID", self._env_map, DEFAULT_MINI_SPACE_ID)
        self.vault_repo: str = _get_cfg("SSE_HF_VAULT_REPO", self._env_map, DEFAULT_MINI_VAULT_REPO)
        self.cf_keepalive_url: str = _get_cfg("SSE_HF_CF_TRIGGER", self._env_map, DEFAULT_CF_KEEPALIVE_URL)

        self.hf_token: str = ""
        self.token_source: str = "NONE"
        for env_key in ("SSE_HF_TOKEN", "HF_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
            v_os = os.getenv(env_key, "").strip()
            if v_os:
                self.hf_token = v_os
                self.token_source = f"ENV:{env_key}"
                break
            v_file = self._env_map.get(env_key, "").strip()
            if v_file:
                self.hf_token = v_file
                self.token_source = f"ENV_LOCAL:{env_key}"
                break

        self._client_lock = threading.Lock()
        self._shared_client: Any = None
        self._last_health_cache: Optional[Dict[str, Any]] = None
        self._last_health_ts: float = 0.0

    def create_client(self) -> Any:
        """Membina instance gradio_client.Client baharu yang selamat untuk panggilan serentak."""
        gc_mod: Any = importlib.import_module("gradio_client")
        ClientCls: Any = getattr(gc_mod, "Client")
        sig_params = inspect.signature(ClientCls.__init__).parameters
        tok = self.hf_token or None
        if "token" in sig_params:
            return ClientCls(self.space_id, token=tok)
        if "hf_token" in sig_params:
            return ClientCls(self.space_id, hf_token=tok)
        return ClientCls(self.space_id)

    def get_client(self, force_reconnect: bool = False) -> Any:
        """Mengguna semula Gradio Client sedia ada untuk elak overhead sambungan berulang."""
        with self._client_lock:
            if force_reconnect or self._shared_client is None:
                self._shared_client = self.create_client()
            return self._shared_client

    def reset_client(self) -> None:
        """Membersihkan cache Gradio Client supaya panggilan seterusnya menyambung semula."""
        with self._client_lock:
            self._shared_client = None

    def predict_json_endpoint(
        self,
        *,
        api_name: str,
        payload: Optional[Dict[str, Any]] = None,
        max_retries: int = 2,
        retry_backoff_sec: float = 3.0,
    ) -> Dict[str, Any]:
        """
        Menghantar panggilan JSON 1-argumen ke endpoint Gradio pada `mini-engine`
        dengan cubaan semula automatik sekiranya sambungan sementara terganggu.
        """
        last_err = ""
        payload_str = json.dumps(payload, ensure_ascii=False) if payload is not None else None

        for attempt in range(1, max(1, max_retries) + 1):
            try:
                client = self.get_client(force_reconnect=(attempt > 1))
                if payload_str is not None:
                    raw = client.predict(payload_str, api_name=api_name)
                else:
                    raw = client.predict(api_name=api_name)

                if isinstance(raw, str):
                    try:
                        parsed = json.loads(raw)
                        if isinstance(parsed, dict):
                            return parsed
                    except Exception:
                        return {"ok": True, "raw_text": raw}
                if isinstance(raw, dict):
                    return raw
                return {"ok": True, "raw_result": raw}
            except Exception as exc:
                last_err = str(exc)
                self.reset_client()
                if attempt < max_retries:
                    time.sleep(retry_backoff_sec * attempt)

        return {
            "ok": False,
            "space_id": self.space_id,
            "api_name": api_name,
            "error": last_err,
        }

    def trigger_cloudflare_keepalive(self, force_health: bool = False, timeout_sec: float = 20.0) -> Dict[str, Any]:
        """Mencetuskan Cloudflare Worker keepalive untuk membangunkan Space jika melahu lama."""
        if not self.cf_keepalive_url:
            return {"ok": False, "error": "SSE_HF_CF_TRIGGER tidak dikonfigurasi."}
        url = self.cf_keepalive_url.rstrip("/")
        if force_health:
            url = f"{url}?health=1"
        t0 = time.perf_counter()
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "StudioStockEngine-F01/1.0"},
                method="GET",
            )
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                body = resp.read().decode("utf-8", errors="replace")
                elapsed = round(time.perf_counter() - t0, 2)
                try:
                    data = json.loads(body)
                except Exception:
                    data = {"raw": body[:400]}
                return {
                    "ok": 200 <= resp.status < 300,
                    "http_status": resp.status,
                    "elapsed_sec": elapsed,
                    "worker_response": data,
                }
        except Exception as exc:
            return {
                "ok": False,
                "elapsed_sec": round(time.perf_counter() - t0, 2),
                "error": str(exc),
            }

    def check_health(self, use_cache_sec: float = 0.0) -> Dict[str, Any]:
        """Menyemak status kesihatan Space, cache 14 model, vCPU & baki RAM selamat."""
        now = time.time()
        if use_cache_sec > 0 and self._last_health_cache is not None and (now - self._last_health_ts) <= use_cache_sec:
            return self._last_health_cache

        t0 = time.perf_counter()
        res = self.predict_json_endpoint(api_name="/health", payload=None, max_retries=2)
        elapsed = round(time.perf_counter() - t0, 2)

        if not res.get("ok"):
            return {
                "ok": False,
                "space_id": self.space_id,
                "elapsed_sec": elapsed,
                "error": res.get("error") or "Gagal menyemak /health Space.",
                "telemetry": res,
            }

        files_cached = res.get("files_cached") or []
        cached_names = {str(item.get("file")) for item in files_cached if isinstance(item, dict)}
        expected_names = {str(spec["filename"]) for spec in MINI_VAULT_14_ASSETS.values()}
        missing_files = sorted(expected_names - cached_names)

        pool = res.get("concurrency_and_ram") or {}
        ram_free_gb = float(pool.get("ram_free_gb") or 0.0)
        safe_min_gb = float(pool.get("safe_min_free_ram_gb") or SAFE_MIN_FREE_RAM_GB)

        coder_block = res.get("coder_engine") or {}
        coder_files_cached = coder_block.get("files_cached") or []
        coder_cached_names = {str(item.get("file")) for item in coder_files_cached if isinstance(item, dict)}
        coder_expected_names = {str(spec["filename"]) for spec in CODER_VAULT_6_ASSETS.values()}
        coder_missing_files = sorted(coder_expected_names - coder_cached_names)
        total_32_cached = len(cached_names) + len(coder_cached_names)

        out = {
            "ok": True,
            "space_id": self.space_id,
            "elapsed_sec": elapsed,
            "total_models_cached": len(cached_names),
            "coder_models_cached": len(coder_cached_names),
            "total_32_models_cached": total_32_cached,
            "all_14_models_ready": len(missing_files) == 0,
            "all_26_models_ready": len(missing_files) == 0,
            "all_6_coder_models_ready": len(coder_missing_files) == 0,
            "all_32_models_ready": (len(missing_files) == 0 and len(coder_missing_files) == 0),
            "missing_files": missing_files,
            "coder_missing_files": coder_missing_files,
            "ram_used_gb": pool.get("ram_used_gb"),
            "ram_limit_gb": pool.get("ram_limit_gb"),
            "ram_free_gb": ram_free_gb,
            "safe_min_free_ram_gb": safe_min_gb,
            "ram_buffer_healthy": ram_free_gb >= safe_min_gb,
            "active_calls_now": pool.get("active_calls_now", 0),
            "workers_in_ram_total": pool.get("workers_in_ram_total", 0),
            "telemetry": res,
            "error": None,
        }
        self._last_health_cache = out
        self._last_health_ts = time.time()
        return out

    def unload_idle_ram(self) -> Dict[str, Any]:
        """Menghantar arahan nyahmuat pekerja LLM/VLM melahu dari RAM Space (/unload)."""
        t0 = time.perf_counter()
        res = self.predict_json_endpoint(api_name="/unload", payload=None, max_retries=2)
        elapsed = round(time.perf_counter() - t0, 2)
        pool = res.get("concurrency_and_ram") or {}
        self._last_health_cache = None
        return {
            "ok": bool(res.get("ok")),
            "space_id": self.space_id,
            "elapsed_sec": elapsed,
            "ram_used_gb": pool.get("ram_used_gb"),
            "ram_free_gb": pool.get("ram_free_gb"),
            "workers_in_ram_total": pool.get("workers_in_ram_total", 0),
            "telemetry": res,
            "error": res.get("error"),
        }

    @staticmethod
    def save_b64_image_to_file(b64_data: str, output_path: str | Path) -> Tuple[str, int]:
        """Menyahkod rentetan base64 imej ke fail dan mengira SHA-256 + saiz bait."""
        clean_b64 = (b64_data or "").strip()
        if not clean_b64:
            raise ValueError("Data base64 imej kosong.")
        if clean_b64.startswith("data:image/") and "," in clean_b64[:80]:
            clean_b64 = clean_b64.split(",", 1)[1]

        raw_bytes = base64.b64decode(clean_b64)
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes(raw_bytes)

        sha256_hex = hashlib.sha256(raw_bytes).hexdigest()
        return sha256_hex, len(raw_bytes)

    @staticmethod
    def encode_image_file_to_b64(image_path: str | Path) -> str:
        """Membaca fail imej tempatan kepada rentetan base64 tulen."""
        p = Path(image_path)
        if not p.exists() or not p.is_file():
            raise FileNotFoundError(f"Fail imej tidak ditemui: {p}")
        return base64.b64encode(p.read_bytes()).decode("ascii")

    def get_summary(self) -> Dict[str, Any]:
        """Memulangkan ringkasan konfigurasi modul F01 tanpa panggilan rangkaian."""
        return {
            "module": "F01_hf_mini_space_guard",
            "space_id": self.space_id,
            "vault_repo": self.vault_repo,
            "total_registered_assets": len(MINI_VAULT_14_ASSETS),
            "coder_vault_repo": DEFAULT_CODER_VAULT_REPO,
            "coder_dataset_repo": DEFAULT_CODER_DATASET_REPO,
            "total_coder_assets": len(CODER_VAULT_6_ASSETS),
            "total_all_32_assets": len(MINI_VAULT_14_ASSETS) + len(CODER_VAULT_6_ASSETS),
            "hf_token_configured": bool(self.hf_token),
            "hf_token_source": self.token_source,
            "cf_keepalive_url": self.cf_keepalive_url,
            "safe_min_free_ram_gb": SAFE_MIN_FREE_RAM_GB,
            "server_concurrency_limits": SERVER_CONCURRENCY_LIMITS,
            "registered_files": [v["filename"] for v in MINI_VAULT_14_ASSETS.values()],
        }


# [PENANDA FUNGSI: F01_04_SINGLETON_DAN_HELPER_IMPORT]
_DEFAULT_SPACE_GUARD: Optional[MiniEngineSpaceGuard] = None


def get_mini_space_guard() -> MiniEngineSpaceGuard:
    """Memulangkan instance singleton MiniEngineSpaceGuard untuk import pantas."""
    global _DEFAULT_SPACE_GUARD
    if _DEFAULT_SPACE_GUARD is None:
        _DEFAULT_SPACE_GUARD = MiniEngineSpaceGuard()
    return _DEFAULT_SPACE_GUARD


def check_mini_space_health(use_cache_sec: float = 0.0) -> Dict[str, Any]:
    return get_mini_space_guard().check_health(use_cache_sec=use_cache_sec)


def unload_mini_space_ram() -> Dict[str, Any]:
    return get_mini_space_guard().unload_idle_ram()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="F01: Pengurus Space braderdin007/mini-engine & 14 Model")
    parser.add_argument("--dry-run", action="store_true", help="Papar ringkasan konfigurasi tanpa panggilan rangkaian.")
    parser.add_argument("--health", action="store_true", help="Semak status /health & 14 model pada Space.")
    parser.add_argument("--unload", action="store_true", help="Nyahmuat pekerja melahu dari RAM Space.")
    args = parser.parse_args()

    guard = get_mini_space_guard()
    if args.health:
        print(json.dumps(guard.check_health(), indent=2, ensure_ascii=False))
    elif args.unload:
        print(json.dumps(guard.unload_idle_ram(), indent=2, ensure_ascii=False))
    else:
        print(json.dumps(guard.get_summary(), indent=2, ensure_ascii=False))
