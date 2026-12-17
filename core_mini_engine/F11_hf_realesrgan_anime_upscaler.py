#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE - ENJIN UPSCALE 4X ILUSTRASI & ANIME 6B (F11)
# LOKASI: /home/braderdin/studio-stock-engine/core_mini_engine/F11_hf_realesrgan_anime_upscaler.py
# MODEL : RealESRGAN_x4plus_anime_6B_diffusion_pytorch_model.safetensors (17.9 MB)
#         & RealESRGAN_x4plus_anime_6B.pth (17.9 MB) pada braderdin007/mini-engine
# API   : /upscale_image (Maksimum 10 panggilan serentak, penampan selamat
#         10 GB RAM, & 0 GB RAM semasa melahu)
#
# FUNGSI TERAS:
# 1. Pembesaran resolusi 4x khusus gaya ilustrasi, komik (`F06`), pixel art
#    (`F05`), lukisan garisan dakwat, dan cel-shading tanpa mengaburkan tepi.
# 2. Menyokong kedua-dua format model dalam gudang (`safetensors` sebagai lalai
#    utama dan `.pth` sebagai alternatif/fallback pantas).
# 3. Stateless sepenuhnya — tidak menulis ke `.db`, memulangkan metadata lengkap.
# ==============================================================================

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core_mini_engine.F01_hf_mini_space_guard import get_mini_space_guard
from core_mini_engine.F09_hf_realesrgan_photo_upscaler import (
    COMMERCIAL_MIN_MEGAPIXELS,
    DEFAULT_REPEATS,
    DEFAULT_TILE_SIZE,
    UPSCALE_API_ENDPOINT,
    inspect_image_dimensions,
)

# [PENANDA FUNGSI: F11_01_TETAPAN_LALAI_REALESRGAN_ANIME_6B]
ANIME_SAFETENSORS_FILENAME = "RealESRGAN_x4plus_anime_6B_diffusion_pytorch_model.safetensors"
ANIME_PTH_FILENAME = "RealESRGAN_x4plus_anime_6B.pth"

ANIME_VARIANTS: Dict[str, str] = {
    "safetensors": ANIME_SAFETENSORS_FILENAME,
    "anime_safetensors": ANIME_SAFETENSORS_FILENAME,
    "pth": ANIME_PTH_FILENAME,
    "anime_pth": ANIME_PTH_FILENAME,
    "anime": ANIME_SAFETENSORS_FILENAME,
}


# [PENANDA FUNGSI: F11_02_KELAS_ENJIN_REALESRGAN_ANIME_MINI]
class MiniRealESRGANAnimeUpscaler:
    """Enjin pembesaran 4x ilustrasi & komik berasaskan RealESRGAN_x4plus_anime_6B."""

    def __init__(self) -> None:
        self.guard = get_mini_space_guard()
        self.space_id = self.guard.space_id

    @staticmethod
    def resolve_model_filename(variant: str = "safetensors") -> str:
        key = str(variant or "safetensors").strip().lower()
        return ANIME_VARIANTS.get(key, ANIME_SAFETENSORS_FILENAME)

    def upscale_anime_4x(
        self,
        *,
        input_image_path: str | Path,
        output_path: str | Path,
        model_variant: str = "safetensors",
        tile_size: int = DEFAULT_TILE_SIZE,
        repeats: int = DEFAULT_REPEATS,
        output_format: str = "PNG",
        preserve_aspect_ratio: bool = True,
        task_tag: str = "UPSCALE_ANIME_4X",
    ) -> Dict[str, Any]:
        """Membesarkan imej ilustrasi/komik/pixel-art 4x melalui `/upscale_image`."""
        src_p = Path(input_image_path)
        if not src_p.exists() or not src_p.is_file():
            raise FileNotFoundError(f"Imej input tidak ditemui: {src_p}")

        in_meta = inspect_image_dimensions(src_p)
        out_p = Path(output_path)
        fmt_norm = "JPEG" if str(output_format).upper() in ("JPG", "JPEG") else "PNG"
        rep_val = max(1, min(2, int(repeats)))
        scale_factor = 4 ** rep_val
        chosen_model = self.resolve_model_filename(model_variant)

        payload: Dict[str, Any] = {
            "image_b64": self.guard.encode_image_file_to_b64(src_p),
            "upscaler_model": chosen_model,
            "tile_size": max(128, min(1024, int(tile_size))),
            "repeats": rep_val,
            "output_format": fmt_norm,
        }

        t0 = time.perf_counter()
        raw_res = self.guard.predict_json_endpoint(
            api_name=UPSCALE_API_ENDPOINT,
            payload=payload,
            max_retries=2,
        )
        elapsed_sec = round(time.perf_counter() - t0, 2)

        if not raw_res.get("ok"):
            return {
                "ok": False,
                "task_tag": task_tag,
                "space_id": self.space_id,
                "upscaler_model": chosen_model,
                "input_path": str(src_p),
                "output_path": str(out_p),
                "elapsed_sec": elapsed_sec,
                "space_metrics": {},
                "error": raw_res.get("error") or "Ralat panggilan /upscale_image.",
            }

        b64_img = str(raw_res.get("image_b64") or "").strip()
        if not b64_img:
            return {
                "ok": False,
                "task_tag": task_tag,
                "space_id": self.space_id,
                "upscaler_model": chosen_model,
                "elapsed_sec": elapsed_sec,
                "error": "Respons /upscale_image tidak mengandungi `image_b64`.",
            }

        sha256_hex, file_size = self.guard.save_b64_image_to_file(b64_img, out_p)

        if preserve_aspect_ratio:
            expected_w = in_meta["width"] * scale_factor
            expected_h = in_meta["height"] * scale_factor
            with Image.open(out_p) as im_chk:
                rw, rh = im_chk.size
                in_ratio = in_meta["width"] / max(1, in_meta["height"])
                out_ratio = rw / max(1, rh)
                if abs(in_ratio - out_ratio) > 0.03:
                    fixed = im_chk.convert("RGB").resize((expected_w, expected_h), Image.Resampling.LANCZOS)
                    if fmt_norm == "JPEG":
                        fixed.save(out_p, format="JPEG", quality=96, subsampling=0)
                    else:
                        fixed.save(out_p, format="PNG")
                    _h = hashlib.sha256()
                    with open(out_p, "rb") as _fh:
                        for _chunk in iter(lambda: _fh.read(65536), b""):
                            _h.update(_chunk)
                    sha256_hex, file_size = _h.hexdigest(), out_p.stat().st_size

        out_meta = inspect_image_dimensions(out_p)
        s_metrics = raw_res.get("metrics") if isinstance(raw_res.get("metrics"), dict) else {}

        return {
            "ok": True,
            "task_tag": task_tag,
            "space_id": self.space_id,
            "upscaler_alias": "anime",
            "upscaler_model": chosen_model,
            "scale_factor": scale_factor,
            "input_path": str(src_p),
            "output_path": str(out_p),
            "input_dimensions": in_meta["dimensions"],
            "input_megapixels": in_meta["megapixels"],
            "output_width": out_meta["width"],
            "output_height": out_meta["height"],
            "output_dimensions": out_meta["dimensions"],
            "output_megapixels": out_meta["megapixels"],
            "meets_4mp_stock_standard": out_meta["meets_4mp_stock_standard"],
            "output_format": fmt_norm,
            "file_size_bytes": file_size,
            "sha256_hash": sha256_hex,
            "elapsed_sec": elapsed_sec,
            "space_metrics": s_metrics,
            "error": None,
        }

    def get_settings_summary(self) -> Dict[str, Any]:
        """Memulangkan ringkasan konfigurasi modul F11."""
        return {
            "module": "F11_hf_realesrgan_anime_upscaler",
            "space_id": self.space_id,
            "default_upscaler_file": ANIME_SAFETENSORS_FILENAME,
            "fallback_upscaler_file": ANIME_PTH_FILENAME,
            "api_endpoint": UPSCALE_API_ENDPOINT,
            "default_tile_size": DEFAULT_TILE_SIZE,
            "scale_factor": 4,
            "commercial_min_megapixels": COMMERCIAL_MIN_MEGAPIXELS,
            "max_concurrent_server_slots": 2,
            "idle_ram_gb": 0.0,
        }


# [PENANDA FUNGSI: F11_03_SINGLETON_DAN_HELPER_IMPORT]
_DEFAULT_MINI_ANIME_UPSCALER: Optional[MiniRealESRGANAnimeUpscaler] = None


def get_mini_anime_upscaler() -> MiniRealESRGANAnimeUpscaler:
    global _DEFAULT_MINI_ANIME_UPSCALER
    if _DEFAULT_MINI_ANIME_UPSCALER is None:
        _DEFAULT_MINI_ANIME_UPSCALER = MiniRealESRGANAnimeUpscaler()
    return _DEFAULT_MINI_ANIME_UPSCALER


def mini_upscale_anime_4x(
    input_image_path: str | Path,
    output_path: str | Path,
    model_variant: str = "safetensors",
    tile_size: int = DEFAULT_TILE_SIZE,
    output_format: str = "PNG",
) -> Dict[str, Any]:
    return get_mini_anime_upscaler().upscale_anime_4x(
        input_image_path=input_image_path,
        output_path=output_path,
        model_variant=model_variant,
        tile_size=tile_size,
        output_format=output_format,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="F11: Enjin Upscale 4x RealESRGAN_x4plus_anime_6B (mini-engine)")
    parser.add_argument("--dry-run", action="store_true", help="Papar ringkasan konfigurasi modul F11.")
    args = parser.parse_args()
    print(json.dumps(get_mini_anime_upscaler().get_settings_summary(), indent=2, ensure_ascii=False))
