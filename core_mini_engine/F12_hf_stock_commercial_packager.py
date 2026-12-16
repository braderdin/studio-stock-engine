#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE - PEMBUNGKUS ASET STOK KOMERSIAL 300 DPI (F12)
# LOKASI: /home/braderdin/studio-stock-engine/core_mini_engine/F12_hf_stock_commercial_packager.py
# MODEL : Penghala Upscale 4x Pintar (`F09` Photo / `F10` UltraSharp / `F11` Anime)
#         + Pemprosesan Komersial Pillow 300 DPI >= 4.0 MP
#
# FUNGSI TERAS:
# 1. Membungkus fail aset akhir mengikut spesifikasi agensi stok komersial
#    (Shutterstock, Adobe Stock, Freepik, Vecteezy):
#    - Resolusi minimum >= 4.0 MP (lalai sasaran `min_megapixels=4.2`).
#    - Suntikan metadata cetakan **300 DPI** (`dpi=(300, 300)`).
#    - Pengekalan nisbah aspek & orientasi asal (melintang/menegak).
#    - Kawalan julat saiz fail (`min_file_mb` - `max_file_mb`).
#    - Penjanaan pratonton JPEG ringan pilihan (`preview_path`, <= 960px).
# 2. Boleh menjalankan pembesaran 4x secara automatik mengikut profil gaya
#    (`photo`, `ultrasharp`, `anime`, atau `auto`) atau terus membungkus imej
#    yang sudah dibesarkan (`skip_upscale=True`).
# 3. Stateless sepenuhnya — tidak menulis ke `.db`, memulangkan metadata lengkap.
# ==============================================================================

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, PngImagePlugin

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core_mini_engine.F09_hf_realesrgan_photo_upscaler import (
    COMMERCIAL_MIN_MEGAPIXELS,
    DEFAULT_TILE_SIZE,
    get_mini_photo_upscaler,
    inspect_image_dimensions,
)
from core_mini_engine.F10_hf_ultrasharp_detail_upscaler import get_mini_ultrasharp_upscaler
from core_mini_engine.F11_hf_realesrgan_anime_upscaler import get_mini_anime_upscaler

# [PENANDA FUNGSI: F12_01_TETAPAN_PIAWAIAN_STOK_KOMERSIAL]
DEFAULT_STOCK_DPI: int = 300
DEFAULT_TARGET_MIN_MP: float = 4.2


def _compute_sha256_and_size(filepath: Path) -> Tuple[str, int]:
    h = hashlib.sha256()
    total = 0
    with open(filepath, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
            total += len(chunk)
    return h.hexdigest(), total


# [PENANDA FUNGSI: F12_02_KELAS_PEMBUNGKUS_STOK_KOMERSIAL]
class MiniStockCommercialPackager:
    """Enjin pembesaran 4x bersepadu & pembungkus piawaian komersial 300 DPI >= 4.0 MP."""

    def __init__(self) -> None:
        self.photo_upscaler = get_mini_photo_upscaler()
        self.ultrasharp_upscaler = get_mini_ultrasharp_upscaler()
        self.anime_upscaler = get_mini_anime_upscaler()

    @staticmethod
    def resolve_upscaler_profile(upscaler_profile: str, style_hint: str = "") -> str:
        prof = str(upscaler_profile or "auto").strip().lower()
        if prof in ("photo", "realesrgan", "real", "natural"):
            return "photo"
        if prof in ("ultrasharp", "detail", "sharp", "product", "architecture"):
            return "ultrasharp"
        if prof in ("anime", "comic", "pixelart", "pixel_art", "illustration"):
            return "anime"

        hint = str(style_hint or "").strip().lower()
        if any(k in hint for k in ("pixel", "comic", "anime", "illustration", "cartoon")):
            return "anime"
        if any(k in hint for k in ("product", "architecture", "macro", "metal", "tech", "sharp")):
            return "ultrasharp"
        return "photo"

    @staticmethod
    def _finalize_commercial_package(
        *,
        raw_image_path: Path,
        final_output_path: Path,
        expected_aspect_ratio: float,
        min_megapixels: float,
        dpi: int,
        min_file_mb: Optional[float],
        max_file_mb: Optional[float],
        title: str,
        description: str,
        keywords: Optional[List[str]],
        preview_path: Optional[Path],
    ) -> Dict[str, Any]:
        with Image.open(raw_image_path) as im_src:
            im_work = im_src.convert("RGB")
            cur_w, cur_h = im_work.size

            # 1. Betulkan nisbah aspek jika pelayan mengubah orientasi
            cur_ratio = cur_w / max(1, cur_h)
            if abs(cur_ratio - expected_aspect_ratio) > 0.04:
                if expected_aspect_ratio >= 1.0:
                    new_w = max(cur_w, cur_h)
                    new_h = max(16, int(round(new_w / expected_aspect_ratio)))
                else:
                    new_h = max(cur_w, cur_h)
                    new_w = max(16, int(round(new_h * expected_aspect_ratio)))
                im_work = im_work.resize((new_w, new_h), Image.Resampling.LANCZOS)
                cur_w, cur_h = im_work.size

            # 2. Pastikan megapiksel memenuhi syarat minimum komersial (>= min_megapixels)
            cur_mp = (cur_w * cur_h) / 1_000_000.0
            if min_megapixels > 0 and cur_mp < min_megapixels:
                scale_needed = (min_megapixels / max(0.01, cur_mp)) ** 0.5
                target_w = int(round(cur_w * scale_needed))
                target_h = int(round(cur_h * scale_needed))
                im_work = im_work.resize((target_w, target_h), Image.Resampling.LANCZOS)
                cur_w, cur_h = im_work.size

            # 3. Jana pratonton JPEG ringan jika preview_path diberikan
            preview_kb: Optional[float] = None
            if preview_path is not None:
                preview_path.parent.mkdir(parents=True, exist_ok=True)
                im_prev = im_work.copy()
                im_prev.thumbnail((960, 960), Image.Resampling.LANCZOS)
                im_prev.save(preview_path, format="JPEG", quality=82, optimize=True, dpi=(dpi, dpi))
                preview_kb = round(preview_path.stat().st_size / 1024.0, 2)

            # 4. Sediakan metadata bersih + 300 DPI
            png_meta = PngImagePlugin.PngInfo()
            png_meta.add_text("Software", "Studio-Stock-Engine F12 Packager")
            if title.strip():
                png_meta.add_text("Title", title.strip())
            if description.strip():
                png_meta.add_text("Description", description.strip())
            if keywords:
                clean_kw = ", ".join(k.strip() for k in keywords if k and k.strip())
                if clean_kw:
                    png_meta.add_text("Keywords", clean_kw)

            final_output_path.parent.mkdir(parents=True, exist_ok=True)
            ext = final_output_path.suffix.lower()
            if ext not in (".png", ".jpg", ".jpeg"):
                final_output_path = final_output_path.with_suffix(".png")
                ext = ".png"

            if ext == ".png":
                im_work.save(final_output_path, format="PNG", pnginfo=png_meta, dpi=(dpi, dpi), compress_level=2)

                if min_file_mb is not None and min_file_mb > 0:
                    for _ in range(4):
                        sz_mb = final_output_path.stat().st_size / (1024.0 * 1024.0)
                        if sz_mb >= min_file_mb:
                            break
                        im_work = im_work.resize(
                            (int(im_work.width * 1.25), int(im_work.height * 1.25)),
                            Image.Resampling.LANCZOS,
                        )
                        im_work.save(
                            final_output_path,
                            format="PNG",
                            pnginfo=png_meta,
                            dpi=(dpi, dpi),
                            compress_level=1,
                        )

                if max_file_mb is not None and max_file_mb > 0:
                    sz_mb = final_output_path.stat().st_size / (1024.0 * 1024.0)
                    if sz_mb > max_file_mb:
                        for c_lvl in (5, 7, 9):
                            im_work.save(
                                final_output_path,
                                format="PNG",
                                pnginfo=png_meta,
                                dpi=(dpi, dpi),
                                compress_level=c_lvl,
                                optimize=True,
                            )
                            sz_mb = final_output_path.stat().st_size / (1024.0 * 1024.0)
                            if sz_mb <= max_file_mb:
                                break
            else:
                q_sel = 96
                if max_file_mb is not None and max_file_mb > 0:
                    for q in (98, 96, 93, 89, 85):
                        im_work.save(final_output_path, format="JPEG", quality=q, subsampling=0, dpi=(dpi, dpi))
                        if (final_output_path.stat().st_size / (1024.0 * 1024.0)) <= max_file_mb:
                            q_sel = q
                            break
                im_work.save(final_output_path, format="JPEG", quality=q_sel, subsampling=0, dpi=(dpi, dpi))

            final_w, final_h = im_work.size
            final_mp = round((final_w * final_h) / 1_000_000.0, 2)

        return {
            "final_path": str(final_output_path),
            "final_width": int(final_w),
            "final_height": int(final_h),
            "final_dimensions": f"{final_w}x{final_h}",
            "final_megapixels": final_mp,
            "dpi": int(dpi),
            "meets_4mp_stock_standard": final_mp >= COMMERCIAL_MIN_MEGAPIXELS,
            "preview_path": str(preview_path) if preview_path else None,
            "preview_kb": preview_kb,
        }

    def package_stock_asset(
        self,
        *,
        input_image_path: str | Path,
        output_path: str | Path,
        preview_path: Optional[str | Path] = None,
        upscaler_profile: str = "auto",
        style_hint: str = "",
        skip_upscale: bool = False,
        tile_size: int = DEFAULT_TILE_SIZE,
        min_megapixels: float = DEFAULT_TARGET_MIN_MP,
        dpi: int = DEFAULT_STOCK_DPI,
        min_file_mb: Optional[float] = None,
        max_file_mb: Optional[float] = None,
        title: str = "",
        description: str = "",
        keywords: Optional[List[str]] = None,
        task_tag: str = "STOCK_PACKAGER_F12",
    ) -> Dict[str, Any]:
        """Membesarkan imej 4x (jika `skip_upscale=False`) dan membungkusnya kepada aset stok 300 DPI >= 4 MP."""
        t0 = time.perf_counter()
        src_p = Path(input_image_path)
        if not src_p.exists() or not src_p.is_file():
            raise FileNotFoundError(f"Imej input tidak ditemui: {src_p}")

        in_meta = inspect_image_dimensions(src_p)
        expected_ratio = in_meta["width"] / max(1, in_meta["height"])
        out_p = Path(output_path)
        prev_p = Path(preview_path) if preview_path is not None else None
        chosen_profile = self.resolve_upscaler_profile(upscaler_profile, style_hint=style_hint)

        temp_up = out_p.parent / f".tmp_f12_up_{os.getpid()}_{int(time.time() * 1000)}.png"
        upscaler_used = "SKIPPED_DIRECT_PACKAGE"
        space_metrics: Dict[str, Any] = {}

        try:
            if skip_upscale:
                raw_target = src_p
            else:
                if chosen_profile == "anime":
                    up_res = self.anime_upscaler.upscale_anime_4x(
                        input_image_path=src_p,
                        output_path=temp_up,
                        tile_size=tile_size,
                        output_format="PNG",
                        task_tag=f"{task_tag}_ANIME",
                    )
                elif chosen_profile == "ultrasharp":
                    up_res = self.ultrasharp_upscaler.upscale_detail_4x(
                        input_image_path=src_p,
                        output_path=temp_up,
                        tile_size=tile_size,
                        output_format="PNG",
                        task_tag=f"{task_tag}_ULTRASHARP",
                    )
                else:
                    up_res = self.photo_upscaler.upscale_photo_4x(
                        input_image_path=src_p,
                        output_path=temp_up,
                        tile_size=tile_size,
                        output_format="PNG",
                        task_tag=f"{task_tag}_PHOTO",
                    )

                if not up_res.get("ok"):
                    return {
                        "ok": False,
                        "task_tag": task_tag,
                        "upscaler_profile": chosen_profile,
                        "input_path": str(src_p),
                        "output_path": str(out_p),
                        "elapsed_sec": round(time.perf_counter() - t0, 2),
                        "error": up_res.get("error") or "Gagal membesarkan imej 4x.",
                    }

                upscaler_used = str(up_res.get("upscaler_model") or chosen_profile)
                raw_sm = up_res.get("space_metrics")
                space_metrics = raw_sm if isinstance(raw_sm, dict) else {}
                raw_target = temp_up

            pkg = self._finalize_commercial_package(
                raw_image_path=raw_target,
                final_output_path=out_p,
                expected_aspect_ratio=expected_ratio,
                min_megapixels=min_megapixels,
                dpi=dpi,
                min_file_mb=min_file_mb,
                max_file_mb=max_file_mb,
                title=title,
                description=description,
                keywords=keywords,
                preview_path=prev_p,
            )

            final_file = Path(str(pkg["final_path"]))
            sha256_hex, file_size_bytes = _compute_sha256_and_size(final_file)
            elapsed_sec = round(time.perf_counter() - t0, 2)

            return {
                "ok": True,
                "task_tag": task_tag,
                "upscaler_profile": chosen_profile,
                "upscaler_model_used": upscaler_used,
                "input_path": str(src_p),
                "input_dimensions": in_meta["dimensions"],
                "input_megapixels": in_meta["megapixels"],
                "output_path": str(final_file),
                "output_width": pkg["final_width"],
                "output_height": pkg["final_height"],
                "output_dimensions": pkg["final_dimensions"],
                "output_megapixels": pkg["final_megapixels"],
                "dpi": pkg["dpi"],
                "meets_4mp_stock_standard": pkg["meets_4mp_stock_standard"],
                "file_size_bytes": file_size_bytes,
                "file_size_mb": round(file_size_bytes / (1024.0 * 1024.0), 2),
                "sha256_hash": sha256_hex,
                "preview_path": pkg["preview_path"],
                "preview_kb": pkg["preview_kb"],
                "elapsed_sec": elapsed_sec,
                "space_metrics": space_metrics,
                "error": None,
            }
        finally:
            temp_up.unlink(missing_ok=True)

    def get_settings_summary(self) -> Dict[str, Any]:
        """Memulangkan ringkasan konfigurasi modul F12."""
        return {
            "module": "F12_hf_stock_commercial_packager",
            "commercial_min_megapixels": COMMERCIAL_MIN_MEGAPIXELS,
            "default_target_min_megapixels": DEFAULT_TARGET_MIN_MP,
            "default_dpi": DEFAULT_STOCK_DPI,
            "supported_upscaler_profiles": ["auto", "photo", "ultrasharp", "anime"],
            "supported_output_formats": [".png", ".jpg", ".jpeg"],
        }


# [PENANDA FUNGSI: F12_03_SINGLETON_DAN_HELPER_IMPORT]
_DEFAULT_MINI_PACKAGER: Optional[MiniStockCommercialPackager] = None


def get_mini_stock_packager() -> MiniStockCommercialPackager:
    global _DEFAULT_MINI_PACKAGER
    if _DEFAULT_MINI_PACKAGER is None:
        _DEFAULT_MINI_PACKAGER = MiniStockCommercialPackager()
    return _DEFAULT_MINI_PACKAGER


def mini_package_stock_asset(
    input_image_path: str | Path,
    output_path: str | Path,
    preview_path: Optional[str | Path] = None,
    upscaler_profile: str = "auto",
    style_hint: str = "",
    min_megapixels: float = DEFAULT_TARGET_MIN_MP,
    dpi: int = DEFAULT_STOCK_DPI,
    title: str = "",
    description: str = "",
    keywords: Optional[List[str]] = None,
) -> Dict[str, Any]:
    return get_mini_stock_packager().package_stock_asset(
        input_image_path=input_image_path,
        output_path=output_path,
        preview_path=preview_path,
        upscaler_profile=upscaler_profile,
        style_hint=style_hint,
        min_megapixels=min_megapixels,
        dpi=dpi,
        title=title,
        description=description,
        keywords=keywords,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="F12: Pembungkus Aset Stok Komersial 300 DPI >= 4 MP")
    parser.add_argument("--dry-run", action="store_true", help="Papar ringkasan konfigurasi modul F12.")
    args = parser.parse_args()
    print(json.dumps(get_mini_stock_packager().get_settings_summary(), indent=2, ensure_ascii=False))
