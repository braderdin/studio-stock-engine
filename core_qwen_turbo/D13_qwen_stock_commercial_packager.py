#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE - PEMBUNGKUS ASET STOK KOMERSIAL QWEN (D13)
# LOKASI: /home/braderdin/studio-stock-engine/core_qwen_turbo/D13_qwen_stock_commercial_packager.py
#
# RUJUKAN SPESIFIKASI & PIAWAIAN MIKROSTOK:
# - Tujuan Utama       : Membungkus hasil janaan/suntingan Qwen-Image-2.1-Turbo
#                        (termasuk imej lutsinar RGBA daripada D11/D12 atau foto
#                        yang telah dibesarkan oleh D09/D10) mengikut syarat
#                        Adobe Stock & Shutterstock:
#                        1. Resolusi minimum >= 4.0 MP (sasaran lalai >= 4.2 MP).
#                        2. Metadata cetakan **300 DPI** (`dpi=(300, 300)`).
#                        3. Pengekalan nisbah aspek asal & mod warna (`RGBA` untuk
#                           PNG lutsinar atau `RGB` untuk JPEG/PNG komersial).
#                        4. Kawalan julat saiz fail (`min_file_mb` - `max_file_mb`)
#                           dan penjanaan pratonton ringan pilihan (`preview_path`).
# ==============================================================================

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

from core_qwen_turbo.D01_qwen_vault_cache_manager import get_qwen_vault_manager
from core_qwen_turbo.D09_realesrgan_photo_upscaler import get_realesrgan_photo_upscaler
from core_qwen_turbo.D10_ultrasharp_detail_upscaler import get_ultrasharp_upscaler

# [PENANDA FUNGSI: D13_01_TETAPAN_PIAWAIAN_STOK_QWEN]
DEFAULT_STOCK_DPI: int = 300
COMMERCIAL_MIN_MEGAPIXELS: float = 4.0
DEFAULT_TARGET_MIN_MP: float = 4.2


# [PENANDA FUNGSI: D13_02_KELAS_PEMBUNGKUS_STOK_KOMERSIAL]
class QwenStockCommercialPackager:
    """Pembungkus aset akhir piawaian mikrostok 300 DPI >= 4.0 MP (RGB & RGBA)."""

    def __init__(self, default_backend: str = "AUTO") -> None:
        self.vault = get_qwen_vault_manager()
        self.default_backend = default_backend.strip().upper()

    @staticmethod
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

    @staticmethod
    def _inspect_image_metrics(filepath: Path) -> Dict[str, Any]:
        with Image.open(filepath) as im:
            w, h = im.size
            mode = im.mode
            dpi_val = im.info.get("dpi", (0, 0))
        mp = round((w * h) / 1_000_000.0, 2)
        return {
            "width": int(w),
            "height": int(h),
            "dimensions": f"{w}x{h}",
            "megapixels": mp,
            "color_mode": mode,
            "dpi": dpi_val,
            "meets_4mp_stock_standard": mp >= COMMERCIAL_MIN_MEGAPIXELS,
        }

    def get_capabilities(self) -> Dict[str, Any]:
        return {
            "module": "D13_qwen_stock_commercial_packager",
            "default_backend": self.default_backend,
            "hf_space_id": self.vault.space_id,
            "hf_token_configured": bool(self.vault.hf_token),
            "commercial_min_megapixels": COMMERCIAL_MIN_MEGAPIXELS,
            "default_target_min_mp": DEFAULT_TARGET_MIN_MP,
            "commercial_dpi": DEFAULT_STOCK_DPI,
            "supported_upscalers": ["NONE", "REALESRGAN_PHOTO", "ULTRASHARP"],
            "supports_rgba_transparency": True,
        }

    @staticmethod
    def _has_meaningful_alpha(im: Image.Image) -> bool:
        if im.mode not in ("RGBA", "LA"):
            return False
        alpha = im.getchannel("A")
        extrema = alpha.getextrema()
        if not extrema:
            return False
        min_alpha = extrema[0]
        return isinstance(min_alpha, (int, float)) and min_alpha < 250

    def package_asset(
        self,
        *,
        input_image_path: str | Path,
        output_path: str | Path,
        preview_path: Optional[str | Path] = None,
        upscale_mode: str = "NONE",
        min_megapixels: float = DEFAULT_TARGET_MIN_MP,
        dpi: int = DEFAULT_STOCK_DPI,
        min_file_mb: Optional[float] = None,
        max_file_mb: Optional[float] = None,
        preserve_alpha: bool = True,
        title: str = "",
        description: str = "",
        keywords: Optional[List[str]] = None,
        backend: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Membungkus fail imej kepada piawaian komersial 300 DPI >= 4.0 MP.
        `upscale_mode`: 'NONE', 'REALESRGAN_PHOTO' (D09), atau 'ULTRASHARP' (D10).
        """
        t_start = time.perf_counter()
        src_img = Path(input_image_path)
        if not src_img.exists() or not src_img.is_file():
            raise FileNotFoundError(f"Imej input untuk pembungkusan tidak ditemui: {src_img}")

        in_metrics = self._inspect_image_metrics(src_img)
        expected_ratio = in_metrics["width"] / max(1, in_metrics["height"])
        out_p = Path(output_path)
        prev_p = Path(preview_path) if preview_path is not None else None
        chosen_backend = (backend or self.default_backend).strip().upper()
        norm_up = upscale_mode.strip().upper()

        working_src = src_img
        temp_up_file: Optional[Path] = None
        upscale_used = "NONE"

        try:
            if norm_up in ("REALESRGAN_PHOTO", "REALESRGAN"):
                temp_up_file = out_p.parent / f".tmp_d13_realesr_{os.getpid()}_{int(time.time() * 1000)}.png"
                up_res = get_realesrgan_photo_upscaler().upscale_photo_4x(
                    input_image_path=src_img,
                    output_path=temp_up_file,
                    backend=chosen_backend,
                )
                if not up_res.get("ok"):
                    return up_res
                working_src = temp_up_file
                upscale_used = "RealESRGAN_x4plus.safetensors"
            elif norm_up in ("ULTRASHARP", "4X-ULTRASHARP"):
                temp_up_file = out_p.parent / f".tmp_d13_ultrasharp_{os.getpid()}_{int(time.time() * 1000)}.png"
                up_res = get_ultrasharp_upscaler().upscale_ultrasharp_4x(
                    input_image_path=src_img,
                    output_path=temp_up_file,
                    backend=chosen_backend,
                )
                if not up_res.get("ok"):
                    return up_res
                working_src = temp_up_file
                upscale_used = "4x-UltraSharp.pth"
            elif norm_up != "NONE":
                raise ValueError(f"Mod upscale tidak sah: '{upscale_mode}'. Pilihan: NONE, REALESRGAN_PHOTO, ULTRASHARP.")

            with Image.open(working_src) as im_raw:
                keep_rgba = bool(preserve_alpha and self._has_meaningful_alpha(im_raw))
                im_work = im_raw.convert("RGBA") if keep_rgba else im_raw.convert("RGB")
                cur_w, cur_h = im_work.size

                # 1. Selaraskan nisbah aspek asal
                cur_ratio = cur_w / max(1, cur_h)
                if abs(cur_ratio - expected_ratio) > 0.05:
                    if expected_ratio >= 1.0:
                        new_w = max(cur_w, cur_h)
                        new_h = max(16, int(round(new_w / expected_ratio)))
                    else:
                        new_h = max(cur_w, cur_h)
                        new_w = max(16, int(round(new_h * expected_ratio)))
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

                # 3. Jana pratonton JPEG ringan (< 350 KB) jika diminta
                preview_kb: Optional[float] = None
                if prev_p is not None:
                    prev_p.parent.mkdir(parents=True, exist_ok=True)
                    if im_work.mode == "RGBA":
                        white_bg = Image.new("RGBA", im_work.size, (255, 255, 255, 255))
                        im_prev = Image.alpha_composite(white_bg, im_work).convert("RGB")
                    else:
                        im_prev = im_work.copy()
                    im_prev.thumbnail((960, 960), Image.Resampling.LANCZOS)
                    im_prev.save(prev_p, format="JPEG", quality=82, optimize=True, dpi=(dpi, dpi))
                    preview_kb = round(prev_p.stat().st_size / 1024.0, 2)

                # 4. Tentukan format eksport akhir
                out_p.parent.mkdir(parents=True, exist_ok=True)
                ext = out_p.suffix.lower()
                if ext not in (".png", ".jpg", ".jpeg"):
                    out_p = out_p.with_suffix(".png")
                    ext = ".png"
                if keep_rgba and ext in (".jpg", ".jpeg"):
                    out_p = out_p.with_suffix(".png")
                    ext = ".png"

                if ext == ".png":
                    png_meta = PngImagePlugin.PngInfo()
                    png_meta.add_text("Software", "Studio-Stock-Engine D13 Qwen Packager")
                    if title.strip():
                        png_meta.add_text("Title", title.strip())
                    if description.strip():
                        png_meta.add_text("Description", description.strip())
                    if keywords:
                        clean_kw = ", ".join(k.strip() for k in keywords if k and k.strip())
                        if clean_kw:
                            png_meta.add_text("Keywords", clean_kw)

                    im_work.save(out_p, format="PNG", pnginfo=png_meta, dpi=(dpi, dpi), compress_level=2)

                    if min_file_mb is not None and min_file_mb > 0:
                        for _ in range(4):
                            if (out_p.stat().st_size / (1024.0 * 1024.0)) >= min_file_mb:
                                break
                            im_work = im_work.resize(
                                (int(im_work.width * 1.25), int(im_work.height * 1.25)),
                                Image.Resampling.LANCZOS,
                            )
                            im_work.save(out_p, format="PNG", pnginfo=png_meta, dpi=(dpi, dpi), compress_level=1)

                    if max_file_mb is not None and max_file_mb > 0:
                        if (out_p.stat().st_size / (1024.0 * 1024.0)) > max_file_mb:
                            for c_lvl in (5, 7, 9):
                                im_work.save(
                                    out_p,
                                    format="PNG",
                                    pnginfo=png_meta,
                                    dpi=(dpi, dpi),
                                    compress_level=c_lvl,
                                    optimize=True,
                                )
                                if (out_p.stat().st_size / (1024.0 * 1024.0)) <= max_file_mb:
                                    break
                else:
                    rgb_out = im_work.convert("RGB")
                    q_sel = 95
                    if max_file_mb is not None and max_file_mb > 0:
                        for q in (97, 95, 92, 88, 84):
                            rgb_out.save(out_p, format="JPEG", quality=q, subsampling=0, dpi=(dpi, dpi))
                            if (out_p.stat().st_size / (1024.0 * 1024.0)) <= max_file_mb:
                                q_sel = q
                                break
                    rgb_out.save(out_p, format="JPEG", quality=q_sel, subsampling=0, dpi=(dpi, dpi))

                final_w, final_h = im_work.size
                final_mode = im_work.mode
                final_mp = round((final_w * final_h) / 1_000_000.0, 2)

            sha256_hex, file_size_bytes = self._compute_sha256_and_size(out_p)
            return {
                "ok": True,
                "upscale_used": upscale_used,
                "input_path": str(src_img),
                "input_dimensions": in_metrics["dimensions"],
                "input_megapixels": in_metrics["megapixels"],
                "output_path": str(out_p),
                "output_width": int(final_w),
                "output_height": int(final_h),
                "output_dimensions": f"{final_w}x{final_h}",
                "output_megapixels": final_mp,
                "color_mode": final_mode,
                "dpi": int(dpi),
                "meets_4mp_stock_standard": final_mp >= COMMERCIAL_MIN_MEGAPIXELS,
                "file_size_bytes": file_size_bytes,
                "file_size_mb": round(file_size_bytes / (1024.0 * 1024.0), 2),
                "sha256_hash": sha256_hex,
                "preview_path": str(prev_p) if prev_p else None,
                "preview_kb": preview_kb,
                "elapsed_sec": round(time.perf_counter() - t_start, 2),
                "error": None,
            }
        except Exception as exc:
            return {
                "ok": False,
                "elapsed_sec": round(time.perf_counter() - t_start, 2),
                "error": str(exc),
            }
        finally:
            if temp_up_file is not None:
                temp_up_file.unlink(missing_ok=True)


# [PENANDA FUNGSI: D13_03_SINGLETON_DAN_HELPER_IMPORT]
_DEFAULT_QWEN_PACKAGER: Optional[QwenStockCommercialPackager] = None


def get_qwen_stock_packager() -> QwenStockCommercialPackager:
    global _DEFAULT_QWEN_PACKAGER
    if _DEFAULT_QWEN_PACKAGER is None:
        _DEFAULT_QWEN_PACKAGER = QwenStockCommercialPackager()
    return _DEFAULT_QWEN_PACKAGER


def qwen_package_commercial_stock(
    input_image_path: str | Path,
    output_path: str | Path,
    preview_path: Optional[str | Path] = None,
    upscale_mode: str = "NONE",
    min_megapixels: float = DEFAULT_TARGET_MIN_MP,
    dpi: int = DEFAULT_STOCK_DPI,
    min_file_mb: Optional[float] = None,
    max_file_mb: Optional[float] = None,
    preserve_alpha: bool = True,
    title: str = "",
    description: str = "",
    keywords: Optional[List[str]] = None,
    backend: str = "AUTO",
) -> Dict[str, Any]:
    return get_qwen_stock_packager().package_asset(
        input_image_path=input_image_path,
        output_path=output_path,
        preview_path=preview_path,
        upscale_mode=upscale_mode,
        min_megapixels=min_megapixels,
        dpi=dpi,
        min_file_mb=min_file_mb,
        max_file_mb=max_file_mb,
        preserve_alpha=preserve_alpha,
        title=title,
        description=description,
        keywords=keywords,
        backend=backend,
    )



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

QwenStockCommercialPackager.package_asset = _wrap_timed_step(QwenStockCommercialPackager.package_asset, "D13-PACKAGER")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="D13: Pembungkus Aset Stok Komersial 300 DPI >= 4 MP")
    parser.add_argument("--dry-run", action="store_true", help="Papar status keupayaan Qwen Commercial Packager.")
    args = parser.parse_args()
    print(json.dumps(get_qwen_stock_packager().get_capabilities(), indent=2, ensure_ascii=False))
