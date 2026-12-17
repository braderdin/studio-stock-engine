#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE - PENGEKSTRAK PETA KEDALAMAN DEPTH V2 ONNX (F23)
# LOKASI: /home/braderdin/studio-stock-engine/core_mini_engine/F23_hf_depth_anything_v2_extractor.py
# MODEL : depth-anything-v2-base-ONNX-model.onnx (0.13 MB) +
#         depth-anything-v2-base-ONNX-model.onnx_data (370.61 MB)
# API   : /depth_extract pada braderdin007/mini-engine (Maksimum 2 serentak,
#         lazy-load & auto-unload 60s supaya RAM idle kekal ~12-14 GB)
#
# FUNGSI TERAS:
# 1. Menghasilkan peta kedalaman (depth map) berketepatan tinggi (FP32) bagi
#    foto alam semula jadi, landskap, seni bina, dan grafik 3D/komputer.
# 2. Menyokong pilihan skema warna `gray`, `inferno`, `magma`, `turbo`, `viridis`.
# 3. Stateless sepenuhnya — tidak menulis ke `.db`, memulangkan metadata lengkap.
# ==============================================================================

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core_mini_engine.F01_hf_mini_space_guard import get_mini_space_guard

# [PENANDA FUNGSI: F23_01_TETAPAN_LALAI_DEPTH_ANYTHING_V2]
DEPTH_V2_ENDPOINT = "/depth_extract"
DEPTH_V2_MODEL_FILES: List[str] = [
    "depth-anything-v2-base-ONNX-model.onnx",
    "depth-anything-v2-base-ONNX-model.onnx_data",
]
DEFAULT_COLORMAP = "gray"
VALID_COLORMAPS = ("gray", "inferno", "magma", "turbo", "viridis")
DEFAULT_OUTPUT_FORMAT = "PNG"


# [PENANDA FUNGSI: F23_02_KELAS_PENGEKSTRAK_DEPTH_ANYTHING_V2]
class MiniDepthAnythingV2Extractor:
    """Klien stateless pengekstrak peta kedalaman Depth Anything V2 Base (ONNX FP32)."""

    def __init__(self) -> None:
        self.guard = get_mini_space_guard()
        self.space_id = self.guard.space_id

    def extract_depth(
        self,
        *,
        input_image_path: str | Path,
        output_path: str | Path,
        colormap: str = DEFAULT_COLORMAP,
        output_format: str = DEFAULT_OUTPUT_FORMAT,
        max_retries: int = 2,
        task_tag: str = "ONNX_DEPTH_V2_EXTRACT",
    ) -> Dict[str, Any]:
        """Menghantar imej ke `/depth_extract` dan menyimpan peta kedalaman."""
        t0 = time.perf_counter()
        in_p = Path(input_image_path)
        out_p = Path(output_path)

        cmap = str(colormap or DEFAULT_COLORMAP).strip().lower()
        if cmap not in VALID_COLORMAPS:
            raise ValueError(f"colormap tidak sah: '{colormap}'. Pilihan: {list(VALID_COLORMAPS)}")

        out_fmt = "JPEG" if str(output_format or DEFAULT_OUTPUT_FORMAT).upper() in ("JPG", "JPEG") else "PNG"

        img_b64 = self.guard.encode_image_file_to_b64(in_p)
        payload = {
            "image_b64": img_b64,
            "colormap": cmap,
            "output_format": out_fmt,
        }
        res = self.guard.predict_json_endpoint(
            api_name=DEPTH_V2_ENDPOINT,
            payload=payload,
            max_retries=max_retries,
        )
        if not res.get("ok"):
            return {
                "ok": False,
                "task_tag": task_tag,
                "space_id": self.space_id,
                "endpoint": DEPTH_V2_ENDPOINT,
                "models": DEPTH_V2_MODEL_FILES,
                "elapsed_sec": round(time.perf_counter() - t0, 2),
                "error": res.get("error") or "Panggilan /depth_extract gagal.",
            }

        sha256_hex, size_bytes = self.guard.save_b64_image_to_file(str(res.get("image_b64") or ""), out_p)
        return {
            "ok": True,
            "task_tag": task_tag,
            "space_id": self.space_id,
            "endpoint": DEPTH_V2_ENDPOINT,
            "model": res.get("model") or DEPTH_V2_MODEL_FILES[0],
            "colormap": cmap,
            "output_format": out_fmt,
            "input_path": str(in_p),
            "output_path": str(out_p),
            "dimensions": res.get("dimensions"),
            "file_size_bytes": size_bytes,
            "file_size_kb": round(size_bytes / 1024.0, 2),
            "sha256_hash": sha256_hex,
            "metrics": res.get("metrics") or {},
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "error": None,
        }

    def get_settings_summary(self) -> Dict[str, Any]:
        """Memulangkan ringkasan konfigurasi modul F23."""
        return {
            "module": "F23_hf_depth_anything_v2_extractor",
            "space_id": self.space_id,
            "endpoint": DEPTH_V2_ENDPOINT,
            "model_files": DEPTH_V2_MODEL_FILES,
            "default_colormap": DEFAULT_COLORMAP,
            "valid_colormaps": list(VALID_COLORMAPS),
            "default_output_format": DEFAULT_OUTPUT_FORMAT,
            "max_concurrent_server_slots": 2,
            "idle_ram_gb": 0.0,
        }


# [PENANDA FUNGSI: F23_03_SINGLETON_DAN_HELPER_IMPORT]
_DEFAULT_MINI_DEPTH_V2: Optional[MiniDepthAnythingV2Extractor] = None


def get_mini_depth_v2_extractor() -> MiniDepthAnythingV2Extractor:
    global _DEFAULT_MINI_DEPTH_V2
    if _DEFAULT_MINI_DEPTH_V2 is None:
        _DEFAULT_MINI_DEPTH_V2 = MiniDepthAnythingV2Extractor()
    return _DEFAULT_MINI_DEPTH_V2


def mini_depth_v2_extract(
    input_image_path: str | Path,
    output_path: str | Path,
    colormap: str = DEFAULT_COLORMAP,
    output_format: str = DEFAULT_OUTPUT_FORMAT,
) -> Dict[str, Any]:
    return get_mini_depth_v2_extractor().extract_depth(
        input_image_path=input_image_path,
        output_path=output_path,
        colormap=colormap,
        output_format=output_format,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="F23: Pengekstrak Peta Kedalaman Depth Anything V2 ONNX")
    parser.add_argument("--dry-run", action="store_true", help="Papar ringkasan konfigurasi modul F23.")
    args = parser.parse_args()
    print(json.dumps(get_mini_depth_v2_extractor().get_settings_summary(), indent=2, ensure_ascii=False))
