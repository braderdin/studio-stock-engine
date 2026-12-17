#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE - PEMOTONG SUBJEK BIREFNET ONNX FP32 (F21)
# LOKASI: /home/braderdin/studio-stock-engine/core_mini_engine/F21_hf_birefnet_cutout_engine.py
# MODEL : BiRefNet-ONNX-model.onnx (927.61 MB)
# API   : /birefnet_cutout pada braderdin007/mini-engine (Maksimum 2 serentak,
#         lazy-load & auto-unload 60s supaya RAM idle kekal ~12-14 GB)
#
# FUNGSI TERAS:
# 1. Memotong subjek berketepatan tinggi melalui CPU ONNX FP32 untuk perincian
#    tepi halus seperti dedaun, dahan pokok, objek kompleks, dan aset grafik.
# 2. Menyokong eksport lutsinar (RGBA) atau latar putih tulen (#FFFFFF).
# 3. Stateless sepenuhnya — tidak menulis ke `.db`, memulangkan metadata lengkap.
# ==============================================================================

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core_mini_engine.F01_hf_mini_space_guard import get_mini_space_guard

# [PENANDA FUNGSI: F21_01_TETAPAN_LALAI_BIREFNET_ONNX]
BIREFNET_ENDPOINT = "/birefnet_cutout"
BIREFNET_MODEL_FILENAME = "BiRefNet-ONNX-model.onnx"
DEFAULT_BG_MODE = "transparent"
DEFAULT_OUTPUT_FORMAT = "PNG"
VALID_BG_MODES = ("transparent", "white")


# [PENANDA FUNGSI: F21_02_KELAS_PEMOTONG_SUBJEK_BIREFNET]
class MiniBiRefNetCutoutEngine:
    """Klien stateless pemotong subjek berketepatan tinggi BiRefNet (ONNX FP32)."""

    def __init__(self) -> None:
        self.guard = get_mini_space_guard()
        self.space_id = self.guard.space_id

    def cutout_subject(
        self,
        *,
        input_image_path: str | Path,
        output_path: str | Path,
        background_mode: str = DEFAULT_BG_MODE,
        output_format: str = DEFAULT_OUTPUT_FORMAT,
        max_retries: int = 2,
        task_tag: str = "ONNX_BIREFNET_CUTOUT",
    ) -> Dict[str, Any]:
        """Menghantar imej ke `/birefnet_cutout` dan menyimpan hasil potongan."""
        t0 = time.perf_counter()
        in_p = Path(input_image_path)
        out_p = Path(output_path)

        bg_mode = str(background_mode or DEFAULT_BG_MODE).strip().lower()
        if bg_mode not in VALID_BG_MODES:
            raise ValueError(f"background_mode tidak sah: '{background_mode}'. Pilihan: {list(VALID_BG_MODES)}")

        out_fmt = "JPEG" if str(output_format or DEFAULT_OUTPUT_FORMAT).upper() in ("JPG", "JPEG") else "PNG"
        if bg_mode == "transparent" and out_fmt == "JPEG":
            out_fmt = "PNG"

        img_b64 = self.guard.encode_image_file_to_b64(in_p)
        payload = {
            "image_b64": img_b64,
            "background_mode": bg_mode,
            "output_format": out_fmt,
        }
        res = self.guard.predict_json_endpoint(
            api_name=BIREFNET_ENDPOINT,
            payload=payload,
            max_retries=max_retries,
        )
        if not res.get("ok"):
            return {
                "ok": False,
                "task_tag": task_tag,
                "space_id": self.space_id,
                "endpoint": BIREFNET_ENDPOINT,
                "model": BIREFNET_MODEL_FILENAME,
                "elapsed_sec": round(time.perf_counter() - t0, 2),
                "error": res.get("error") or "Panggilan /birefnet_cutout gagal.",
            }

        sha256_hex, size_bytes = self.guard.save_b64_image_to_file(str(res.get("image_b64") or ""), out_p)
        return {
            "ok": True,
            "task_tag": task_tag,
            "space_id": self.space_id,
            "endpoint": BIREFNET_ENDPOINT,
            "model": res.get("model") or BIREFNET_MODEL_FILENAME,
            "background_mode": bg_mode,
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
        """Memulangkan ringkasan konfigurasi modul F21."""
        return {
            "module": "F21_hf_birefnet_cutout_engine",
            "space_id": self.space_id,
            "endpoint": BIREFNET_ENDPOINT,
            "model_file": BIREFNET_MODEL_FILENAME,
            "default_background_mode": DEFAULT_BG_MODE,
            "valid_background_modes": list(VALID_BG_MODES),
            "default_output_format": DEFAULT_OUTPUT_FORMAT,
            "max_concurrent_server_slots": 2,
            "idle_ram_gb": 0.0,
        }


# [PENANDA FUNGSI: F21_03_SINGLETON_DAN_HELPER_IMPORT]
_DEFAULT_MINI_BIREFNET: Optional[MiniBiRefNetCutoutEngine] = None


def get_mini_birefnet_engine() -> MiniBiRefNetCutoutEngine:
    global _DEFAULT_MINI_BIREFNET
    if _DEFAULT_MINI_BIREFNET is None:
        _DEFAULT_MINI_BIREFNET = MiniBiRefNetCutoutEngine()
    return _DEFAULT_MINI_BIREFNET


def mini_birefnet_cutout(
    input_image_path: str | Path,
    output_path: str | Path,
    background_mode: str = DEFAULT_BG_MODE,
    output_format: str = DEFAULT_OUTPUT_FORMAT,
) -> Dict[str, Any]:
    return get_mini_birefnet_engine().cutout_subject(
        input_image_path=input_image_path,
        output_path=output_path,
        background_mode=background_mode,
        output_format=output_format,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="F21: Pemotong Subjek BiRefNet ONNX (FP32)")
    parser.add_argument("--dry-run", action="store_true", help="Papar ringkasan konfigurasi modul F21.")
    args = parser.parse_args()
    print(json.dumps(get_mini_birefnet_engine().get_settings_summary(), indent=2, ensure_ascii=False))
