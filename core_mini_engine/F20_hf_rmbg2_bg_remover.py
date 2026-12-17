#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE - PEMBUANG LATAR BELAKANG RMBG-2.0 ONNX (F20)
# LOKASI: /home/braderdin/studio-stock-engine/core_mini_engine/F20_hf_rmbg2_bg_remover.py
# MODEL : RMBG-2.0-ONNX-model_int8.onnx (348.12 MB)
# API   : /rmbg2_remove pada braderdin007/mini-engine (Maksimum 2 serentak,
#         lazy-load & auto-unload 60s supaya RAM idle kekal ~12-14 GB)
#
# FUNGSI TERAS:
# 1. Membuang latar belakang imej secara pantas melalui CPU ONNX INT8 untuk
#    menghasilkan output lutsinar (RGBA) atau latar putih tulen (#FFFFFF).
# 2. Sesuai untuk potongan produk, aset grafik 2x2 spritesheet (`F18`), dan
#    subjek kartun/animasi sebelum digabungkan atau dibesarkan 4x.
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

# [PENANDA FUNGSI: F20_01_TETAPAN_LALAI_RMBG2_ONNX]
RMBG2_ENDPOINT = "/rmbg2_remove"
RMBG2_MODEL_FILENAME = "RMBG-2.0-ONNX-model_int8.onnx"
DEFAULT_BG_MODE = "transparent"
DEFAULT_OUTPUT_FORMAT = "PNG"
VALID_BG_MODES = ("transparent", "white")


# [PENANDA FUNGSI: F20_02_KELAS_PEMBUANG_LATAR_RMBG2]
class MiniRMBG2BackgroundRemover:
    """Klien stateless pembuang latar belakang pantas RMBG-2.0 (ONNX INT8)."""

    def __init__(self) -> None:
        self.guard = get_mini_space_guard()
        self.space_id = self.guard.space_id

    def remove_background(
        self,
        *,
        input_image_path: str | Path,
        output_path: str | Path,
        background_mode: str = DEFAULT_BG_MODE,
        output_format: str = DEFAULT_OUTPUT_FORMAT,
        max_retries: int = 2,
        task_tag: str = "ONNX_RMBG2_REMOVE",
    ) -> Dict[str, Any]:
        """Menghantar imej ke `/rmbg2_remove` dan menyimpan hasil potongan."""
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
            api_name=RMBG2_ENDPOINT,
            payload=payload,
            max_retries=max_retries,
        )
        if not res.get("ok"):
            return {
                "ok": False,
                "task_tag": task_tag,
                "space_id": self.space_id,
                "endpoint": RMBG2_ENDPOINT,
                "model": RMBG2_MODEL_FILENAME,
                "elapsed_sec": round(time.perf_counter() - t0, 2),
                "error": res.get("error") or "Panggilan /rmbg2_remove gagal.",
            }

        sha256_hex, size_bytes = self.guard.save_b64_image_to_file(str(res.get("image_b64") or ""), out_p)
        return {
            "ok": True,
            "task_tag": task_tag,
            "space_id": self.space_id,
            "endpoint": RMBG2_ENDPOINT,
            "model": res.get("model") or RMBG2_MODEL_FILENAME,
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
        """Memulangkan ringkasan konfigurasi modul F20."""
        return {
            "module": "F20_hf_rmbg2_bg_remover",
            "space_id": self.space_id,
            "endpoint": RMBG2_ENDPOINT,
            "model_file": RMBG2_MODEL_FILENAME,
            "default_background_mode": DEFAULT_BG_MODE,
            "valid_background_modes": list(VALID_BG_MODES),
            "default_output_format": DEFAULT_OUTPUT_FORMAT,
            "max_concurrent_server_slots": 2,
            "idle_ram_gb": 0.0,
        }


# [PENANDA FUNGSI: F20_03_SINGLETON_DAN_HELPER_IMPORT]
_DEFAULT_MINI_RMBG2: Optional[MiniRMBG2BackgroundRemover] = None


def get_mini_rmbg2_remover() -> MiniRMBG2BackgroundRemover:
    global _DEFAULT_MINI_RMBG2
    if _DEFAULT_MINI_RMBG2 is None:
        _DEFAULT_MINI_RMBG2 = MiniRMBG2BackgroundRemover()
    return _DEFAULT_MINI_RMBG2


def mini_rmbg2_remove_bg(
    input_image_path: str | Path,
    output_path: str | Path,
    background_mode: str = DEFAULT_BG_MODE,
    output_format: str = DEFAULT_OUTPUT_FORMAT,
) -> Dict[str, Any]:
    return get_mini_rmbg2_remover().remove_background(
        input_image_path=input_image_path,
        output_path=output_path,
        background_mode=background_mode,
        output_format=output_format,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="F20: Pembuang Latar Belakang RMBG-2.0 ONNX (INT8)")
    parser.add_argument("--dry-run", action="store_true", help="Papar ringkasan konfigurasi modul F20.")
    args = parser.parse_args()
    print(json.dumps(get_mini_rmbg2_remover().get_settings_summary(), indent=2, ensure_ascii=False))
