#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE - PENGEKSTRAK RANGKA POSE DWPOSE ONNX (F22)
# LOKASI: /home/braderdin/studio-stock-engine/core_mini_engine/F22_hf_dwpose_extractor.py
# MODEL : DWPose-yolox_l.onnx (206.71 MB) + DWPose-dw-ll_ucoco_384.onnx (128.17 MB)
# API   : /dwpose_extract pada braderdin007/mini-engine (Maksimum 2 serentak,
#         lazy-load & auto-unload 60s supaya RAM idle kekal ~12-14 GB)
#
# FUNGSI TERAS:
# 1. Mengekstrak rangka postur (keypoints/skeleton) daripada imej rujukan
#    menggunakan pasangan ONNX YOLOX-L + RTMPose pada CPU.
# 2. Sesuai sebagai pra-proses automatik untuk disuapkan ke `F08`
#    (`refcontrol-pose` LoRA) bagi watak animasi, kartun, atau komik.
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

# [PENANDA FUNGSI: F22_01_TETAPAN_LALAI_DWPOSE_ONNX]
DWPOSE_ENDPOINT = "/dwpose_extract"
DWPOSE_MODEL_FILES: List[str] = [
    "DWPose-yolox_l.onnx",
    "DWPose-dw-ll_ucoco_384.onnx",
]
DEFAULT_SCORE_THRESHOLD: float = 0.3
DEFAULT_OUTPUT_FORMAT = "PNG"


# [PENANDA FUNGSI: F22_02_KELAS_PENGEKSTRAK_DWPOSE]
class MiniDWPoseExtractor:
    """Klien stateless pengekstrak rangka pose DWPose (ONNX CPU)."""

    def __init__(self) -> None:
        self.guard = get_mini_space_guard()
        self.space_id = self.guard.space_id

    def extract_pose(
        self,
        *,
        input_image_path: str | Path,
        output_path: str | Path,
        score_threshold: float = DEFAULT_SCORE_THRESHOLD,
        output_format: str = DEFAULT_OUTPUT_FORMAT,
        max_retries: int = 2,
        task_tag: str = "ONNX_DWPOSE_EXTRACT",
    ) -> Dict[str, Any]:
        """Menghantar imej ke `/dwpose_extract` dan menyimpan imej rangka pose."""
        t0 = time.perf_counter()
        in_p = Path(input_image_path)
        out_p = Path(output_path)

        thr = max(0.05, min(0.95, float(score_threshold)))
        out_fmt = "JPEG" if str(output_format or DEFAULT_OUTPUT_FORMAT).upper() in ("JPG", "JPEG") else "PNG"

        img_b64 = self.guard.encode_image_file_to_b64(in_p)
        payload = {
            "image_b64": img_b64,
            "score_threshold": thr,
            "output_format": out_fmt,
        }
        res = self.guard.predict_json_endpoint(
            api_name=DWPOSE_ENDPOINT,
            payload=payload,
            max_retries=max_retries,
        )
        if not res.get("ok"):
            return {
                "ok": False,
                "task_tag": task_tag,
                "space_id": self.space_id,
                "endpoint": DWPOSE_ENDPOINT,
                "models": DWPOSE_MODEL_FILES,
                "elapsed_sec": round(time.perf_counter() - t0, 2),
                "error": res.get("error") or "Panggilan /dwpose_extract gagal.",
            }

        sha256_hex, size_bytes = self.guard.save_b64_image_to_file(str(res.get("image_b64") or ""), out_p)
        return {
            "ok": True,
            "task_tag": task_tag,
            "space_id": self.space_id,
            "endpoint": DWPOSE_ENDPOINT,
            "models": res.get("models") or DWPOSE_MODEL_FILES,
            "detected_subjects": int(res.get("detected_subjects") or 0),
            "score_threshold": thr,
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
        """Memulangkan ringkasan konfigurasi modul F22."""
        return {
            "module": "F22_hf_dwpose_extractor",
            "space_id": self.space_id,
            "endpoint": DWPOSE_ENDPOINT,
            "model_files": DWPOSE_MODEL_FILES,
            "default_score_threshold": DEFAULT_SCORE_THRESHOLD,
            "default_output_format": DEFAULT_OUTPUT_FORMAT,
            "max_concurrent_server_slots": 2,
            "idle_ram_gb": 0.0,
        }


# [PENANDA FUNGSI: F22_03_SINGLETON_DAN_HELPER_IMPORT]
_DEFAULT_MINI_DWPOSE: Optional[MiniDWPoseExtractor] = None


def get_mini_dwpose_extractor() -> MiniDWPoseExtractor:
    global _DEFAULT_MINI_DWPOSE
    if _DEFAULT_MINI_DWPOSE is None:
        _DEFAULT_MINI_DWPOSE = MiniDWPoseExtractor()
    return _DEFAULT_MINI_DWPOSE


def mini_dwpose_extract(
    input_image_path: str | Path,
    output_path: str | Path,
    score_threshold: float = DEFAULT_SCORE_THRESHOLD,
    output_format: str = DEFAULT_OUTPUT_FORMAT,
) -> Dict[str, Any]:
    return get_mini_dwpose_extractor().extract_pose(
        input_image_path=input_image_path,
        output_path=output_path,
        score_threshold=score_threshold,
        output_format=output_format,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="F22: Pengekstrak Rangka Pose DWPose ONNX")
    parser.add_argument("--dry-run", action="store_true", help="Papar ringkasan konfigurasi modul F22.")
    args = parser.parse_args()
    print(json.dumps(get_mini_dwpose_extractor().get_settings_summary(), indent=2, ensure_ascii=False))
