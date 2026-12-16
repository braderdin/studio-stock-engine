#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE - ENJIN CONSISTENCY LORA FLUX.2-KLEIN-4B (F07)
# LOKASI: /home/braderdin/studio-stock-engine/core_mini_engine/F07_hf_flux2_consistency_lora_engine.py
# MODEL : flux2-klein-4b_consist_20260314.safetensors (385 MB) +
#         flux-2-klein-4b-Q8_0.gguf (4.30 GB) + Qwen3-4B-Q8_0.gguf (4.28 GB)
# API   : /flux_generate pada braderdin007/mini-engine (Maksimum 10 serentak,
#         penampan selamat 10 GB RAM, & 0 GB RAM semasa melahu)
#
# FUNGSI TERAS:
# 1. Enjin khusus pengekalan identiti subjek, wajah, pakaian, produk, atau
#    palet pencahayaan merentas siri aset stok komersial (I2I & T2I rujukan).
# 2. Menggunakan LoRA `flux2-klein-4b_consist_20260314.safetensors` bersama
#    imej sumber (`init_image_path`) atau imej rujukan (`ref_image_paths`),
#    serta pengesyoran upscaler foto `RealESRGAN_x4plus.safetensors`.
# 3. Stateless sepenuhnya — tidak menulis ke `.db`, memulangkan metadata lengkap.
# ==============================================================================

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core_mini_engine.F04_hf_flux2_klein_t2i_engine import (
    ASPECT_RATIO_BASE_DIMS,
    DEFAULT_FLUX_CFG_SCALE,
    DEFAULT_FLUX_SAMPLER,
    DEFAULT_FLUX_STEPS,
    DEFAULT_NEGATIVE_PROMPT,
    get_mini_flux_base_engine,
    resolve_flux_dimensions,
)

# [PENANDA FUNGSI: F07_01_TETAPAN_LALAI_CONSISTENCY_LORA]
CONSIST_LORA_ALIAS = "consist"
CONSIST_LORA_FILENAME = "flux2-klein-4b_consist_20260314.safetensors"
DEFAULT_CONSIST_LORA_WEIGHT: float = 0.85
DEFAULT_CONSIST_I2I_STRENGTH: float = 0.55
RECOMMENDED_UPSCALER_MODEL = "RealESRGAN_x4plus.safetensors"


# [PENANDA FUNGSI: F07_02_KELAS_ENJIN_CONSISTENCY_LORA_MINI]
class MiniFlux2ConsistencyEngine:
    """Enjin khusus Consistency LoRA berasaskan FLUX.2-klein-4B Q8_0."""

    def __init__(self) -> None:
        self.base_engine = get_mini_flux_base_engine()
        self.space_id = self.base_engine.space_id

    @staticmethod
    def _resolve_target_dims(
        *,
        init_image_path: Optional[str | Path],
        width: Optional[int],
        height: Optional[int],
        aspect_ratio: str,
    ) -> Tuple[int, int]:
        if width is not None and height is not None and int(width) > 0 and int(height) > 0:
            return resolve_flux_dimensions(width=width, height=height, aspect_ratio=aspect_ratio)
        if init_image_path is not None:
            p = Path(init_image_path)
            if p.exists() and p.is_file():
                with Image.open(p) as im:
                    ow, oh = im.size
                return resolve_flux_dimensions(width=ow, height=oh, aspect_ratio=aspect_ratio)
        return resolve_flux_dimensions(width=None, height=None, aspect_ratio=aspect_ratio)

    def generate_consistent_subject(
        self,
        *,
        prompt: str,
        output_path: str | Path,
        init_image_path: Optional[str | Path] = None,
        ref_image_paths: Optional[List[str | Path]] = None,
        aspect_ratio: str = "3:2",
        width: Optional[int] = None,
        height: Optional[int] = None,
        lora_weight: float = DEFAULT_CONSIST_LORA_WEIGHT,
        strength: float = DEFAULT_CONSIST_I2I_STRENGTH,
        negative_prompt: str = DEFAULT_NEGATIVE_PROMPT,
        steps: int = DEFAULT_FLUX_STEPS,
        cfg_scale: float = DEFAULT_FLUX_CFG_SCALE,
        seed: Optional[int] = None,
        sampling_method: str = DEFAULT_FLUX_SAMPLER,
        extra_loras: Optional[List[Dict[str, Any]]] = None,
        output_format: str = "PNG",
        task_tag: str = "FLUX2_CONSISTENCY",
    ) -> Dict[str, Any]:
        """Menjana variasi baharu sambil mengekalkan identiti subjek/gaya asal."""
        clean_p = str(prompt or "").strip()
        if not clean_p:
            raise ValueError("Parameter `prompt` tidak boleh kosong untuk penjanaan Consistency.")

        target_w, target_h = self._resolve_target_dims(
            init_image_path=init_image_path,
            width=width,
            height=height,
            aspect_ratio=aspect_ratio,
        )

        loras_payload: List[Dict[str, Any]] = [
            {"name": CONSIST_LORA_ALIAS, "weight": max(0.1, min(1.5, float(lora_weight)))}
        ]
        if extra_loras:
            loras_payload.extend(extra_loras)

        res = self.base_engine.generate_image(
            prompt=clean_p,
            output_path=output_path,
            negative_prompt=negative_prompt,
            aspect_ratio=aspect_ratio,
            width=target_w,
            height=target_h,
            steps=steps,
            cfg_scale=cfg_scale,
            seed=seed,
            sampling_method=sampling_method,
            init_image_path=init_image_path,
            strength=strength,
            ref_image_paths=ref_image_paths,
            loras=loras_payload,
            output_format=output_format,
            task_tag=task_tag,
        )

        if res.get("ok"):
            res["style_code"] = "CONSISTENCY"
            res["primary_lora"] = CONSIST_LORA_FILENAME
            res["lora_weight"] = float(lora_weight)
            res["denoise_strength"] = float(strength) if init_image_path is not None else None
            res["recommended_upscaler"] = RECOMMENDED_UPSCALER_MODEL
        return res

    def get_settings_summary(self) -> Dict[str, Any]:
        """Memulangkan ringkasan konfigurasi modul F07."""
        return {
            "module": "F07_hf_flux2_consistency_lora_engine",
            "space_id": self.space_id,
            "lora_alias": CONSIST_LORA_ALIAS,
            "lora_file": CONSIST_LORA_FILENAME,
            "default_lora_weight": DEFAULT_CONSIST_LORA_WEIGHT,
            "default_i2i_strength": DEFAULT_CONSIST_I2I_STRENGTH,
            "recommended_upscaler": RECOMMENDED_UPSCALER_MODEL,
            "max_concurrent_server_slots": 10,
            "idle_ram_gb": 0.0,
            "aspect_ratio_presets": {k: f"{v[0]}x{v[1]}" for k, v in ASPECT_RATIO_BASE_DIMS.items()},
        }


# [PENANDA FUNGSI: F07_03_SINGLETON_DAN_HELPER_IMPORT]
_DEFAULT_MINI_CONSISTENCY: Optional[MiniFlux2ConsistencyEngine] = None


def get_mini_consistency_engine() -> MiniFlux2ConsistencyEngine:
    global _DEFAULT_MINI_CONSISTENCY
    if _DEFAULT_MINI_CONSISTENCY is None:
        _DEFAULT_MINI_CONSISTENCY = MiniFlux2ConsistencyEngine()
    return _DEFAULT_MINI_CONSISTENCY


def mini_flux_generate_consistent(
    prompt: str,
    output_path: str | Path,
    init_image_path: Optional[str | Path] = None,
    ref_image_paths: Optional[List[str | Path]] = None,
    lora_weight: float = DEFAULT_CONSIST_LORA_WEIGHT,
    strength: float = DEFAULT_CONSIST_I2I_STRENGTH,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    return get_mini_consistency_engine().generate_consistent_subject(
        prompt=prompt,
        output_path=output_path,
        init_image_path=init_image_path,
        ref_image_paths=ref_image_paths,
        lora_weight=lora_weight,
        strength=strength,
        seed=seed,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="F07: Enjin Consistency LoRA FLUX.2-klein-4B Q8_0")
    parser.add_argument("--dry-run", action="store_true", help="Papar ringkasan konfigurasi modul F07.")
    args = parser.parse_args()
    print(json.dumps(get_mini_consistency_engine().get_settings_summary(), indent=2, ensure_ascii=False))
