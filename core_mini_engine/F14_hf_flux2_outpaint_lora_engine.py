#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE - ENJIN LORA OUTPAINT FLUX.2-KLEIN-4B (F14)
# LOKASI: /home/braderdin/studio-stock-engine/core_mini_engine/F14_hf_flux2_outpaint_lora_engine.py
# MODEL : flux2-klein-4B_outpaint-lora.safetensors (72.52 MB) +
#         flux-2-klein-4b-Q8_0.gguf (4.30 GB) + Qwen3-4B-Q8_0.gguf (4.28 GB)
# API   : /flux_generate pada braderdin007/mini-engine (Maksimum 2 serentak,
#         penampan selamat 10 GB RAM, & 0 GB RAM semasa melahu)
#
# FUNGSI TERAS:
# 1. Enjin khusus perluasan kanvas/bingkai (Outpainting) berasaskan sempadan
#    hijau `#00FF00` untuk meluaskan landskap alam semula jadi, seni bina, atau
#    menukar nisbah aspek komersial (portrait <-> landscape).
# 2. Menggunakan LoRA `flux2-klein-4B_outpaint-lora.safetensors` dengan prom
#    pencetus lalai `"Fill the green spaces according to the image"`.
# 3. Stateless sepenuhnya — tidak menulis ke `.db`, memulangkan metadata lengkap.
# ==============================================================================

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core_mini_engine.F04_hf_flux2_klein_t2i_engine import (
    ASPECT_RATIO_BASE_DIMS,
    DEFAULT_FLUX_CFG_SCALE,
    DEFAULT_FLUX_SAMPLER,
    DEFAULT_FLUX_STEPS,
    get_mini_flux_base_engine,
)

# [PENANDA FUNGSI: F14_01_TETAPAN_LALAI_OUTPAINT_LORA]
OUTPAINT_LORA_ALIAS = "outpaint"
OUTPAINT_LORA_FILENAME = "flux2-klein-4B_outpaint-lora.safetensors"
DEFAULT_OUTPAINT_LORA_WEIGHT: float = 0.90
DEFAULT_OUTPAINT_I2I_STRENGTH: float = 0.72
DEFAULT_OUTPAINT_PROMPT: str = "Fill the green spaces according to the image"
RECOMMENDED_UPSCALER_MODEL = "RealESRGAN_x4plus.safetensors"

OUTPAINT_NEGATIVE_PROMPT: str = (
    "green border, neon green frame, visible seam, hard edge boundary, color mismatch, "
    "blurry extension, watermark, signature, text overlay, jpeg artifacts, deformed"
)


# [PENANDA FUNGSI: F14_02_KELAS_ENJIN_OUTPAINT_LORA_MINI]
class MiniFlux2OutpaintEngine:
    """Enjin khusus Outpaint LoRA berasaskan FLUX.2-klein-4B Q8_0."""

    def __init__(self) -> None:
        self.base_engine = get_mini_flux_base_engine()
        self.space_id = self.base_engine.space_id

    def outpaint_image(
        self,
        *,
        init_image_path: str | Path,
        output_path: str | Path,
        prompt: str = DEFAULT_OUTPAINT_PROMPT,
        aspect_ratio: str = "3:2",
        width: Optional[int] = None,
        height: Optional[int] = None,
        lora_weight: float = DEFAULT_OUTPAINT_LORA_WEIGHT,
        apply_trigger_prefix: bool = True,
        negative_prompt: str = OUTPAINT_NEGATIVE_PROMPT,
        steps: int = DEFAULT_FLUX_STEPS,
        cfg_scale: float = DEFAULT_FLUX_CFG_SCALE,
        seed: Optional[int] = None,
        sampling_method: str = DEFAULT_FLUX_SAMPLER,
        strength: float = DEFAULT_OUTPAINT_I2I_STRENGTH,
        extra_loras: Optional[List[Dict[str, Any]]] = None,
        output_format: str = "PNG",
        task_tag: str = "FLUX2_OUTPAINT",
    ) -> Dict[str, Any]:
        """Meluaskan kawasan sempadan hijau `#00FF00` pada imej rujukan melalui `mini-engine`."""
        clean_p = str(prompt or "").strip() or DEFAULT_OUTPAINT_PROMPT
        styled_prompt = clean_p
        if apply_trigger_prefix and "green" not in clean_p.lower():
            styled_prompt = f"{DEFAULT_OUTPAINT_PROMPT}, {clean_p}"

        loras_payload: List[Dict[str, Any]] = [
            {"name": OUTPAINT_LORA_ALIAS, "weight": max(0.1, min(1.5, float(lora_weight)))}
        ]
        if extra_loras:
            loras_payload.extend(extra_loras)

        res = self.base_engine.generate_image(
            prompt=styled_prompt,
            output_path=output_path,
            negative_prompt=negative_prompt,
            aspect_ratio=aspect_ratio,
            width=width,
            height=height,
            steps=steps,
            cfg_scale=cfg_scale,
            seed=seed,
            sampling_method=sampling_method,
            init_image_path=init_image_path,
            strength=strength,
            loras=loras_payload,
            output_format=output_format,
            task_tag=task_tag,
        )

        if res.get("ok"):
            res["style_code"] = "OUTPAINT"
            res["primary_lora"] = OUTPAINT_LORA_FILENAME
            res["lora_weight"] = float(lora_weight)
            res["recommended_upscaler"] = RECOMMENDED_UPSCALER_MODEL
        return res

    def get_settings_summary(self) -> Dict[str, Any]:
        """Memulangkan ringkasan konfigurasi modul F14."""
        return {
            "module": "F14_hf_flux2_outpaint_lora_engine",
            "space_id": self.space_id,
            "lora_alias": OUTPAINT_LORA_ALIAS,
            "lora_file": OUTPAINT_LORA_FILENAME,
            "default_lora_weight": DEFAULT_OUTPAINT_LORA_WEIGHT,
            "default_i2i_strength": DEFAULT_OUTPAINT_I2I_STRENGTH,
            "default_trigger_prompt": DEFAULT_OUTPAINT_PROMPT,
            "recommended_upscaler": RECOMMENDED_UPSCALER_MODEL,
            "max_concurrent_server_slots": 2,
            "idle_ram_gb": 0.0,
            "aspect_ratio_presets": {k: f"{v[0]}x{v[1]}" for k, v in ASPECT_RATIO_BASE_DIMS.items()},
        }


# [PENANDA FUNGSI: F14_03_SINGLETON_DAN_HELPER_IMPORT]
_DEFAULT_MINI_OUTPAINT: Optional[MiniFlux2OutpaintEngine] = None


def get_mini_outpaint_engine() -> MiniFlux2OutpaintEngine:
    global _DEFAULT_MINI_OUTPAINT
    if _DEFAULT_MINI_OUTPAINT is None:
        _DEFAULT_MINI_OUTPAINT = MiniFlux2OutpaintEngine()
    return _DEFAULT_MINI_OUTPAINT


def mini_flux_outpaint_image(
    init_image_path: str | Path,
    output_path: str | Path,
    prompt: str = DEFAULT_OUTPAINT_PROMPT,
    aspect_ratio: str = "3:2",
    lora_weight: float = DEFAULT_OUTPAINT_LORA_WEIGHT,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    return get_mini_outpaint_engine().outpaint_image(
        init_image_path=init_image_path,
        output_path=output_path,
        prompt=prompt,
        aspect_ratio=aspect_ratio,
        lora_weight=lora_weight,
        seed=seed,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="F14: Enjin Outpaint LoRA FLUX.2-klein-4B Q8_0")
    parser.add_argument("--dry-run", action="store_true", help="Papar ringkasan konfigurasi modul F14.")
    args = parser.parse_args()
    print(json.dumps(get_mini_outpaint_engine().get_settings_summary(), indent=2, ensure_ascii=False))
