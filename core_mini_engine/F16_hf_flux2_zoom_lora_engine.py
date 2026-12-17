#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE - ENJIN LORA RED ZOOM FLUX.2-KLEIN-4B (F16)
# LOKASI: /home/braderdin/studio-stock-engine/core_mini_engine/F16_hf_flux2_zoom_lora_engine.py
# MODEL : flux2-klein-4B_red-zoom-lora.safetensors (72.52 MB) +
#         flux-2-klein-4b-Q8_0.gguf (4.30 GB) + Qwen3-4B-Q8_0.gguf (4.28 GB)
# API   : /flux_generate pada braderdin007/mini-engine (Maksimum 2 serentak,
#         penampan selamat 10 GB RAM, & 0 GB RAM semasa melahu)
#
# FUNGSI TERAS:
# 1. Enjin khusus pembesaran tumpuan (Red Highlight Zoom) untuk mengekstrak
#    dan memperincikan tekstur/bahagian objek yang ditanda kotak/garisan merah.
# 2. Menggunakan LoRA `flux2-klein-4B_red-zoom-lora.safetensors` dengan prom
#    pencetus lalai `"Zoom into the red highlighted area"`.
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

# [PENANDA FUNGSI: F16_01_TETAPAN_LALAI_RED_ZOOM_LORA]
ZOOM_LORA_ALIAS = "red-zoom"
ZOOM_LORA_FILENAME = "flux2-klein-4B_red-zoom-lora.safetensors"
DEFAULT_ZOOM_LORA_WEIGHT: float = 0.90
DEFAULT_ZOOM_I2I_STRENGTH: float = 0.72
DEFAULT_ZOOM_PROMPT: str = "Zoom into the red highlighted area"
RECOMMENDED_UPSCALER_MODEL = "4x-UltraSharp.pth"

ZOOM_NEGATIVE_PROMPT: str = (
    "red box, red outline, red highlight frame, blurry crop, pixelated, "
    "watermark, signature, text overlay, jpeg artifacts, deformed"
)


# [PENANDA FUNGSI: F16_02_KELAS_ENJIN_RED_ZOOM_LORA_MINI]
class MiniFlux2ZoomEngine:
    """Enjin khusus Red Zoom LoRA berasaskan FLUX.2-klein-4B Q8_0."""

    def __init__(self) -> None:
        self.base_engine = get_mini_flux_base_engine()
        self.space_id = self.base_engine.space_id

    def zoom_highlighted_area(
        self,
        *,
        init_image_path: str | Path,
        output_path: str | Path,
        prompt: str = DEFAULT_ZOOM_PROMPT,
        aspect_ratio: str = "1:1",
        width: Optional[int] = None,
        height: Optional[int] = None,
        lora_weight: float = DEFAULT_ZOOM_LORA_WEIGHT,
        apply_trigger_prefix: bool = True,
        negative_prompt: str = ZOOM_NEGATIVE_PROMPT,
        steps: int = DEFAULT_FLUX_STEPS,
        cfg_scale: float = DEFAULT_FLUX_CFG_SCALE,
        seed: Optional[int] = None,
        sampling_method: str = DEFAULT_FLUX_SAMPLER,
        strength: float = DEFAULT_ZOOM_I2I_STRENGTH,
        extra_loras: Optional[List[Dict[str, Any]]] = None,
        output_format: str = "PNG",
        task_tag: str = "FLUX2_RED_ZOOM",
    ) -> Dict[str, Any]:
        """Memperbesar dan memperincikan kawasan bertanda merah pada imej rujukan."""
        clean_p = str(prompt or "").strip() or DEFAULT_ZOOM_PROMPT
        styled_prompt = clean_p
        if apply_trigger_prefix and "zoom" not in clean_p.lower():
            styled_prompt = f"{DEFAULT_ZOOM_PROMPT}, {clean_p}"

        loras_payload: List[Dict[str, Any]] = [
            {"name": ZOOM_LORA_ALIAS, "weight": max(0.1, min(1.5, float(lora_weight)))}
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
            res["style_code"] = "RED_ZOOM"
            res["primary_lora"] = ZOOM_LORA_FILENAME
            res["lora_weight"] = float(lora_weight)
            res["recommended_upscaler"] = RECOMMENDED_UPSCALER_MODEL
        return res

    def get_settings_summary(self) -> Dict[str, Any]:
        """Memulangkan ringkasan konfigurasi modul F16."""
        return {
            "module": "F16_hf_flux2_zoom_lora_engine",
            "space_id": self.space_id,
            "lora_alias": ZOOM_LORA_ALIAS,
            "lora_file": ZOOM_LORA_FILENAME,
            "default_lora_weight": DEFAULT_ZOOM_LORA_WEIGHT,
            "default_i2i_strength": DEFAULT_ZOOM_I2I_STRENGTH,
            "default_trigger_prompt": DEFAULT_ZOOM_PROMPT,
            "recommended_upscaler": RECOMMENDED_UPSCALER_MODEL,
            "max_concurrent_server_slots": 2,
            "idle_ram_gb": 0.0,
            "aspect_ratio_presets": {k: f"{v[0]}x{v[1]}" for k, v in ASPECT_RATIO_BASE_DIMS.items()},
        }


# [PENANDA FUNGSI: F16_03_SINGLETON_DAN_HELPER_IMPORT]
_DEFAULT_MINI_ZOOM: Optional[MiniFlux2ZoomEngine] = None


def get_mini_zoom_engine() -> MiniFlux2ZoomEngine:
    global _DEFAULT_MINI_ZOOM
    if _DEFAULT_MINI_ZOOM is None:
        _DEFAULT_MINI_ZOOM = MiniFlux2ZoomEngine()
    return _DEFAULT_MINI_ZOOM


def mini_flux_zoom_image(
    init_image_path: str | Path,
    output_path: str | Path,
    prompt: str = DEFAULT_ZOOM_PROMPT,
    aspect_ratio: str = "1:1",
    lora_weight: float = DEFAULT_ZOOM_LORA_WEIGHT,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    return get_mini_zoom_engine().zoom_highlighted_area(
        init_image_path=init_image_path,
        output_path=output_path,
        prompt=prompt,
        aspect_ratio=aspect_ratio,
        lora_weight=lora_weight,
        seed=seed,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="F16: Enjin Red Zoom LoRA FLUX.2-klein-4B Q8_0")
    parser.add_argument("--dry-run", action="store_true", help="Papar ringkasan konfigurasi modul F16.")
    args = parser.parse_args()
    print(json.dumps(get_mini_zoom_engine().get_settings_summary(), indent=2, ensure_ascii=False))
