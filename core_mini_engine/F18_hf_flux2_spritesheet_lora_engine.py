#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE - ENJIN LORA SPRITESHEET FLUX.2-KLEIN-4B (F18)
# LOKASI: /home/braderdin/studio-stock-engine/core_mini_engine/F18_hf_flux2_spritesheet_lora_engine.py
# MODEL : flux2-klein-4B_spritesheet-lora.safetensors (72.52 MB) +
#         flux-2-klein-4b-Q8_0.gguf (4.30 GB) + Qwen3-4B-Q8_0.gguf (4.28 GB)
# API   : /flux_generate pada braderdin007/mini-engine (Maksimum 2 serentak,
#         penampan selamat 10 GB RAM, & 0 GB RAM semasa melahu)
#
# FUNGSI TERAS:
# 1. Enjin khusus penjanaan 2x2 multi-view sprite sheet (isometrik, sisi, atas,
#    depan) berlatar belakang merah pepejal untuk memudahkan pemotongan objek
#    menggunakan `RMBG-2.0` (`F20`) atau `BiRefNet` (`F21`).
# 2. Menggunakan LoRA `flux2-klein-4B_spritesheet-lora.safetensors` dengan
#    pengesyoran upscaler `4x-UltraSharp.pth` bagi ketajaman tepi aset.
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

# [PENANDA FUNGSI: F18_01_TETAPAN_LALAI_SPRITESHEET_LORA]
SPRITESHEET_LORA_ALIAS = "spritesheet"
SPRITESHEET_LORA_FILENAME = "flux2-klein-4B_spritesheet-lora.safetensors"
DEFAULT_SPRITESHEET_LORA_WEIGHT: float = 0.88
DEFAULT_SPRITESHEET_I2I_STRENGTH: float = 0.68
RECOMMENDED_UPSCALER_MODEL = "4x-UltraSharp.pth"

SPRITESHEET_PROMPT_PREFIX: str = (
    "2x2 multi-view sprite sheet grid, front view, side view, back view, isometric view, "
    "clean solid red background #FF0000, consistent game asset design"
)
SPRITESHEET_NEGATIVE_PROMPT: str = (
    "cluttered background, gradient background, overlapping views, inconsistent proportions, "
    "blurry, watermark, signature, text overlay, jpeg artifacts, deformed"
)


# [PENANDA FUNGSI: F18_02_KELAS_ENJIN_SPRITESHEET_LORA_MINI]
class MiniFlux2SpritesheetEngine:
    """Enjin khusus Spritesheet 2x2 LoRA berasaskan FLUX.2-klein-4B Q8_0."""

    def __init__(self) -> None:
        self.base_engine = get_mini_flux_base_engine()
        self.space_id = self.base_engine.space_id

    def generate_spritesheet(
        self,
        *,
        prompt: str,
        output_path: str | Path,
        aspect_ratio: str = "1:1",
        width: Optional[int] = None,
        height: Optional[int] = None,
        lora_weight: float = DEFAULT_SPRITESHEET_LORA_WEIGHT,
        apply_style_prefix: bool = True,
        negative_prompt: str = SPRITESHEET_NEGATIVE_PROMPT,
        steps: int = DEFAULT_FLUX_STEPS,
        cfg_scale: float = DEFAULT_FLUX_CFG_SCALE,
        seed: Optional[int] = None,
        sampling_method: str = DEFAULT_FLUX_SAMPLER,
        init_image_path: Optional[str | Path] = None,
        ref_image_paths: Optional[List[str | Path]] = None,
        strength: float = DEFAULT_SPRITESHEET_I2I_STRENGTH,
        extra_loras: Optional[List[Dict[str, Any]]] = None,
        output_format: str = "PNG",
        task_tag: str = "FLUX2_SPRITESHEET",
    ) -> Dict[str, Any]:
        """Menjana 2x2 multi-view sprite sheet (T2I, I2I atau rujukan) melalui `mini-engine`."""
        clean_p = str(prompt or "").strip()
        if not clean_p:
            raise ValueError("Parameter `prompt` tidak boleh kosong untuk penjanaan Spritesheet.")

        styled_prompt = clean_p
        if apply_style_prefix and "sprite" not in clean_p.lower():
            styled_prompt = f"{SPRITESHEET_PROMPT_PREFIX}, {clean_p}"

        loras_payload: List[Dict[str, Any]] = [
            {"name": SPRITESHEET_LORA_ALIAS, "weight": max(0.1, min(1.5, float(lora_weight)))}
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
            ref_image_paths=ref_image_paths,
            strength=strength,
            loras=loras_payload,
            output_format=output_format,
            task_tag=task_tag,
        )

        if res.get("ok"):
            res["style_code"] = "SPRITESHEET"
            res["primary_lora"] = SPRITESHEET_LORA_FILENAME
            res["lora_weight"] = float(lora_weight)
            res["recommended_upscaler"] = RECOMMENDED_UPSCALER_MODEL
        return res

    def get_settings_summary(self) -> Dict[str, Any]:
        """Memulangkan ringkasan konfigurasi modul F18."""
        return {
            "module": "F18_hf_flux2_spritesheet_lora_engine",
            "space_id": self.space_id,
            "lora_alias": SPRITESHEET_LORA_ALIAS,
            "lora_file": SPRITESHEET_LORA_FILENAME,
            "default_lora_weight": DEFAULT_SPRITESHEET_LORA_WEIGHT,
            "default_i2i_strength": DEFAULT_SPRITESHEET_I2I_STRENGTH,
            "recommended_upscaler": RECOMMENDED_UPSCALER_MODEL,
            "max_concurrent_server_slots": 2,
            "idle_ram_gb": 0.0,
            "aspect_ratio_presets": {k: f"{v[0]}x{v[1]}" for k, v in ASPECT_RATIO_BASE_DIMS.items()},
        }


# [PENANDA FUNGSI: F18_03_SINGLETON_DAN_HELPER_IMPORT]
_DEFAULT_MINI_SPRITESHEET: Optional[MiniFlux2SpritesheetEngine] = None


def get_mini_spritesheet_engine() -> MiniFlux2SpritesheetEngine:
    global _DEFAULT_MINI_SPRITESHEET
    if _DEFAULT_MINI_SPRITESHEET is None:
        _DEFAULT_MINI_SPRITESHEET = MiniFlux2SpritesheetEngine()
    return _DEFAULT_MINI_SPRITESHEET


def mini_flux_generate_spritesheet(
    prompt: str,
    output_path: str | Path,
    aspect_ratio: str = "1:1",
    lora_weight: float = DEFAULT_SPRITESHEET_LORA_WEIGHT,
    seed: Optional[int] = None,
    init_image_path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    return get_mini_spritesheet_engine().generate_spritesheet(
        prompt=prompt,
        output_path=output_path,
        aspect_ratio=aspect_ratio,
        lora_weight=lora_weight,
        seed=seed,
        init_image_path=init_image_path,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="F18: Enjin Spritesheet LoRA FLUX.2-klein-4B Q8_0")
    parser.add_argument("--dry-run", action="store_true", help="Papar ringkasan konfigurasi modul F18.")
    args = parser.parse_args()
    print(json.dumps(get_mini_spritesheet_engine().get_settings_summary(), indent=2, ensure_ascii=False))
