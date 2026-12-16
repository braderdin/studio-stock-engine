#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE - ENJIN LORA ILUSTRASI KOMIK FLUX.2-KLEIN-4B (F06)
# LOKASI: /home/braderdin/studio-stock-engine/core_mini_engine/F06_hf_flux2_comic_lora_engine.py
# MODEL : flux2-klein-4b_comic-illustration-lora.safetensors (97.2 MB) +
#         flux-2-klein-4b-Q8_0.gguf (4.30 GB) + Qwen3-4B-Q8_0.gguf (4.28 GB)
# API   : /flux_generate pada braderdin007/mini-engine (Maksimum 10 serentak,
#         penampan selamat 10 GB RAM, & 0 GB RAM semasa melahu)
#
# FUNGSI TERAS:
# 1. Enjin khusus penjanaan ilustrasi komik, novel grafik, dakwat editorial &
#    cel-shading komersial secara T2I atau I2I.
# 2. Menggabungkan LoRA `flux2-klein-4b_comic-illustration-lora.safetensors`
#    bersama penalaan garisan bersih dan pengesyoran upscaler `anime_6B`
#    supaya garisan dakwat kekal kemas selepas dibesarkan 4x.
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

# [PENANDA FUNGSI: F06_01_TETAPAN_LALAI_COMIC_ILLUSTRATION_LORA]
COMIC_LORA_ALIAS = "comic"
COMIC_LORA_FILENAME = "flux2-klein-4b_comic-illustration-lora.safetensors"
DEFAULT_COMIC_LORA_WEIGHT: float = 0.85
DEFAULT_COMIC_I2I_STRENGTH: float = 0.65
RECOMMENDED_UPSCALER_MODEL = "RealESRGAN_x4plus_anime_6B.pth"

COMIC_PROMPT_PREFIX: str = (
    "comic book illustration style, clean ink linework, expressive cel shading, editorial graphic novel art"
)
COMIC_NEGATIVE_PROMPT: str = (
    "3d realistic render, raw photograph, blurry ink lines, muddy colors, speech bubble text, "
    "watermark, signature, logo, jpeg artifacts, distorted anatomy, extra fingers"
)


# [PENANDA FUNGSI: F06_02_KELAS_ENJIN_COMIC_LORA_MINI]
class MiniFlux2ComicEngine:
    """Enjin khusus Comic Illustration LoRA berasaskan FLUX.2-klein-4B Q8_0."""

    def __init__(self) -> None:
        self.base_engine = get_mini_flux_base_engine()
        self.space_id = self.base_engine.space_id

    def generate_comic_illustration(
        self,
        *,
        prompt: str,
        output_path: str | Path,
        aspect_ratio: str = "3:2",
        width: Optional[int] = None,
        height: Optional[int] = None,
        lora_weight: float = DEFAULT_COMIC_LORA_WEIGHT,
        apply_style_prefix: bool = True,
        negative_prompt: str = COMIC_NEGATIVE_PROMPT,
        steps: int = DEFAULT_FLUX_STEPS,
        cfg_scale: float = DEFAULT_FLUX_CFG_SCALE,
        seed: Optional[int] = None,
        sampling_method: str = DEFAULT_FLUX_SAMPLER,
        init_image_path: Optional[str | Path] = None,
        strength: float = DEFAULT_COMIC_I2I_STRENGTH,
        extra_loras: Optional[List[Dict[str, Any]]] = None,
        output_format: str = "PNG",
        task_tag: str = "FLUX2_COMIC",
    ) -> Dict[str, Any]:
        """Menjana ilustrasi komik (T2I atau I2I) melalui `braderdin007/mini-engine`."""
        clean_p = str(prompt or "").strip()
        if not clean_p:
            raise ValueError("Parameter `prompt` tidak boleh kosong untuk penjanaan Comic Illustration.")

        styled_prompt = clean_p
        if apply_style_prefix and "comic" not in clean_p.lower():
            styled_prompt = f"{COMIC_PROMPT_PREFIX}, {clean_p}"

        loras_payload: List[Dict[str, Any]] = [
            {"name": COMIC_LORA_ALIAS, "weight": max(0.1, min(1.5, float(lora_weight)))}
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
            res["style_code"] = "COMIC"
            res["primary_lora"] = COMIC_LORA_FILENAME
            res["lora_weight"] = float(lora_weight)
            res["recommended_upscaler"] = RECOMMENDED_UPSCALER_MODEL
        return res

    def get_settings_summary(self) -> Dict[str, Any]:
        """Memulangkan ringkasan konfigurasi modul F06."""
        return {
            "module": "F06_hf_flux2_comic_lora_engine",
            "space_id": self.space_id,
            "lora_alias": COMIC_LORA_ALIAS,
            "lora_file": COMIC_LORA_FILENAME,
            "default_lora_weight": DEFAULT_COMIC_LORA_WEIGHT,
            "default_i2i_strength": DEFAULT_COMIC_I2I_STRENGTH,
            "recommended_upscaler": RECOMMENDED_UPSCALER_MODEL,
            "max_concurrent_server_slots": 10,
            "idle_ram_gb": 0.0,
            "aspect_ratio_presets": {k: f"{v[0]}x{v[1]}" for k, v in ASPECT_RATIO_BASE_DIMS.items()},
        }


# [PENANDA FUNGSI: F06_03_SINGLETON_DAN_HELPER_IMPORT]
_DEFAULT_MINI_COMIC: Optional[MiniFlux2ComicEngine] = None


def get_mini_comic_engine() -> MiniFlux2ComicEngine:
    global _DEFAULT_MINI_COMIC
    if _DEFAULT_MINI_COMIC is None:
        _DEFAULT_MINI_COMIC = MiniFlux2ComicEngine()
    return _DEFAULT_MINI_COMIC


def mini_flux_generate_comic(
    prompt: str,
    output_path: str | Path,
    aspect_ratio: str = "3:2",
    lora_weight: float = DEFAULT_COMIC_LORA_WEIGHT,
    seed: Optional[int] = None,
    init_image_path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    return get_mini_comic_engine().generate_comic_illustration(
        prompt=prompt,
        output_path=output_path,
        aspect_ratio=aspect_ratio,
        lora_weight=lora_weight,
        seed=seed,
        init_image_path=init_image_path,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="F06: Enjin Comic Illustration LoRA FLUX.2-klein-4B Q8_0")
    parser.add_argument("--dry-run", action="store_true", help="Papar ringkasan konfigurasi modul F06.")
    args = parser.parse_args()
    print(json.dumps(get_mini_comic_engine().get_settings_summary(), indent=2, ensure_ascii=False))
