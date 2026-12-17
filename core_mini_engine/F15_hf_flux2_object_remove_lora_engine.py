#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE - ENJIN LORA OBJECT REMOVE FLUX.2-KLEIN-4B (F15)
# LOKASI: /home/braderdin/studio-stock-engine/core_mini_engine/F15_hf_flux2_object_remove_lora_engine.py
# MODEL : flux2-klein-4B_object-remove-lora.safetensors (55.73 MB) +
#         flux-2-klein-4b-Q8_0.gguf (4.30 GB) + Qwen3-4B-Q8_0.gguf (4.28 GB)
# API   : /flux_generate pada braderdin007/mini-engine (Maksimum 2 serentak,
#         penampan selamat 10 GB RAM, & 0 GB RAM semasa melahu)
#
# FUNGSI TERAS:
# 1. Enjin khusus pembuangan objek yang ditanda/di-highlight (seperti sampah,
#    teks, logo, atau elemen gangguan dalam gambar alam/produk/grafik).
# 2. Menggunakan LoRA `flux2-klein-4B_object-remove-lora.safetensors` dengan prom
#    pencetus lalai `"Remove the highlighted object from the scene"`.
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

# [PENANDA FUNGSI: F15_01_TETAPAN_LALAI_OBJECT_REMOVE_LORA]
OBJECT_REMOVE_LORA_ALIAS = "object-remove"
OBJECT_REMOVE_LORA_FILENAME = "flux2-klein-4B_object-remove-lora.safetensors"
DEFAULT_OBJECT_REMOVE_LORA_WEIGHT: float = 0.90
DEFAULT_OBJECT_REMOVE_I2I_STRENGTH: float = 0.70
DEFAULT_OBJECT_REMOVE_PROMPT: str = "Remove the highlighted object from the scene"
RECOMMENDED_UPSCALER_MODEL = "RealESRGAN_x4plus.safetensors"

OBJECT_REMOVE_NEGATIVE_PROMPT: str = (
    "leftover object, ghost artifact, highlight mask, colored overlay, blurry patch, "
    "unnatural seam, watermark, signature, text overlay, jpeg artifacts, deformed"
)


# [PENANDA FUNGSI: F15_02_KELAS_ENJIN_OBJECT_REMOVE_LORA_MINI]
class MiniFlux2ObjectRemoveEngine:
    """Enjin khusus Object Remove LoRA berasaskan FLUX.2-klein-4B Q8_0."""

    def __init__(self) -> None:
        self.base_engine = get_mini_flux_base_engine()
        self.space_id = self.base_engine.space_id

    def remove_object(
        self,
        *,
        init_image_path: str | Path,
        output_path: str | Path,
        prompt: str = DEFAULT_OBJECT_REMOVE_PROMPT,
        aspect_ratio: str = "3:2",
        width: Optional[int] = None,
        height: Optional[int] = None,
        lora_weight: float = DEFAULT_OBJECT_REMOVE_LORA_WEIGHT,
        apply_trigger_prefix: bool = True,
        negative_prompt: str = OBJECT_REMOVE_NEGATIVE_PROMPT,
        steps: int = DEFAULT_FLUX_STEPS,
        cfg_scale: float = DEFAULT_FLUX_CFG_SCALE,
        seed: Optional[int] = None,
        sampling_method: str = DEFAULT_FLUX_SAMPLER,
        strength: float = DEFAULT_OBJECT_REMOVE_I2I_STRENGTH,
        extra_loras: Optional[List[Dict[str, Any]]] = None,
        output_format: str = "PNG",
        task_tag: str = "FLUX2_OBJECT_REMOVE",
    ) -> Dict[str, Any]:
        """Membuang objek yang ditanda pada imej rujukan melalui `braderdin007/mini-engine`."""
        clean_p = str(prompt or "").strip() or DEFAULT_OBJECT_REMOVE_PROMPT
        styled_prompt = clean_p
        if apply_trigger_prefix and "remove" not in clean_p.lower():
            styled_prompt = f"{DEFAULT_OBJECT_REMOVE_PROMPT}, {clean_p}"

        loras_payload: List[Dict[str, Any]] = [
            {"name": OBJECT_REMOVE_LORA_ALIAS, "weight": max(0.1, min(1.5, float(lora_weight)))}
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
            res["style_code"] = "OBJECT_REMOVE"
            res["primary_lora"] = OBJECT_REMOVE_LORA_FILENAME
            res["lora_weight"] = float(lora_weight)
            res["recommended_upscaler"] = RECOMMENDED_UPSCALER_MODEL
        return res

    def get_settings_summary(self) -> Dict[str, Any]:
        """Memulangkan ringkasan konfigurasi modul F15."""
        return {
            "module": "F15_hf_flux2_object_remove_lora_engine",
            "space_id": self.space_id,
            "lora_alias": OBJECT_REMOVE_LORA_ALIAS,
            "lora_file": OBJECT_REMOVE_LORA_FILENAME,
            "default_lora_weight": DEFAULT_OBJECT_REMOVE_LORA_WEIGHT,
            "default_i2i_strength": DEFAULT_OBJECT_REMOVE_I2I_STRENGTH,
            "default_trigger_prompt": DEFAULT_OBJECT_REMOVE_PROMPT,
            "recommended_upscaler": RECOMMENDED_UPSCALER_MODEL,
            "max_concurrent_server_slots": 2,
            "idle_ram_gb": 0.0,
            "aspect_ratio_presets": {k: f"{v[0]}x{v[1]}" for k, v in ASPECT_RATIO_BASE_DIMS.items()},
        }


# [PENANDA FUNGSI: F15_03_SINGLETON_DAN_HELPER_IMPORT]
_DEFAULT_MINI_OBJECT_REMOVE: Optional[MiniFlux2ObjectRemoveEngine] = None


def get_mini_object_remove_engine() -> MiniFlux2ObjectRemoveEngine:
    global _DEFAULT_MINI_OBJECT_REMOVE
    if _DEFAULT_MINI_OBJECT_REMOVE is None:
        _DEFAULT_MINI_OBJECT_REMOVE = MiniFlux2ObjectRemoveEngine()
    return _DEFAULT_MINI_OBJECT_REMOVE


def mini_flux_remove_object(
    init_image_path: str | Path,
    output_path: str | Path,
    prompt: str = DEFAULT_OBJECT_REMOVE_PROMPT,
    aspect_ratio: str = "3:2",
    lora_weight: float = DEFAULT_OBJECT_REMOVE_LORA_WEIGHT,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    return get_mini_object_remove_engine().remove_object(
        init_image_path=init_image_path,
        output_path=output_path,
        prompt=prompt,
        aspect_ratio=aspect_ratio,
        lora_weight=lora_weight,
        seed=seed,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="F15: Enjin Object Remove LoRA FLUX.2-klein-4B Q8_0")
    parser.add_argument("--dry-run", action="store_true", help="Papar ringkasan konfigurasi modul F15.")
    args = parser.parse_args()
    print(json.dumps(get_mini_object_remove_engine().get_settings_summary(), indent=2, ensure_ascii=False))
