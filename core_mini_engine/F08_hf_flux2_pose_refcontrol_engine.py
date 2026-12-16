#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE - ENJIN POSE & REFCONTROL LORA FLUX.2-KLEIN-4B (F08)
# LOKASI: /home/braderdin/studio-stock-engine/core_mini_engine/F08_hf_flux2_pose_refcontrol_engine.py
# MODEL : flux2-klein-4b_refcontrol-pose.safetensors (92.4 MB) +
#         flux-2-klein-4b-Q8_0.gguf (4.30 GB) + Qwen3-4B-Q8_0.gguf (4.28 GB)
# API   : /flux_generate pada braderdin007/mini-engine (Maksimum 10 serentak,
#         penampan selamat 10 GB RAM, & 0 GB RAM semasa melahu)
#
# FUNGSI TERAS:
# 1. Kawalan postur, posisi kamera, dan struktur rujukan menggunakan LoRA
#    `flux2-klein-4b_refcontrol-pose.safetensors` bersama mod rujukan `-r`
#    (`ref_image_paths`) atau suntingan berpandukan imej `-i` (`init_image_path`).
# 2. Menyokong penggabungan bersama LoRA `consist` (`combine_consistency=True`)
#    apabila diperlukan untuk mengekalkan wajah/pakaian sambil mengubah pose.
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
    get_mini_flux_base_engine,
    resolve_flux_dimensions,
)

# [PENANDA FUNGSI: F08_01_TETAPAN_LALAI_POSE_REFCONTROL_LORA]
POSE_LORA_ALIAS = "pose"
POSE_LORA_FILENAME = "flux2-klein-4b_refcontrol-pose.safetensors"
DEFAULT_POSE_LORA_WEIGHT: float = 0.85
DEFAULT_POSE_I2I_STRENGTH: float = 0.62
RECOMMENDED_UPSCALER_MODEL = "RealESRGAN_x4plus.safetensors"

POSE_NEGATIVE_PROMPT: str = (
    "blurry, low quality, distorted anatomy, extra limbs, extra fingers, mutated hands, "
    "watermark, signature, text overlay, jpeg artifacts, deformed face, duplicate body"
)


# [PENANDA FUNGSI: F08_02_KELAS_ENJIN_POSE_REFCONTROL_MINI]
class MiniFlux2PoseRefControlEngine:
    """Enjin khusus RefControl Pose LoRA berasaskan FLUX.2-klein-4B Q8_0."""

    def __init__(self) -> None:
        self.base_engine = get_mini_flux_base_engine()
        self.space_id = self.base_engine.space_id

    @staticmethod
    def _resolve_pose_dims(
        *,
        reference_image_path: Path,
        width: Optional[int],
        height: Optional[int],
        aspect_ratio: str,
    ) -> Tuple[int, int]:
        if width is not None and height is not None and int(width) > 0 and int(height) > 0:
            return resolve_flux_dimensions(width=width, height=height, aspect_ratio=aspect_ratio)
        if reference_image_path.exists() and reference_image_path.is_file():
            with Image.open(reference_image_path) as im:
                ow, oh = im.size
            return resolve_flux_dimensions(width=ow, height=oh, aspect_ratio=aspect_ratio)
        return resolve_flux_dimensions(width=None, height=None, aspect_ratio=aspect_ratio)

    def generate_pose_variation(
        self,
        *,
        reference_image_path: str | Path,
        pose_prompt: str,
        output_path: str | Path,
        use_ref_flag: bool = True,
        also_use_init_img: bool = False,
        extra_ref_image_paths: Optional[List[str | Path]] = None,
        aspect_ratio: str = "2:3",
        width: Optional[int] = None,
        height: Optional[int] = None,
        lora_weight: float = DEFAULT_POSE_LORA_WEIGHT,
        strength: float = DEFAULT_POSE_I2I_STRENGTH,
        combine_consistency: bool = False,
        consistency_weight: float = 0.65,
        negative_prompt: str = POSE_NEGATIVE_PROMPT,
        steps: int = DEFAULT_FLUX_STEPS,
        cfg_scale: float = DEFAULT_FLUX_CFG_SCALE,
        seed: Optional[int] = None,
        sampling_method: str = DEFAULT_FLUX_SAMPLER,
        output_format: str = "PNG",
        task_tag: str = "FLUX2_POSE_REFCONTROL",
    ) -> Dict[str, Any]:
        """
        Menjana variasi postur/sudut subjek berpandukan `reference_image_path`.
        Secara lalai menghantar rujukan melalui `-r` (`ref_images_b64`) bagi seni bina
        FLUX.2-klein, atau boleh menggabungkan `-i` (`also_use_init_img=True`).
        """
        ref_p = Path(reference_image_path)
        if not ref_p.exists() or not ref_p.is_file():
            raise FileNotFoundError(f"Imej rujukan pose tidak ditemui: {ref_p}")

        clean_p = str(pose_prompt or "").strip()
        if not clean_p:
            raise ValueError("Parameter `pose_prompt` tidak boleh kosong.")

        target_w, target_h = self._resolve_pose_dims(
            reference_image_path=ref_p,
            width=width,
            height=height,
            aspect_ratio=aspect_ratio,
        )

        loras_payload: List[Dict[str, Any]] = [
            {"name": POSE_LORA_ALIAS, "weight": max(0.1, min(1.5, float(lora_weight)))}
        ]
        if combine_consistency:
            loras_payload.append(
                {"name": "consist", "weight": max(0.1, min(1.2, float(consistency_weight)))}
            )

        ref_list: Optional[List[str | Path]] = None
        if use_ref_flag:
            ref_list = [ref_p]
            if extra_ref_image_paths:
                ref_list.extend(extra_ref_image_paths[:3])

        init_img: Optional[Path] = ref_p if (also_use_init_img or not use_ref_flag) else None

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
            init_image_path=init_img,
            strength=strength,
            ref_image_paths=ref_list,
            loras=loras_payload,
            output_format=output_format,
            task_tag=task_tag,
        )

        if res.get("ok"):
            res["style_code"] = "POSE_REFCONTROL"
            res["primary_lora"] = POSE_LORA_FILENAME
            res["lora_weight"] = float(lora_weight)
            res["reference_image_path"] = str(ref_p)
            res["recommended_upscaler"] = RECOMMENDED_UPSCALER_MODEL
        return res

    def get_settings_summary(self) -> Dict[str, Any]:
        """Memulangkan ringkasan konfigurasi modul F08."""
        return {
            "module": "F08_hf_flux2_pose_refcontrol_engine",
            "space_id": self.space_id,
            "lora_alias": POSE_LORA_ALIAS,
            "lora_file": POSE_LORA_FILENAME,
            "default_lora_weight": DEFAULT_POSE_LORA_WEIGHT,
            "default_i2i_strength": DEFAULT_POSE_I2I_STRENGTH,
            "recommended_upscaler": RECOMMENDED_UPSCALER_MODEL,
            "supports_ref_flag": True,
            "supports_consistency_combo": True,
            "max_concurrent_server_slots": 10,
            "idle_ram_gb": 0.0,
            "aspect_ratio_presets": {k: f"{v[0]}x{v[1]}" for k, v in ASPECT_RATIO_BASE_DIMS.items()},
        }


# [PENANDA FUNGSI: F08_03_SINGLETON_DAN_HELPER_IMPORT]
_DEFAULT_MINI_POSE: Optional[MiniFlux2PoseRefControlEngine] = None


def get_mini_pose_refcontrol_engine() -> MiniFlux2PoseRefControlEngine:
    global _DEFAULT_MINI_POSE
    if _DEFAULT_MINI_POSE is None:
        _DEFAULT_MINI_POSE = MiniFlux2PoseRefControlEngine()
    return _DEFAULT_MINI_POSE


def mini_flux_generate_pose(
    reference_image_path: str | Path,
    pose_prompt: str,
    output_path: str | Path,
    lora_weight: float = DEFAULT_POSE_LORA_WEIGHT,
    combine_consistency: bool = False,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    return get_mini_pose_refcontrol_engine().generate_pose_variation(
        reference_image_path=reference_image_path,
        pose_prompt=pose_prompt,
        output_path=output_path,
        lora_weight=lora_weight,
        combine_consistency=combine_consistency,
        seed=seed,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="F08: Enjin Pose & RefControl LoRA FLUX.2-klein-4B Q8_0")
    parser.add_argument("--dry-run", action="store_true", help="Papar ringkasan konfigurasi modul F08.")
    args = parser.parse_args()
    print(json.dumps(get_mini_pose_refcontrol_engine().get_settings_summary(), indent=2, ensure_ascii=False))
