#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE - ENJIN ASAS FLUX.2-KLEIN-4B Q8_0 T2I & I2I (F04)
# LOKASI: /home/braderdin/studio-stock-engine/core_mini_engine/F04_hf_flux2_klein_t2i_engine.py
# MODEL : flux-2-klein-4b-Q8_0.gguf (4.30 GB) + Qwen3-4B-Q8_0.gguf (4.28 GB) +
#         flux2-vae.safetensors (336 MB) + sd-cli (60.8 MB)
# API   : /flux_generate pada braderdin007/mini-engine (Maksimum 10 serentak,
#         penampan selamat 10 GB RAM, & 0 GB RAM semasa melahu)
#
# FUNGSI TERAS:
# 1. Penjanaan imej asas berketepatan tinggi 8-bit (`Q8_0`, lesen komersial
#    Apache 2.0) untuk Text-to-Image (`T2I`) dan Image-to-Image (`I2I`) tanpa LoRA.
# 2. Menyokong preset nisbah aspek komersial sejajar gandaan 16 (`3:2`, `2:3`,
#    `16:9`, `9:16`, `4:3`, `3:4`, `1:1`) supaya bersedia terus untuk upscale 4x
#    melebihi piawaian >= 4.0 MP stok agensi.
# 3. Menyahkod `image_b64` terus ke fail tempatan dan memulangkan metadata
#    lengkap (`output_path`, `width`, `height`, `seed`, `sha256_hash`,
#    `file_size_bytes`, `elapsed_sec`, `space_metrics`) tanpa menulis ke `.db`.
# ==============================================================================

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core_mini_engine.F01_hf_mini_space_guard import get_mini_space_guard

# [PENANDA FUNGSI: F04_01_TETAPAN_LALAI_DAN_NISBAH_ASPEK_FLUX2_Q8]
FLUX_MODEL_FILENAME = "flux-2-klein-4b-Q8_0.gguf"
FLUX_TEXT_ENCODER_FILENAME = "Qwen3-4B-Q8_0.gguf"
FLUX_VAE_FILENAME = "flux2-vae.safetensors"
FLUX_API_ENDPOINT = "/flux_generate"

DEFAULT_FLUX_STEPS: int = 4
DEFAULT_FLUX_CFG_SCALE: float = 1.0
DEFAULT_FLUX_SAMPLER: str = "euler"
DEFAULT_I2I_STRENGTH: float = 0.65

ASPECT_RATIO_BASE_DIMS: Dict[str, Tuple[int, int]] = {
    "3:2": (864, 576),     # -> 4x = 3456x2304 (~7.96 MP)
    "2:3": (576, 864),     # -> 4x = 2304x3456 (~7.96 MP)
    "16:9": (960, 544),    # -> 4x = 3840x2176 (~8.36 MP)
    "9:16": (544, 960),    # -> 4x = 2176x3840 (~8.36 MP)
    "4:3": (832, 624),     # -> 4x = 3328x2496 (~8.31 MP)
    "3:4": (624, 832),     # -> 4x = 2496x3328 (~8.31 MP)
    "1:1": (768, 768),     # -> 4x = 3072x3072 (~9.44 MP)
}

DEFAULT_NEGATIVE_PROMPT: str = (
    "blurry, low quality, distorted anatomy, extra fingers, extra limbs, "
    "watermark, signature, text overlay, logo, jpeg artifacts, oversaturated, deformed"
)


# [PENANDA FUNGSI: F04_02_PENYELARASAN_DIMENSI_GANDAAN_16]
def resolve_flux_dimensions(
    *,
    width: Optional[int] = None,
    height: Optional[int] = None,
    aspect_ratio: str = "3:2",
) -> Tuple[int, int]:
    """Menyelaraskan lebar dan tinggi kepada gandaan 16 untuk kestabilan laten FLUX.2."""
    if width is not None and height is not None and int(width) > 0 and int(height) > 0:
        w_aligned = max(256, min(1536, (int(width) // 16) * 16))
        h_aligned = max(256, min(1536, (int(height) // 16) * 16))
        return w_aligned, h_aligned

    ratio_key = str(aspect_ratio or "3:2").strip()
    return ASPECT_RATIO_BASE_DIMS.get(ratio_key, ASPECT_RATIO_BASE_DIMS["3:2"])


# [PENANDA FUNGSI: F04_03_KELAS_ENJIN_FLUX2_KLEIN_Q8_ASAS]
class MiniFlux2KleinBaseEngine:
    """Enjin asas T2I & I2I FLUX.2-klein-4B Q8_0 melalui braderdin007/mini-engine."""

    def __init__(self) -> None:
        self.guard = get_mini_space_guard()
        self.space_id = self.guard.space_id

    def generate_image(
        self,
        *,
        prompt: str,
        output_path: str | Path,
        negative_prompt: str = DEFAULT_NEGATIVE_PROMPT,
        aspect_ratio: str = "3:2",
        width: Optional[int] = None,
        height: Optional[int] = None,
        steps: int = DEFAULT_FLUX_STEPS,
        cfg_scale: float = DEFAULT_FLUX_CFG_SCALE,
        seed: Optional[int] = None,
        sampling_method: str = DEFAULT_FLUX_SAMPLER,
        init_image_path: Optional[str | Path] = None,
        strength: float = DEFAULT_I2I_STRENGTH,
        ref_image_paths: Optional[List[str | Path]] = None,
        loras: Optional[List[Dict[str, Any]]] = None,
        output_format: str = "PNG",
        task_tag: str = "FLUX2_BASE",
    ) -> Dict[str, Any]:
        """
        Menghantar permintaan penjanaan T2I / I2I ke `/flux_generate` pada `mini-engine`.
        Boleh dipanggil terus sebagai penjana asas tanpa LoRA atau dengan `loras` tersuai.
        """
        clean_prompt = str(prompt or "").strip()
        if not clean_prompt:
            raise ValueError("Parameter `prompt` tidak boleh kosong.")

        target_w, target_h = resolve_flux_dimensions(
            width=width,
            height=height,
            aspect_ratio=aspect_ratio,
        )
        active_seed = int(seed) if seed is not None and int(seed) >= 0 else random.randint(1, 2_147_483_647)
        out_p = Path(output_path)
        fmt_norm = "JPEG" if str(output_format).upper() in ("JPG", "JPEG") else "PNG"

        payload: Dict[str, Any] = {
            "prompt": clean_prompt,
            "negative_prompt": str(negative_prompt or "").strip(),
            "width": target_w,
            "height": target_h,
            "steps": max(1, min(30, int(steps))),
            "cfg_scale": float(cfg_scale),
            "seed": active_seed,
            "sampling_method": str(sampling_method or DEFAULT_FLUX_SAMPLER).strip(),
            "output_format": fmt_norm,
        }

        mode_label = "T2I_BASE"
        if init_image_path is not None:
            payload["init_image_b64"] = self.guard.encode_image_file_to_b64(init_image_path)
            payload["strength"] = max(0.05, min(0.98, float(strength)))
            mode_label = "I2I_BASE"

        if ref_image_paths:
            ref_b64_list: List[str] = []
            for rp in ref_image_paths[:4]:
                ref_b64_list.append(self.guard.encode_image_file_to_b64(rp))
            if ref_b64_list:
                payload["ref_images_b64"] = ref_b64_list
                mode_label = "REF_CONTROL"

        if loras:
            payload["loras"] = loras
            if mode_label == "T2I_BASE":
                mode_label = "T2I_LORA"

        t0 = time.perf_counter()
        raw_res = self.guard.predict_json_endpoint(
            api_name=FLUX_API_ENDPOINT,
            payload=payload,
            max_retries=2,
        )
        elapsed_sec = round(time.perf_counter() - t0, 2)

        if not raw_res.get("ok"):
            return {
                "ok": False,
                "task_tag": task_tag,
                "mode": mode_label,
                "space_id": self.space_id,
                "model": FLUX_MODEL_FILENAME,
                "text_encoder": FLUX_TEXT_ENCODER_FILENAME,
                "output_path": str(out_p),
                "elapsed_sec": elapsed_sec,
                "space_metrics": {},
                "error": raw_res.get("error") or "Ralat panggilan /flux_generate.",
            }

        b64_img = str(raw_res.get("image_b64") or "").strip()
        if not b64_img:
            return {
                "ok": False,
                "task_tag": task_tag,
                "mode": mode_label,
                "space_id": self.space_id,
                "model": FLUX_MODEL_FILENAME,
                "elapsed_sec": elapsed_sec,
                "error": "Respons /flux_generate tidak mengandungi `image_b64`.",
            }

        sha256_hex, file_size = self.guard.save_b64_image_to_file(b64_img, out_p)
        s_metrics = raw_res.get("metrics") if isinstance(raw_res.get("metrics"), dict) else {}

        return {
            "ok": True,
            "task_tag": task_tag,
            "mode": mode_label,
            "space_id": self.space_id,
            "model": FLUX_MODEL_FILENAME,
            "text_encoder": FLUX_TEXT_ENCODER_FILENAME,
            "vae": FLUX_VAE_FILENAME,
            "loras_used": raw_res.get("loras_used") or [],
            "output_path": str(out_p),
            "width": target_w,
            "height": target_h,
            "dimensions": f"{target_w}x{target_h}",
            "aspect_ratio": aspect_ratio,
            "steps": payload["steps"],
            "cfg_scale": payload["cfg_scale"],
            "seed": active_seed,
            "prompt": clean_prompt,
            "output_format": fmt_norm,
            "file_size_bytes": file_size,
            "sha256_hash": sha256_hex,
            "elapsed_sec": elapsed_sec,
            "space_metrics": s_metrics,
            "error": None,
        }

    def get_settings_summary(self) -> Dict[str, Any]:
        """Memulangkan ringkasan konfigurasi modul F04."""
        return {
            "module": "F04_hf_flux2_klein_t2i_engine",
            "space_id": self.space_id,
            "model_repo": self.guard.vault_repo,
            "diffusion_model": FLUX_MODEL_FILENAME,
            "text_encoder_model": FLUX_TEXT_ENCODER_FILENAME,
            "vae_model": FLUX_VAE_FILENAME,
            "api_endpoint": FLUX_API_ENDPOINT,
            "max_concurrent_server_slots": 10,
            "idle_ram_gb": 0.0,
            "default_steps": DEFAULT_FLUX_STEPS,
            "default_cfg_scale": DEFAULT_FLUX_CFG_SCALE,
            "aspect_ratio_presets": {k: f"{v[0]}x{v[1]}" for k, v in ASPECT_RATIO_BASE_DIMS.items()},
            "hf_token_configured": bool(self.guard.hf_token),
        }


# [PENANDA FUNGSI: F04_04_SINGLETON_DAN_HELPER_IMPORT]
_DEFAULT_MINI_FLUX_BASE: Optional[MiniFlux2KleinBaseEngine] = None


def get_mini_flux_base_engine() -> MiniFlux2KleinBaseEngine:
    global _DEFAULT_MINI_FLUX_BASE
    if _DEFAULT_MINI_FLUX_BASE is None:
        _DEFAULT_MINI_FLUX_BASE = MiniFlux2KleinBaseEngine()
    return _DEFAULT_MINI_FLUX_BASE


def mini_flux_generate_base(
    prompt: str,
    output_path: str | Path,
    aspect_ratio: str = "3:2",
    width: Optional[int] = None,
    height: Optional[int] = None,
    steps: int = DEFAULT_FLUX_STEPS,
    cfg_scale: float = DEFAULT_FLUX_CFG_SCALE,
    seed: Optional[int] = None,
    init_image_path: Optional[str | Path] = None,
    strength: float = DEFAULT_I2I_STRENGTH,
) -> Dict[str, Any]:
    return get_mini_flux_base_engine().generate_image(
        prompt=prompt,
        output_path=output_path,
        aspect_ratio=aspect_ratio,
        width=width,
        height=height,
        steps=steps,
        cfg_scale=cfg_scale,
        seed=seed,
        init_image_path=init_image_path,
        strength=strength,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="F04: Enjin Asas FLUX.2-klein-4B Q8_0 (mini-engine)")
    parser.add_argument("--dry-run", action="store_true", help="Papar ringkasan konfigurasi modul F04.")
    args = parser.parse_args()
    print(json.dumps(get_mini_flux_base_engine().get_settings_summary(), indent=2, ensure_ascii=False))
