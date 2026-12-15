#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE - PENGHALA ORKESTRASI BERSEPADU QWEN (D14)
# LOKASI: /home/braderdin/studio-stock-engine/core_qwen_turbo/D14_qwen_pipeline_router.py
#
# RUJUKAN SPESIFIKASI & ALIRAN KERJA HUJUNG-KE-HUJUNG:
# - Tujuan Utama       : Satu pintu masuk tunggal (`run_qwen_stock_pipeline`) yang
#                        menghubungkan keseluruhan 13 modul `D01`–`D13`:
#                        1. Penjanaan / Suntingan / LoRA (`D02`–`D08`)
#                        2. Pembesaran 4x Realistik / UltraSharp (`D09`–`D10`)
#                        3. Pembuangan Latar Belakang RMBG-2.0 / BiRefNet (`D11`–`D12`)
#                        4. Pembungkusan Stok Komersial 300 DPI >= 4.2 MP (`D13`)
# ==============================================================================

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core_qwen_turbo.D01_qwen_vault_cache_manager import get_qwen_vault_manager
from core_qwen_turbo.D02_qwen_t2i_engine import get_qwen_t2i_engine
from core_qwen_turbo.D03_qwen_i2i_vision_editor import get_qwen_i2i_editor
from core_qwen_turbo.D04_qwen_realism_photo_engine import get_qwen_realism_engine
from core_qwen_turbo.D05_qwen_hyper_portrait_engine import get_qwen_portrait_engine
from core_qwen_turbo.D06_qwen_isometric_3d_engine import get_qwen_isometric_engine
from core_qwen_turbo.D07_qwen_flat_illustration_engine import get_qwen_illustration_engine
from core_qwen_turbo.D08_qwen_relight_studio_engine import get_qwen_relight_engine
from core_qwen_turbo.D09_realesrgan_photo_upscaler import get_realesrgan_photo_upscaler
from core_qwen_turbo.D10_ultrasharp_detail_upscaler import get_ultrasharp_upscaler
from core_qwen_turbo.D11_rmbg2_background_remover import get_rmbg2_remover
from core_qwen_turbo.D12_birefnet_precision_cutout import get_birefnet_cutout
from core_qwen_turbo.D13_qwen_stock_commercial_packager import (
    DEFAULT_STOCK_DPI,
    DEFAULT_TARGET_MIN_MP,
    get_qwen_stock_packager,
)

# [PENANDA FUNGSI: D14_01_DAFTAR_MOD_GENERASI_UPSCALER_DAN_CUTOUT]
GENERATION_MODES: List[str] = [
    "T2I",
    "I2I_VISION",
    "REALISM",
    "HYPER_PORTRAIT",
    "ISOMETRIC_3D",
    "FLAT_ILLUSTRATION",
    "RELIGHT",
]

UPSCALE_MODES: List[str] = [
    "NONE",
    "REALESRGAN_PHOTO",
    "ULTRASHARP",
]

BG_REMOVAL_MODES: List[str] = [
    "NONE",
    "RMBG2",
    "RMBG2_FP16",
    "RMBG2_INT8",
    "BIREFNET",
    "BIREFNET_FP16",
    "BIREFNET_FP32",
]


# [PENANDA FUNGSI: D14_02_KELAS_PENGHALA_ORKESTRASI_QWEN]
class QwenPipelineRouter:
    """Penghala orkestrasi bersepadu untuk keseluruhan saluran pengeluaran Qwen-Turbo."""

    def __init__(self, default_backend: str = "AUTO") -> None:
        self.vault = get_qwen_vault_manager()
        self.default_backend = default_backend.strip().upper()

    def get_system_overview(self) -> Dict[str, Any]:
        inv = self.vault.get_inventory_status()
        return {
            "module": "D14_qwen_pipeline_router",
            "default_backend": self.default_backend,
            "hf_space_id": self.vault.space_id,
            "vault_repo": self.vault.vault_repo,
            "total_vault_models": inv["total_vault_items"],
            "cached_local_models": inv["cached_items_count"],
            "hf_token_configured": inv["hf_token_configured"],
            "supported_generation_modes": GENERATION_MODES,
            "supported_upscale_modes": UPSCALE_MODES,
            "supported_bg_removal_modes": BG_REMOVAL_MODES,
            "resource_telemetry": inv["resource_telemetry"],
        }

    def run_pipeline(
        self,
        *,
        prompt: str,
        output_path: str | Path,
        generation_mode: str = "T2I",
        reference_image_path: Optional[str | Path] = None,
        negative_prompt: Optional[str] = None,
        width: Optional[int] = None,
        height: Optional[int] = None,
        steps: int = 8,
        cfg_scale: float = 1.0,
        lora_weight: float = 0.85,
        strength: float = 0.65,
        lighting_preset: Optional[str] = "GOLDEN_HOUR",
        relight_variant: str = "RELIGHT_2511",
        upscale_mode: str = "REALESRGAN_PHOTO",
        bg_removal_mode: str = "NONE",
        white_bg_output_path: Optional[str | Path] = None,
        preview_path: Optional[str | Path] = None,
        min_megapixels: float = DEFAULT_TARGET_MIN_MP,
        dpi: int = DEFAULT_STOCK_DPI,
        min_file_mb: Optional[float] = None,
        max_file_mb: Optional[float] = None,
        title: str = "",
        description: str = "",
        keywords: Optional[List[str]] = None,
        seed: Optional[int] = None,
        backend: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Menjalankan aliran kerja lengkap (Generate -> Upscale 4x -> Cutout -> Package 300 DPI)."""
        t_start = time.perf_counter()
        g_mode = generation_mode.strip().upper()
        u_mode = upscale_mode.strip().upper()
        bg_mode = bg_removal_mode.strip().upper()
        chosen_backend = (backend or self.default_backend).strip().upper()

        if g_mode not in GENERATION_MODES:
            raise ValueError(f"generation_mode tidak sah: '{generation_mode}'. Pilihan: {GENERATION_MODES}")
        if u_mode not in UPSCALE_MODES:
            raise ValueError(f"upscale_mode tidak sah: '{upscale_mode}'. Pilihan: {UPSCALE_MODES}")
        if bg_mode not in BG_REMOVAL_MODES:
            raise ValueError(f"bg_removal_mode tidak sah: '{bg_removal_mode}'. Pilihan: {BG_REMOVAL_MODES}")

        out_p = Path(output_path)
        prev_p = Path(preview_path) if preview_path is not None else None
        work_dir = Path(tempfile.mkdtemp(prefix="qwen_d14_pipe_"))
        step_logs: Dict[str, Any] = {}

        try:
            # ------------------------------------------------------------------
            # LANGKAH 1: PENJANAAN / SUNTINGAN IMEJ ASAS (D02 - D08)
            # ------------------------------------------------------------------
            step1_png = work_dir / "01_generated.png"
            if g_mode == "T2I":
                gen_res = get_qwen_t2i_engine().generate_t2i(
                    prompt=prompt,
                    output_path=step1_png,
                    negative_prompt=negative_prompt or "blurry, low quality, watermark, deformed",
                    width=width or 768,
                    height=height or 768,
                    steps=steps,
                    cfg_scale=cfg_scale,
                    seed=seed,
                    backend=chosen_backend,
                )
            elif g_mode == "I2I_VISION":
                if reference_image_path is None:
                    raise ValueError("generation_mode='I2I_VISION' memerlukan `reference_image_path`.")
                gen_res = get_qwen_i2i_editor().edit_image_vision(
                    reference_image_path=reference_image_path,
                    edit_prompt=prompt,
                    output_path=step1_png,
                    negative_prompt=negative_prompt or "blurry, low quality, watermark, deformed",
                    width=width,
                    height=height,
                    steps=steps,
                    cfg_scale=cfg_scale,
                    strength=strength,
                    seed=seed,
                    backend=chosen_backend,
                )
            elif g_mode == "REALISM":
                gen_res = get_qwen_realism_engine().generate_realism_photo(
                    prompt=prompt,
                    output_path=step1_png,
                    init_image_path=reference_image_path,
                    width=width,
                    height=height,
                    steps=steps,
                    cfg_scale=cfg_scale,
                    lora_weight=lora_weight,
                    strength=strength,
                    seed=seed,
                    backend=chosen_backend,
                )
            elif g_mode == "HYPER_PORTRAIT":
                gen_res = get_qwen_portrait_engine().generate_hyper_portrait(
                    prompt=prompt,
                    output_path=step1_png,
                    init_image_path=reference_image_path,
                    width=width,
                    height=height,
                    steps=steps,
                    cfg_scale=cfg_scale,
                    lora_weight=lora_weight,
                    strength=strength,
                    seed=seed,
                    backend=chosen_backend,
                )
            elif g_mode == "ISOMETRIC_3D":
                gen_res = get_qwen_isometric_engine().generate_isometric_3d(
                    prompt=prompt,
                    output_path=step1_png,
                    init_image_path=reference_image_path,
                    width=width,
                    height=height,
                    steps=steps,
                    cfg_scale=cfg_scale,
                    lora_weight=lora_weight,
                    strength=strength,
                    seed=seed,
                    backend=chosen_backend,
                )
            elif g_mode == "FLAT_ILLUSTRATION":
                gen_res = get_qwen_illustration_engine().generate_flat_illustration(
                    prompt=prompt,
                    output_path=step1_png,
                    init_image_path=reference_image_path,
                    width=width,
                    height=height,
                    steps=steps,
                    cfg_scale=cfg_scale,
                    lora_weight=lora_weight,
                    strength=strength,
                    seed=seed,
                    backend=chosen_backend,
                )
            elif g_mode == "RELIGHT":
                if reference_image_path is None:
                    raise ValueError("generation_mode='RELIGHT' memerlukan `reference_image_path`.")
                gen_res = get_qwen_relight_engine().relight_image(
                    reference_image_path=reference_image_path,
                    output_path=step1_png,
                    lighting_prompt=prompt,
                    lighting_preset=lighting_preset,
                    relight_variant=relight_variant,
                    width=width,
                    height=height,
                    steps=steps,
                    cfg_scale=cfg_scale,
                    lora_weight=lora_weight,
                    strength=strength,
                    seed=seed,
                    backend=chosen_backend,
                )
            else:
                raise ValueError(f"Mod tidak disokong: {g_mode}")

            step_logs["step_1_generation"] = {k: v for k, v in gen_res.items() if k != "image_b64"}
            if not gen_res.get("ok"):
                return {"ok": False, "failed_step": "step_1_generation", "steps": step_logs, "error": gen_res.get("error")}

            current_img = step1_png

            # ------------------------------------------------------------------
            # LANGKAH 2: PEMBESARAN RESOLUSI 4X (D09 / D10)
            # ------------------------------------------------------------------
            if u_mode != "NONE":
                step2_png = work_dir / "02_upscaled_4x.png"
                if u_mode == "REALESRGAN_PHOTO":
                    up_res = get_realesrgan_photo_upscaler().upscale_photo_4x(
                        input_image_path=current_img,
                        output_path=step2_png,
                        backend=chosen_backend,
                    )
                else:
                    up_res = get_ultrasharp_upscaler().upscale_ultrasharp_4x(
                        input_image_path=current_img,
                        output_path=step2_png,
                        backend=chosen_backend,
                    )
                step_logs["step_2_upscale"] = {k: v for k, v in up_res.items() if k != "image_b64"}
                if not up_res.get("ok"):
                    return {"ok": False, "failed_step": "step_2_upscale", "steps": step_logs, "error": up_res.get("error")}
                current_img = step2_png

            # ------------------------------------------------------------------
            # LANGKAH 3: PEMBUANGAN LATAR BELAKANG ONNX (D11 / D12)
            # ------------------------------------------------------------------
            if bg_mode != "NONE":
                step3_png = work_dir / "03_cutout_rgba.png"
                if bg_mode.startswith("RMBG2"):
                    variant = "RMBG2_INT8" if bg_mode == "RMBG2_INT8" else "RMBG2_FP16"
                    bg_res = get_rmbg2_remover().remove_background(
                        input_image_path=current_img,
                        output_path=step3_png,
                        variant=variant,
                        white_bg_output_path=white_bg_output_path,
                        backend=chosen_backend,
                    )
                else:
                    variant = "BIREFNET_FP32" if bg_mode == "BIREFNET_FP32" else "BIREFNET_FP16"
                    bg_res = get_birefnet_cutout().precision_cutout(
                        input_image_path=current_img,
                        output_path=step3_png,
                        variant=variant,
                        white_bg_output_path=white_bg_output_path,
                        backend=chosen_backend,
                    )
                step_logs["step_3_bg_removal"] = {k: v for k, v in bg_res.items() if k != "image_b64"}
                if not bg_res.get("ok"):
                    return {"ok": False, "failed_step": "step_3_bg_removal", "steps": step_logs, "error": bg_res.get("error")}
                current_img = step3_png

            # ------------------------------------------------------------------
            # LANGKAH 4: PEMBUNGKUSAN KOMERSIAL 300 DPI >= 4.2 MP (D13)
            # ------------------------------------------------------------------
            pkg_res = get_qwen_stock_packager().package_asset(
                input_image_path=current_img,
                output_path=out_p,
                preview_path=prev_p,
                upscale_mode="NONE",
                min_megapixels=min_megapixels,
                dpi=dpi,
                min_file_mb=min_file_mb,
                max_file_mb=max_file_mb,
                preserve_alpha=(bg_mode != "NONE"),
                title=title,
                description=description,
                keywords=keywords,
                backend=chosen_backend,
            )
            step_logs["step_4_packaging"] = pkg_res
            if not pkg_res.get("ok"):
                return {"ok": False, "failed_step": "step_4_packaging", "steps": step_logs, "error": pkg_res.get("error")}

            return {
                "ok": True,
                "generation_mode": g_mode,
                "upscale_mode": u_mode,
                "bg_removal_mode": bg_mode,
                "output_path": pkg_res["output_path"],
                "output_dimensions": pkg_res["output_dimensions"],
                "output_megapixels": pkg_res["output_megapixels"],
                "color_mode": pkg_res["color_mode"],
                "dpi": pkg_res["dpi"],
                "meets_4mp_stock_standard": pkg_res["meets_4mp_stock_standard"],
                "file_size_bytes": pkg_res["file_size_bytes"],
                "file_size_mb": pkg_res["file_size_mb"],
                "sha256_hash": pkg_res["sha256_hash"],
                "preview_path": pkg_res["preview_path"],
                "white_bg_output_path": str(white_bg_output_path) if (bg_mode != "NONE" and white_bg_output_path) else None,
                "steps": step_logs,
                "total_elapsed_sec": round(time.perf_counter() - t_start, 2),
                "error": None,
            }
        except Exception as exc:
            return {
                "ok": False,
                "steps": step_logs,
                "total_elapsed_sec": round(time.perf_counter() - t_start, 2),
                "error": str(exc),
            }
        finally:
            import shutil
            shutil.rmtree(work_dir, ignore_errors=True)


# [PENANDA FUNGSI: D14_03_SINGLETON_DAN_HELPER_IMPORT]
_DEFAULT_PIPELINE_ROUTER: Optional[QwenPipelineRouter] = None


def get_qwen_pipeline_router() -> QwenPipelineRouter:
    global _DEFAULT_PIPELINE_ROUTER
    if _DEFAULT_PIPELINE_ROUTER is None:
        _DEFAULT_PIPELINE_ROUTER = QwenPipelineRouter()
    return _DEFAULT_PIPELINE_ROUTER


def run_qwen_stock_pipeline(
    prompt: str,
    output_path: str | Path,
    generation_mode: str = "T2I",
    reference_image_path: Optional[str | Path] = None,
    upscale_mode: str = "REALESRGAN_PHOTO",
    bg_removal_mode: str = "NONE",
    white_bg_output_path: Optional[str | Path] = None,
    preview_path: Optional[str | Path] = None,
    width: Optional[int] = None,
    height: Optional[int] = None,
    lora_weight: float = 0.85,
    title: str = "",
    description: str = "",
    keywords: Optional[List[str]] = None,
    seed: Optional[int] = None,
    backend: str = "AUTO",
) -> Dict[str, Any]:
    return get_qwen_pipeline_router().run_pipeline(
        prompt=prompt,
        output_path=output_path,
        generation_mode=generation_mode,
        reference_image_path=reference_image_path,
        upscale_mode=upscale_mode,
        bg_removal_mode=bg_removal_mode,
        white_bg_output_path=white_bg_output_path,
        preview_path=preview_path,
        width=width,
        height=height,
        lora_weight=lora_weight,
        title=title,
        description=description,
        keywords=keywords,
        seed=seed,
        backend=backend,
    )



# [PENANDA FUNGSI: D_TELEMETRY_TIMESTAMP_WRAPPER]
def _wrap_timed_step(fn, tag: str):
    import functools, time as _t
    from datetime import datetime as _dt
    if getattr(fn, "_has_timer_wrap", False):
        return fn
    @functools.wraps(fn)
    def _wrapped(*args, **kwargs):
        ts0 = _dt.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"[{ts0}] [{tag}] Mula proses...", flush=True)
        t0 = _t.perf_counter()
        res = fn(*args, **kwargs)
        dt_sec = _t.perf_counter() - t0
        ts1 = _dt.now().strftime("%Y-%m-%d %H:%M:%S")
        ok_flag = res.get("ok", True) if isinstance(res, dict) else True
        print(f"[{ts1}] [{tag}] Selesai (ok={ok_flag} | {dt_sec:.2f}s)", flush=True)
        return res
    setattr(_wrapped, "_has_timer_wrap", True)
    return _wrapped

QwenPipelineRouter.run_pipeline = _wrap_timed_step(QwenPipelineRouter.run_pipeline, "D14-ROUTER")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="D14: Penghala Orkestrasi Bersepadu Qwen-Image-2.1-Turbo")
    parser.add_argument("--dry-run", action="store_true", help="Papar ringkasan sistem kesemua 14 modul Qwen-Turbo.")
    args = parser.parse_args()
    print(json.dumps(get_qwen_pipeline_router().get_system_overview(), indent=2, ensure_ascii=False))
