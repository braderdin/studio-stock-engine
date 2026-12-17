#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE - PENGHALA SALURAN PAIP BERSEPADU MINI-ENGINE (F13)
# LOKASI: /home/braderdin/studio-stock-engine/core_mini_engine/F13_hf_mini_pipeline_router.py
# SPACE : braderdin007/mini-engine (16 vCPU + 98 GB RAM | 14 Model Vault)
#
# FUNGSI TERAS:
# 1. Menghubungkan kesemua modul pakar `F01`–`F12` dalam satu aliran kerja
#    bersepadu dan stateless (tanpa menulis ke `.db`):
#      [F01 Space Guard] -> [F02 LLM Penala Prom (pilihan)] ->
#      [F04..F08 Penjana FLUX.2-klein-4B Q8_0] ->
#      [F03 Audit Kualiti VLM (pilihan + auto-retry)] ->
#      [F12 Pembungkus 300 DPI >= 4.0 MP via F09/F10/F11]
# 2. Menyokong pemilihan profil gaya automatik:
#      - `BASE`            -> `F04_hf_flux2_klein_t2i_engine`
#      - `PIXEL_ART`       -> `F05_hf_flux2_pixelart_lora_engine`
#      - `COMIC`           -> `F06_hf_flux2_comic_lora_engine`
#      - `CONSISTENCY`     -> `F07_hf_flux2_consistency_lora_engine`
#      - `POSE_REFCONTROL` -> `F08_hf_flux2_pose_refcontrol_engine`
# 3. Menyediakan pelaksanaan berkelompok selari (`run_batch_pipeline`) dengan
#    had pekerja selaras dengan 10 slot serentak FLUX/Upscale pada pelayan.
# ==============================================================================

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core_mini_engine.F01_hf_mini_space_guard import get_mini_space_guard
from core_mini_engine.F02_hf_qwen35_llm_engine import get_mini_llm_engine
from core_mini_engine.F03_hf_qwen35_vlm_auditor import get_mini_vlm_auditor
from core_mini_engine.F04_hf_flux2_klein_t2i_engine import (
    DEFAULT_FLUX_CFG_SCALE,
    DEFAULT_FLUX_STEPS,
    get_mini_flux_base_engine,
)
from core_mini_engine.F05_hf_flux2_pixelart_lora_engine import get_mini_pixelart_engine
from core_mini_engine.F06_hf_flux2_comic_lora_engine import get_mini_comic_engine
from core_mini_engine.F07_hf_flux2_consistency_lora_engine import get_mini_consistency_engine
from core_mini_engine.F08_hf_flux2_pose_refcontrol_engine import get_mini_pose_refcontrol_engine
from core_mini_engine.F12_hf_stock_commercial_packager import (
    DEFAULT_STOCK_DPI,
    DEFAULT_TARGET_MIN_MP,
    get_mini_stock_packager,
)
from core_mini_engine.F14_hf_flux2_outpaint_lora_engine import get_mini_outpaint_engine
from core_mini_engine.F15_hf_flux2_object_remove_lora_engine import get_mini_object_remove_engine
from core_mini_engine.F16_hf_flux2_zoom_lora_engine import get_mini_zoom_engine
from core_mini_engine.F17_hf_flux2_animestyle_lora_engine import get_mini_animestyle_engine
from core_mini_engine.F18_hf_flux2_spritesheet_lora_engine import get_mini_spritesheet_engine
from core_mini_engine.F19_hf_flux2_doodle_lora_engine import get_mini_doodle_engine
from core_mini_engine.F20_hf_rmbg2_bg_remover import get_mini_rmbg2_remover
from core_mini_engine.F21_hf_birefnet_cutout_engine import get_mini_birefnet_engine
from core_mini_engine.F22_hf_dwpose_extractor import get_mini_dwpose_extractor
from core_mini_engine.F23_hf_depth_anything_v2_extractor import get_mini_depth_v2_extractor

# [PENANDA FUNGSI: F13_01_TETAPAN_PENGHALA_DAN_PROFIL_GAYA]
SUPPORTED_STYLE_MODES: List[str] = [
    "BASE",
    "PIXEL_ART",
    "COMIC",
    "CONSISTENCY",
    "POSE_REFCONTROL",
    "OUTPAINT",
    "OBJECT_REMOVE",
    "RED_ZOOM",
    "ANIME_STYLE",
    "SPRITESHEET",
    "SCRIBBLY_DOODLE",
]

MAX_CLIENT_BATCH_WORKERS: int = 2


# [PENANDA FUNGSI: F13_02_KELAS_PENGHALA_PAIP_MINI_ENGINE]
class MiniEnginePipelineRouter:
    """Penghala orkestrasi hujung-ke-hujung untuk kesemua 14 model braderdin007/mini-engine."""

    def __init__(self) -> None:
        self.guard = get_mini_space_guard()
        self.llm = get_mini_llm_engine()
        self.vlm = get_mini_vlm_auditor()
        self.flux_base = get_mini_flux_base_engine()
        self.flux_pixelart = get_mini_pixelart_engine()
        self.flux_comic = get_mini_comic_engine()
        self.flux_consistency = get_mini_consistency_engine()
        self.flux_pose = get_mini_pose_refcontrol_engine()
        self.flux_outpaint = get_mini_outpaint_engine()
        self.flux_object_remove = get_mini_object_remove_engine()
        self.flux_zoom = get_mini_zoom_engine()
        self.flux_animestyle = get_mini_animestyle_engine()
        self.flux_spritesheet = get_mini_spritesheet_engine()
        self.flux_doodle = get_mini_doodle_engine()
        self.onnx_rmbg2 = get_mini_rmbg2_remover()
        self.onnx_birefnet = get_mini_birefnet_engine()
        self.onnx_dwpose = get_mini_dwpose_extractor()
        self.onnx_depth_v2 = get_mini_depth_v2_extractor()
        self.packager = get_mini_stock_packager()

    @staticmethod
    def normalize_style_mode(style_mode: str) -> str:
        key = str(style_mode or "BASE").strip().upper()
        aliases: Dict[str, str] = {
            "BASE": "BASE",
            "PHOTO": "BASE",
            "T2I": "BASE",
            "I2I": "BASE",
            "PIXEL": "PIXEL_ART",
            "PIXELART": "PIXEL_ART",
            "PIXEL_ART": "PIXEL_ART",
            "COMIC": "COMIC",
            "ILLUSTRATION": "COMIC",
            "CONSIST": "CONSISTENCY",
            "CONSISTENCY": "CONSISTENCY",
            "POSE": "POSE_REFCONTROL",
            "REFCONTROL": "POSE_REFCONTROL",
            "POSE_REFCONTROL": "POSE_REFCONTROL",
            "OUTPAINT": "OUTPAINT",
            "OBJECT_REMOVE": "OBJECT_REMOVE",
            "OBJECT-REMOVE": "OBJECT_REMOVE",
            "REMOVE": "OBJECT_REMOVE",
            "RED_ZOOM": "RED_ZOOM",
            "RED-ZOOM": "RED_ZOOM",
            "ZOOM": "RED_ZOOM",
            "ANIME_STYLE": "ANIME_STYLE",
            "ANIME": "ANIME_STYLE",
            "KONI_ANIMESTYLE": "ANIME_STYLE",
            "SPRITESHEET": "SPRITESHEET",
            "SPRITE": "SPRITESHEET",
            "SCRIBBLY_DOODLE": "SCRIBBLY_DOODLE",
            "DOODLE": "SCRIBBLY_DOODLE",
        }
        if key not in aliases:
            raise ValueError(f"Mod gaya tidak sah: '{style_mode}'. Pilihan: {SUPPORTED_STYLE_MODES}")
        return aliases[key]

    @staticmethod
    def _default_upscaler_for_style(norm_style: str, upscaler_profile: str) -> str:
        prof = str(upscaler_profile or "auto").strip().lower()
        if prof != "auto":
            return prof
        if norm_style in ("PIXEL_ART", "COMIC", "ANIME_STYLE", "SCRIBBLY_DOODLE"):
            return "anime"
        if norm_style in ("RED_ZOOM", "SPRITESHEET"):
            return "ultrasharp"
        return "photo"

    def _dispatch_generation(
        self,
        *,
        norm_style: str,
        prompt: str,
        raw_output_path: Path,
        aspect_ratio: str,
        width: Optional[int],
        height: Optional[int],
        steps: int,
        cfg_scale: float,
        seed: int,
        lora_weight: Optional[float],
        strength: Optional[float],
        init_image_path: Optional[str | Path],
        reference_image_path: Optional[str | Path],
        combine_consistency: bool,
        task_tag: str,
    ) -> Dict[str, Any]:
        if norm_style == "PIXEL_ART":
            return self.flux_pixelart.generate_pixel_art(
                prompt=prompt,
                output_path=raw_output_path,
                aspect_ratio=aspect_ratio,
                width=width,
                height=height,
                lora_weight=float(lora_weight) if lora_weight is not None else 0.88,
                steps=steps,
                cfg_scale=cfg_scale,
                seed=seed,
                init_image_path=init_image_path,
                strength=float(strength) if strength is not None else 0.68,
                output_format="PNG",
                task_tag=task_tag,
            )

        if norm_style == "COMIC":
            return self.flux_comic.generate_comic_illustration(
                prompt=prompt,
                output_path=raw_output_path,
                aspect_ratio=aspect_ratio,
                width=width,
                height=height,
                lora_weight=float(lora_weight) if lora_weight is not None else 0.85,
                steps=steps,
                cfg_scale=cfg_scale,
                seed=seed,
                init_image_path=init_image_path,
                strength=float(strength) if strength is not None else 0.65,
                output_format="PNG",
                task_tag=task_tag,
            )

        if norm_style == "CONSISTENCY":
            ref_list = [reference_image_path] if reference_image_path is not None else None
            return self.flux_consistency.generate_consistent_subject(
                prompt=prompt,
                output_path=raw_output_path,
                init_image_path=init_image_path,
                ref_image_paths=ref_list,
                aspect_ratio=aspect_ratio,
                width=width,
                height=height,
                lora_weight=float(lora_weight) if lora_weight is not None else 0.85,
                strength=float(strength) if strength is not None else 0.55,
                steps=steps,
                cfg_scale=cfg_scale,
                seed=seed,
                output_format="PNG",
                task_tag=task_tag,
            )

        if norm_style == "POSE_REFCONTROL":
            ref_target = reference_image_path or init_image_path
            if ref_target is None:
                raise ValueError("Mod POSE_REFCONTROL memerlukan `reference_image_path` atau `init_image_path`.")
            return self.flux_pose.generate_pose_variation(
                reference_image_path=ref_target,
                pose_prompt=prompt,
                output_path=raw_output_path,
                aspect_ratio=aspect_ratio,
                width=width,
                height=height,
                lora_weight=float(lora_weight) if lora_weight is not None else 0.85,
                strength=float(strength) if strength is not None else 0.62,
                combine_consistency=combine_consistency,
                steps=steps,
                cfg_scale=cfg_scale,
                seed=seed,
                output_format="PNG",
                task_tag=task_tag,
            )

        if norm_style == "OUTPAINT":
            if init_image_path is None:
                raise ValueError("Mod OUTPAINT memerlukan `init_image_path`.")
            return self.flux_outpaint.outpaint_image(
                init_image_path=init_image_path,
                output_path=raw_output_path,
                prompt=prompt,
                aspect_ratio=aspect_ratio,
                width=width,
                height=height,
                lora_weight=float(lora_weight) if lora_weight is not None else 0.90,
                strength=float(strength) if strength is not None else 0.72,
                steps=steps,
                cfg_scale=cfg_scale,
                seed=seed,
                output_format="PNG",
                task_tag=task_tag,
            )

        if norm_style == "OBJECT_REMOVE":
            if init_image_path is None:
                raise ValueError("Mod OBJECT_REMOVE memerlukan `init_image_path`.")
            return self.flux_object_remove.remove_object(
                init_image_path=init_image_path,
                output_path=raw_output_path,
                prompt=prompt,
                aspect_ratio=aspect_ratio,
                width=width,
                height=height,
                lora_weight=float(lora_weight) if lora_weight is not None else 0.90,
                strength=float(strength) if strength is not None else 0.70,
                steps=steps,
                cfg_scale=cfg_scale,
                seed=seed,
                output_format="PNG",
                task_tag=task_tag,
            )

        if norm_style == "RED_ZOOM":
            if init_image_path is None:
                raise ValueError("Mod RED_ZOOM memerlukan `init_image_path`.")
            return self.flux_zoom.zoom_highlighted_area(
                init_image_path=init_image_path,
                output_path=raw_output_path,
                prompt=prompt,
                aspect_ratio=aspect_ratio,
                width=width,
                height=height,
                lora_weight=float(lora_weight) if lora_weight is not None else 0.90,
                strength=float(strength) if strength is not None else 0.72,
                steps=steps,
                cfg_scale=cfg_scale,
                seed=seed,
                output_format="PNG",
                task_tag=task_tag,
            )

        if norm_style == "ANIME_STYLE":
            return self.flux_animestyle.generate_anime_style(
                prompt=prompt,
                output_path=raw_output_path,
                aspect_ratio=aspect_ratio,
                width=width,
                height=height,
                lora_weight=float(lora_weight) if lora_weight is not None else 0.85,
                steps=steps,
                cfg_scale=cfg_scale,
                seed=seed,
                init_image_path=init_image_path,
                strength=float(strength) if strength is not None else 0.65,
                output_format="PNG",
                task_tag=task_tag,
            )

        if norm_style == "SPRITESHEET":
            ref_list = [reference_image_path] if reference_image_path is not None else None
            return self.flux_spritesheet.generate_spritesheet(
                prompt=prompt,
                output_path=raw_output_path,
                aspect_ratio=aspect_ratio,
                width=width,
                height=height,
                lora_weight=float(lora_weight) if lora_weight is not None else 0.88,
                steps=steps,
                cfg_scale=cfg_scale,
                seed=seed,
                init_image_path=init_image_path,
                ref_image_paths=ref_list,
                strength=float(strength) if strength is not None else 0.68,
                output_format="PNG",
                task_tag=task_tag,
            )

        if norm_style == "SCRIBBLY_DOODLE":
            return self.flux_doodle.generate_doodle(
                prompt=prompt,
                output_path=raw_output_path,
                aspect_ratio=aspect_ratio,
                width=width,
                height=height,
                lora_weight=float(lora_weight) if lora_weight is not None else 0.85,
                steps=steps,
                cfg_scale=cfg_scale,
                seed=seed,
                init_image_path=init_image_path,
                strength=float(strength) if strength is not None else 0.65,
                output_format="PNG",
                task_tag=task_tag,
            )

        # Lalai: BASE (`F04`)
        ref_list = [reference_image_path] if reference_image_path is not None else None
        return self.flux_base.generate_image(
            prompt=prompt,
            output_path=raw_output_path,
            aspect_ratio=aspect_ratio,
            width=width,
            height=height,
            steps=steps,
            cfg_scale=cfg_scale,
            seed=seed,
            init_image_path=init_image_path,
            strength=float(strength) if strength is not None else 0.65,
            ref_image_paths=ref_list,
            output_format="PNG",
            task_tag=task_tag,
        )

    def run_single_asset_pipeline(
        self,
        *,
        prompt: str,
        output_path: str | Path,
        preview_path: Optional[str | Path] = None,
        keep_base_path: Optional[str | Path] = None,
        style_mode: str = "BASE",
        aspect_ratio: str = "3:2",
        width: Optional[int] = None,
        height: Optional[int] = None,
        steps: int = DEFAULT_FLUX_STEPS,
        cfg_scale: float = DEFAULT_FLUX_CFG_SCALE,
        seed: Optional[int] = None,
        lora_weight: Optional[float] = None,
        strength: Optional[float] = None,
        init_image_path: Optional[str | Path] = None,
        reference_image_path: Optional[str | Path] = None,
        combine_consistency: bool = False,
        enable_vlm_audit: bool = True,
        forbid_people: bool = False,
        forbid_text_watermark: bool = True,
        max_vlm_retries: int = 1,
        enable_upscale_package: bool = True,
        upscaler_profile: str = "auto",
        min_megapixels: float = DEFAULT_TARGET_MIN_MP,
        dpi: int = DEFAULT_STOCK_DPI,
        min_file_mb: Optional[float] = None,
        max_file_mb: Optional[float] = None,
        title: str = "",
        description: str = "",
        keywords: Optional[List[str]] = None,
        task_tag: str = "MINI_PIPELINE_F13",
    ) -> Dict[str, Any]:
        """Menjalankan paip lengkap: Jana -> Audit VLM (pilihan) -> Upscale 4x & Bungkus 300 DPI."""
        t0 = time.perf_counter()
        clean_prompt = str(prompt or "").strip()
        if not clean_prompt:
            raise ValueError("Parameter `prompt` tidak boleh kosong.")

        norm_style = self.normalize_style_mode(style_mode)
        chosen_up_profile = self._default_upscaler_for_style(norm_style, upscaler_profile)
        out_p = Path(output_path)
        prev_p = Path(preview_path) if preview_path is not None else None
        base_keep_p = Path(keep_base_path) if keep_base_path is not None else None

        temp_base = out_p.parent / f".tmp_f13_base_{os.getpid()}_{int(time.time() * 1000)}.png"
        base_seed = int(seed) if seed is not None and int(seed) >= 0 else random.randint(1, 2_147_483_647)

        gen_res: Dict[str, Any] = {}
        audit_res: Optional[Dict[str, Any]] = None
        attempts_total = 1 + (max(0, int(max_vlm_retries)) if enable_vlm_audit else 0)

        try:
            for attempt in range(1, attempts_total + 1):
                cur_seed = base_seed if attempt == 1 else (base_seed + attempt * 7919)
                gen_res = self._dispatch_generation(
                    norm_style=norm_style,
                    prompt=clean_prompt,
                    raw_output_path=temp_base,
                    aspect_ratio=aspect_ratio,
                    width=width,
                    height=height,
                    steps=steps,
                    cfg_scale=cfg_scale,
                    seed=cur_seed,
                    lora_weight=lora_weight,
                    strength=strength,
                    init_image_path=init_image_path,
                    reference_image_path=reference_image_path,
                    combine_consistency=combine_consistency,
                    task_tag=f"{task_tag}#gen{attempt}",
                )
                if not gen_res.get("ok"):
                    return {
                        "ok": False,
                        "task_tag": task_tag,
                        "stage_failed": "GENERATION",
                        "style_mode": norm_style,
                        "elapsed_sec": round(time.perf_counter() - t0, 2),
                        "error": gen_res.get("error") or "Penjanaan FLUX gagal.",
                    }

                if not enable_vlm_audit:
                    break

                audit_res = self.vlm.audit_stock_image_quality(
                    image_source=temp_base,
                    expected_subject=clean_prompt[:180],
                    forbid_people=forbid_people,
                    forbid_text_watermark=forbid_text_watermark,
                    image_max_dim=512,
                )
                if audit_res.get("ok") and audit_res.get("passed"):
                    break

            if base_keep_p is not None and temp_base.exists():
                base_keep_p.parent.mkdir(parents=True, exist_ok=True)
                base_keep_p.write_bytes(temp_base.read_bytes())

            pkg_res = self.packager.package_stock_asset(
                input_image_path=temp_base,
                output_path=out_p,
                preview_path=prev_p,
                upscaler_profile=chosen_up_profile,
                style_hint=norm_style,
                skip_upscale=not enable_upscale_package,
                min_megapixels=min_megapixels if enable_upscale_package else 0.0,
                dpi=dpi,
                min_file_mb=min_file_mb,
                max_file_mb=max_file_mb,
                title=title,
                description=description,
                keywords=keywords,
                task_tag=f"{task_tag}#pkg",
            )
            if not pkg_res.get("ok"):
                return {
                    "ok": False,
                    "task_tag": task_tag,
                    "stage_failed": "UPSCALE_PACKAGING",
                    "style_mode": norm_style,
                    "base_generation": gen_res,
                    "vlm_audit": audit_res,
                    "elapsed_sec": round(time.perf_counter() - t0, 2),
                    "error": pkg_res.get("error") or "Pembungkusan & upscale gagal.",
                }

            total_sec = round(time.perf_counter() - t0, 2)
            return {
                "ok": True,
                "task_tag": task_tag,
                "space_id": self.guard.space_id,
                "style_mode": norm_style,
                "model": gen_res.get("model"),
                "text_encoder": gen_res.get("text_encoder"),
                "loras_used": gen_res.get("loras_used") or [],
                "upscaler_model_used": pkg_res.get("upscaler_model_used"),
                "base_dimensions": gen_res.get("dimensions"),
                "base_kept_path": str(base_keep_p) if base_keep_p else None,
                "output_path": pkg_res["output_path"],
                "output_dimensions": pkg_res["output_dimensions"],
                "output_megapixels": pkg_res["output_megapixels"],
                "dpi": pkg_res["dpi"],
                "meets_4mp_stock_standard": pkg_res["meets_4mp_stock_standard"],
                "file_size_bytes": pkg_res["file_size_bytes"],
                "file_size_mb": pkg_res["file_size_mb"],
                "sha256_hash": pkg_res["sha256_hash"],
                "preview_path": pkg_res["preview_path"],
                "preview_kb": pkg_res["preview_kb"],
                "seed": gen_res.get("seed"),
                "prompt": clean_prompt,
                "vlm_audit": audit_res,
                "generation_elapsed_sec": gen_res.get("elapsed_sec"),
                "packaging_elapsed_sec": pkg_res.get("elapsed_sec"),
                "elapsed_sec": total_sec,
                "error": None,
            }
        finally:
            temp_base.unlink(missing_ok=True)

    def run_batch_pipeline(
        self,
        jobs: List[Dict[str, Any]],
        max_workers: int = 4,
    ) -> Dict[str, Any]:
        """Menjalankan senarai tugasan secara selari (terhad maksimum 10 pekerja serentak)."""
        t0 = time.perf_counter()
        if not jobs:
            return {"ok": True, "total": 0, "succeeded": 0, "failed": 0, "results": [], "elapsed_sec": 0.0}

        workers = max(1, min(MAX_CLIENT_BATCH_WORKERS, int(max_workers)))
        results: List[Optional[Dict[str, Any]]] = [None] * len(jobs)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            fut_map = {
                pool.submit(self.run_single_asset_pipeline, **job): idx
                for idx, job in enumerate(jobs)
            }
            for fut in as_completed(fut_map):
                idx = fut_map[fut]
                try:
                    results[idx] = fut.result()
                except Exception as exc:
                    results[idx] = {"ok": False, "job_index": idx, "error": str(exc)}

        final_list = [r if r is not None else {"ok": False, "error": "Tiada hasil"} for r in results]
        ok_cnt = sum(1 for r in final_list if r.get("ok"))
        return {
            "ok": ok_cnt == len(final_list),
            "total": len(final_list),
            "succeeded": ok_cnt,
            "failed": len(final_list) - ok_cnt,
            "workers_used": workers,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "results": final_list,
        }

    def get_router_summary(self) -> Dict[str, Any]:
        """Memulangkan ringkasan keseluruhan seni bina F01–F13."""
        return {
            "module": "F13_hf_mini_pipeline_router",
            "space_id": self.guard.space_id,
            "vault_repo": self.guard.vault_repo,
            "supported_style_modes": SUPPORTED_STYLE_MODES,
            "max_client_batch_workers": MAX_CLIENT_BATCH_WORKERS,
            "connected_modules": [
                "F01_hf_mini_space_guard",
                "F02_hf_qwen35_llm_engine",
                "F03_hf_qwen35_vlm_auditor",
                "F04_hf_flux2_klein_t2i_engine",
                "F05_hf_flux2_pixelart_lora_engine",
                "F06_hf_flux2_comic_lora_engine",
                "F07_hf_flux2_consistency_lora_engine",
                "F08_hf_flux2_pose_refcontrol_engine",
                "F09_hf_realesrgan_photo_upscaler",
                "F10_hf_ultrasharp_detail_upscaler",
                "F11_hf_realesrgan_anime_upscaler",
                "F12_hf_stock_commercial_packager",
                "F13_hf_mini_pipeline_router",
                "F14_hf_flux2_outpaint_lora_engine",
                "F15_hf_flux2_object_remove_lora_engine",
                "F16_hf_flux2_zoom_lora_engine",
                "F17_hf_flux2_animestyle_lora_engine",
                "F18_hf_flux2_spritesheet_lora_engine",
                "F19_hf_flux2_doodle_lora_engine",
                "F20_hf_rmbg2_bg_remover",
                "F21_hf_birefnet_cutout_engine",
                "F22_hf_dwpose_extractor",
                "F23_hf_depth_anything_v2_extractor",
            ],
            "total_connected_modules": 23,
            "hf_token_configured": bool(self.guard.hf_token),
        }


# [PENANDA FUNGSI: F13_03_SINGLETON_DAN_HELPER_IMPORT]
_DEFAULT_MINI_ROUTER: Optional[MiniEnginePipelineRouter] = None


def get_mini_pipeline_router() -> MiniEnginePipelineRouter:
    global _DEFAULT_MINI_ROUTER
    if _DEFAULT_MINI_ROUTER is None:
        _DEFAULT_MINI_ROUTER = MiniEnginePipelineRouter()
    return _DEFAULT_MINI_ROUTER


def mini_run_stock_pipeline(
    prompt: str,
    output_path: str | Path,
    preview_path: Optional[str | Path] = None,
    style_mode: str = "BASE",
    aspect_ratio: str = "3:2",
    enable_vlm_audit: bool = True,
    enable_upscale_package: bool = True,
    title: str = "",
    description: str = "",
    keywords: Optional[List[str]] = None,
) -> Dict[str, Any]:
    return get_mini_pipeline_router().run_single_asset_pipeline(
        prompt=prompt,
        output_path=output_path,
        preview_path=preview_path,
        style_mode=style_mode,
        aspect_ratio=aspect_ratio,
        enable_vlm_audit=enable_vlm_audit,
        enable_upscale_package=enable_upscale_package,
        title=title,
        description=description,
        keywords=keywords,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="F13: Penghala Saluran Paip Bersepadu Mini-Engine (F01-F13)")
    parser.add_argument("--dry-run", action="store_true", help="Papar ringkasan keseluruhan modul F01-F13.")
    args = parser.parse_args()
    print(json.dumps(get_mini_pipeline_router().get_router_summary(), indent=2, ensure_ascii=False))
