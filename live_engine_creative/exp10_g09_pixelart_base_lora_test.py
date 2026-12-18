#!/usr/bin/env python3
# ==============================================================================
# EXP10: Ujian 10 Gambar Base + LoRA Pixel Art (Tanpa Upscale)
# Guna semula VLM & LLM daripada G09 + FLUX dari G04 -> Kompres ke temp/
# ==============================================================================
from __future__ import annotations

import inspect
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENGINE_DIR = PROJECT_ROOT / "live_engine_creative"
for _p in (str(PROJECT_ROOT), str(ENGINE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core_mini_engine.F01_hf_mini_space_guard import unload_mini_space_ram
from G01_ss_www_session_harvester import harvest_reference_images
from G04_flux_lora_upscale_renderer import FLUX_COMPACT_RATIOS, get_mini_flux_base_engine
from G08_pexels_fallback_harvester import harvest_pexels_fallback_images
from G09_pixelart_creative_engine import (
    load_pixelart_keywords,
    run_g09_llm_restyle,
    run_g09_vlm_500,
)

TARGET_COUNT = 10
BASE_DIR = PROJECT_ROOT / "temp" / "exp10_base"
COMP_DIR = PROJECT_ROOT / "temp" / "exp10_compressed"
SUMMARY_JSON = PROJECT_ROOT / "temp" / "exp10_summary.json"
PIXELART_LORA_FILE = "flux2-klein-4B_pixelart_lora.safetensors"


def _log(msg: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"{ts} EXP10 {msg}", flush=True)


def _compress_for_review(src_png: Path, dst_jpg: Path, max_dim: int = 1024, quality: int = 75) -> float:
    with Image.open(src_png) as im:
        rgb = im.convert("RGB")
        rgb.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
        rgb.save(dst_jpg, format="JPEG", quality=quality, optimize=True)
    return round(dst_jpg.stat().st_size / 1024.0, 1)


def main() -> None:
    BASE_DIR.mkdir(parents=True, exist_ok=True)
    COMP_DIR.mkdir(parents=True, exist_ok=True)

    keywords = load_pixelart_keywords()
    kw_pool = list(dict.fromkeys(keywords)) if keywords else ["pixel art cozy coffee shop interior"]
    random.shuffle(kw_pool)

    # 1. Tuai calon rujukan (G01 hingga 3 kata kunci -> fallback G08)
    sources: List[Dict[str, Any]] = []
    chosen_kw = kw_pool[0]
    for idx, kw in enumerate(kw_pool[:3], start=1):
        try:
            g01 = harvest_reference_images(keyword=kw, limit=TARGET_COUNT, headless=True)
            found = list(g01.get("items") or g01.get("sources") or [])
            if found:
                chosen_kw = kw
                sources = found
                _log(f"G01 berjaya ({idx}/3): '{kw}' -> {len(sources)} calon")
                break
        except Exception as exc:
            _log(f"G01 cubaan {idx}/3 gagal ({exc})")
        time.sleep(2)

    if not sources:
        _log(f"Beralih ke Pexels fallback (G08) untuk '{chosen_kw}'...")
        g08 = harvest_pexels_fallback_images(keyword=chosen_kw, limit=TARGET_COUNT, per_page=80)
        sources = list(g08.get("items") or g08.get("sources") or [])

    if not sources:
        _log("GAGAL: Tiada imej rujukan ditemui dari G01/G08.")
        raise SystemExit(1)

    flux = get_mini_flux_base_engine()
    sig_params = inspect.signature(flux.generate_image).parameters
    results: List[Dict[str, Any]] = []
    recent_titles: List[str] = []

    try:
        for i, src in enumerate(sources, start=1):
            if len(results) >= TARGET_COUNT:
                break
            src_path = Path(str(src.get("local_image_path") or src.get("local_path") or src.get("image_path") or ""))
            if not src_path.exists():
                continue

            idx_num = len(results) + 1
            asset_id = f"exp10_{idx_num:02d}"
            _log(f"--- [{idx_num}/{TARGET_COUNT}] {asset_id} (ref={src_path.name}) ---")

            # VLM (G09)
            vlm_data = run_g09_vlm_500(src_path)
            if not vlm_data.get("ok"):
                _log(f"  [VLM GAGAL] {vlm_data.get('error')}")
                continue

            # LLM (G09)
            g03_item = run_g09_llm_restyle(
                src={**src, "theme_keyword": src.get("theme_keyword") or chosen_kw},
                vlm_data=vlm_data,
                recent_titles=recent_titles,
                recent_vectors=[],
            )
            if not g03_item.get("ok"):
                _log(f"  [LLM GAGAL] {g03_item.get('error')}")
                continue

            ratio = str(g03_item.get("suggested_aspect_ratio") or "16:9")
            if ratio not in FLUX_COMPACT_RATIOS:
                ratio = "16:9"
            r_cfg = FLUX_COMPACT_RATIOS[ratio]

            prompt_en = str(g03_item.get("final_prompt_en") or "").strip()
            title_en = str(g03_item.get("title_en") or asset_id).strip()
            base_png = BASE_DIR / f"{asset_id}_base.png"
            comp_jpg = COMP_DIR / f"{asset_id}_base.jpg"

            flux_kwargs: Dict[str, Any] = {
                "prompt": prompt_en,
                "negative_prompt": str(g03_item.get("negative_prompt_en") or ""),
                "output_path": base_png,
                "aspect_ratio": ratio,
                "steps": 4,
                "cfg_scale": 1.0,
                "loras": [{"filename": PIXELART_LORA_FILE, "weight": 0.85}],
                "output_format": "PNG",
                "task_tag": f"EXP10_{asset_id}",
            }
            if "width" in sig_params and "height" in sig_params:
                flux_kwargs["width"] = int(r_cfg["flux_w"])
                flux_kwargs["height"] = int(r_cfg["flux_h"])

            render_mode = str(vlm_data.get("render_mode") or "T2I").upper()
            if render_mode == "I2I" and "init_image_path" in sig_params:
                flux_kwargs["init_image_path"] = str(src_path)
                flux_kwargs["strength"] = 0.68
                flux_kwargs["steps"] = 6

            gen_res = flux.generate_image(**flux_kwargs)
            if not gen_res.get("ok") or not base_png.exists():
                _log(f"  [FLUX GAGAL] {gen_res.get('error')}")
                continue

            comp_kb = _compress_for_review(base_png, comp_jpg)
            recent_titles.append(title_en)
            results.append(
                {
                    "asset_id": asset_id,
                    "title_en": title_en,
                    "theme_keyword": src.get("theme_keyword") or chosen_kw,
                    "render_mode": render_mode,
                    "ratio": ratio,
                    "base_dims": f"{r_cfg['flux_w']}x{r_cfg['flux_h']}",
                    "base_png": str(base_png),
                    "compressed_jpg": str(comp_jpg),
                    "compressed_kb": comp_kb,
                    "vlm_summary": vlm_data.get("scene_summary", ""),
                    "final_prompt_en": prompt_en,
                }
            )
            _log(f"  OK | {comp_jpg.name} ({comp_kb} KB) | {title_en}")
    finally:
        try:
            unload_mini_space_ram()
        except Exception:
            pass

    SUMMARY_JSON.write_text(
        json.dumps({"ok": True, "count": len(results), "items": results}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    _log(f"Selesai EXP10: {len(results)}/{TARGET_COUNT} gambar -> {COMP_DIR}")
    _log(f"Ringkasan JSON -> {SUMMARY_JSON}")


if __name__ == "__main__":
    main()
