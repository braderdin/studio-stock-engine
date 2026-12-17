#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE (EXP07)
# FAIL  : /home/braderdin/studio-stock-engine/exp/exp07_creative_text_lora_test.py
# FUNGSI:
#   Ujian khas 5 gambar hujung-ke-hujung ringan (TANPA upscale / ONNX / Telegram / DB):
#     1. G01 (headless=True) : Tuai 1 imej rujukan per tema daripada shutterstock.com
#     2. G02 (VLM 512px)     : Terjemahan visual penuh tanpa pemotongan
#     3. G03 (LLM F02)       : Olahan idea & gaya baharu (1 reka bentuk fokus, teks kemas)
#     4. F04 (Base FLUX)     : Jana base image SAHAJA + bandingkan 5 tetapan LoRA:
#                              NONE, comic, koni_animestyle, scribbly-doodle, pixelart
#     5. Salinan ringan      : Simpan `_gemini.jpg` (maks 640px) & laporan `.json` lengkap
# ==============================================================================

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image
from rich.console import Console

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENGINE_DIR = PROJECT_ROOT / "live_engine_creative"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from core_mini_engine.F01_hf_mini_space_guard import unload_mini_space_ram
from core_mini_engine.F04_hf_flux2_klein_t2i_engine import get_mini_flux_base_engine
from live_engine_creative.G01_ss_www_session_harvester import harvest_reference_images
from live_engine_creative.G02_vlm_scene_translator import translate_reference_image
from live_engine_creative.G03_llm_creative_restyle import restyle_from_vlm_item
from live_engine_creative.G04_flux_lora_upscale_renderer import LORA_REGISTRY

OUT_DIR = PROJECT_ROOT / "temp" / "exp07_creative_text_lora"
REPORT_JSON = OUT_DIR / "exp07_report.json"

DEFAULT_TEST_PLAN: List[Dict[str, Optional[str]]] = [
    {"keyword": "happy holidays", "lora": None, "ratio": "3:2"},
    {"keyword": "merry christmas", "lora": "comic", "ratio": "16:9"},
    {"keyword": "christmas tree", "lora": "koni_animestyle", "ratio": "1:1"},
    {"keyword": "snowflakes", "lora": "scribbly-doodle", "ratio": "3:2"},
    {"keyword": "happy new year", "lora": "pixelart", "ratio": "16:9"},
]

console = Console()


# [PENANDA FUNGSI: EXP07_01_UTILITI_LOG_DAN_PRATONTON]
def log_exp(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    console.print(f"[dim]{ts}[/dim] [bold cyan]EXP07[/bold cyan] {msg}")


def _make_gemini_preview(src_path: Path, dst_path: Path, max_dim: int = 640, quality: int = 82) -> Dict[str, Any]:
    with Image.open(src_path) as im:
        rgb = im.convert("RGB")
        rgb.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        rgb.save(dst_path, format="JPEG", quality=quality, optimize=True)
        w, h = rgb.size
    size_kb = round(dst_path.stat().st_size / 1024.0, 2)
    return {"path": str(dst_path), "dimensions": f"{w}x{h}", "size_kb": size_kb}


# [PENANDA FUNGSI: EXP07_02_PELAKSANAAN_5_UJIAN_BASE_DAN_LORA]
def run_exp07(
    *,
    count: int = 5,
    steps: int = 4,
    no_unload: bool = False,
    dry_run: bool = False,
) -> Dict[str, Any]:
    t_all = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plan = DEFAULT_TEST_PLAN[: max(1, min(len(DEFAULT_TEST_PLAN), int(count)))]

    if dry_run:
        return {
            "ok": True,
            "experiment": "exp07_creative_text_lora_test",
            "mode": "DRY_RUN",
            "output_dir": str(OUT_DIR),
            "report_json": str(REPORT_JSON),
            "steps": int(steps),
            "heavy_models_disabled": ["upscale_4x", "onnx", "telegram_upload", "sqlite_db_write"],
            "test_plan": plan,
        }

    flux = get_mini_flux_base_engine()
    results: List[Dict[str, Any]] = []
    passed = 0

    for idx, slot in enumerate(plan, start=1):
        kw = str(slot["keyword"])
        lora_key = slot["lora"]
        forced_ratio = str(slot["ratio"])
        t_item = time.perf_counter()
        log_exp(f"=== Ujian [{idx}/{len(plan)}] tema='{kw}' | LoRA={lora_key or 'BASE_NONE'} | ratio={forced_ratio} ===")

        entry: Dict[str, Any] = {
            "index": idx,
            "keyword": kw,
            "lora_tested": lora_key or "NONE",
            "ratio_used": forced_ratio,
            "started_at_utc": datetime.now(timezone.utc).isoformat(),
            "timings_sec": {},
            "ok": False,
        }

        try:
            # 1. G01 — Tuai 1 sumber (headless=True)
            t1 = time.perf_counter()
            g01_res = harvest_reference_images(keyword=kw, limit=1, headless=True)
            entry["timings_sec"]["g01_harvest"] = round(time.perf_counter() - t1, 2)
            items = g01_res.get("items") or []
            if not g01_res.get("ok") or not items:
                entry["error"] = f"G01 gagal: {g01_res.get('error') or 'tiada imej ditemui'}"
                results.append(entry)
                continue

            src = items[0]
            src_img = Path(str(src["local_image_path"]))
            src_preview = OUT_DIR / f"exp07_{idx:02d}_{lora_key or 'base'}_source_gemini.jpg"
            src_prev_info = _make_gemini_preview(src_img, src_preview)
            entry["source"] = {
                "source_id": src.get("source_id"),
                "source_alt": src.get("source_alt"),
                "local_image_path": str(src_img),
                "preview_gemini": src_prev_info,
            }

            # 2. G02 — VLM 512px penuh
            t2 = time.perf_counter()
            g02_res = translate_reference_image(
                image_path=src_img,
                source_meta=src,
                image_index=idx,
                total_images=len(plan),
            )
            entry["timings_sec"]["g02_vlm_512px"] = round(time.perf_counter() - t2, 2)
            if not g02_res.get("ok"):
                entry["error"] = f"G02 gagal: {g02_res.get('error')}"
                results.append(entry)
                continue

            entry["vlm"] = {
                "word_count": g02_res.get("word_count"),
                "style_category": g02_res.get("style_category"),
                "detected_greeting_text": g02_res.get("detected_greeting_text"),
                "detected_signmarks": g02_res.get("detected_signmarks"),
                "has_realistic_human": g02_res.get("has_realistic_human"),
                "vlm_full_notes": g02_res.get("vlm_full_notes"),
            }

            # 3. G03 — LLM restyle (tanpa vector untuk ujian bersih)
            t3 = time.perf_counter()
            g03_res = restyle_from_vlm_item(g02_res, use_vector_enrich=False)
            entry["timings_sec"]["g03_llm_restyle"] = round(time.perf_counter() - t3, 2)
            if not g03_res.get("ok"):
                entry["error"] = f"G03 gagal: {g03_res.get('error')}"
                results.append(entry)
                continue

            entry["llm"] = {
                "title_en": g03_res.get("title_en"),
                "style_family": g03_res.get("style_family"),
                "kept_greeting_text": g03_res.get("kept_greeting_text"),
                "stripped_signmark": g03_res.get("stripped_signmark"),
                "recommended_loras_by_llm": g03_res.get("recommended_loras"),
                "recommended_upscaler": g03_res.get("recommended_upscaler"),
                "final_prompt_en": g03_res.get("final_prompt_en"),
                "negative_prompt_en": g03_res.get("negative_prompt_en"),
                "json_attempts": g03_res.get("json_attempts"),
            }

            # 4. F04 — Jana base image SAHAJA dengan LoRA paksa ikut pelan ujian
            loras_payload: Optional[List[Dict[str, Any]]] = None
            if lora_key and lora_key in LORA_REGISTRY:
                spec = LORA_REGISTRY[lora_key]
                loras_payload = [{
                    "name": spec["filename"],
                    "alias": spec["alias"],
                    "weight": float(spec["default_weight"]),
                }]

            base_png = OUT_DIR / f"exp07_{idx:02d}_{lora_key or 'base'}_full.png"
            t4 = time.perf_counter()
            gen_res = flux.generate_image(
                prompt=str(g03_res["final_prompt_en"]),
                negative_prompt=str(g03_res["negative_prompt_en"]),
                output_path=base_png,
                aspect_ratio=forced_ratio,
                steps=steps,
                cfg_scale=1.0,
                loras=loras_payload,
                output_format="PNG",
                task_tag=f"EXP07_{idx:02d}_{lora_key or 'BASE'}",
            )
            entry["timings_sec"]["f04_flux_base"] = round(time.perf_counter() - t4, 2)
            if not gen_res.get("ok"):
                entry["error"] = f"F04 gagal: {gen_res.get('error')}"
                results.append(entry)
                continue

            gen_preview = OUT_DIR / f"exp07_{idx:02d}_{lora_key or 'base'}_gemini.jpg"
            gen_prev_info = _make_gemini_preview(base_png, gen_preview)

            entry["output"] = {
                "full_png_path": str(base_png),
                "dimensions": gen_res.get("dimensions"),
                "seed": gen_res.get("seed"),
                "file_size_kb": round(float(gen_res.get("file_size_bytes") or 0) / 1024.0, 2),
                "preview_gemini": gen_prev_info,
            }
            entry["ok"] = True
            passed += 1
            log_exp(
                f"LULUS [{idx}/{len(plan)}] {lora_key or 'BASE'} -> {gen_prev_info['path']} "
                f"({gen_prev_info['size_kb']} KB | jumlah={time.perf_counter() - t_item:.2f}s)"
            )
        except Exception as exc:
            entry["error"] = str(exc)

        entry["timings_sec"]["item_total"] = round(time.perf_counter() - t_item, 2)
        entry["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        results.append(entry)

    unload_info: Optional[Dict[str, Any]] = None
    if not no_unload:
        log_exp("Menyahmuat RAM melahu HF Space (/unload)...")
        unload_info = unload_mini_space_ram()

    report: Dict[str, Any] = {
        "ok": passed > 0,
        "experiment": "exp07_creative_text_lora_test",
        "passed_count": passed,
        "total_planned": len(plan),
        "total_elapsed_sec": round(time.perf_counter() - t_all, 2),
        "output_dir": str(OUT_DIR),
        "report_json": str(REPORT_JSON),
        "space_unload": {
            "ok": unload_info.get("ok") if unload_info else None,
            "ram_used_gb": unload_info.get("ram_used_gb") if unload_info else None,
            "ram_free_gb": unload_info.get("ram_free_gb") if unload_info else None,
        },
        "items": results,
    }
    REPORT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    log_exp(f"SELESAI EXP07: {passed}/{len(plan)} lulus ({report['total_elapsed_sec']}s) -> {REPORT_JSON}")
    return report


# [PENANDA FUNGSI: EXP07_03_CLI_DAN_DRY_RUN]
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="EXP07: Ujian 5 Gambar Base + LoRA Comparison (Tiada Upscale/ONNX/DB)")
    parser.add_argument("--dry-run", action="store_true", help="Semak pelan 5 ujian tanpa memanggil HF Space.")
    parser.add_argument("--count", type=int, default=5, help="Bilangan gambar ujian (1-5).")
    parser.add_argument("--steps", type=int, default=4, help="Bilangan langkah FLUX.2.")
    parser.add_argument("--no-unload", action="store_true", help="Jangan panggil /unload selepas siap.")
    args = parser.parse_args()

    out = run_exp07(
        count=args.count,
        steps=args.steps,
        no_unload=args.no_unload,
        dry_run=args.dry_run,
    )
    print(json.dumps(out, indent=2, ensure_ascii=False))
