#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE - PENANDA ARAS PENUH 13 MODUL MINI-ENGINE (EXP05)
# LOKASI: /home/braderdin/studio-stock-engine/exp/exp05_mini_engine_13mod_benchmark.py
#
# FUNGSI TERAS:
# 1. Mengimport kesemua 13 modul pakar daripada `core_mini_engine/` (`F01`–`F13`).
# 2. Menjalankan ujian penanda aras berfasa dengan paparan `rich` bertemakan
#    cap masa (`timestamp`) dan masa pemprosesan (`elapsed_sec`):
#    - Fasa 1 (`F01`): Semakan kesihatan Space, pengesahan cache 14 model & RAM 10 GB.
#    - Fasa 2 (`F02`): Ujian LLM No-Thinking, Thinking, JSON Strict & 4 panggilan serentak.
#    - Fasa 3 (`F04`–`F08`): Ujian FLUX.2-klein-4B Q8_0 (2 serentak Base T2I, Base I2I,
#      PixelArt LoRA, Comic LoRA, Consistency LoRA, dan Pose RefControl LoRA).
#    - Fasa 4 (`F03`): Ujian VLM OCR & Audit Kualiti Stok (tunggal & 3 panggilan serentak).
#    - Fasa 5 (`F09`–`F12`): Ujian 4x Upscaler (2 serentak RealESRGAN Photo & UltraSharp,
#      Anime 6B `.safetensors` & `.pth`), Pembungkus Komersial 300 DPI >= 4 MP, serta
#      ukuran persamaan struktur (`dHash 64-bit`) & ketepatan piksel base vs upscale.
#    - Fasa 6 (`F13` + `F01`): Ujian Penghala Paip Hujung-ke-Hujung & semakan `/unload`
#      untuk mengesahkan RAM melahu kembali bersih.
# 3. Menyimpan maksimum 4 fail `.json` laporan di `temp/` bersama gambar base,
#    gambar upscale 4x, dan salinan JPEG ringan versi Gemini (`exp05_*_gemini.jpg`).
# ==============================================================================

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Import kesemua 13 modul daripada core_mini_engine/
from core_mini_engine.F01_hf_mini_space_guard import get_mini_space_guard
from core_mini_engine.F02_hf_qwen35_llm_engine import get_mini_llm_engine
from core_mini_engine.F03_hf_qwen35_vlm_auditor import get_mini_vlm_auditor
from core_mini_engine.F04_hf_flux2_klein_t2i_engine import get_mini_flux_base_engine
from core_mini_engine.F05_hf_flux2_pixelart_lora_engine import get_mini_pixelart_engine
from core_mini_engine.F06_hf_flux2_comic_lora_engine import get_mini_comic_engine
from core_mini_engine.F07_hf_flux2_consistency_lora_engine import get_mini_consistency_engine
from core_mini_engine.F08_hf_flux2_pose_refcontrol_engine import get_mini_pose_refcontrol_engine
from core_mini_engine.F09_hf_realesrgan_photo_upscaler import get_mini_photo_upscaler
from core_mini_engine.F10_hf_ultrasharp_detail_upscaler import get_mini_ultrasharp_upscaler
from core_mini_engine.F11_hf_realesrgan_anime_upscaler import get_mini_anime_upscaler
from core_mini_engine.F12_hf_stock_commercial_packager import get_mini_stock_packager
from core_mini_engine.F13_hf_mini_pipeline_router import get_mini_pipeline_router

PROMPTS_DIR = PROJECT_ROOT / "exp" / "prompts"
PROMPT_FILE_LLM_VLM = PROMPTS_DIR / "exp05_llm_vlm_prompts.txt"
PROMPT_FILE_FLUX_STYLE = PROMPTS_DIR / "exp05_flux_style_prompts.txt"
TEMP_DIR = PROJECT_ROOT / "temp"

# Maksimum 4 fail .json output di temp/
JSON_OUT_01_SPACE_LLM_VLM = TEMP_DIR / "exp05_01_space_llm_vlm.json"
JSON_OUT_02_FLUX_LORAS = TEMP_DIR / "exp05_02_flux_models_loras.json"
JSON_OUT_03_UPSCALERS_PKG = TEMP_DIR / "exp05_03_upscalers_packager.json"
JSON_OUT_04_FULL_SUMMARY = TEMP_DIR / "exp05_04_full_benchmark_summary.json"

console = Console()


# [PENANDA FUNGSI: EXP05_01_UTILITI_LOG_PROM_DAN_PERBANDINGAN_IMEJ]
def log_exp05(stage: str, msg: str, elapsed: Optional[float] = None) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    dur = f" [bold yellow]({elapsed:.2f}s)[/bold yellow]" if elapsed is not None else ""
    console.print(
        f"[dim][{ts}][/dim] [bold cyan][EXP05::{stage}][/bold cyan] {msg}{dur}",
        highlight=False,
    )


def load_prompt_table(txt_path: Path) -> Dict[str, Dict[str, str]]:
    if not txt_path.exists():
        raise FileNotFoundError(f"Fail prom tidak ditemui: {txt_path}")
    records: Dict[str, Dict[str, str]] = {}
    for raw_line in txt_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) == 3:
            records[parts[0]] = {"mode": parts[1], "prompt": parts[2]}
        elif len(parts) >= 4:
            records[parts[0]] = {"style": parts[1], "ratio": parts[2], "prompt": parts[3]}
    return records


def build_gemini_preview_copy(src_img: Path, dst_jpg: Path, max_dim: int = 960, quality: int = 84) -> float:
    """Menjana salinan JPEG ringan (< 350 KB) supaya mudah dikongsikan kepada Gemini."""
    dst_jpg.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src_img) as im:
        rgb = im.convert("RGB")
        if max(rgb.size) > max_dim:
            rgb.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
        rgb.save(dst_jpg, format="JPEG", quality=quality, optimize=True)
    return round(dst_jpg.stat().st_size / 1024.0, 1)


def compare_base_and_upscaled(base_path: Path, upscaled_path: Path) -> Dict[str, Any]:
    """Mengira persamaan struktur (dHash 64-bit) & ketepatan piksel antara imej base dan upscale 4x."""
    with Image.open(base_path) as im_b, Image.open(upscaled_path) as im_u:
        rgb_b = im_b.convert("RGB")
        rgb_u = im_u.convert("RGB")
        bw, bh = rgb_b.size
        uw, uh = rgb_u.size

        u_resized = rgb_u.resize((bw, bh), Image.Resampling.LANCZOS)
        arr_b = np.asarray(rgb_b, dtype=np.float32)
        arr_u = np.asarray(u_resized, dtype=np.float32)

        mad = float(np.mean(np.abs(arr_b - arr_u)))
        pixel_fidelity_pct = round(max(0.0, 100.0 - (mad / 255.0) * 100.0), 2)

        def _dhash(img: Image.Image) -> str:
            g = img.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
            px = list(g.getdata())
            bits: List[str] = []
            for r in range(8):
                off = r * 9
                for c in range(8):
                    bits.append("1" if px[off + c] > px[off + c + 1] else "0")
            return "".join(bits)

        b_bits = _dhash(rgb_b)
        u_bits = _dhash(rgb_u)
        hamming = sum(1 for a, b in zip(b_bits, u_bits) if a != b)
        struct_match_pct = round(((64 - hamming) / 64.0) * 100.0, 2)

    return {
        "base_dims": f"{bw}x{bh}",
        "upscaled_dims": f"{uw}x{uh}",
        "structure_match_pct": struct_match_pct,
        "pixel_fidelity_pct": pixel_fidelity_pct,
        "hamming_distance_64bit": hamming,
    }


def cleanup_previous_exp05_artifacts() -> None:
    """Membersihkan fail output lama `exp05_*` di `temp/` sebelum ujian bermula."""
    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    for old_f in TEMP_DIR.glob("exp05_*"):
        if old_f.is_file():
            old_f.unlink(missing_ok=True)


# [PENANDA FUNGSI: EXP05_02_PENANDA_ARAS_UTAMA_13_MODUL]
def run_exp05_benchmark(
    llm_concurrent: int = 4,
    vlm_concurrent: int = 3,
    heavy_concurrent: int = 2,
) -> Dict[str, Any]:
    t_suite_start = time.perf_counter()
    cleanup_previous_exp05_artifacts()

    llm_vlm_prompts = load_prompt_table(PROMPT_FILE_LLM_VLM)
    flux_prompts = load_prompt_table(PROMPT_FILE_FLUX_STYLE)

    guard = get_mini_space_guard()
    llm_eng = get_mini_llm_engine()
    vlm_aud = get_mini_vlm_auditor()
    flux_base = get_mini_flux_base_engine()
    flux_pixel = get_mini_pixelart_engine()
    flux_comic = get_mini_comic_engine()
    flux_consist = get_mini_consistency_engine()
    flux_pose = get_mini_pose_refcontrol_engine()
    up_photo = get_mini_photo_upscaler()
    up_ultra = get_mini_ultrasharp_upscaler()
    up_anime = get_mini_anime_upscaler()
    packager = get_mini_stock_packager()
    router = get_mini_pipeline_router()

    benchmark_rows: List[Dict[str, Any]] = []

    console.print(
        Panel.fit(
            "[bold cyan]STUDIO-STOCK-ENGINE :: PENANDA ARAS 13 MODUL MINI-ENGINE (EXP05)[/bold cyan]\n"
            f"Space Sasaran : [bold green]{guard.space_id}[/bold green] (14 Model Vault)\n"
            f"Konkurensi    : LLM=[bold]{llm_concurrent}x[/bold] | VLM=[bold]{vlm_concurrent}x[/bold] | "
            f"FLUX/Upscale=[bold]{heavy_concurrent}x[/bold]\n"
            f"Output Temp   : [bold]{TEMP_DIR}[/bold] (Maks 4 JSON + Base + Upscale + Versi Gemini)",
            border_style="cyan",
        )
    )

    # --------------------------------------------------------------------------
    # FASA 1: F01 SPACE GUARD & PENGESAHAN 14 MODEL + PENAMPAN 10 GB RAM
    # --------------------------------------------------------------------------
    log_exp05("FASA-1", "Menyemak /health & kesediaan 14 model pada braderdin007/mini-engine (F01)...")
    t_f1 = time.perf_counter()
    health_before = guard.check_health(use_cache_sec=0.0)
    f1_sec = round(time.perf_counter() - t_f1, 2)
    if not health_before.get("ok") or not health_before.get("all_14_models_ready"):
        raise RuntimeError(f"Space mini-engine belum bersedia: {health_before}")

    benchmark_rows.append({
        "module": "F01_hf_mini_space_guard",
        "test_case": "Health Check & 14-Model Cache Audit",
        "concurrency": 1,
        "ok": True,
        "elapsed_sec": f1_sec,
        "detail": (
            f"Cached={health_before['total_models_cached']}/14 | "
            f"RAM Free={health_before['ram_free_gb']} GB (>= {health_before['safe_min_free_ram_gb']} GB)"
        ),
    })
    log_exp05(
        "FASA-1",
        f"F01 OK | 14/14 model sedia | RAM Bebas={health_before['ram_free_gb']} GB",
        elapsed=f1_sec,
    )

    # --------------------------------------------------------------------------
    # FASA 2: F02 QWEN3.5-4B LLM (NO-THINKING, THINKING, JSON STRICT & 4x CONCURRENT)
    # --------------------------------------------------------------------------
    log_exp05("FASA-2", "Menguji F02 LLM: Mod Pantas (No-Thinking), Mod Thinking & JSON Strict...")
    t_llm_fast = time.perf_counter()
    res_llm_fast = llm_eng.generate_stateless(
        user_prompt=llm_vlm_prompts["LLM_FAST_01"]["prompt"],
        mood_code="M3_FAKTA_KETAT",
        max_tokens=256,
        enable_thinking=False,
        task_tag="EXP05_LLM_NO_THINK",
    )
    sec_llm_fast = round(time.perf_counter() - t_llm_fast, 2)
    tok_s_fast = round(res_llm_fast.get("completion_tokens", 0) / max(0.1, sec_llm_fast), 2)
    benchmark_rows.append({
        "module": "F02_hf_qwen35_llm_engine",
        "test_case": "Single-Turn No-Thinking (Pantas)",
        "concurrency": 1,
        "ok": bool(res_llm_fast.get("ok")),
        "elapsed_sec": sec_llm_fast,
        "detail": f"Tokens={res_llm_fast.get('completion_tokens', 0)} (~{tok_s_fast} tok/s)",
    })
    log_exp05("FASA-2", f"LLM No-Thinking selesai | ~{tok_s_fast} tok/s", elapsed=sec_llm_fast)

    t_llm_think = time.perf_counter()
    res_llm_think = llm_eng.generate_stateless(
        user_prompt=llm_vlm_prompts["LLM_THINK_01"]["prompt"],
        mood_code="M2_ANALISIS_TEPAT",
        max_tokens=1600,
        enable_thinking=True,
        task_tag="EXP05_LLM_THINK",
    )
    sec_llm_think = round(time.perf_counter() - t_llm_think, 2)
    benchmark_rows.append({
        "module": "F02_hf_qwen35_llm_engine",
        "test_case": "Single-Turn Thinking Mode",
        "concurrency": 1,
        "ok": bool(res_llm_think.get("ok")),
        "elapsed_sec": sec_llm_think,
        "detail": f"Tokens={res_llm_think.get('completion_tokens', 0)}",
    })
    log_exp05("FASA-2", "LLM Thinking Mode selesai", elapsed=sec_llm_think)

    t_llm_json = time.perf_counter()
    res_llm_json = llm_eng.generate_json_strict(
        user_prompt=llm_vlm_prompts["LLM_JSON_01"]["prompt"],
        mood_code="M1_JSON_METADATA",
        max_tokens=512,
        enable_thinking=False,
        task_tag="EXP05_LLM_JSON",
    )
    sec_llm_json = round(time.perf_counter() - t_llm_json, 2)
    benchmark_rows.append({
        "module": "F02_hf_qwen35_llm_engine",
        "test_case": "JSON Strict Schema Validation",
        "concurrency": 1,
        "ok": bool(res_llm_json.get("ok")),
        "elapsed_sec": sec_llm_json,
        "detail": f"Valid JSON keys={list(res_llm_json['data'].keys()) if isinstance(res_llm_json.get('data'), dict) else 'ERR'}",
    })
    log_exp05("FASA-2", "LLM JSON Strict selesai", elapsed=sec_llm_json)

    # Ujian konkurensi ringan LLM (4 panggilan serentak)
    log_exp05("FASA-2", f"Menjalankan ujian konkurensi LLM ({llm_concurrent} panggilan serentak)...")
    llm_batch_inputs = [
        llm_vlm_prompts["LLM_FAST_01"]["prompt"],
        llm_vlm_prompts["LLM_FAST_02"]["prompt"],
        llm_vlm_prompts["LLM_THINK_02"]["prompt"],
        llm_vlm_prompts["LLM_FAST_02"]["prompt"],
    ][:llm_concurrent]
    t_llm_conc = time.perf_counter()
    llm_conc_results: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=llm_concurrent) as pool:
        futs = [
            pool.submit(
                llm_eng.generate_stateless,
                user_prompt=p_txt,
                mood_code="M3_FAKTA_KETAT",
                max_tokens=300,
                enable_thinking=False,
                task_tag=f"EXP05_LLM_CONC_{i+1}",
            )
            for i, p_txt in enumerate(llm_batch_inputs)
        ]
        for fut in as_completed(futs):
            llm_conc_results.append(fut.result())
    sec_llm_conc = round(time.perf_counter() - t_llm_conc, 2)
    llm_conc_ok = sum(1 for r in llm_conc_results if r.get("ok"))
    benchmark_rows.append({
        "module": "F02_hf_qwen35_llm_engine",
        "test_case": f"Concurrent Batch ({llm_concurrent}x Serentak)",
        "concurrency": llm_concurrent,
        "ok": llm_conc_ok == llm_concurrent,
        "elapsed_sec": sec_llm_conc,
        "detail": f"Berjaya={llm_conc_ok}/{llm_concurrent}",
    })
    log_exp05("FASA-2", f"LLM Konkurensi {llm_conc_ok}/{llm_concurrent} siap", elapsed=sec_llm_conc)

    # --------------------------------------------------------------------------
    # FASA 3: F04..F08 PENJANAAN FLUX.2-KLEIN-4B Q8_0 & 4 LORA (1-2 SERENTAK)
    # --------------------------------------------------------------------------
    log_exp05("FASA-3", f"Menguji F04 FLUX.2-klein-4B Q8_0 Base T2I ({heavy_concurrent} panggilan serentak)...")
    f04_base_01_path = TEMP_DIR / "exp05_f04_base_01.png"
    f04_base_02_path = TEMP_DIR / "exp05_f04_base_02.png"

    t_f04_conc = time.perf_counter()
    f04_jobs = [
        ("F04_BASE_01", f04_base_01_path, 102026),
        ("F04_BASE_02", f04_base_02_path, 202026),
    ][:heavy_concurrent]
    f04_results: Dict[str, Dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=heavy_concurrent) as pool:
        fut_map = {
            pool.submit(
                flux_base.generate_image,
                prompt=flux_prompts[code]["prompt"],
                output_path=out_p,
                aspect_ratio=flux_prompts[code]["ratio"],
                seed=sd,
                task_tag=f"EXP05_{code}",
            ): code
            for code, out_p, sd in f04_jobs
        }
        for fut in as_completed(fut_map):
            c = fut_map[fut]
            f04_results[c] = fut.result()
    sec_f04_conc = round(time.perf_counter() - t_f04_conc, 2)
    f04_ok_cnt = sum(1 for r in f04_results.values() if r.get("ok"))

    for code, out_p, _ in f04_jobs:
        if out_p.exists():
            build_gemini_preview_copy(out_p, TEMP_DIR / f"{out_p.stem}_gemini.jpg")

    benchmark_rows.append({
        "module": "F04_hf_flux2_klein_t2i_engine",
        "test_case": f"Base T2I Q8_0 ({len(f04_jobs)}x Serentak)",
        "concurrency": len(f04_jobs),
        "ok": f04_ok_cnt == len(f04_jobs),
        "elapsed_sec": sec_f04_conc,
        "detail": f"Berjaya={f04_ok_cnt}/{len(f04_jobs)} | 864x576 & 832x624",
    })
    log_exp05("FASA-3", f"F04 Base T2I {f04_ok_cnt}/{len(f04_jobs)} siap", elapsed=sec_f04_conc)
    if len(f04_jobs) >= 2 and not f04_base_02_path.exists():
        log_exp05("FASA-3", "Mencuba semula F04_BASE_02 secara tunggal selepas pemanasan binari...")
        retry_02 = flux_base.generate_image(
            prompt=flux_prompts["F04_BASE_02"]["prompt"],
            output_path=f04_base_02_path,
            aspect_ratio=flux_prompts["F04_BASE_02"]["ratio"],
            seed=202026,
            task_tag="EXP05_F04_BASE_02_RETRY",
        )
        f04_results["F04_BASE_02"] = retry_02
        if f04_base_02_path.exists():
            build_gemini_preview_copy(f04_base_02_path, TEMP_DIR / f"{f04_base_02_path.stem}_gemini.jpg")
            f04_ok_cnt = sum(1 for r in f04_results.values() if r.get("ok"))
            benchmark_rows[-1]["ok"] = f04_ok_cnt == len(f04_jobs)
            benchmark_rows[-1]["detail"] = f"Berjaya={f04_ok_cnt}/{len(f04_jobs)} (1 retry) | 864x576 & 832x624"

    if not f04_base_01_path.exists():
        err_details = {k: v.get("error") for k, v in f04_results.items()}
        raise RuntimeError(f"F04 Base T2I gagal menjana imej rujukan: {err_details}")

    # F04 I2I Base (menggunakan f04_base_01 sebagai input)
    log_exp05("FASA-3", "Menguji F04 FLUX.2-klein-4B Q8_0 Base I2I (Suntingan Pencahayaan)...")
    f04_i2i_path = TEMP_DIR / "exp05_f04_i2i_sunset.png"
    t_f04_i2i = time.perf_counter()
    res_f04_i2i = flux_base.generate_image(
        prompt=flux_prompts["F04_I2I_01"]["prompt"],
        output_path=f04_i2i_path,
        init_image_path=f04_base_01_path,
        strength=0.58,
        aspect_ratio="3:2",
        seed=302026,
        task_tag="EXP05_F04_I2I",
    )
    sec_f04_i2i = round(time.perf_counter() - t_f04_i2i, 2)
    if f04_i2i_path.exists():
        build_gemini_preview_copy(f04_i2i_path, TEMP_DIR / "exp05_f04_i2i_sunset_gemini.jpg")
    benchmark_rows.append({
        "module": "F04_hf_flux2_klein_t2i_engine",
        "test_case": "Base I2I Q8_0 (Strength 0.58)",
        "concurrency": 1,
        "ok": bool(res_f04_i2i.get("ok")),
        "elapsed_sec": sec_f04_i2i,
        "detail": f"Dims={res_f04_i2i.get('dimensions')}",
    })
    log_exp05("FASA-3", "F04 Base I2I selesai", elapsed=sec_f04_i2i)

    # F05 PixelArt LoRA & F06 Comic LoRA (2 serentak)
    log_exp05("FASA-3", "Menguji F05 PixelArt LoRA & F06 Comic LoRA (2 panggilan serentak)...")
    f05_pixel_path = TEMP_DIR / "exp05_f05_pixelart_base.png"
    f06_comic_path = TEMP_DIR / "exp05_f06_comic_base.png"
    t_f05_f06 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=min(2, heavy_concurrent)) as pool:
        fut_px = pool.submit(
            flux_pixel.generate_pixel_art,
            prompt=flux_prompts["F05_PIXEL_01"]["prompt"],
            output_path=f05_pixel_path,
            aspect_ratio=flux_prompts["F05_PIXEL_01"]["ratio"],
            seed=402026,
            task_tag="EXP05_F05_PIXEL",
        )
        fut_cm = pool.submit(
            flux_comic.generate_comic_illustration,
            prompt=flux_prompts["F06_COMIC_01"]["prompt"],
            output_path=f06_comic_path,
            aspect_ratio=flux_prompts["F06_COMIC_01"]["ratio"],
            seed=502026,
            task_tag="EXP05_F06_COMIC",
        )
        res_f05 = fut_px.result()
        res_f06 = fut_cm.result()
    sec_f05_f06 = round(time.perf_counter() - t_f05_f06, 2)

    if f05_pixel_path.exists():
        build_gemini_preview_copy(f05_pixel_path, TEMP_DIR / "exp05_f05_pixelart_base_gemini.jpg")
    if f06_comic_path.exists():
        build_gemini_preview_copy(f06_comic_path, TEMP_DIR / "exp05_f06_comic_base_gemini.jpg")

    benchmark_rows.append({
        "module": "F05_hf_flux2_pixelart_lora_engine",
        "test_case": "PixelArt LoRA T2I (1:1)",
        "concurrency": min(2, heavy_concurrent),
        "ok": bool(res_f05.get("ok")),
        "elapsed_sec": float(res_f05.get("elapsed_sec") or sec_f05_f06),
        "detail": f"Dims={res_f05.get('dimensions')} | LoRA={res_f05.get('primary_lora')}",
    })
    benchmark_rows.append({
        "module": "F06_hf_flux2_comic_lora_engine",
        "test_case": "Comic Illustration LoRA T2I (3:2)",
        "concurrency": min(2, heavy_concurrent),
        "ok": bool(res_f06.get("ok")),
        "elapsed_sec": float(res_f06.get("elapsed_sec") or sec_f05_f06),
        "detail": f"Dims={res_f06.get('dimensions')} | LoRA={res_f06.get('primary_lora')}",
    })
    log_exp05("FASA-3", "F05 PixelArt & F06 Comic selesai", elapsed=sec_f05_f06)

    # F07 Consistency LoRA & F08 Pose RefControl LoRA (2 serentak)
    log_exp05("FASA-3", "Menguji F07 Consistency LoRA & F08 Pose RefControl LoRA (2 panggilan serentak)...")
    f07_consist_path = TEMP_DIR / "exp05_f07_consistency.png"
    f08_pose_path = TEMP_DIR / "exp05_f08_pose_refcontrol.png"
    t_f07_f08 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=min(2, heavy_concurrent)) as pool:
        fut_con = pool.submit(
            flux_consist.generate_consistent_subject,
            prompt=flux_prompts["F07_CONSIST_01"]["prompt"],
            output_path=f07_consist_path,
            init_image_path=f04_base_01_path,
            aspect_ratio="3:2",
            seed=602026,
            task_tag="EXP05_F07_CONSIST",
        )
        fut_pose = pool.submit(
            flux_pose.generate_pose_variation,
            reference_image_path=f04_base_01_path,
            pose_prompt=flux_prompts["F08_POSE_01"]["prompt"],
            output_path=f08_pose_path,
            aspect_ratio="3:2",
            combine_consistency=True,
            seed=702026,
            task_tag="EXP05_F08_POSE",
        )
        res_f07 = fut_con.result()
        res_f08 = fut_pose.result()
    sec_f07_f08 = round(time.perf_counter() - t_f07_f08, 2)

    if f07_consist_path.exists():
        build_gemini_preview_copy(f07_consist_path, TEMP_DIR / "exp05_f07_consistency_gemini.jpg")
    if f08_pose_path.exists():
        build_gemini_preview_copy(f08_pose_path, TEMP_DIR / "exp05_f08_pose_refcontrol_gemini.jpg")

    benchmark_rows.append({
        "module": "F07_hf_flux2_consistency_lora_engine",
        "test_case": "Consistency LoRA I2I",
        "concurrency": min(2, heavy_concurrent),
        "ok": bool(res_f07.get("ok")),
        "elapsed_sec": float(res_f07.get("elapsed_sec") or sec_f07_f08),
        "detail": f"Dims={res_f07.get('dimensions')}",
    })
    benchmark_rows.append({
        "module": "F08_hf_flux2_pose_refcontrol_engine",
        "test_case": "Pose RefControl (-r) + Consist Combo",
        "concurrency": min(2, heavy_concurrent),
        "ok": bool(res_f08.get("ok")),
        "elapsed_sec": float(res_f08.get("elapsed_sec") or sec_f07_f08),
        "detail": f"Dims={res_f08.get('dimensions')} | LoRAs={res_f08.get('loras_used')}",
    })
    log_exp05("FASA-3", "F07 Consistency & F08 Pose RefControl selesai", elapsed=sec_f07_f08)

    # --------------------------------------------------------------------------
    # FASA 4: F03 QWEN3.5-4B VLM OCR & AUDIT KUALITI (TUNGGAL & 3x SERENTAK)
    # --------------------------------------------------------------------------
    log_exp05("FASA-4", f"Menguji F03 VLM OCR & Audit Kualiti Stok ({vlm_concurrent} panggilan serentak)...")
    vlm_targets = [f04_base_01_path, f05_pixel_path, f06_comic_path][:vlm_concurrent]
    t_vlm_conc = time.perf_counter()
    vlm_audit_results: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=vlm_concurrent) as pool:
        futs = [
            pool.submit(
                vlm_aud.audit_stock_image_quality,
                image_source=img_p,
                forbid_people=True,
                forbid_text_watermark=True,
                image_max_dim=384,
            )
            for img_p in vlm_targets
        ]
        for fut in as_completed(futs):
            vlm_audit_results.append(fut.result())
    sec_vlm_conc = round(time.perf_counter() - t_vlm_conc, 2)
    vlm_ok_cnt = sum(1 for r in vlm_audit_results if r.get("ok"))

    t_vlm_ocr = time.perf_counter()
    res_vlm_ocr = vlm_aud.analyze_single_image(
        image_source=f04_base_01_path,
        image_index=1,
        total_images=1,
        image_max_dim=384,
        topic_hint="Ceramic pour-over coffee on wooden table",
    )
    sec_vlm_ocr = round(time.perf_counter() - t_vlm_ocr, 2)

    benchmark_rows.append({
        "module": "F03_hf_qwen35_vlm_auditor",
        "test_case": f"Audit Kualiti Stok ({vlm_concurrent}x Serentak @384px)",
        "concurrency": vlm_concurrent,
        "ok": vlm_ok_cnt == vlm_concurrent,
        "elapsed_sec": sec_vlm_conc,
        "detail": f"Berjaya={vlm_ok_cnt}/{vlm_concurrent}",
    })
    benchmark_rows.append({
        "module": "F03_hf_qwen35_vlm_auditor",
        "test_case": "Single-Image OCR & Scene Inspector",
        "concurrency": 1,
        "ok": bool(res_vlm_ocr.get("ok")),
        "elapsed_sec": sec_vlm_ocr,
        "detail": f"Words={res_vlm_ocr.get('word_count', 0)} | Text={res_vlm_ocr.get('visible_text')}",
    })
    log_exp05("FASA-4", f"F03 VLM selesai ({vlm_ok_cnt}/{vlm_concurrent} audit + OCR)", elapsed=round(sec_vlm_conc + sec_vlm_ocr, 2))

    # --------------------------------------------------------------------------
    # FASA 5: F09..F12 UPSCALER 4X & PEMBUNGKUS KOMERSIAL 300 DPI >= 4 MP
    # --------------------------------------------------------------------------
    log_exp05("FASA-5", "Menguji F09 RealESRGAN Photo & F10 UltraSharp Detail (2 serentak 4x Upscale)...")
    f09_photo_up_path = TEMP_DIR / "exp05_f09_photo_upscaled_4x.png"
    f10_ultra_up_path = TEMP_DIR / "exp05_f10_ultrasharp_upscaled_4x.png"
    t_f09_f10 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=min(2, heavy_concurrent)) as pool:
        fut_f09 = pool.submit(
            up_photo.upscale_photo_4x,
            input_image_path=f04_base_01_path,
            output_path=f09_photo_up_path,
            tile_size=512,
            output_format="PNG",
            task_tag="EXP05_F09_PHOTO_4X",
        )
        fut_f10 = pool.submit(
            up_ultra.upscale_detail_4x,
            input_image_path=f04_base_02_path,
            output_path=f10_ultra_up_path,
            tile_size=512,
            output_format="PNG",
            task_tag="EXP05_F10_ULTRA_4X",
        )
        res_f09 = fut_f09.result()
        res_f10 = fut_f10.result()
    sec_f09_f10 = round(time.perf_counter() - t_f09_f10, 2)

    sim_f09 = compare_base_and_upscaled(f04_base_01_path, f09_photo_up_path) if f09_photo_up_path.exists() else {}
    sim_f10 = compare_base_and_upscaled(f04_base_02_path, f10_ultra_up_path) if f10_ultra_up_path.exists() else {}
    if f09_photo_up_path.exists():
        build_gemini_preview_copy(f09_photo_up_path, TEMP_DIR / "exp05_f09_photo_upscaled_4x_gemini.jpg")
    if f10_ultra_up_path.exists():
        build_gemini_preview_copy(f10_ultra_up_path, TEMP_DIR / "exp05_f10_ultrasharp_upscaled_4x_gemini.jpg")

    benchmark_rows.append({
        "module": "F09_hf_realesrgan_photo_upscaler",
        "test_case": "RealESRGAN_x4plus Photo 4x",
        "concurrency": min(2, heavy_concurrent),
        "ok": bool(res_f09.get("ok")),
        "elapsed_sec": float(res_f09.get("elapsed_sec") or sec_f09_f10),
        "detail": (
            f"{res_f09.get('output_dimensions')} ({res_f09.get('output_megapixels')} MP) | "
            f"Struktur={sim_f09.get('structure_match_pct')}%"
        ),
    })
    benchmark_rows.append({
        "module": "F10_hf_ultrasharp_detail_upscaler",
        "test_case": "4x-UltraSharp Detail 4x",
        "concurrency": min(2, heavy_concurrent),
        "ok": bool(res_f10.get("ok")),
        "elapsed_sec": float(res_f10.get("elapsed_sec") or sec_f09_f10),
        "detail": (
            f"{res_f10.get('output_dimensions')} ({res_f10.get('output_megapixels')} MP) | "
            f"Struktur={sim_f10.get('structure_match_pct')}%"
        ),
    })
    log_exp05("FASA-5", "F09 Photo & F10 UltraSharp 4x siap", elapsed=sec_f09_f10)

    # F11 Anime 6B (kedua-dua varian: safetensors ke atas PixelArt & .pth ke atas Comic)
    log_exp05("FASA-5", "Menguji F11 RealESRGAN_x4plus_anime_6B (.safetensors & .pth)...")
    f11_st_path = TEMP_DIR / "exp05_f11_pixelart_upscaled_st.png"
    f11_pth_path = TEMP_DIR / "exp05_f11_comic_upscaled_pth.png"
    t_f11 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=min(2, heavy_concurrent)) as pool:
        fut_st = pool.submit(
            up_anime.upscale_anime_4x,
            input_image_path=f05_pixel_path,
            output_path=f11_st_path,
            model_variant="safetensors",
            tile_size=512,
            task_tag="EXP05_F11_ST",
        )
        fut_pth = pool.submit(
            up_anime.upscale_anime_4x,
            input_image_path=f06_comic_path,
            output_path=f11_pth_path,
            model_variant="pth",
            tile_size=512,
            task_tag="EXP05_F11_PTH",
        )
        res_f11_st = fut_st.result()
        res_f11_pth = fut_pth.result()
    sec_f11 = round(time.perf_counter() - t_f11, 2)

    sim_f11_st = compare_base_and_upscaled(f05_pixel_path, f11_st_path) if f11_st_path.exists() else {}
    sim_f11_pth = compare_base_and_upscaled(f06_comic_path, f11_pth_path) if f11_pth_path.exists() else {}
    if f11_st_path.exists():
        build_gemini_preview_copy(f11_st_path, TEMP_DIR / "exp05_f11_pixelart_upscaled_st_gemini.jpg")
    if f11_pth_path.exists():
        build_gemini_preview_copy(f11_pth_path, TEMP_DIR / "exp05_f11_comic_upscaled_pth_gemini.jpg")

    benchmark_rows.append({
        "module": "F11_hf_realesrgan_anime_upscaler",
        "test_case": "Anime 6B (.safetensors + .pth)",
        "concurrency": min(2, heavy_concurrent),
        "ok": bool(res_f11_st.get("ok") and res_f11_pth.get("ok")),
        "elapsed_sec": sec_f11,
        "detail": (
            f"ST={res_f11_st.get('output_dimensions')} (Struktur {sim_f11_st.get('structure_match_pct')}%) | "
            f"PTH={res_f11_pth.get('output_dimensions')} (Struktur {sim_f11_pth.get('structure_match_pct')}%)"
        ),
    })
    log_exp05("FASA-5", "F11 Anime 6B (.safetensors & .pth) siap", elapsed=sec_f11)

    # F12 Pembungkus Komersial 300 DPI >= 4.0 MP (terhadap f09_photo_up_path)
    log_exp05("FASA-5", "Menguji F12 Pembungkus Stok Komersial 300 DPI >= 4.0 MP...")
    f12_pkg_path = TEMP_DIR / "exp05_f12_commercial_300dpi.jpg"
    f12_prev_path = TEMP_DIR / "exp05_f12_commercial_300dpi_gemini.jpg"
    t_f12 = time.perf_counter()
    res_f12 = packager.package_stock_asset(
        input_image_path=f09_photo_up_path,
        output_path=f12_pkg_path,
        preview_path=f12_prev_path,
        skip_upscale=True,
        min_megapixels=4.2,
        dpi=300,
        title="Ceramic Pour Over Coffee Dripper on Sunlit Walnut Table",
        description="Minimalist morning coffee brewing setup in natural window sunlight.",
        keywords=["coffee", "ceramic", "pour over", "morning", "sunlight", "wooden table"],
    )
    sec_f12 = round(time.perf_counter() - t_f12, 2)
    benchmark_rows.append({
        "module": "F12_hf_stock_commercial_packager",
        "test_case": "Stock Packager 300 DPI >= 4.0 MP",
        "concurrency": 1,
        "ok": bool(res_f12.get("ok") and res_f12.get("meets_4mp_stock_standard")),
        "elapsed_sec": sec_f12,
        "detail": (
            f"{res_f12.get('output_dimensions')} | {res_f12.get('output_megapixels')} MP | "
            f"{res_f12.get('dpi')} DPI | {res_f12.get('file_size_mb')} MB"
        ),
    })
    log_exp05("FASA-5", "F12 Stock Packager 300 DPI selesai", elapsed=sec_f12)

    # --------------------------------------------------------------------------
    # FASA 6: F13 PENGHALA PAIP HUJUNG-KE-HUJUNG + SEMAKAN /UNLOAD RAM
    # --------------------------------------------------------------------------
    log_exp05("FASA-6", "Menguji F13 Penghala Paip Hujung-ke-Hujung (Jana -> Audit VLM -> Upscale 4x -> 300 DPI)...")
    f13_base_kept = TEMP_DIR / "exp05_f13_pipeline_base.png"
    f13_final_path = TEMP_DIR / "exp05_f13_pipeline_final_300dpi.jpg"
    f13_prev_path = TEMP_DIR / "exp05_f13_pipeline_final_gemini.jpg"
    t_f13 = time.perf_counter()
    res_f13 = router.run_single_asset_pipeline(
        prompt=flux_prompts["F13_PIPE_01"]["prompt"],
        output_path=f13_final_path,
        preview_path=f13_prev_path,
        keep_base_path=f13_base_kept,
        style_mode="BASE",
        aspect_ratio=flux_prompts["F13_PIPE_01"]["ratio"],
        enable_vlm_audit=True,
        forbid_people=True,
        forbid_text_watermark=True,
        max_vlm_retries=1,
        enable_upscale_package=True,
        upscaler_profile="photo",
        dpi=300,
        title="Fresh Artisan Sourdough Bread Loaves on Cooling Rack",
        description="Warm sunlit bakery kitchen tabletop with freshly baked sourdough loaves.",
        keywords=["sourdough", "bread", "bakery", "artisan", "kitchen", "morning light"],
    )
    sec_f13 = round(time.perf_counter() - t_f13, 2)
    sim_f13 = compare_base_and_upscaled(f13_base_kept, f13_final_path) if (f13_base_kept.exists() and f13_final_path.exists()) else {}
    if f13_base_kept.exists():
        build_gemini_preview_copy(f13_base_kept, TEMP_DIR / "exp05_f13_pipeline_base_gemini.jpg")

    benchmark_rows.append({
        "module": "F13_hf_mini_pipeline_router",
        "test_case": "End-to-End Pipeline (Gen+VLM+4x+300DPI)",
        "concurrency": 1,
        "ok": bool(res_f13.get("ok")),
        "elapsed_sec": sec_f13,
        "detail": (
            f"{res_f13.get('output_dimensions')} ({res_f13.get('output_megapixels')} MP) | "
            f"Struktur={sim_f13.get('structure_match_pct')}%"
        ),
    })
    log_exp05("FASA-6", "F13 End-to-End Pipeline selesai", elapsed=sec_f13)

    # Semakan /unload RAM melahu di penghujung penanda aras
    unload_after = guard.unload_idle_ram()
    total_suite_sec = round(time.perf_counter() - t_suite_start, 2)

    # --------------------------------------------------------------------------
    # SIMPAN MAKSIMUM 4 FAIL .JSON DI TEMP/
    # --------------------------------------------------------------------------
    JSON_OUT_01_SPACE_LLM_VLM.write_text(
        json.dumps(
            {
                "health_before": health_before,
                "llm_no_thinking": res_llm_fast,
                "llm_thinking": res_llm_think,
                "llm_json_strict": res_llm_json,
                "llm_concurrent_batch": llm_conc_results,
                "vlm_concurrent_audits": vlm_audit_results,
                "vlm_single_ocr": res_vlm_ocr,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    JSON_OUT_02_FLUX_LORAS.write_text(
        json.dumps(
            {
                "f04_base_t2i_concurrent": f04_results,
                "f04_base_i2i": res_f04_i2i,
                "f05_pixelart_lora": res_f05,
                "f06_comic_lora": res_f06,
                "f07_consistency_lora": res_f07,
                "f08_pose_refcontrol_lora": res_f08,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    JSON_OUT_03_UPSCALERS_PKG.write_text(
        json.dumps(
            {
                "f09_realesrgan_photo_4x": {**res_f09, "similarity_vs_base": sim_f09},
                "f10_ultrasharp_detail_4x": {**res_f10, "similarity_vs_base": sim_f10},
                "f11_anime_6b_safetensors": {**res_f11_st, "similarity_vs_base": sim_f11_st},
                "f11_anime_6b_pth": {**res_f11_pth, "similarity_vs_base": sim_f11_pth},
                "f12_commercial_packager_300dpi": res_f12,
                "f13_end_to_end_router": {**res_f13, "similarity_vs_base": sim_f13},
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    passed_count = sum(1 for r in benchmark_rows if r["ok"])
    summary_payload: Dict[str, Any] = {
        "ok": passed_count == len(benchmark_rows),
        "benchmark_id": "exp05_mini_engine_13mod_benchmark",
        "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_elapsed_sec": total_suite_sec,
        "modules_verified_count": 13,
        "tests_passed": passed_count,
        "tests_total": len(benchmark_rows),
        "ram_free_before_gb": health_before.get("ram_free_gb"),
        "ram_free_after_unload_gb": unload_after.get("ram_free_gb"),
        "json_reports_written": [
            str(JSON_OUT_01_SPACE_LLM_VLM),
            str(JSON_OUT_02_FLUX_LORAS),
            str(JSON_OUT_03_UPSCALERS_PKG),
            str(JSON_OUT_04_FULL_SUMMARY),
        ],
        "benchmark_matrix": benchmark_rows,
    }
    JSON_OUT_04_FULL_SUMMARY.write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # --------------------------------------------------------------------------
    # PAPARAN JADUAL RICH AKHIR
    # --------------------------------------------------------------------------
    tbl = Table(
        title="Keputusan Penanda Aras 13 Modul Mini-Engine (F01 - F13)",
        border_style="green",
    )
    tbl.add_column("Modul", style="bold cyan")
    tbl.add_column("Ujian Penanda Aras", style="white")
    tbl.add_column("Serentak", justify="center", style="yellow")
    tbl.add_column("Status", justify="center")
    tbl.add_column("Masa (s)", justify="right", style="bold yellow")
    tbl.add_column("Metrik & Perincian", style="dim")

    for row in benchmark_rows:
        st_str = "[bold green]PASS[/bold green]" if row["ok"] else "[bold red]FAIL[/bold red]"
        tbl.add_row(
            row["module"],
            row["test_case"],
            f"{row['concurrency']}x",
            st_str,
            f"{row['elapsed_sec']:.2f}s",
            row["detail"],
        )

    console.print(tbl)
    log_exp05(
        "SELESAI",
        f"Lulus={passed_count}/{len(benchmark_rows)} | RAM Bebas Akhir={unload_after.get('ram_free_gb')} GB | "
        f"Laporan JSON (4 fail) & imej rujukan disimpan di {TEMP_DIR}",
        elapsed=total_suite_sec,
    )
    return summary_payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="EXP05: Penanda Aras Penuh 13 Modul Mini-Engine (F01-F13)")
    parser.add_argument("--dry-run", action="store_true", help="Sahkan import 13 modul & fail prom tanpa panggilan Space.")
    parser.add_argument("--llm-concurrent", type=int, default=4, help="Bilangan panggilan serentak LLM (2-7, lalai 4).")
    parser.add_argument("--vlm-concurrent", type=int, default=3, help="Bilangan panggilan serentak VLM (2-7, lalai 3).")
    parser.add_argument("--heavy-concurrent", type=int, default=2, help="Bilangan panggilan serentak FLUX/Upscale (1-3, lalai 2).")
    args = parser.parse_args()

    if args.dry_run:
        p1 = load_prompt_table(PROMPT_FILE_LLM_VLM)
        p2 = load_prompt_table(PROMPT_FILE_FLUX_STYLE)
        log_exp05(
            "DRY-RUN",
            f"13/13 modul F01-F13 berjaya diimport | Prom LLM/VLM={len(p1)} | Prom FLUX/Style={len(p2)} | "
            f"Space={get_mini_space_guard().space_id}",
        )
    else:
        run_exp05_benchmark(
            llm_concurrent=max(2, min(7, args.llm_concurrent)),
            vlm_concurrent=max(2, min(7, args.vlm_concurrent)),
            heavy_concurrent=max(1, min(3, args.heavy_concurrent)),
        )
