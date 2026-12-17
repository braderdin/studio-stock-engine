#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE - PENANDA ARAS PENUH 23 MODUL MINI-ENGINE (EXP06)
# LOKASI: /home/braderdin/studio-stock-engine/exp/exp06_mini_engine_23mod_benchmark.py
#
# FUNGSI TERAS:
# 1. Mengimport & menguji kesemua 23 modul `core_mini_engine/` (`F01`–`F23`).
# 2. Model berat (FLUX, LoRA, Upscaler, ONNX) dipanggil SATU DEMI SATU (sequential)
#    dengan timestamp dan masa siap bagi setiap panggilan.
# 3. Model ringan (LLM & VLM) diuji secara tunggal dan 2-4 panggilan serentak:
#    - LLM Thinking Mode (max_tokens=5000): sasaran 200, 500, 1000, 2000 aksara.
#    - VLM: 384px & 512px (tunggal + serentak).
# 4. Merekodkan metrik kelajuan (`tok/s`, `elapsed_sec`) serta bacaan RAM & CPU
#    daripada HF Space (`braderdin007/mini-engine`) bagi setiap model.
# 5. Menjana laporan terperinci `.json` & `.txt` di `/home/braderdin/studio-stock-engine/temp/`.
# ==============================================================================

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
from PIL import Image, ImageDraw
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Import kesemua 23 modul daripada core_mini_engine/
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

PROMPTS_DIR = PROJECT_ROOT / "exp" / "prompts"
PROMPT_FILE_LLM_VLM = PROMPTS_DIR / "exp06_llm_vlm_prompts.txt"
PROMPT_FILE_FLUX_ONNX = PROMPTS_DIR / "exp06_flux_onnx_prompts.txt"
TEMP_DIR = PROJECT_ROOT / "temp"

JSON_OUT_01_LLM_VLM = TEMP_DIR / "exp06_01_llm_vlm.json"
JSON_OUT_02_FLUX_LORAS = TEMP_DIR / "exp06_02_flux_loras.json"
JSON_OUT_03_ONNX_UPSCALERS = TEMP_DIR / "exp06_03_onnx_upscalers_pkg.json"
JSON_OUT_04_FULL_SUMMARY = TEMP_DIR / "exp06_04_full_summary.json"
TXT_OUT_FULL_REPORT = TEMP_DIR / "exp06_full_report.txt"

console = Console()


# [PENANDA FUNGSI: EXP06_01_UTILITI_LOG_PROM_DAN_TELEMETRI]
def now_ts() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log_exp06(stage: str, msg: str, elapsed: Optional[float] = None) -> None:
    dur = f" [bold yellow]({elapsed:.2f}s)[/bold yellow]" if elapsed is not None else ""
    console.print(
        f"[dim][{now_ts()}][/dim] [bold cyan][EXP06::{stage}][/bold cyan] {msg}{dur}",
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
    dst_jpg.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src_img) as im:
        rgb = im.convert("RGB")
        if max(rgb.size) > max_dim:
            rgb.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
        rgb.save(dst_jpg, format="JPEG", quality=quality, optimize=True)
    return round(dst_jpg.stat().st_size / 1024.0, 1)


def compare_base_and_upscaled(base_path: Path, upscaled_path: Path) -> Dict[str, Any]:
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
            return "".join(
                "1" if px[r * 9 + c] > px[r * 9 + c + 1] else "0"
                for r in range(8)
                for c in range(8)
            )

        hamming = sum(1 for a, b in zip(_dhash(rgb_b), _dhash(rgb_u)) if a != b)
        struct_match_pct = round(((64 - hamming) / 64.0) * 100.0, 2)

    return {
        "base_dims": f"{bw}x{bh}",
        "upscaled_dims": f"{uw}x{uh}",
        "structure_match_pct": struct_match_pct,
        "pixel_fidelity_pct": pixel_fidelity_pct,
        "hamming_distance_64bit": hamming,
    }


def extract_space_telemetry(res: Dict[str, Any], guard: Any, fallback_health: bool = True) -> Dict[str, Any]:
    """Mengekstrak metrik RAM & CPU HF Space daripada respons model atau /health."""
    metrics = res.get("metrics") or {}
    snap = metrics.get("pool_snapshot")
    cpu_info: Dict[str, Any] = {}
    if not isinstance(snap, dict) and fallback_health:
        h = guard.check_health(use_cache_sec=0.0)
        tel = h.get("telemetry") or {}
        snap = tel.get("concurrency_and_ram") or {}
        cpu_info = tel.get("cpu_guard") or {}
    snap = snap if isinstance(snap, dict) else {}
    return {
        "ram_used_gb": snap.get("ram_used_gb"),
        "ram_free_gb": snap.get("ram_free_gb"),
        "ram_percent": snap.get("ram_percent"),
        "workers_in_ram_total": snap.get("workers_in_ram_total"),
        "onnx_sessions_in_ram": snap.get("onnx_sessions_in_ram"),
        "active_calls_now": snap.get("active_calls_now"),
        "threads_allocated": metrics.get("threads_allocated") or metrics.get("intra_op_threads"),
        "infer_sec_server": metrics.get("infer_sec"),
        "queue_wait_sec_server": metrics.get("queue_wait_sec"),
        "cgroup_vcpu_quota": cpu_info.get("cgroup_vcpu_quota", 16),
    }


def prepare_edit_helper_images(base_img: Path) -> Dict[str, Path]:
    """Menyediakan imej input khas bagi F14 (border hijau), F15 (highlight), dan F16 (kotak merah)."""
    paths = {
        "outpaint": TEMP_DIR / "exp06_input_f14_green_border.png",
        "remove": TEMP_DIR / "exp06_input_f15_highlight.png",
        "zoom": TEMP_DIR / "exp06_input_f16_red_box.png",
    }
    with Image.open(base_img) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size

        # F14: sempadan hijau #00FF00 di kiri & kanan
        canvas = Image.new("RGB", (w, h), (0, 255, 0))
        inner_w = int(w * 0.72)
        inner_h = int(h * 0.78)
        inner = rgb.resize((inner_w, inner_h), Image.Resampling.LANCZOS)
        canvas.paste(inner, ((w - inner_w) // 2, (h - inner_h) // 2))
        canvas.save(paths["outpaint"], format="PNG")

        # F15: tanda highlight neon di bucu kanan bawah
        rem = rgb.copy()
        dr_r = ImageDraw.Draw(rem)
        dr_r.rectangle([int(w * 0.70), int(h * 0.65), int(w * 0.88), int(h * 0.85)], fill=(255, 0, 255))
        rem.save(paths["remove"], format="PNG")

        # F16: kotak garisan merah di tengah subjek
        zm = rgb.copy()
        dr_z = ImageDraw.Draw(zm)
        dr_z.rectangle([int(w * 0.30), int(h * 0.25), int(w * 0.70), int(h * 0.75)], outline=(255, 0, 0), width=6)
        zm.save(paths["zoom"], format="PNG")

    return paths


def cleanup_previous_exp06_artifacts() -> None:
    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    for old_f in TEMP_DIR.glob("exp06_*"):
        if old_f.is_file():
            old_f.unlink(missing_ok=True)


def run_step(
    *,
    stage: str,
    module_name: str,
    test_case: str,
    concurrency: int,
    fn: Callable[[], Dict[str, Any]],
    guard: Any,
    benchmark_rows: List[Dict[str, Any]],
    extra_detail_fn: Optional[Callable[[Dict[str, Any]], str]] = None,
    fallback_health: bool = True,
) -> Dict[str, Any]:
    started_at = now_ts()
    t0 = time.perf_counter()
    log_exp06(stage, f"MULA {module_name} :: {test_case} (serentak={concurrency}x)")
    try:
        res = fn()
    except Exception as exc:
        res = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    elapsed = round(time.perf_counter() - t0, 2)
    finished_at = now_ts()
    ok = bool(res.get("ok"))
    tele = extract_space_telemetry(res, guard, fallback_health=fallback_health)
    detail = ""
    if ok and extra_detail_fn is not None:
        try:
            detail = extra_detail_fn(res)
        except Exception:
            detail = ""
    elif not ok:
        detail = f"ERR: {str(res.get('error') or 'unknown')[:140]}"

    row = {
        "stage": stage,
        "module": module_name,
        "test_case": test_case,
        "concurrency": concurrency,
        "ok": ok,
        "started_at": started_at,
        "finished_at": finished_at,
        "elapsed_sec": elapsed,
        "space_ram_used_gb": tele.get("ram_used_gb"),
        "space_ram_free_gb": tele.get("ram_free_gb"),
        "space_threads": tele.get("threads_allocated"),
        "space_infer_sec": tele.get("infer_sec_server"),
        "space_queue_wait_sec": tele.get("queue_wait_sec_server"),
        "detail": detail,
        "telemetry": tele,
    }
    benchmark_rows.append(row)
    st_lbl = "[bold green]PASS[/bold green]" if ok else "[bold red]FAIL[/bold red]"
    log_exp06(
        stage,
        f"{st_lbl} {module_name} | RAM={tele.get('ram_used_gb')}GB used / {tele.get('ram_free_gb')}GB free | {detail}",
        elapsed=elapsed,
    )
    return {"result": res, "row": row}


# [PENANDA FUNGSI: EXP06_02_PENANDA_ARAS_UTAMA_23_MODUL]
def run_exp06_benchmark(llm_concurrent: int = 4, vlm_concurrent: int = 2) -> Dict[str, Any]:
    t_suite = time.perf_counter()
    suite_started = now_ts()
    cleanup_previous_exp06_artifacts()

    p_llm_vlm = load_prompt_table(PROMPT_FILE_LLM_VLM)
    p_flux_onnx = load_prompt_table(PROMPT_FILE_FLUX_ONNX)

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
    flux_outpaint = get_mini_outpaint_engine()
    flux_remove = get_mini_object_remove_engine()
    flux_zoom = get_mini_zoom_engine()
    flux_anime = get_mini_animestyle_engine()
    flux_sprite = get_mini_spritesheet_engine()
    flux_doodle = get_mini_doodle_engine()
    onnx_rmbg2 = get_mini_rmbg2_remover()
    onnx_birefnet = get_mini_birefnet_engine()
    onnx_dwpose = get_mini_dwpose_extractor()
    onnx_depth = get_mini_depth_v2_extractor()

    rows: List[Dict[str, Any]] = []
    llm_vlm_data: Dict[str, Any] = {}
    flux_data: Dict[str, Any] = {}
    onnx_up_data: Dict[str, Any] = {}

    console.print(
        Panel.fit(
            "[bold cyan]STUDIO-STOCK-ENGINE :: PENANDA ARAS PENUH 23 MODUL MINI-ENGINE (EXP06)[/bold cyan]\n"
            f"Space Sasaran : [bold green]{guard.space_id}[/bold green] (26 Model Vault | 14 Endpoint API)\n"
            f"Polisi        : Berat (FLUX/LoRA/Upscale/ONNX)=[bold]1x berurutan[/bold] | "
            f"LLM=[bold]{llm_concurrent}x[/bold] | VLM=[bold]{vlm_concurrent}x[/bold]\n"
            f"Output Temp   : [bold]{TEMP_DIR}[/bold]",
            border_style="cyan",
        )
    )

    # --------------------------------------------------------------------------
    # FASA 1: F01 SPACE GUARD & SEMAKAN 26 MODEL
    # --------------------------------------------------------------------------
    f1 = run_step(
        stage="FASA-1",
        module_name="F01_hf_mini_space_guard",
        test_case="Health Check & 26-Model Cache Audit",
        concurrency=1,
        fn=lambda: guard.check_health(use_cache_sec=0.0),
        guard=guard,
        benchmark_rows=rows,
        extra_detail_fn=lambda r: (
            f"Cached={r.get('total_models_cached')}/26 | "
            f"Missing={len(r.get('missing_files') or [])} | FreeRAM={r.get('ram_free_gb')}GB"
        ),
        fallback_health=False,
    )
    llm_vlm_data["health_before"] = f1["result"]

    # --------------------------------------------------------------------------
    # FASA 2: F02 LLM (NO-THINK, JSON, THINKING 5000 TOKEN x 200/500/1000/2000 AKSARA, & SERENTAK)
    # --------------------------------------------------------------------------
    def _llm_detail(r: Dict[str, Any]) -> str:
        toks = int(r.get("completion_tokens") or 0)
        sec = float(r.get("elapsed_sec") or 0.1)
        chars = len(str(r.get("text") or ""))
        return f"Chars={chars} | Tokens={toks} | ~{round(toks / max(0.1, sec), 2)} tok/s"

    s_fast = run_step(
        stage="FASA-2",
        module_name="F02_hf_qwen35_llm_engine",
        test_case="No-Thinking Fast (256 tok)",
        concurrency=1,
        fn=lambda: llm_eng.generate_stateless(
            user_prompt=p_llm_vlm["LLM_FAST_01"]["prompt"],
            mood_code="M3_FAKTA_KETAT",
            max_tokens=256,
            enable_thinking=False,
            task_tag="EXP06_LLM_FAST",
        ),
        guard=guard,
        benchmark_rows=rows,
        extra_detail_fn=_llm_detail,
    )
    llm_vlm_data["llm_no_thinking"] = s_fast["result"]

    s_json = run_step(
        stage="FASA-2",
        module_name="F02_hf_qwen35_llm_engine",
        test_case="JSON Strict Schema (512 tok)",
        concurrency=1,
        fn=lambda: llm_eng.generate_json_strict(
            user_prompt=p_llm_vlm["LLM_JSON_01"]["prompt"],
            mood_code="M1_JSON_METADATA",
            max_tokens=512,
            enable_thinking=False,
            task_tag="EXP06_LLM_JSON",
        ),
        guard=guard,
        benchmark_rows=rows,
        extra_detail_fn=lambda r: (
            f"Keys={list(r['data'].keys()) if isinstance(r.get('data'), dict) else 'ERR'}"
        ),
    )
    llm_vlm_data["llm_json_strict"] = s_json["result"]

    llm_think_map: Dict[str, Any] = {}
    for target_chars, p_key in [
        (200, "LLM_THINK_200"),
        (500, "LLM_THINK_500"),
        (1000, "LLM_THINK_1000"),
        (2000, "LLM_THINK_2000"),
    ]:
        s_th = run_step(
            stage="FASA-2",
            module_name="F02_hf_qwen35_llm_engine",
            test_case=f"Thinking 5000 tok (Target {target_chars} aksara)",
            concurrency=1,
            fn=lambda pk=p_key, tc=target_chars: llm_eng.generate_stateless(
                user_prompt=p_llm_vlm[pk]["prompt"],
                mood_code="M2_ANALISIS_TEPAT",
                max_tokens=5000,
                enable_thinking=True,
                task_tag=f"EXP06_LLM_THINK_{tc}",
            ),
            guard=guard,
            benchmark_rows=rows,
            extra_detail_fn=_llm_detail,
        )
        llm_think_map[f"target_{target_chars}_chars"] = s_th["result"]
    llm_vlm_data["llm_thinking_5000tok"] = llm_think_map

    # Ujian konkurensi ringan LLM (2-4 panggilan serentak)
    def _run_llm_batch() -> Dict[str, Any]:
        batch_prompts = [
            p_llm_vlm["LLM_FAST_01"]["prompt"],
            p_llm_vlm["LLM_FAST_02"]["prompt"],
            p_llm_vlm["LLM_THINK_200"]["prompt"],
            p_llm_vlm["LLM_FAST_02"]["prompt"],
        ][:llm_concurrent]
        t_b = time.perf_counter()
        results_list: List[Dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=llm_concurrent) as pool:
            futs = [
                pool.submit(
                    llm_eng.generate_stateless,
                    user_prompt=txt,
                    mood_code="M3_FAKTA_KETAT",
                    max_tokens=256,
                    enable_thinking=False,
                    task_tag=f"EXP06_LLM_CONC_{i+1}",
                )
                for i, txt in enumerate(batch_prompts)
            ]
            for fut in as_completed(futs):
                results_list.append(fut.result())
        total_b = round(time.perf_counter() - t_b, 2)
        ok_n = sum(1 for x in results_list if x.get("ok"))
        total_toks = sum(int(x.get("completion_tokens") or 0) for x in results_list)
        return {
            "ok": ok_n == len(batch_prompts),
            "succeeded": ok_n,
            "total": len(batch_prompts),
            "total_completion_tokens": total_toks,
            "aggregate_tok_per_sec": round(total_toks / max(0.1, total_b), 2),
            "elapsed_sec": total_b,
            "results": results_list,
        }

    s_llm_c = run_step(
        stage="FASA-2",
        module_name="F02_hf_qwen35_llm_engine",
        test_case=f"Concurrent Batch ({llm_concurrent}x Serentak)",
        concurrency=llm_concurrent,
        fn=_run_llm_batch,
        guard=guard,
        benchmark_rows=rows,
        extra_detail_fn=lambda r: (
            f"OK={r.get('succeeded')}/{r.get('total')} | Agg~{r.get('aggregate_tok_per_sec')} tok/s"
        ),
    )
    llm_vlm_data["llm_concurrent_batch"] = s_llm_c["result"]

    # --------------------------------------------------------------------------
    # FASA 3: FLUX.2-KLEIN-4B Q8_0 & SEMUA 10 LORA (F04..F08, F14..F19) — 1x BERURUTAN
    # --------------------------------------------------------------------------
    f04_b1 = TEMP_DIR / "exp06_f04_base_01.png"
    f04_b2 = TEMP_DIR / "exp06_f04_base_02.png"
    f04_i2i = TEMP_DIR / "exp06_f04_i2i_sunset.png"

    s_f04_1 = run_step(
        stage="FASA-3",
        module_name="F04_hf_flux2_klein_t2i_engine",
        test_case="Base T2I Q8_0 #1 (3:2)",
        concurrency=1,
        fn=lambda: flux_base.generate_image(
            prompt=p_flux_onnx["F04_BASE_01"]["prompt"],
            output_path=f04_b1,
            aspect_ratio=p_flux_onnx["F04_BASE_01"]["ratio"],
            seed=102026,
            task_tag="EXP06_F04_BASE_01",
        ),
        guard=guard,
        benchmark_rows=rows,
        extra_detail_fn=lambda r: f"Dims={r.get('dimensions')}",
    )
    if f04_b1.exists():
        build_gemini_preview_copy(f04_b1, TEMP_DIR / "exp06_f04_base_01_gemini.jpg")
    flux_data["f04_base_01"] = s_f04_1["result"]

    s_f04_2 = run_step(
        stage="FASA-3",
        module_name="F04_hf_flux2_klein_t2i_engine",
        test_case="Base T2I Q8_0 #2 (4:3)",
        concurrency=1,
        fn=lambda: flux_base.generate_image(
            prompt=p_flux_onnx["F04_BASE_02"]["prompt"],
            output_path=f04_b2,
            aspect_ratio=p_flux_onnx["F04_BASE_02"]["ratio"],
            seed=202026,
            task_tag="EXP06_F04_BASE_02",
        ),
        guard=guard,
        benchmark_rows=rows,
        extra_detail_fn=lambda r: f"Dims={r.get('dimensions')}",
    )
    if f04_b2.exists():
        build_gemini_preview_copy(f04_b2, TEMP_DIR / "exp06_f04_base_02_gemini.jpg")
    flux_data["f04_base_02"] = s_f04_2["result"]

    edit_inputs: Dict[str, Path] = prepare_edit_helper_images(f04_b1) if f04_b1.exists() else {}

    if f04_b1.exists():
        s_i2i = run_step(
            stage="FASA-3",
            module_name="F04_hf_flux2_klein_t2i_engine",
            test_case="Base I2I Q8_0 (Strength 0.58)",
            concurrency=1,
            fn=lambda: flux_base.generate_image(
                prompt=p_flux_onnx["F04_I2I_01"]["prompt"],
                output_path=f04_i2i,
                init_image_path=f04_b1,
                strength=0.58,
                aspect_ratio="3:2",
                seed=302026,
                task_tag="EXP06_F04_I2I",
            ),
            guard=guard,
            benchmark_rows=rows,
            extra_detail_fn=lambda r: f"Dims={r.get('dimensions')}",
        )
        if f04_i2i.exists():
            build_gemini_preview_copy(f04_i2i, TEMP_DIR / "exp06_f04_i2i_sunset_gemini.jpg")
        flux_data["f04_i2i"] = s_i2i["result"]

    # F05 PixelArt
    f05_out = TEMP_DIR / "exp06_f05_pixelart.png"
    s_f05 = run_step(
        stage="FASA-3",
        module_name="F05_hf_flux2_pixelart_lora_engine",
        test_case="PixelArt LoRA T2I (1:1)",
        concurrency=1,
        fn=lambda: flux_pixel.generate_pixel_art(
            prompt=p_flux_onnx["F05_PIXEL_01"]["prompt"],
            output_path=f05_out,
            aspect_ratio=p_flux_onnx["F05_PIXEL_01"]["ratio"],
            seed=402026,
            task_tag="EXP06_F05_PIXEL",
        ),
        guard=guard,
        benchmark_rows=rows,
        extra_detail_fn=lambda r: f"Dims={r.get('dimensions')}",
    )
    if f05_out.exists():
        build_gemini_preview_copy(f05_out, TEMP_DIR / "exp06_f05_pixelart_gemini.jpg")
    flux_data["f05_pixelart"] = s_f05["result"]

    # F06 Comic
    f06_out = TEMP_DIR / "exp06_f06_comic.png"
    s_f06 = run_step(
        stage="FASA-3",
        module_name="F06_hf_flux2_comic_lora_engine",
        test_case="Comic Illustration LoRA T2I (3:2)",
        concurrency=1,
        fn=lambda: flux_comic.generate_comic_illustration(
            prompt=p_flux_onnx["F06_COMIC_01"]["prompt"],
            output_path=f06_out,
            aspect_ratio=p_flux_onnx["F06_COMIC_01"]["ratio"],
            seed=502026,
            task_tag="EXP06_F06_COMIC",
        ),
        guard=guard,
        benchmark_rows=rows,
        extra_detail_fn=lambda r: f"Dims={r.get('dimensions')}",
    )
    if f06_out.exists():
        build_gemini_preview_copy(f06_out, TEMP_DIR / "exp06_f06_comic_gemini.jpg")
    flux_data["f06_comic"] = s_f06["result"]

    # F07 Consistency
    f07_out = TEMP_DIR / "exp06_f07_consistency.png"
    if f04_b1.exists():
        s_f07 = run_step(
            stage="FASA-3",
            module_name="F07_hf_flux2_consistency_lora_engine",
            test_case="Consistency LoRA I2I (3:2)",
            concurrency=1,
            fn=lambda: flux_consist.generate_consistent_subject(
                prompt=p_flux_onnx["F07_CONSIST_01"]["prompt"],
                output_path=f07_out,
                init_image_path=f04_b1,
                aspect_ratio="3:2",
                seed=602026,
                task_tag="EXP06_F07_CONSIST",
            ),
            guard=guard,
            benchmark_rows=rows,
            extra_detail_fn=lambda r: f"Dims={r.get('dimensions')}",
        )
        if f07_out.exists():
            build_gemini_preview_copy(f07_out, TEMP_DIR / "exp06_f07_consistency_gemini.jpg")
        flux_data["f07_consistency"] = s_f07["result"]

    # F08 Pose RefControl
    f08_out = TEMP_DIR / "exp06_f08_pose_refcontrol.png"
    if f04_b1.exists():
        s_f08 = run_step(
            stage="FASA-3",
            module_name="F08_hf_flux2_pose_refcontrol_engine",
            test_case="Pose RefControl (-r) + Consist Combo",
            concurrency=1,
            fn=lambda: flux_pose.generate_pose_variation(
                reference_image_path=f04_b1,
                pose_prompt=p_flux_onnx["F08_POSE_01"]["prompt"],
                output_path=f08_out,
                aspect_ratio="3:2",
                combine_consistency=True,
                seed=702026,
                task_tag="EXP06_F08_POSE",
            ),
            guard=guard,
            benchmark_rows=rows,
            extra_detail_fn=lambda r: f"Dims={r.get('dimensions')}",
        )
        if f08_out.exists():
            build_gemini_preview_copy(f08_out, TEMP_DIR / "exp06_f08_pose_refcontrol_gemini.jpg")
        flux_data["f08_pose_refcontrol"] = s_f08["result"]

    # F14 Outpaint
    f14_out = TEMP_DIR / "exp06_f14_outpaint.png"
    if "outpaint" in edit_inputs:
        s_f14 = run_step(
            stage="FASA-3",
            module_name="F14_hf_flux2_outpaint_lora_engine",
            test_case="Outpaint LoRA (#00FF00 border)",
            concurrency=1,
            fn=lambda: flux_outpaint.outpaint_image(
                init_image_path=edit_inputs["outpaint"],
                output_path=f14_out,
                prompt=p_flux_onnx["F14_OUTPAINT_01"]["prompt"],
                aspect_ratio="3:2",
                seed=802026,
                task_tag="EXP06_F14_OUTPAINT",
            ),
            guard=guard,
            benchmark_rows=rows,
            extra_detail_fn=lambda r: f"Dims={r.get('dimensions')}",
        )
        if f14_out.exists():
            build_gemini_preview_copy(f14_out, TEMP_DIR / "exp06_f14_outpaint_gemini.jpg")
        flux_data["f14_outpaint"] = s_f14["result"]

    # F15 Object Remove
    f15_out = TEMP_DIR / "exp06_f15_object_remove.png"
    if "remove" in edit_inputs:
        s_f15 = run_step(
            stage="FASA-3",
            module_name="F15_hf_flux2_object_remove_lora_engine",
            test_case="Object Remove LoRA (Highlight)",
            concurrency=1,
            fn=lambda: flux_remove.remove_object(
                init_image_path=edit_inputs["remove"],
                output_path=f15_out,
                prompt=p_flux_onnx["F15_REMOVE_01"]["prompt"],
                aspect_ratio="3:2",
                seed=812026,
                task_tag="EXP06_F15_REMOVE",
            ),
            guard=guard,
            benchmark_rows=rows,
            extra_detail_fn=lambda r: f"Dims={r.get('dimensions')}",
        )
        if f15_out.exists():
            build_gemini_preview_copy(f15_out, TEMP_DIR / "exp06_f15_object_remove_gemini.jpg")
        flux_data["f15_object_remove"] = s_f15["result"]

    # F16 Red Zoom
    f16_out = TEMP_DIR / "exp06_f16_red_zoom.png"
    if "zoom" in edit_inputs:
        s_f16 = run_step(
            stage="FASA-3",
            module_name="F16_hf_flux2_zoom_lora_engine",
            test_case="Red Zoom LoRA (1:1)",
            concurrency=1,
            fn=lambda: flux_zoom.zoom_highlighted_area(
                init_image_path=edit_inputs["zoom"],
                output_path=f16_out,
                prompt=p_flux_onnx["F16_ZOOM_01"]["prompt"],
                aspect_ratio="1:1",
                seed=822026,
                task_tag="EXP06_F16_ZOOM",
            ),
            guard=guard,
            benchmark_rows=rows,
            extra_detail_fn=lambda r: f"Dims={r.get('dimensions')}",
        )
        if f16_out.exists():
            build_gemini_preview_copy(f16_out, TEMP_DIR / "exp06_f16_red_zoom_gemini.jpg")
        flux_data["f16_red_zoom"] = s_f16["result"]

    # F17 Anime Style
    f17_out = TEMP_DIR / "exp06_f17_animestyle.png"
    s_f17 = run_step(
        stage="FASA-3",
        module_name="F17_hf_flux2_animestyle_lora_engine",
        test_case="Koni AnimeStyle LoRA T2I (3:2)",
        concurrency=1,
        fn=lambda: flux_anime.generate_anime_style(
            prompt=p_flux_onnx["F17_ANIME_01"]["prompt"],
            output_path=f17_out,
            aspect_ratio=p_flux_onnx["F17_ANIME_01"]["ratio"],
            seed=832026,
            task_tag="EXP06_F17_ANIME",
        ),
        guard=guard,
        benchmark_rows=rows,
        extra_detail_fn=lambda r: f"Dims={r.get('dimensions')}",
    )
    if f17_out.exists():
        build_gemini_preview_copy(f17_out, TEMP_DIR / "exp06_f17_animestyle_gemini.jpg")
    flux_data["f17_animestyle"] = s_f17["result"]

    # F18 Spritesheet
    f18_out = TEMP_DIR / "exp06_f18_spritesheet.png"
    s_f18 = run_step(
        stage="FASA-3",
        module_name="F18_hf_flux2_spritesheet_lora_engine",
        test_case="Spritesheet 2x2 LoRA T2I (1:1)",
        concurrency=1,
        fn=lambda: flux_sprite.generate_spritesheet(
            prompt=p_flux_onnx["F18_SPRITE_01"]["prompt"],
            output_path=f18_out,
            aspect_ratio=p_flux_onnx["F18_SPRITE_01"]["ratio"],
            seed=842026,
            task_tag="EXP06_F18_SPRITE",
        ),
        guard=guard,
        benchmark_rows=rows,
        extra_detail_fn=lambda r: f"Dims={r.get('dimensions')}",
    )
    if f18_out.exists():
        build_gemini_preview_copy(f18_out, TEMP_DIR / "exp06_f18_spritesheet_gemini.jpg")
    flux_data["f18_spritesheet"] = s_f18["result"]

    # F19 Scribbly Doodle
    f19_out = TEMP_DIR / "exp06_f19_doodle.png"
    s_f19 = run_step(
        stage="FASA-3",
        module_name="F19_hf_flux2_doodle_lora_engine",
        test_case="Scribbly Doodle LoRA T2I (1:1)",
        concurrency=1,
        fn=lambda: flux_doodle.generate_doodle(
            prompt=p_flux_onnx["F19_DOODLE_01"]["prompt"],
            output_path=f19_out,
            aspect_ratio=p_flux_onnx["F19_DOODLE_01"]["ratio"],
            seed=852026,
            task_tag="EXP06_F19_DOODLE",
        ),
        guard=guard,
        benchmark_rows=rows,
        extra_detail_fn=lambda r: f"Dims={r.get('dimensions')}",
    )
    if f19_out.exists():
        build_gemini_preview_copy(f19_out, TEMP_DIR / "exp06_f19_doodle_gemini.jpg")
    flux_data["f19_doodle"] = s_f19["result"]

    # --------------------------------------------------------------------------
    # FASA 4: F03 VLM (384px & 512px TUNGGAL + SERENTAK)
    # --------------------------------------------------------------------------
    if f04_b1.exists():
        for dim in (384, 512):
            s_va = run_step(
                stage="FASA-4",
                module_name="F03_hf_qwen35_vlm_auditor",
                test_case=f"Audit Kualiti Stok ({dim}px)",
                concurrency=1,
                fn=lambda d=dim: vlm_aud.audit_stock_image_quality(
                    image_source=f04_b1,
                    forbid_people=True,
                    forbid_text_watermark=True,
                    image_max_dim=d,
                ),
                guard=guard,
                benchmark_rows=rows,
                extra_detail_fn=lambda r: f"Passed={r.get('passed')} | Dim={r.get('image_max_dim')}",
            )
            llm_vlm_data[f"vlm_audit_{dim}px"] = s_va["result"]

            s_vo = run_step(
                stage="FASA-4",
                module_name="F03_hf_qwen35_vlm_auditor",
                test_case=f"OCR & Scene Inspector ({dim}px)",
                concurrency=1,
                fn=lambda d=dim: vlm_aud.analyze_single_image(
                    image_source=f04_b1,
                    image_index=1,
                    total_images=1,
                    image_max_dim=d,
                    topic_hint="Ceramic pour-over coffee on wooden table",
                ),
                guard=guard,
                benchmark_rows=rows,
                extra_detail_fn=lambda r: f"Words={r.get('word_count', 0)}",
            )
            llm_vlm_data[f"vlm_ocr_{dim}px"] = s_vo["result"]

        # Ujian serentak VLM (2-4x)
        def _run_vlm_batch() -> Dict[str, Any]:
            targets = [p for p in (f04_b1, f05_out, f06_out, f17_out) if p.exists()][:vlm_concurrent]
            if not targets:
                return {"ok": False, "error": "Tiada imej rujukan untuk ujian serentak VLM."}
            t_b = time.perf_counter()
            out_l: List[Dict[str, Any]] = []
            with ThreadPoolExecutor(max_workers=len(targets)) as pool:
                futs = [
                    pool.submit(
                        vlm_aud.audit_stock_image_quality,
                        image_source=tp,
                        forbid_people=True,
                        forbid_text_watermark=True,
                        image_max_dim=384,
                    )
                    for tp in targets
                ]
                for fut in as_completed(futs):
                    out_l.append(fut.result())
            ok_n = sum(1 for x in out_l if x.get("ok"))
            return {
                "ok": ok_n == len(targets),
                "succeeded": ok_n,
                "total": len(targets),
                "elapsed_sec": round(time.perf_counter() - t_b, 2),
                "results": out_l,
            }

        s_vc = run_step(
            stage="FASA-4",
            module_name="F03_hf_qwen35_vlm_auditor",
            test_case=f"Concurrent Audit ({vlm_concurrent}x Serentak @384px)",
            concurrency=vlm_concurrent,
            fn=_run_vlm_batch,
            guard=guard,
            benchmark_rows=rows,
            extra_detail_fn=lambda r: f"OK={r.get('succeeded')}/{r.get('total')}",
        )
        llm_vlm_data["vlm_concurrent_audits"] = s_vc["result"]

    # --------------------------------------------------------------------------
    # FASA 5: 4 MODEL ONNX (F20..F23) — 1x BERURUTAN
    # --------------------------------------------------------------------------
    if f04_b1.exists():
        f20_out = TEMP_DIR / "exp06_f20_rmbg2.png"
        s_f20 = run_step(
            stage="FASA-5",
            module_name="F20_hf_rmbg2_bg_remover",
            test_case="RMBG-2.0 INT8 Remove BG (RGBA)",
            concurrency=1,
            fn=lambda: onnx_rmbg2.remove_background(
                input_image_path=f18_out if f18_out.exists() else f04_b1,
                output_path=f20_out,
                background_mode="transparent",
                task_tag="EXP06_F20_RMBG2",
            ),
            guard=guard,
            benchmark_rows=rows,
            extra_detail_fn=lambda r: f"Dims={r.get('dimensions')} | Size={r.get('file_size_kb')}KB",
        )
        if f20_out.exists():
            build_gemini_preview_copy(f20_out, TEMP_DIR / "exp06_f20_rmbg2_gemini.jpg")
        onnx_up_data["f20_rmbg2"] = s_f20["result"]

        f21_out = TEMP_DIR / "exp06_f21_birefnet.png"
        s_f21 = run_step(
            stage="FASA-5",
            module_name="F21_hf_birefnet_cutout_engine",
            test_case="BiRefNet FP32 Cutout (RGBA)",
            concurrency=1,
            fn=lambda: onnx_birefnet.cutout_subject(
                input_image_path=f04_b1,
                output_path=f21_out,
                background_mode="transparent",
                task_tag="EXP06_F21_BIREFNET",
            ),
            guard=guard,
            benchmark_rows=rows,
            extra_detail_fn=lambda r: f"Dims={r.get('dimensions')} | Size={r.get('file_size_kb')}KB",
        )
        if f21_out.exists():
            build_gemini_preview_copy(f21_out, TEMP_DIR / "exp06_f21_birefnet_gemini.jpg")
        onnx_up_data["f21_birefnet"] = s_f21["result"]

        f22_out = TEMP_DIR / "exp06_f22_dwpose.png"
        s_f22 = run_step(
            stage="FASA-5",
            module_name="F22_hf_dwpose_extractor",
            test_case="DWPose Skeleton Extract",
            concurrency=1,
            fn=lambda: onnx_dwpose.extract_pose(
                input_image_path=f17_out if f17_out.exists() else f04_b1,
                output_path=f22_out,
                score_threshold=0.3,
                task_tag="EXP06_F22_DWPOSE",
            ),
            guard=guard,
            benchmark_rows=rows,
            extra_detail_fn=lambda r: f"Subjects={r.get('detected_subjects')} | Dims={r.get('dimensions')}",
        )
        if f22_out.exists():
            build_gemini_preview_copy(f22_out, TEMP_DIR / "exp06_f22_dwpose_gemini.jpg")
        onnx_up_data["f22_dwpose"] = s_f22["result"]

        f23_out = TEMP_DIR / "exp06_f23_depth_v2.png"
        s_f23 = run_step(
            stage="FASA-5",
            module_name="F23_hf_depth_anything_v2_extractor",
            test_case="Depth Anything V2 Base (inferno)",
            concurrency=1,
            fn=lambda: onnx_depth.extract_depth(
                input_image_path=f04_b2 if f04_b2.exists() else f04_b1,
                output_path=f23_out,
                colormap="inferno",
                task_tag="EXP06_F23_DEPTH_V2",
            ),
            guard=guard,
            benchmark_rows=rows,
            extra_detail_fn=lambda r: f"Dims={r.get('dimensions')} | Size={r.get('file_size_kb')}KB",
        )
        if f23_out.exists():
            build_gemini_preview_copy(f23_out, TEMP_DIR / "exp06_f23_depth_v2_gemini.jpg")
        onnx_up_data["f23_depth_v2"] = s_f23["result"]

    # --------------------------------------------------------------------------
    # FASA 6: UPSCALER 4X (F09..F11) & PEMBUNGKUS 300 DPI (F12) — 1x BERURUTAN
    # --------------------------------------------------------------------------
    f09_out = TEMP_DIR / "exp06_f09_photo_4x.png"
    if f04_b1.exists():
        s_f09 = run_step(
            stage="FASA-6",
            module_name="F09_hf_realesrgan_photo_upscaler",
            test_case="RealESRGAN_x4plus Photo 4x",
            concurrency=1,
            fn=lambda: up_photo.upscale_photo_4x(
                input_image_path=f04_b1,
                output_path=f09_out,
                tile_size=512,
                output_format="PNG",
                task_tag="EXP06_F09_PHOTO_4X",
            ),
            guard=guard,
            benchmark_rows=rows,
            extra_detail_fn=lambda r: f"{r.get('output_dimensions')} ({r.get('output_megapixels')} MP)",
        )
        sim_09 = compare_base_and_upscaled(f04_b1, f09_out) if f09_out.exists() else {}
        if f09_out.exists():
            build_gemini_preview_copy(f09_out, TEMP_DIR / "exp06_f09_photo_4x_gemini.jpg")
        onnx_up_data["f09_photo_4x"] = {**s_f09["result"], "similarity_vs_base": sim_09}

    f10_out = TEMP_DIR / "exp06_f10_ultrasharp_4x.png"
    if f04_b2.exists():
        s_f10 = run_step(
            stage="FASA-6",
            module_name="F10_hf_ultrasharp_detail_upscaler",
            test_case="4x-UltraSharp Detail 4x",
            concurrency=1,
            fn=lambda: up_ultra.upscale_detail_4x(
                input_image_path=f04_b2,
                output_path=f10_out,
                tile_size=512,
                output_format="PNG",
                task_tag="EXP06_F10_ULTRA_4X",
            ),
            guard=guard,
            benchmark_rows=rows,
            extra_detail_fn=lambda r: f"{r.get('output_dimensions')} ({r.get('output_megapixels')} MP)",
        )
        sim_10 = compare_base_and_upscaled(f04_b2, f10_out) if f10_out.exists() else {}
        if f10_out.exists():
            build_gemini_preview_copy(f10_out, TEMP_DIR / "exp06_f10_ultrasharp_4x_gemini.jpg")
        onnx_up_data["f10_ultrasharp_4x"] = {**s_f10["result"], "similarity_vs_base": sim_10}

    f11_st_out = TEMP_DIR / "exp06_f11_anime_st_4x.png"
    if f05_out.exists():
        s_f11_st = run_step(
            stage="FASA-6",
            module_name="F11_hf_realesrgan_anime_upscaler",
            test_case="Anime 6B 4x (.safetensors)",
            concurrency=1,
            fn=lambda: up_anime.upscale_anime_4x(
                input_image_path=f05_out,
                output_path=f11_st_out,
                model_variant="safetensors",
                tile_size=512,
                task_tag="EXP06_F11_ST",
            ),
            guard=guard,
            benchmark_rows=rows,
            extra_detail_fn=lambda r: f"{r.get('output_dimensions')} ({r.get('output_megapixels')} MP)",
        )
        if f11_st_out.exists():
            build_gemini_preview_copy(f11_st_out, TEMP_DIR / "exp06_f11_anime_st_4x_gemini.jpg")
        onnx_up_data["f11_anime_st"] = s_f11_st["result"]

    f11_pth_out = TEMP_DIR / "exp06_f11_anime_pth_4x.png"
    if f06_out.exists():
        s_f11_pth = run_step(
            stage="FASA-6",
            module_name="F11_hf_realesrgan_anime_upscaler",
            test_case="Anime 6B 4x (.pth)",
            concurrency=1,
            fn=lambda: up_anime.upscale_anime_4x(
                input_image_path=f06_out,
                output_path=f11_pth_out,
                model_variant="pth",
                tile_size=512,
                task_tag="EXP06_F11_PTH",
            ),
            guard=guard,
            benchmark_rows=rows,
            extra_detail_fn=lambda r: f"{r.get('output_dimensions')} ({r.get('output_megapixels')} MP)",
        )
        if f11_pth_out.exists():
            build_gemini_preview_copy(f11_pth_out, TEMP_DIR / "exp06_f11_anime_pth_4x_gemini.jpg")
        onnx_up_data["f11_anime_pth"] = s_f11_pth["result"]

    # F12 Packager
    f12_out = TEMP_DIR / "exp06_f12_commercial_300dpi.jpg"
    f12_prev = TEMP_DIR / "exp06_f12_commercial_300dpi_gemini.jpg"
    if f09_out.exists():
        s_f12 = run_step(
            stage="FASA-6",
            module_name="F12_hf_stock_commercial_packager",
            test_case="Stock Packager 300 DPI >= 4.2 MP",
            concurrency=1,
            fn=lambda: packager.package_stock_asset(
                input_image_path=f09_out,
                output_path=f12_out,
                preview_path=f12_prev,
                skip_upscale=True,
                min_megapixels=4.2,
                dpi=300,
                title="Ceramic Pour Over Coffee Dripper on Sunlit Walnut Table",
                description="Minimalist morning coffee brewing setup in natural window sunlight.",
                keywords=["coffee", "ceramic", "pour over", "morning", "sunlight", "wooden table"],
            ),
            guard=guard,
            benchmark_rows=rows,
            extra_detail_fn=lambda r: (
                f"{r.get('output_dimensions')} | {r.get('output_megapixels')} MP | {r.get('file_size_mb')} MB"
            ),
            fallback_health=False,
        )
        onnx_up_data["f12_packager"] = s_f12["result"]

    # --------------------------------------------------------------------------
    # FASA 7: F13 END-TO-END ROUTER + F01 /UNLOAD RAM
    # --------------------------------------------------------------------------
    f13_base = TEMP_DIR / "exp06_f13_base.png"
    f13_final = TEMP_DIR / "exp06_f13_final_300dpi.jpg"
    f13_prev = TEMP_DIR / "exp06_f13_final_gemini.jpg"
    s_f13 = run_step(
        stage="FASA-7",
        module_name="F13_hf_mini_pipeline_router",
        test_case="End-to-End Pipeline (Gen+VLM+4x+300DPI)",
        concurrency=1,
        fn=lambda: router.run_single_asset_pipeline(
            prompt=p_flux_onnx["F13_PIPE_01"]["prompt"],
            output_path=f13_final,
            preview_path=f13_prev,
            keep_base_path=f13_base,
            style_mode="BASE",
            aspect_ratio=p_flux_onnx["F13_PIPE_01"]["ratio"],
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
        ),
        guard=guard,
        benchmark_rows=rows,
        extra_detail_fn=lambda r: f"{r.get('output_dimensions')} ({r.get('output_megapixels')} MP)",
    )
    onnx_up_data["f13_pipeline"] = s_f13["result"]

    unload_after = guard.unload_idle_ram()
    total_sec = round(time.perf_counter() - t_suite, 2)
    suite_finished = now_ts()

    # --------------------------------------------------------------------------
    # TULIS LAPORAN .JSON & .TXT DI TEMP/
    # --------------------------------------------------------------------------
    JSON_OUT_01_LLM_VLM.write_text(json.dumps(llm_vlm_data, indent=2, ensure_ascii=False), encoding="utf-8")
    JSON_OUT_02_FLUX_LORAS.write_text(json.dumps(flux_data, indent=2, ensure_ascii=False), encoding="utf-8")
    JSON_OUT_03_ONNX_UPSCALERS.write_text(json.dumps(onnx_up_data, indent=2, ensure_ascii=False), encoding="utf-8")

    passed_cnt = sum(1 for r in rows if r["ok"])
    summary: Dict[str, Any] = {
        "ok": passed_cnt == len(rows),
        "benchmark_id": "exp06_mini_engine_23mod_benchmark",
        "space_id": guard.space_id,
        "started_at": suite_started,
        "finished_at": suite_finished,
        "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_elapsed_sec": total_sec,
        "modules_covered": 23,
        "tests_passed": passed_cnt,
        "tests_total": len(rows),
        "ram_used_before_gb": f1["result"].get("ram_used_gb"),
        "ram_free_before_gb": f1["result"].get("ram_free_gb"),
        "ram_used_after_unload_gb": unload_after.get("ram_used_gb"),
        "ram_free_after_unload_gb": unload_after.get("ram_free_gb"),
        "reports_written": [
            str(JSON_OUT_01_LLM_VLM),
            str(JSON_OUT_02_FLUX_LORAS),
            str(JSON_OUT_03_ONNX_UPSCALERS),
            str(JSON_OUT_04_FULL_SUMMARY),
            str(TXT_OUT_FULL_REPORT),
        ],
        "benchmark_matrix": rows,
    }
    JSON_OUT_04_FULL_SUMMARY.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Laporan teks mudah dibaca / dikongsi
    lines = [
        "=" * 92,
        "LAPORAN PENANDA ARAS 23 MODUL MINI-ENGINE (EXP06)",
        f"Space       : {guard.space_id}",
        f"Mula        : {suite_started} | Tamat: {suite_finished} | Jumlah: {total_sec:.2f}s",
        f"Keputusan   : {passed_cnt}/{len(rows)} LULUS",
        f"RAM Sebelum : used={f1['result'].get('ram_used_gb')} GB | free={f1['result'].get('ram_free_gb')} GB",
        f"RAM Unload  : used={unload_after.get('ram_used_gb')} GB | free={unload_after.get('ram_free_gb')} GB",
        "=" * 92,
    ]
    for r in rows:
        st = "PASS" if r["ok"] else "FAIL"
        lines.append(
            f"[{r['started_at']} -> {r['finished_at']}] [{st}] {r['stage']} | {r['module']} | "
            f"{r['test_case']} | {r['elapsed_sec']:.2f}s | RAM={r['space_ram_used_gb']}GB/{r['space_ram_free_gb']}GB | "
            f"Thr={r['space_threads']} | {r['detail']}"
        )
    TXT_OUT_FULL_REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")

    tbl = Table(title="Keputusan Penanda Aras 23 Modul Mini-Engine (F01 - F23)", border_style="green")
    tbl.add_column("Modul", style="bold cyan")
    tbl.add_column("Ujian", style="white")
    tbl.add_column("Status", justify="center")
    tbl.add_column("Masa (s)", justify="right", style="bold yellow")
    tbl.add_column("RAM Used/Free", justify="center", style="magenta")
    tbl.add_column("Metrik / Ralat", style="dim")

    for r in rows:
        st = "[bold green]PASS[/bold green]" if r["ok"] else "[bold red]FAIL[/bold red]"
        tbl.add_row(
            r["module"],
            r["test_case"],
            st,
            f"{r['elapsed_sec']:.2f}s",
            f"{r['space_ram_used_gb']}/{r['space_ram_free_gb']} GB",
            r["detail"],
        )
    console.print(tbl)
    log_exp06(
        "SELESAI",
        f"Lulus={passed_cnt}/{len(rows)} | Laporan JSON & TXT disimpan di {TEMP_DIR}",
        elapsed=total_sec,
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="EXP06: Penanda Aras Penuh 23 Modul Mini-Engine (F01-F23)")
    parser.add_argument("--dry-run", action="store_true", help="Sahkan import 23 modul & fail prom tanpa panggilan Space.")
    parser.add_argument("--llm-concurrent", type=int, default=4, help="Bilangan panggilan serentak LLM (2-4, lalai 4).")
    parser.add_argument("--vlm-concurrent", type=int, default=2, help="Bilangan panggilan serentak VLM (2-4, lalai 2).")
    args = parser.parse_args()

    if args.dry_run:
        p1 = load_prompt_table(PROMPT_FILE_LLM_VLM)
        p2 = load_prompt_table(PROMPT_FILE_FLUX_ONNX)
        log_exp06(
            "DRY-RUN",
            f"23/23 modul F01-F23 berjaya diimport | Prom LLM/VLM={len(p1)} | Prom FLUX/ONNX={len(p2)} | "
            f"Space={get_mini_space_guard().space_id}",
        )
    else:
        run_exp06_benchmark(
            llm_concurrent=max(2, min(4, args.llm_concurrent)),
            vlm_concurrent=max(2, min(4, args.vlm_concurrent)),
        )
