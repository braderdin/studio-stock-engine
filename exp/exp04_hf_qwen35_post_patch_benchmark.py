#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE - PENANDA ARAS PASCA-KEMASKINI & TOK/S (EXP04)
# LOKASI: /home/braderdin/studio-stock-engine/exp/exp04_hf_qwen35_post_patch_benchmark.py
# MODUL : core/A13_hf_qwen35_llm_engine.py & core/A14_hf_qwen35_vlm_ocr_engine.py
# SPACE : braderdin007/mini-engine (16 vCPU + 100 GB Cap | 15 LLM + 15 VLM)
#
# SKOP VERIFIKASI & PENANDA ARAS:
# 1. Verifikasi `/health` & `/unload` tanpa ralat `403 Forbidden` (semak slot 15+15)
# 2. Verifikasi `A13` mod Thinking (`enable_thinking=True`) vs `no_thinking=True`
#    serta panggilan bebas `system_prompt` daripada fail pengimport
# 3. Penanda aras kelajuan penjanaan (`tok/s` inferens Space & `tok/s` hujung-ke-hujung)
# 4. Verifikasi `A14` VLM OCR Bahasa Inggeris (384px & 512px) tanpa pemotongan latar
#    belakang serta sokongan `custom_prompt` daripada fail pengimport
# 5. Ujian beban serentak bercampur (LLM + VLM serentak) & nyahmuat RAM akhir
# 6. Simpan laporan lengkap `.json` di `/home/braderdin/studio-stock-engine/temp/`
# ==============================================================================

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List

import psutil
from PIL import Image, ImageDraw

PROJECT_ROOT = Path("/home/braderdin/studio-stock-engine")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.A13_hf_qwen35_llm_engine import get_hf_llm_engine
from core.A14_hf_qwen35_vlm_ocr_engine import get_hf_vlm_ocr_engine

TEMP_OUTPUT_DIR = PROJECT_ROOT / "temp"


def _ts() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _log(tag: str, msg: str) -> None:
    print(f"[{_ts()}] [{tag}] {msg}", flush=True)


def _calc_tok_per_sec(tokens: int, sec: float) -> float:
    if tokens <= 0 or sec <= 0.0:
        return 0.0
    return round(tokens / sec, 2)


def get_local_telemetry() -> Dict[str, Any]:
    proc = psutil.Process(os.getpid())
    vm = psutil.virtual_memory()
    return {
        "timestamp": _ts(),
        "local_cpu_percent": psutil.cpu_percent(interval=0.1),
        "local_process_rss_mb": round(proc.memory_info().rss / (1024 * 1024), 2),
        "local_system_ram_used_gb": round(vm.used / (1024 ** 3), 2),
        "local_system_ram_avail_gb": round(vm.available / (1024 ** 3), 2),
    }


def _build_english_ocr_test_image(tag_label: str) -> bytes:
    """Menjana imej ujian sintetik dengan teks jelas, 4 objek & latar bergradien."""
    w, h = 1024, 768
    img = Image.new("RGB", (w, h), (18, 45, 86))
    draw = ImageDraw.Draw(img)

    for y in range(h):
        ratio = y / max(1, h - 1)
        r = int(18 + (232 - 18) * ratio)
        g = int(45 + (142 - 45) * ratio)
        b = int(86 + (42 - 86) * ratio)
        draw.line([(0, y), (w, y)], fill=(r, g, b))

    draw.rectangle([90, 85, 934, 330], fill=(248, 250, 252), outline=(15, 23, 42), width=6)
    draw.ellipse([120, 410, 320, 610], fill=(220, 38, 38), outline=(255, 255, 255), width=5)
    draw.rectangle([410, 420, 620, 600], fill=(22, 163, 74), outline=(255, 255, 255), width=5)
    draw.polygon([(810, 410), (690, 605), (930, 605)], fill=(250, 204, 21), outline=(15, 23, 42))

    draw.text((135, 135), f"MINI ENGINE VERIFY :: {tag_label}", fill=(15, 23, 42))
    draw.text((135, 205), "QWEN3.5-4B VLM OCR ENGLISH ARCHIVE", fill=(30, 64, 175))
    draw.text((135, 265), "BATCH-ID: 2026-12-EXP04-OK", fill=(21, 128, 61))

    buf = BytesIO()
    img.save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def step1_verify_health_and_unload(llm: Any) -> Dict[str, Any]:
    """Langkah 1: Sahkan /health & /unload berfungsi bersih tanpa ralat 403 Forbidden."""
    t0 = time.perf_counter()
    _log("STEP-1", "Mula Langkah 1 :: Verifikasi /health & /unload HF Space tanpa ralat 403...")

    h1 = llm.check_space_health()
    tel = h1.get("telemetry") if isinstance(h1.get("telemetry"), dict) else {}
    pool = tel.get("concurrency_and_ram") if isinstance(tel.get("concurrency_and_ram"), dict) else {}
    cpu_g = tel.get("cpu_guard") if isinstance(tel.get("cpu_guard"), dict) else {}

    _log(
        "STEP-1",
        f"Health ok={h1.get('ok')} ({h1.get('elapsed_sec')}s) | "
        f"vCPU={cpu_g.get('total_usable_vcpus')} | RAM={pool.get('ram_used_gb')}/{pool.get('ram_limit_gb')} GB | "
        f"MaxLLM={pool.get('max_llm_concurrent')} | MaxVLM={pool.get('max_vlm_concurrent')} | Err={h1.get('error')}",
    )

    u1 = llm.unload_remote_ram()
    _log("STEP-1", f"Unload ok={u1.get('ok')} ({u1.get('elapsed_sec')}s) | Err={u1.get('error')}")

    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "step": "STEP_1_HEALTH_AND_UNLOAD_BUG_CHECK",
        "elapsed_sec": elapsed,
        "health_ok": bool(h1.get("ok")),
        "unload_ok": bool(u1.get("ok")),
        "health_telemetry": tel,
        "unload_telemetry": u1.get("telemetry"),
        "errors": [e for e in (h1.get("error"), u1.get("error")) if e],
    }


def step2_verify_thinking_and_tok_per_sec(llm: Any) -> Dict[str, Any]:
    """Langkah 2: Uji Thinking vs No-Thinking, panggilan bebas system_prompt & ukur tok/s."""
    t0 = time.perf_counter()
    _log("STEP-2", "Mula Langkah 2 :: Ujian Thinking vs No-Thinking, Prompt Bebas & Penanda Aras tok/s...")

    cases_spec = [
        {
            "name": "NO_THINKING_SHORT_PROMPT_ONLY",
            "user_prompt": "List 5 essential camera settings for night street photography in concise bullet points.",
            "system_prompt": "",
            "mood_code": "M3_FAKTA_KETAT",
            "max_tokens": 512,
            "enable_thinking": False,
            "no_thinking": True,
        },
        {
            "name": "NO_THINKING_MEDIUM_PARAGRAPH",
            "user_prompt": (
                "Write a detailed 3-paragraph editorial description of misty highland tea plantations at dawn, "
                "focusing on natural light, dew textures, and atmospheric depth."
            ),
            "system_prompt": "You are a commercial stock photography editor.",
            "mood_code": "M4_ULASAN_SEIMBANG",
            "max_tokens": 1024,
            "enable_thinking": False,
            "no_thinking": True,
        },
        {
            "name": "THINKING_MODE_REASONING",
            "user_prompt": (
                "A photographer shoots at f/2.8, 1/60s, ISO 800 and wants the exact same exposure at f/5.6 and ISO 1600. "
                "Calculate the required shutter speed step by step and give the final fraction."
            ),
            "system_prompt": "You are an optical physics expert.",
            "mood_code": "M2_ANALISIS_TEPAT",
            "max_tokens": 4096,
            "enable_thinking": True,
            "no_thinking": False,
        },
    ]

    results: List[Dict[str, Any]] = []
    for spec in cases_spec:
        tc0 = time.perf_counter()
        _log("STEP-2", f"Menjalankan kes: {spec['name']} (enable_thinking={spec['enable_thinking']})...")
        res = llm.generate_stateless(
            user_prompt=spec["user_prompt"],
            system_prompt=spec["system_prompt"],
            mood_code=spec["mood_code"],
            n_ctx=16384,
            max_tokens=spec["max_tokens"],
            enable_thinking=spec["enable_thinking"],
            no_thinking=spec["no_thinking"],
            task_tag=spec["name"],
        )
        c_sec = round(time.perf_counter() - tc0, 2)
        s_met = res.get("space_metrics") or {}
        infer_sec = float(s_met.get("infer_sec") or 0.0)
        comp_tok = int(res.get("completion_tokens") or 0)
        prompt_tok = int(res.get("prompt_tokens") or 0)
        think_txt = str(res.get("thinking_text") or "")
        final_txt = str(res.get("text") or "")

        infer_tps = _calc_tok_per_sec(comp_tok, infer_sec)
        e2e_tps = _calc_tok_per_sec(comp_tok, c_sec)

        _log(
            "STEP-2",
            f"{spec['name']} siap ({c_sec:.2f}s) | Tokens={comp_tok} | "
            f"Infer tok/s={infer_tps} | E2E tok/s={e2e_tps} | "
            f"Thinking chars={len(think_txt)} | Final chars={len(final_txt)}",
        )
        results.append({
            "case": spec["name"],
            "ok": res.get("ok"),
            "enable_thinking": spec["enable_thinking"],
            "prompt_tokens": prompt_tok,
            "completion_tokens": comp_tok,
            "space_infer_sec": infer_sec,
            "total_client_sec": c_sec,
            "infer_tok_per_sec": infer_tps,
            "end_to_end_tok_per_sec": e2e_tps,
            "threads_allocated": s_met.get("threads_allocated"),
            "thinking_chars": len(think_txt),
            "final_chars": len(final_txt),
            "thinking_preview": think_txt[:350],
            "final_answer_preview": final_txt[:350],
            "error": res.get("error"),
        })

    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "step": "STEP_2_THINKING_AND_TOK_PER_SEC_BENCHMARK",
        "elapsed_sec": elapsed,
        "cases": results,
    }


def step3_verify_vlm_english_and_custom_prompt(vlm: Any) -> Dict[str, Any]:
    """Langkah 3: Uji VLM OCR English (384px & 512px), semak laporan 40w penuh, custom_prompt & tok/s."""
    t0 = time.perf_counter()
    _log("STEP-3", "Mula Langkah 3 :: Verifikasi VLM English (384px & 512px), Custom Prompt & tok/s...")

    vlm_runs: List[Dict[str, Any]] = []

    # 3A & 3B: Standard English 40-word OCR pada 384px dan 512px
    for idx, dim_px in enumerate((384, 512), start=1):
        tv0 = time.perf_counter()
        img_bytes = _build_english_ocr_test_image(f"RES-{dim_px}PX")
        res = vlm.analyze_single_image(
            image_source=img_bytes,
            image_index=idx,
            total_images=3,
            image_max_dim=dim_px,
            topic_hint="Commercial archive signboard and geometric shapes",
        )
        v_sec = round(time.perf_counter() - tv0, 2)
        s_met = res.get("space_metrics") or {}
        infer_sec = float(s_met.get("infer_sec") or 0.0)
        # Anggaran token output daripada teks mentah jika usage tidak dihantar
        raw_words = len(str(res.get("raw_text") or "").split())
        approx_out_tokens = max(1, int(round(raw_words * 1.35)))
        infer_tps = _calc_tok_per_sec(approx_out_tokens, infer_sec)

        report_txt = str(res.get("ocr_report") or "")
        bg_detail = str(res.get("background_color_detail") or "")
        bg_intact = bool(bg_detail) and (bg_detail.rstrip(".").lower() in report_txt.lower())

        _log(
            "STEP-3",
            f"VLM English {dim_px}px siap ({v_sec:.2f}s) | Infer={infer_sec:.2f}s (~{infer_tps} tok/s) | "
            f"Words={res.get('word_count')}w | BG_Intact={bg_intact}",
        )
        _log("STEP-3-OCR", f"[{dim_px}px] {report_txt}")

        vlm_runs.append({
            "mode": f"STANDARD_ENGLISH_OCR_{dim_px}PX",
            "ok": res.get("ok"),
            "image_dim_px": dim_px,
            "actual_dimensions": res.get("dimensions"),
            "compressed_kb": res.get("compressed_kb"),
            "total_client_sec": v_sec,
            "space_infer_sec": infer_sec,
            "approx_infer_tok_per_sec": infer_tps,
            "word_count": res.get("word_count"),
            "background_detail_intact": bg_intact,
            "visible_text": res.get("visible_text"),
            "ocr_report": report_txt,
            "error": res.get("error"),
        })

    # 3C: Custom Prompt daripada fail pengimport pada 512px
    tv_cust = time.perf_counter()
    img_bytes_cust = _build_english_ocr_test_image("CUSTOM-PROMPT")
    custom_q = (
        "Inspect this image and answer in 2 concise English sentences: "
        "1) What is the exact batch ID written on the white sign? "
        "2) What colors are the three geometric shapes at the bottom?"
    )
    res_cust = vlm.analyze_single_image(
        image_source=img_bytes_cust,
        image_index=3,
        total_images=3,
        image_max_dim=512,
        custom_prompt=custom_q,
        custom_system_prompt="You are a strict visual QA auditor. Answer directly in English.",
    )
    cust_sec = round(time.perf_counter() - tv_cust, 2)
    s_met_c = res_cust.get("space_metrics") or {}
    infer_sec_c = float(s_met_c.get("infer_sec") or 0.0)
    cust_answer = str(res_cust.get("text") or "")

    _log("STEP-3", f"VLM Custom Prompt 512px siap ({cust_sec:.2f}s) | Answer: {cust_answer}")
    vlm_runs.append({
        "mode": "CUSTOM_PROMPT_OVERRIDE_512PX",
        "ok": res_cust.get("ok"),
        "image_dim_px": 512,
        "total_client_sec": cust_sec,
        "space_infer_sec": infer_sec_c,
        "custom_answer": cust_answer,
        "error": res_cust.get("error"),
    })

    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "step": "STEP_3_VLM_ENGLISH_AND_CUSTOM_PROMPT",
        "elapsed_sec": elapsed,
        "runs": vlm_runs,
    }


def step4_mixed_concurrent_llm_vlm_test(llm: Any, vlm: Any) -> Dict[str, Any]:
    """Langkah 4: Uji 6 LLM + 2 VLM berjalan serentak (menguji pengasingan slot 15 LLM + 15 VLM)."""
    t0 = time.perf_counter()
    _log("STEP-4", "Mula Langkah 4 :: Ujian Serentak Bercampur (6 LLM + 2 VLM serentak)...")

    shared_img = _build_english_ocr_test_image("CONCURRENT-VLM")

    def _run_llm_worker(i: int) -> Dict[str, Any]:
        tw = time.perf_counter()
        r = llm.generate_stateless(
            user_prompt=f"Task {i}: Describe a misty pine forest at sunrise in 2 English sentences.",
            mood_code="M3_FAKTA_KETAT",
            max_tokens=256,
            no_thinking=True,
            task_tag=f"MIX_LLM_{i}",
        )
        sec = round(time.perf_counter() - tw, 2)
        sm = r.get("space_metrics") or {}
        ps = sm.get("pool_snapshot") or {}
        tok = int(r.get("completion_tokens") or 0)
        inf_s = float(sm.get("infer_sec") or 0.0)
        return {
            "kind": "LLM",
            "index": i,
            "ok": r.get("ok"),
            "client_sec": sec,
            "infer_sec": inf_s,
            "infer_tok_per_sec": _calc_tok_per_sec(tok, inf_s),
            "queue_wait_sec": sm.get("queue_wait_sec"),
            "threads_allocated": sm.get("threads_allocated"),
            "hf_ram_used_gb": ps.get("ram_used_gb"),
            "hf_active_llm": ps.get("active_llm_calls"),
            "hf_active_vlm": ps.get("active_vlm_calls"),
            "error": r.get("error"),
        }

    def _run_vlm_worker(i: int) -> Dict[str, Any]:
        tw = time.perf_counter()
        r = vlm.analyze_single_image(
            image_source=shared_img,
            image_index=i,
            total_images=2,
            image_max_dim=384,
            custom_prompt="State the visible text on the white sign in one short English sentence.",
        )
        sec = round(time.perf_counter() - tw, 2)
        sm = r.get("space_metrics") or {}
        ps = sm.get("pool_snapshot") or {}
        return {
            "kind": "VLM",
            "index": i,
            "ok": r.get("ok"),
            "client_sec": sec,
            "infer_sec": sm.get("infer_sec"),
            "queue_wait_sec": sm.get("queue_wait_sec"),
            "threads_allocated": sm.get("threads_allocated"),
            "hf_ram_used_gb": ps.get("ram_used_gb"),
            "hf_active_llm": ps.get("active_llm_calls"),
            "hf_active_vlm": ps.get("active_vlm_calls"),
            "error": r.get("error"),
        }

    tasks_out: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [_run_llm_worker(i) for i in range(1, 7)]
        futures = [ex.submit(_run_llm_worker, i) for i in range(1, 7)] + [
            ex.submit(_run_vlm_worker, j) for j in range(1, 3)
        ]
        _ = futs  # pastikan tiada amaran pemboleh ubah tidak digunakan
        for f in as_completed(futures):
            tasks_out.append(f.result())

    # Semak status kesihatan puncak sebelum unload & selepas unload
    health_before_unload = llm.check_space_health()
    unload_final = llm.unload_remote_ram()
    health_after_unload = llm.check_space_health()

    peak_ram = max((float(x.get("hf_ram_used_gb") or 0.0) for x in tasks_out), default=0.0)
    ok_all = sum(1 for x in tasks_out if x.get("ok"))
    elapsed = round(time.perf_counter() - t0, 2)

    _log(
        "STEP-4",
        f"Selesai Langkah 4 ({elapsed:.2f}s) | Berjaya={ok_all}/{len(tasks_out)} | "
        f"Puncak HF RAM={peak_ram:.2f} GB | Unload akhir ok={unload_final.get('ok')}",
    )

    return {
        "step": "STEP_4_MIXED_CONCURRENT_LLM_VLM",
        "elapsed_sec": elapsed,
        "succeeded": ok_all,
        "total_tasks": len(tasks_out),
        "peak_hf_ram_used_gb": peak_ram,
        "tasks": tasks_out,
        "health_before_unload": health_before_unload.get("telemetry"),
        "unload_final_ok": unload_final.get("ok"),
        "health_after_unload": health_after_unload.get("telemetry"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="EXP04: Penanda Aras Pasca-Kemaskini A13 & A14 (Bugs + tok/s)")
    parser.add_argument("--dry-run", action="store_true", help="Papar konfigurasi aktif tanpa menjalankan ujian langsung.")
    args = parser.parse_args()

    llm = get_hf_llm_engine()
    vlm = get_hf_vlm_ocr_engine()

    if args.dry_run:
        print(
            json.dumps(
                {
                    "experiment": "exp04_hf_qwen35_post_patch_benchmark",
                    "timestamp": _ts(),
                    "a13_summary": llm.get_settings_summary(),
                    "a14_summary": vlm.get_settings_summary(),
                    "local_telemetry": get_local_telemetry(),
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return

    t_start = time.perf_counter()
    started_at = _ts()
    _log("EXP04-START", "Memulakan ujian pengesahan pepijat & penanda aras tok/s (A13 + A14)...")

    s1 = step1_verify_health_and_unload(llm)
    s2 = step2_verify_thinking_and_tok_per_sec(llm)
    s3 = step3_verify_vlm_english_and_custom_prompt(vlm)
    s4 = step4_mixed_concurrent_llm_vlm_test(llm, vlm)

    total_sec = round(time.perf_counter() - t_start, 2)
    finished_at = _ts()

    TEMP_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_stamped = TEMP_OUTPUT_DIR / f"exp04_hf_qwen35_post_patch_{stamp}.json"
    out_latest = TEMP_OUTPUT_DIR / "exp04_hf_qwen35_post_patch_latest.json"

    report: Dict[str, Any] = {
        "experiment": "exp04_hf_qwen35_post_patch_benchmark",
        "space_id": llm.space_id,
        "started_at": started_at,
        "finished_at": finished_at,
        "total_elapsed_sec": total_sec,
        "step_1_health_and_unload": s1,
        "step_2_thinking_and_tok_per_sec": s2,
        "step_3_vlm_english_and_custom_prompt": s3,
        "step_4_mixed_concurrent_llm_vlm": s4,
    }

    txt_json = json.dumps(report, indent=2, ensure_ascii=False)
    out_stamped.write_text(txt_json, encoding="utf-8")
    out_latest.write_text(txt_json, encoding="utf-8")

    _log("EXP04-DONE", f"Semua ujian selesai dalam {total_sec:.2f}s.")
    _log("EXP04-DONE", f"Laporan disimpan ke: {out_stamped}")


if __name__ == "__main__":
    main()
