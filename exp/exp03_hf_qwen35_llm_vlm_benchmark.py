#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE - PENANDA ARAS & UJIAN BEBAN LLM + VLM HF (EXP03)
# LOKASI: /home/braderdin/studio-stock-engine/exp/exp03_hf_qwen35_llm_vlm_benchmark.py
# MODUL : core/A13_hf_qwen35_llm_engine.py & core/A14_hf_qwen35_vlm_ocr_engine.py
# SPACE : braderdin007/mini-engine (16 vCPU + 98 GB RAM | Max 10 Concurrent + Queue)
#
# SKOP UJIAN & PENANDA ARAS:
# 1. Ujian Panjang Aksara : 200 aksara, 500 aksara, 1000 aksara
# 2. Ujian Mod Penaakulan : Thinking Mode (`enable_thinking=True`) vs
#                           No-Thinking Mode (`no_thinking=True`)
# 3. Ujian Beban Tunggal  : Penggunaan RAM & CPU per 1 panggilan LLM + Unload
# 4. Ujian Konkurensi 11x : 11 panggilan LLM serentak (menguji had 10 serentak
#                           & giliran Queue panggilan ke-11 + puncak RAM/CPU HF)
# 5. Ujian VLM OCR        : Resolusi 384px & 512px (1 gambar per proses terasing)
# 6. Output Debugging     : Log timestamp terminal + laporan penuh `.json` di
#                           `/home/braderdin/studio-stock-engine/temp/`
# ==============================================================================

import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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


def _log(step_tag: str, msg: str) -> None:
    print(f"[{_ts()}] [{step_tag}] {msg}", flush=True)


def get_local_machine_telemetry() -> Dict[str, Any]:
    """Merekod penggunaan CPU & RAM mesin lokal (WSL / GitHub Actions runner)."""
    proc = psutil.Process(os.getpid())
    vm = psutil.virtual_memory()
    return {
        "timestamp": _ts(),
        "local_cpu_percent": psutil.cpu_percent(interval=0.1),
        "local_cpu_cores": os.cpu_count() or 1,
        "local_process_rss_mb": round(proc.memory_info().rss / (1024 * 1024), 2),
        "local_system_ram_used_gb": round(vm.used / (1024 ** 3), 2),
        "local_system_ram_avail_gb": round(vm.available / (1024 ** 3), 2),
        "local_system_ram_percent": vm.percent,
    }


def capture_full_telemetry(llm_engine: Any, label: str) -> Dict[str, Any]:
    """Menggabungkan telemetri lokal dan telemetri RAM/CPU/Queue HF Space."""
    t0 = time.perf_counter()
    local_tel = get_local_machine_telemetry()
    hf_health = llm_engine.check_space_health()
    hf_tel = hf_health.get("telemetry") if isinstance(hf_health, dict) else {}
    if not isinstance(hf_tel, dict):
        hf_tel = {}

    cpu_guard = hf_tel.get("cpu_guard") if isinstance(hf_tel.get("cpu_guard"), dict) else {}
    ram_pool = hf_tel.get("concurrency_and_ram") if isinstance(hf_tel.get("concurrency_and_ram"), dict) else {}

    return {
        "label": label,
        "captured_at": _ts(),
        "probe_elapsed_sec": round(time.perf_counter() - t0, 2),
        "local": local_tel,
        "hf_space": {
            "ok": hf_health.get("ok", False),
            "space_id": hf_health.get("space_id", ""),
            "usable_vcpus": cpu_guard.get("total_usable_vcpus"),
            "cgroup_cpu_max": cpu_guard.get("cgroup_cpu_max"),
            "ram_used_gb": ram_pool.get("ram_used_gb"),
            "ram_limit_gb": ram_pool.get("ram_limit_gb"),
            "ram_free_gb": ram_pool.get("ram_free_gb"),
            "ram_percent": ram_pool.get("ram_percent"),
            "active_calls_now": ram_pool.get("active_calls_now"),
            "queued_calls_waiting": ram_pool.get("queued_calls_waiting"),
            "total_queued_events": ram_pool.get("total_queued_events"),
            "workers_in_ram_total": ram_pool.get("workers_in_ram_total"),
            "llm_workers_in_ram": ram_pool.get("llm_workers_in_ram"),
            "vlm_workers_in_ram": ram_pool.get("vlm_workers_in_ram"),
            "total_ram_unloads": ram_pool.get("total_ram_unloads"),
            "error": hf_health.get("error"),
        },
    }


def _build_synthetic_ocr_test_image(variant: str = "384") -> bytes:
    """
    Menjana imej ujian sintetik beresolusi tinggi dengan teks jelas, berbilang objek,
    dan latar belakang bergradien warna untuk menguji ketepatan VLM OCR (384px & 512px).
    """
    w, h = 1024, 768
    img = Image.new("RGB", (w, h), (22, 58, 99))
    draw = ImageDraw.Draw(img)

    # Latar belakang bergradien biru tua ke jingga keemasan
    for y in range(h):
        ratio = y / max(1, h - 1)
        r = int(22 + (218 - 22) * ratio)
        g = int(58 + (135 - 58) * ratio)
        b = int(99 + (45 - 99) * ratio)
        draw.line([(0, y), (w, y)], fill=(r, g, b))

    # Objek 1: Kotak putih papan tanda utama
    draw.rectangle([90, 90, 934, 340], fill=(248, 250, 252), outline=(15, 23, 42), width=6)
    # Objek 2: Bulatan merah di kiri bawah
    draw.ellipse([120, 420, 320, 620], fill=(220, 38, 38), outline=(255, 255, 255), width=5)
    # Objek 3: Segi empat hijau di tengah bawah
    draw.rectangle([410, 430, 620, 610], fill=(22, 163, 74), outline=(255, 255, 255), width=5)
    # Objek 4: Segi tiga kuning di kanan bawah
    draw.polygon([(810, 420), (690, 615), (930, 615)], fill=(250, 204, 21), outline=(15, 23, 42))

    # Teks jelas pada papan tanda
    label_code = "BATCH-384PX" if variant == "384" else "BATCH-512PX"
    draw.text((140, 145), f"STUDIO STOCK ENGINE :: {label_code}", fill=(15, 23, 42))
    draw.text((140, 215), "PIXEL 9 PRO XL OPTICAL ARCHIVE 2026", fill=(30, 64, 175))
    draw.text((140, 275), "STATUS: VERIFIED ZERO-WATERMARK", fill=(21, 128, 61))

    buf = BytesIO()
    img.save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def run_step1_single_call_and_unload_benchmark(llm: Any) -> Dict[str, Any]:
    """Langkah 1: Mengukur baseline RAM/CPU, 1 panggilan tunggal LLM, dan nyahmuat RAM."""
    t0 = time.perf_counter()
    _log("STEP-1", "Mula Langkah 1 :: Penanda Aras Panggilan Tunggal LLM & Nyahmuat RAM...")

    tel_before = capture_full_telemetry(llm, "before_single_llm_call")
    _log(
        "STEP-1",
        f"Sebelum Panggilan -> HF RAM: {tel_before['hf_space']['ram_used_gb']} GB / "
        f"{tel_before['hf_space']['ram_limit_gb']} GB | Workers={tel_before['hf_space']['workers_in_ram_total']}",
    )

    res = llm.generate_stateless(
        system_prompt="You are a concise technical assistant.",
        user_prompt="State the name of Malaysia's capital city and one famous landmark in two sentences.",
        mood_code="M3_FAKTA_KETAT",
        n_ctx=16384,
        max_tokens=512,
        no_thinking=True,
        task_tag="SINGLE_CALL_PROBE",
    )

    tel_after_call = capture_full_telemetry(llm, "immediately_after_single_llm_call")
    _log(
        "STEP-1",
        f"Selepas Panggilan ({res.get('elapsed_sec')}s) -> HF RAM: {tel_after_call['hf_space']['ram_used_gb']} GB | "
        f"Workers={tel_after_call['hf_space']['workers_in_ram_total']} | "
        f"Threads={res.get('space_metrics', {}).get('threads_allocated')}",
    )

    unload_res = llm.unload_remote_ram()
    tel_after_unload = capture_full_telemetry(llm, "after_remote_ram_unload")
    _log(
        "STEP-1",
        f"Selepas Unload RAM ({unload_res.get('elapsed_sec')}s) -> HF RAM: {tel_after_unload['hf_space']['ram_used_gb']} GB | "
        f"Workers={tel_after_unload['hf_space']['workers_in_ram_total']}",
    )

    elapsed = round(time.perf_counter() - t0, 2)
    _log("STEP-1", f"Selesai Langkah 1 dalam {elapsed:.2f}s")
    return {
        "step": "STEP_1_SINGLE_CALL_AND_UNLOAD",
        "elapsed_sec": elapsed,
        "telemetry_before": tel_before,
        "call_result": {
            "ok": res.get("ok"),
            "elapsed_sec": res.get("elapsed_sec"),
            "step_timings_sec": res.get("step_timings_sec"),
            "prompt_tokens": res.get("prompt_tokens"),
            "completion_tokens": res.get("completion_tokens"),
            "space_metrics": res.get("space_metrics"),
            "output_preview": str(res.get("text", ""))[:200],
            "error": res.get("error"),
        },
        "telemetry_after_call": tel_after_call,
        "telemetry_after_unload": tel_after_unload,
    }


def run_step2_char_length_benchmark(llm: Any) -> Dict[str, Any]:
    """Langkah 2: Ujian penjanaan teks 200 aksara, 500 aksara, dan 1000 aksara."""
    t0 = time.perf_counter()
    _log("STEP-2", "Mula Langkah 2 :: Ujian Penjanaan 200, 500 & 1000 Aksara...")

    targets = [
        (200, 600),
        (500, 1200),
        (1000, 2200),
    ]
    cases: List[Dict[str, Any]] = []

    for target_chars, max_tok in targets:
        tc0 = time.perf_counter()
        _log("STEP-2", f"Menjana teks sasaran ~{target_chars} aksara (no_thinking=True)...")
        prompt = (
            f"Write an informative, continuous descriptive paragraph in English about misty rainforest waterfalls "
            f"and mountain streams. Aim for approximately {target_chars} characters in total length. "
            f"Output plain prose only without bullet points or markdown headers."
        )
        res = llm.generate_stateless(
            system_prompt="You are a precise nature documentary writer. Follow target character length closely.",
            user_prompt=prompt,
            mood_code="M4_ULASAN_SEIMBANG",
            n_ctx=16384,
            max_tokens=max_tok,
            no_thinking=True,
            task_tag=f"CHARS_{target_chars}",
        )
        txt = str(res.get("text") or "")
        actual_chars = len(txt)
        actual_words = len(txt.split())
        case_sec = round(time.perf_counter() - tc0, 2)
        pool_snap = (res.get("space_metrics") or {}).get("pool_snapshot") or {}

        _log(
            "STEP-2",
            f"Sasaran {target_chars} aksara siap ({case_sec:.2f}s) -> Output={actual_chars} aksara ({actual_words} perkataan) | "
            f"Tokens={res.get('completion_tokens')} | HF RAM={pool_snap.get('ram_used_gb')} GB",
        )
        cases.append({
            "target_chars": target_chars,
            "actual_chars": actual_chars,
            "actual_words": actual_words,
            "char_diff": actual_chars - target_chars,
            "ok": res.get("ok"),
            "elapsed_sec": case_sec,
            "step_timings_sec": res.get("step_timings_sec"),
            "prompt_tokens": res.get("prompt_tokens"),
            "completion_tokens": res.get("completion_tokens"),
            "space_metrics": res.get("space_metrics"),
            "local_telemetry": get_local_machine_telemetry(),
            "output_text": txt,
            "error": res.get("error"),
        })

    elapsed = round(time.perf_counter() - t0, 2)
    _log("STEP-2", f"Selesai Langkah 2 dalam {elapsed:.2f}s")
    return {
        "step": "STEP_2_CHARACTER_LENGTH_BENCHMARK",
        "elapsed_sec": elapsed,
        "cases": cases,
    }


def run_step3_thinking_vs_nothinking_benchmark(llm: Any) -> Dict[str, Any]:
    """Langkah 3: Perbandingan prestasi Thinking Mode vs No-Thinking Mode."""
    t0 = time.perf_counter()
    _log("STEP-3", "Mula Langkah 3 :: Perbandingan Mod Thinking vs Mod No-Thinking...")

    test_prompt = (
        "A photographer captures 3 exposures of a river: 1/4s, 1.0s, and 2.5s at ISO 100. "
        "Explain briefly which shutter speed produces the smoothest silky water motion and why, in 3 concise sentences."
    )
    modes = [
        ("THINKING_MODE", True, False, 4096),
        ("NO_THINKING_MODE", False, True, 1024),
    ]
    results: List[Dict[str, Any]] = []

    for mode_label, en_think, no_think, max_tok in modes:
        tm0 = time.perf_counter()
        _log("STEP-3", f"Menguji {mode_label} (enable_thinking={en_think}, no_thinking={no_think})...")
        res = llm.generate_stateless(
            system_prompt="You are a technical photography instructor.",
            user_prompt=test_prompt,
            mood_code="M2_ANALISIS_TEPAT",
            n_ctx=16384,
            max_tokens=max_tok,
            enable_thinking=en_think,
            no_thinking=no_think,
            task_tag=mode_label,
        )
        m_sec = round(time.perf_counter() - tm0, 2)
        think_txt = str(res.get("thinking_text") or "")
        final_txt = str(res.get("text") or "")
        pool_snap = (res.get("space_metrics") or {}).get("pool_snapshot") or {}

        _log(
            "STEP-3",
            f"{mode_label} siap ({m_sec:.2f}s) -> Thinking chars={len(think_txt)} | "
            f"Final chars={len(final_txt)} | Completion tokens={res.get('completion_tokens')} | "
            f"HF RAM={pool_snap.get('ram_used_gb')} GB",
        )
        results.append({
            "mode": mode_label,
            "enable_thinking": en_think,
            "no_thinking": no_think,
            "ok": res.get("ok"),
            "elapsed_sec": m_sec,
            "step_timings_sec": res.get("step_timings_sec"),
            "thinking_chars": len(think_txt),
            "final_answer_chars": len(final_txt),
            "prompt_tokens": res.get("prompt_tokens"),
            "completion_tokens": res.get("completion_tokens"),
            "space_metrics": res.get("space_metrics"),
            "local_telemetry": get_local_machine_telemetry(),
            "thinking_preview": think_txt[:400],
            "final_answer": final_txt,
            "error": res.get("error"),
        })

    elapsed = round(time.perf_counter() - t0, 2)
    _log("STEP-3", f"Selesai Langkah 3 dalam {elapsed:.2f}s")
    return {
        "step": "STEP_3_THINKING_VS_NO_THINKING",
        "elapsed_sec": elapsed,
        "comparisons": results,
    }


def run_step4_11x_concurrent_stress_benchmark(llm: Any) -> Dict[str, Any]:
    """
    Langkah 4: Melancarkan 11 panggilan LLM serentak untuk menguji had maksimum
    10 panggilan serentak dan giliran Queue panggilan ke-11+ di braderdin007/mini-engine,
    sambil memantau puncak penggunaan RAM & CPU di HF Space dan mesin lokal.
    """
    t0 = time.perf_counter()
    total_parallel = 11
    _log("STEP-4", f"Mula Langkah 4 :: Ujian Beban {total_parallel} Panggilan Serentak (Had 10 + Queue 11+)...")

    tel_before = capture_full_telemetry(llm, "before_11x_concurrent")
    stop_monitor = threading.Event()
    timeline_samples: List[Dict[str, Any]] = []

    def _monitor_loop() -> None:
        while not stop_monitor.is_set():
            try:
                snap = capture_full_telemetry(llm, "during_11x_concurrent_load")
                timeline_samples.append(snap)
                hf_s = snap["hf_space"]
                _log(
                    "STEP-4-MONITOR",
                    f"HF Active={hf_s.get('active_calls_now')} | Queued={hf_s.get('queued_calls_waiting')} | "
                    f"HF RAM={hf_s.get('ram_used_gb')} GB ({hf_s.get('ram_percent')}%) | "
                    f"Workers={hf_s.get('workers_in_ram_total')} | Local CPU={snap['local']['local_cpu_percent']}%",
                )
            except Exception:
                pass
            stop_monitor.wait(3.0)

    mon_thread = threading.Thread(target=_monitor_loop, daemon=True)
    mon_thread.start()

    def _worker_call(idx: int) -> Dict[str, Any]:
        tw0 = time.perf_counter()
        res = llm.generate_stateless(
            system_prompt="You are a concise assistant.",
            user_prompt=f"Worker #{idx}: Give 2 short sentences describing tropical mountain mist at sunrise.",
            mood_code="M3_FAKTA_KETAT",
            n_ctx=16384,
            max_tokens=256,
            no_thinking=True,
            task_tag=f"CONCURRENT_11X_{idx:02d}",
        )
        w_sec = round(time.perf_counter() - tw0, 2)
        s_metrics = res.get("space_metrics") or {}
        p_snap = s_metrics.get("pool_snapshot") or {}
        return {
            "worker_index": idx,
            "ok": res.get("ok"),
            "total_client_sec": w_sec,
            "space_slot_id": s_metrics.get("slot_id"),
            "space_threads_allocated": s_metrics.get("threads_allocated"),
            "space_queue_wait_sec": s_metrics.get("queue_wait_sec"),
            "space_infer_sec": s_metrics.get("infer_sec"),
            "hf_ram_used_gb_at_finish": p_snap.get("ram_used_gb"),
            "hf_active_calls_at_finish": p_snap.get("active_calls_now"),
            "hf_queued_waiting_at_finish": p_snap.get("queued_calls_waiting"),
            "hf_total_queued_events": p_snap.get("total_queued_events"),
            "hf_workers_in_ram": p_snap.get("workers_in_ram_total"),
            "completion_tokens": res.get("completion_tokens"),
            "output_preview": str(res.get("text") or "")[:140],
            "error": res.get("error"),
        }

    worker_results: List[Dict[str, Any]] = []
    try:
        with ThreadPoolExecutor(max_workers=total_parallel) as executor:
            futures = [executor.submit(_worker_call, i) for i in range(1, total_parallel + 1)]
            for fut in as_completed(futures):
                worker_results.append(fut.result())
    finally:
        stop_monitor.set()
        mon_thread.join(timeout=5.0)

    worker_results.sort(key=lambda x: x["worker_index"])
    tel_after = capture_full_telemetry(llm, "after_11x_concurrent")

    # Kira statistik puncak dari sampel monitor & metrik pekerja
    peak_hf_ram_gb = 0.0
    peak_hf_active = 0
    peak_hf_queued = 0
    peak_hf_workers = 0
    peak_local_cpu = 0.0
    peak_local_rss_mb = 0.0

    for s in timeline_samples + [tel_before, tel_after]:
        hf_s = s.get("hf_space") or {}
        loc_s = s.get("local") or {}
        peak_hf_ram_gb = max(peak_hf_ram_gb, float(hf_s.get("ram_used_gb") or 0.0))
        peak_hf_active = max(peak_hf_active, int(hf_s.get("active_calls_now") or 0))
        peak_hf_queued = max(peak_hf_queued, int(hf_s.get("queued_calls_waiting") or 0))
        peak_hf_workers = max(peak_hf_workers, int(hf_s.get("workers_in_ram_total") or 0))
        peak_local_cpu = max(peak_local_cpu, float(loc_s.get("local_cpu_percent") or 0.0))
        peak_local_rss_mb = max(peak_local_rss_mb, float(loc_s.get("local_process_rss_mb") or 0.0))

    for w in worker_results:
        peak_hf_ram_gb = max(peak_hf_ram_gb, float(w.get("hf_ram_used_gb_at_finish") or 0.0))
        peak_hf_workers = max(peak_hf_workers, int(w.get("hf_workers_in_ram") or 0))

    ok_count = sum(1 for w in worker_results if w.get("ok"))
    max_queue_wait = max((float(w.get("space_queue_wait_sec") or 0.0) for w in worker_results), default=0.0)
    elapsed = round(time.perf_counter() - t0, 2)

    _log(
        "STEP-4",
        f"Selesai Langkah 4 ({elapsed:.2f}s) | Berjaya={ok_count}/{total_parallel} | "
        f"Puncak HF RAM={peak_hf_ram_gb:.2f} GB | Puncak Workers={peak_hf_workers} | "
        f"Puncak Queue={peak_hf_queued} | Max Queue Wait={max_queue_wait:.2f}s",
    )

    return {
        "step": "STEP_4_11X_CONCURRENT_STRESS_TEST",
        "total_concurrent_requests": total_parallel,
        "succeeded_requests": ok_count,
        "elapsed_sec": elapsed,
        "peak_summary": {
            "peak_hf_ram_used_gb": round(peak_hf_ram_gb, 2),
            "peak_hf_active_calls": peak_hf_active,
            "peak_hf_queued_waiting": peak_hf_queued,
            "peak_hf_workers_in_ram": peak_hf_workers,
            "max_worker_queue_wait_sec": round(max_queue_wait, 3),
            "peak_local_cpu_percent": round(peak_local_cpu, 1),
            "peak_local_process_rss_mb": round(peak_local_rss_mb, 2),
        },
        "telemetry_before": tel_before,
        "telemetry_after": tel_after,
        "monitor_timeline": timeline_samples,
        "workers": worker_results,
    }


def run_step5_vlm_ocr_384_512_benchmark(vlm: Any, llm: Any) -> Dict[str, Any]:
    """Langkah 5: Ujian VLM OCR (384px & 512px) secara berasingan 1 gambar per proses."""
    t0 = time.perf_counter()
    _log("STEP-5", "Mula Langkah 5 :: Ujian VLM OCR Resolusi 384px & 512px (1 Gambar Per Proses)...")

    resolutions = [384, 512]
    vlm_cases: List[Dict[str, Any]] = []

    for idx, dim_px in enumerate(resolutions, start=1):
        tv0 = time.perf_counter()
        _log("STEP-5", f"Ujian VLM [{idx}/2] pada resolusi {dim_px}px...")
        img_bytes = _build_synthetic_ocr_test_image(variant=str(dim_px))

        ocr_res = vlm.analyze_single_image(
            image_source=img_bytes,
            image_index=idx,
            total_images=len(resolutions),
            image_max_dim=dim_px,
            lang="BM",
            topic_hint="Signboard and geometric shapes test image",
            n_ctx=16384,
            max_tokens=2500,
        )
        v_sec = round(time.perf_counter() - tv0, 2)
        s_metrics = ocr_res.get("space_metrics") or {}
        p_snap = s_metrics.get("pool_snapshot") or {}

        _log(
            "STEP-5",
            f"VLM {dim_px}px siap ({v_sec:.2f}s) | Objek={ocr_res.get('object_count')} | "
            f"Perkataan={ocr_res.get('word_count')}w | Saiz={ocr_res.get('compressed_kb')} KB | "
            f"HF RAM={p_snap.get('ram_used_gb')} GB",
        )
        _log("STEP-5-OCR", f"Laporan ({dim_px}px): {ocr_res.get('ocr_report')}")

        vlm_cases.append({
            "requested_image_dim_px": dim_px,
            "ok": ocr_res.get("ok"),
            "elapsed_sec": v_sec,
            "step_timings_sec": ocr_res.get("step_timings_sec"),
            "actual_dimensions": ocr_res.get("dimensions"),
            "compressed_kb": ocr_res.get("compressed_kb"),
            "object_count": ocr_res.get("object_count"),
            "objects_list": ocr_res.get("objects_list"),
            "visible_text": ocr_res.get("visible_text"),
            "background_color_detail": ocr_res.get("background_color_detail"),
            "word_count": ocr_res.get("word_count"),
            "ocr_report": ocr_res.get("ocr_report"),
            "space_metrics": s_metrics,
            "local_telemetry": get_local_machine_telemetry(),
            "error": ocr_res.get("error"),
        })

    # Nyahmuat pekerja VLM selepas selesai ujian dan semak baki RAM Space
    unload_after_vlm = vlm.unload_remote_ram()
    tel_final = capture_full_telemetry(llm, "final_after_all_benchmarks_and_unload")

    elapsed = round(time.perf_counter() - t0, 2)
    _log("STEP-5", f"Selesai Langkah 5 dalam {elapsed:.2f}s")
    return {
        "step": "STEP_5_VLM_OCR_384_512_BENCHMARK",
        "elapsed_sec": elapsed,
        "cases": vlm_cases,
        "unload_after_vlm": unload_after_vlm,
        "final_telemetry": tel_final,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="EXP03: Penanda Aras Lengkap A13 LLM & A14 VLM OCR (HF Space)")
    parser.add_argument("--dry-run", action="store_true", help="Papar pelan ujian & status sambungan tanpa menjalankan beban penuh.")
    args = parser.parse_args()

    llm = get_hf_llm_engine()
    vlm = get_hf_vlm_ocr_engine()

    if args.dry_run:
        summary = {
            "experiment": "exp03_hf_qwen35_llm_vlm_benchmark",
            "timestamp": _ts(),
            "a13_llm": llm.get_settings_summary(),
            "a14_vlm": vlm.get_settings_summary(),
            "local_telemetry": get_local_machine_telemetry(),
            "planned_steps": [
                "STEP_1_SINGLE_CALL_AND_UNLOAD",
                "STEP_2_CHARACTER_LENGTH_200_500_1000",
                "STEP_3_THINKING_VS_NO_THINKING",
                "STEP_4_11X_CONCURRENT_STRESS_TEST",
                "STEP_5_VLM_OCR_384PX_AND_512PX",
            ],
        }
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return

    t_bench_start = time.perf_counter()
    started_at = _ts()
    _log("EXP03-START", "Memulakan penanda aras lengkap A13 (LLM) & A14 (VLM OCR) di braderdin007/mini-engine...")

    step1 = run_step1_single_call_and_unload_benchmark(llm)
    step2 = run_step2_char_length_benchmark(llm)
    step3 = run_step3_thinking_vs_nothinking_benchmark(llm)
    step4 = run_step4_11x_concurrent_stress_benchmark(llm)
    step5 = run_step5_vlm_ocr_384_512_benchmark(vlm, llm)

    total_bench_sec = round(time.perf_counter() - t_bench_start, 2)
    finished_at = _ts()

    TEMP_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    file_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_stamped = TEMP_OUTPUT_DIR / f"exp03_hf_qwen35_benchmark_{file_stamp}.json"
    json_latest = TEMP_OUTPUT_DIR / "exp03_hf_qwen35_benchmark_latest.json"

    report: Dict[str, Any] = {
        "experiment": "exp03_hf_qwen35_llm_vlm_benchmark",
        "space_id": llm.space_id,
        "started_at": started_at,
        "finished_at": finished_at,
        "total_benchmark_sec": total_bench_sec,
        "a13_config": llm.get_settings_summary(),
        "a14_config": vlm.get_settings_summary(),
        "step_1_single_call_and_unload": step1,
        "step_2_char_length_benchmark": step2,
        "step_3_thinking_vs_no_thinking": step3,
        "step_4_11x_concurrent_stress_test": step4,
        "step_5_vlm_ocr_384_512_benchmark": step5,
    }

    payload_str = json.dumps(report, indent=2, ensure_ascii=False)
    json_stamped.write_text(payload_str, encoding="utf-8")
    json_latest.write_text(payload_str, encoding="utf-8")

    _log("EXP03-DONE", f"Semua penanda aras selesai dalam {total_bench_sec:.2f}s.")
    _log("EXP03-DONE", f"Laporan penuh disimpan ke: {json_stamped}")
    _log("EXP03-DONE", f"Salinan terkini disimpan ke: {json_latest}")


if __name__ == "__main__":
    main()
