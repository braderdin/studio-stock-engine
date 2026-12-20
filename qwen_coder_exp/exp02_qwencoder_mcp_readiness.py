#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE - EXP02 MCP & TOOLS READINESS BENCHMARK
# LOKASI: /home/braderdin/studio-stock-engine/qwen_coder_exp/exp02_qwencoder_mcp_readiness.py
# TUJUAN: Uji 5 perkara penting sebelum tambah modul Tools & MCP:
#   1. Overhead Client-Reuse (F01 shared Gradio Client via F25 embed_qwen3)
#   2. Tool-Calling JSON Schema ketat (7b_q4 vs 7b_q8)
#   3. Konteks panjang (~4K token) + KV Cache reuse (7b_q4)
#   4. Konkurensi 2 slot serentak (7b_q4 + 3b_q8)
#   5. Baki RAM pasca-load (/health selepas semua worker dalam RAM) & F26 Push/Pull
# ==============================================================================

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from core_mini_engine.F01_hf_mini_space_guard import get_mini_space_guard
from core_mini_engine.F24_hf_qwen_coder_engine import get_mini_coder_engine
from core_mini_engine.F25_hf_coder_embed_engine import embed_qwen3
from core_mini_engine.F26_hf_coder_dataset_vault import get_coder_dataset_vault

PROMPT_DIR = ROOT_DIR / "qwen_coder_exp" / "prompt"
TEMP_DIR = ROOT_DIR / "qwen_coder_exp" / "temp"
TEMP_DIR.mkdir(parents=True, exist_ok=True)

REQUIRED_TOOL_KEYS = {"tool_name", "arguments", "next_step_expected", "reason"}
VALID_TOOLS = {"read_file", "run_pytest", "apply_patch", "search_codebase", "finish"}

console = Console()


def now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def build_synthetic_long_module(num_funcs: int = 180) -> str:
    """Bina fail Python sintetik ~3.5K-4.5K token dengan 1 bug tersembunyi pada item_142."""
    lines: List[str] = [
        "# Synthetic benchmark module for EXP02 long-context prefill + KV cache test",
        "from typing import List, Optional",
        "",
    ]
    for i in range(1, num_funcs + 1):
        if i == 142:
            lines.extend([
                f"def compute_metric_item_{i}(values: List[Optional[float]]) -> float:",
                f"    \"\"\"BUGGY: item_{i} does not filter None or empty list before division.\"\"\"",
                "    total = 0.0",
                "    for v in values:",
                "        total += v  # intentional bug: TypeError if None present",
                "    return total / len(values)  # intentional bug: ZeroDivisionError if empty",
                "",
            ])
        else:
            lines.extend([
                f"def compute_metric_item_{i}(values: List[float], weight: float = {round(0.5 + (i % 7) * 0.1, 2)}) -> float:",
                f"    \"\"\"Compute weighted average for pipeline stage item_{i}.\"\"\"",
                "    if not values:",
                "        return 0.0",
                "    return round((sum(values) / len(values)) * weight, 4)",
                "",
            ])
    return "\n".join(lines)


def validate_tool_json(data: Any) -> Dict[str, Any]:
    if not isinstance(data, dict):
        return {"schema_ok": False, "reason": "Bukan dict JSON."}
    missing = sorted(REQUIRED_TOOL_KEYS - set(data.keys()))
    if missing:
        return {"schema_ok": False, "reason": f"Kekunci hilang: {missing}"}
    tool_name = str(data.get("tool_name") or "")
    if tool_name not in VALID_TOOLS:
        return {"schema_ok": False, "reason": f"tool_name tidak sah: {tool_name}"}
    if not isinstance(data.get("arguments"), dict):
        return {"schema_ok": False, "reason": "arguments mesti dict."}
    return {"schema_ok": True, "reason": "OK", "tool_name": tool_name}


def fmt_infer(val: Any) -> str:
    return f"{float(val):.3f}" if isinstance(val, (int, float)) else "-"


def main() -> None:
    parser = argparse.ArgumentParser(description="EXP02 MCP & Tools Readiness Benchmark")
    parser.add_argument("--dry-run", action="store_true", help="Semak modul & prompt tanpa panggil Space.")
    parser.add_argument("--push-dataset", action="store_true", help="Uji push & pull sebenar F26 ke HF dataset repo.")
    parser.add_argument("--skip-longctx", action="store_true", help="Langkau ujian prefill 4K token (~6.5 minit) untuk semakan pantas.")
    args = parser.parse_args()

    t_start_all = time.perf_counter()
    ts_start = now_str()

    console.print(Panel.fit(
        f"[bold cyan]EXP02 :: Qwen2.5-Coder MCP & Tools Readiness Suite[/bold cyan]\n"
        f"Timestamp: {ts_start} | Dry-Run: {args.dry_run} | Push Dataset: {args.push_dataset}",
        border_style="cyan",
    ))

    p_toolcall = (PROMPT_DIR / "p06_toolcall_step1.txt").read_text(encoding="utf-8")
    p_followup = (PROMPT_DIR / "p07_long_context_followup.txt").read_text(encoding="utf-8")
    long_module = build_synthetic_long_module(180)

    if args.dry_run:
        console.print(f"[{now_str()}] Modul panjang sintetik: {len(long_module)} aksara (~{len(long_module)//4} anggaran token).")
        console.print(f"[{now_str()}] Output dir: {TEMP_DIR}")
        console.print(f"[bold green][{now_str()}] DRY-RUN LULUS! Semua modul & fail prompt sedia.[/bold green]")
        return

    guard = get_mini_space_guard()
    coder = get_mini_coder_engine()
    vault = get_coder_dataset_vault()

    summary_rows: List[Dict[str, Any]] = []
    outputs: Dict[str, Any] = {
        "run_at": ts_start,
        "push_dataset_flag": args.push_dataset,
    }

    def add_row(step: str, model: str, ok: bool, elapsed: float, infer: Any,
                p_tok: int, c_tok: int, kv_reset: Any, note: str, queue_wait: Any = None) -> None:
        summary_rows.append({
            "timestamp": now_str(),
            "step": step,
            "model": model,
            "ok": ok,
            "elapsed_sec": round(elapsed, 2),
            "infer_sec": round(float(infer), 3) if isinstance(infer, (int, float)) else None,
            "queue_wait_sec": round(float(queue_wait), 3) if isinstance(queue_wait, (int, float)) else None,
            "prompt_tokens": int(p_tok or 0),
            "completion_tokens": int(c_tok or 0),
            "kv_was_reset": kv_reset,
            "note": note,
        })

    # 1. Ujian Client-Reuse Overhead (3 panggilan qwen3_embed berturut-turut)
    console.print(f"[{now_str()}] 1/5 Ujian Client-Reuse (3 panggilan qwen3_embed berturut-turut)...")
    reuse_results: List[Dict[str, Any]] = []
    for idx in range(1, 4):
        t0 = time.perf_counter()
        res = embed_qwen3([f"client reuse probe query number {idx} python TypeError NoneType"], task_type="query")
        elapsed = time.perf_counter() - t0
        sm = res.get("space_metrics") or {}
        reuse_results.append({
            "call": idx,
            "ok": bool(res.get("ok")),
            "elapsed_sec": round(elapsed, 2),
            "infer_sec": sm.get("infer_sec"),
            "dim": res.get("dimensions"),
            "error": res.get("error"),
        })
        add_row(
            f"1{chr(64+idx)}_REUSE_CALL_{idx}", "qwen3_embed", bool(res.get("ok")),
            elapsed, sm.get("infer_sec"), 0, 0, None,
            f"dim={res.get('dimensions')} | {'cold' if idx == 1 else 'reused'}",
            queue_wait=sm.get("queue_wait_sec"),
        )
    outputs["1_client_reuse"] = reuse_results

    # 2. Ujian Tool-Calling JSON Schema Ketat (7b_q4 vs 7b_q8)
    for label, alias in [("2A_TOOLCALL_7B_Q4", "7b_q4"), ("2B_TOOLCALL_7B_Q8", "7b_q8")]:
        console.print(f"[{now_str()}] 2/5 Ujian Tool-Calling JSON ketat ({alias})...")
        t0 = time.perf_counter()
        res = coder.generate_json_strict(
            user_prompt=p_toolcall,
            system_prompt="Return ONLY a single valid JSON object. No markdown, no explanations.",
            preset_code="C1_BUGFIX_STRICT",
            model=alias,
            n_ctx=16384,
            max_tokens=512,
            max_json_retries=2,
            task_tag=f"EXP02_{alias}_TOOLCALL",
        )
        elapsed = time.perf_counter() - t0
        val = validate_tool_json(res.get("data"))
        sm = res.get("space_metrics") or {}
        outputs[label.lower()] = {"response": res, "schema_validation": val}
        add_row(
            label, alias, bool(res.get("ok")) and val["schema_ok"],
            elapsed, sm.get("infer_sec"),
            int(res.get("prompt_tokens") or 0),
            int(res.get("completion_tokens") or 0),
            res.get("kv_was_reset"),
            f"schema={val['schema_ok']} | tool={val.get('tool_name', '?')} | tries={res.get('json_attempts', 1)}",
            queue_wait=sm.get("queue_wait_sec"),
        )

    # 3. Ujian Konteks Panjang (~4K token) + KV Cache Hit (7b_q4)
    if args.skip_longctx:
        console.print(f"[{now_str()}] 3/5 Ujian Konteks Panjang dilangkau (--skip-longctx).")
        outputs["3a_longctx_prefill"] = {"skipped": True}
        outputs["3b_longctx_kv_hit"] = {"skipped": True}
        add_row("3A_LONGCTX_PREFILL", "7b_q4", True, 0.0, None, 0, 0, None, "skipped (--skip-longctx)")
        add_row("3B_LONGCTX_KV_HIT", "7b_q4", True, 0.0, None, 0, 0, None, "skipped (--skip-longctx)")
    else:
        long_session = f"exp02_long_{int(time.time())}"
        console.print(f"[{now_str()}] 3/5 Ujian Konteks Panjang Prefill (session={long_session})...")
        t0 = time.perf_counter()
        res_prefill = coder.generate_code(
            user_prompt=f"Read and memorize this Python module for the next question. Reply ONLY with 'READY'.\n\n{long_module}",
            system_prompt="You are a concise code analyzer.",
            preset_code="C1_BUGFIX_STRICT",
            model="7b_q4",
            n_ctx=32768,
            max_tokens=64,
            session_id=long_session,
            reset_kv=True,
            task_tag="EXP02_LONGCTX_PREFILL",
        )
        elapsed_pre = time.perf_counter() - t0
        sm_pre = res_prefill.get("space_metrics") or {}
        outputs["3a_longctx_prefill"] = res_prefill
        add_row(
            "3A_LONGCTX_PREFILL", "7b_q4", bool(res_prefill.get("ok")),
            elapsed_pre, sm_pre.get("infer_sec"),
            int(res_prefill.get("prompt_tokens") or 0),
            int(res_prefill.get("completion_tokens") or 0),
            res_prefill.get("kv_was_reset"),
            f"kv_reset={res_prefill.get('kv_was_reset')} | reply={str(res_prefill.get('text') or '').strip()[:24]}",
            queue_wait=sm_pre.get("queue_wait_sec"),
        )

        console.print(f"[{now_str()}] 3/5 Ujian Konteks Panjang KV-Cache Hit (session sama)...")
        t0 = time.perf_counter()
        res_hit = coder.generate_code(
            user_prompt=p_followup,
            system_prompt="You are a concise code analyzer.",
            preset_code="C1_BUGFIX_STRICT",
            model="7b_q4",
            n_ctx=32768,
            max_tokens=160,
            session_id=long_session,
            reset_kv=False,
            task_tag="EXP02_LONGCTX_KV_HIT",
        )
        elapsed_hit = time.perf_counter() - t0
        sm_hit = res_hit.get("space_metrics") or {}
        hit_text = str(res_hit.get("text") or "")
        found_142 = "142" in hit_text
        outputs["3b_longctx_kv_hit"] = {"response": res_hit, "found_item_142": found_142}
        add_row(
            "3B_LONGCTX_KV_HIT", "7b_q4", bool(res_hit.get("ok")) and found_142,
            elapsed_hit, sm_hit.get("infer_sec"),
            int(res_hit.get("prompt_tokens") or 0),
            int(res_hit.get("completion_tokens") or 0),
            res_hit.get("kv_was_reset"),
            f"kv_reset={res_hit.get('kv_was_reset')} | found_142={found_142}",
            queue_wait=sm_hit.get("queue_wait_sec"),
        )


    # 4. Ujian Konkurensi 2 Slot Serentak (7b_q4 + 3b_q8)
    console.print(f"[{now_str()}] 4/5 Ujian Konkurensi 2 Slot Serentak (7b_q4 + 3b_q8)...")
    def run_slot_task(alias: str, prompt: str, tag: str) -> Dict[str, Any]:
        ts = time.perf_counter()
        r = coder.generate_code(
            user_prompt=prompt,
            system_prompt="Reply in one short sentence.",
            preset_code="C4_FAST_HELPER" if alias == "3b_q8" else "C2_WRITE_CODE",
            model=alias,
            n_ctx=8192,
            max_tokens=96,
            reset_kv=True,
            task_tag=tag,
        )
        return {"alias": alias, "elapsed": round(time.perf_counter() - ts, 2), "res": r}

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=2) as pool:
        fut_a = pool.submit(run_slot_task, "7b_q4", "Give a 1-line Python fix for division by zero.", "EXP02_CONC_A")
        fut_b = pool.submit(run_slot_task, "3b_q8", "Name 3 Python stdlib modules for JSON and AST.", "EXP02_CONC_B")
        res_a, res_b = fut_a.result(), fut_b.result()
    elapsed_conc = time.perf_counter() - t0
    conc_ok = bool(res_a["res"].get("ok")) and bool(res_b["res"].get("ok"))
    outputs["4_concurrency_2_slots"] = {"slot_a": res_a, "slot_b": res_b, "wall_sec": round(elapsed_conc, 2)}
    add_row(
        "4_CONC_2_SLOTS", "7b_q4+3b_q8", conc_ok,
        elapsed_conc, None,
        int(res_a["res"].get("prompt_tokens") or 0) + int(res_b["res"].get("prompt_tokens") or 0),
        int(res_a["res"].get("completion_tokens") or 0) + int(res_b["res"].get("completion_tokens") or 0),
        None,
        f"a={res_a['elapsed']}s(ok={res_a['res'].get('ok')}) | b={res_b['elapsed']}s(ok={res_b['res'].get('ok')})",
    )

    # 5A. Semakan RAM Pasca-Load (/health selepas semua worker dalam RAM)
    console.print(f"[{now_str()}] 5/5 Semakan /health pasca-load (baki RAM & workers_in_ram)...")
    t0 = time.perf_counter()
    health_post = guard.check_health()
    elapsed_hp = time.perf_counter() - t0
    ram_free = health_post.get("ram_free_gb")
    if ram_free is None:
        ram_free = (health_post.get("raw") or {}).get("ram_free_gb")
    coder_info = (health_post.get("raw") or health_post).get("coder_engine") or {}
    pool_snap = coder_info.get("pool_snapshot") or {}
    workers_in_ram = pool_snap.get("workers_in_ram") or []
    outputs["5a_health_post_load"] = {
        "ram_free_gb": ram_free,
        "workers_in_ram_count": len(workers_in_ram),
        "workers_in_ram": workers_in_ram,
        "total_unloads": pool_snap.get("total_unloads"),
    }
    add_row(
        "5A_HEALTH_POST", "F01_space_guard", bool(health_post.get("ok")),
        elapsed_hp, None, 0, 0, None,
        f"ram_free={ram_free}GB | workers={len(workers_in_ram)} | unloads={pool_snap.get('total_unloads')}",
    )

    # 5B. Ujian F26 Push/Pull Sebenar (pilihan --push-dataset)
    if args.push_dataset:
        console.print(f"[{now_str()}] 5/5 Ujian F26 Push/Pull sebenar ke HF dataset repo...")
        t0 = time.perf_counter()
        push_res = vault.push_file(kind="error_fix")
        pull_res = vault.pull_file(kind="error_fix")
        elapsed_ds = time.perf_counter() - t0
        ds_ok = bool(push_res.get("ok")) and bool(pull_res.get("ok"))
        outputs["5b_f26_push_pull"] = {"push": push_res, "pull": pull_res}
        add_row(
            "5B_F26_PUSH_PULL", "F26_dataset_vault", ds_ok,
            elapsed_ds, None, 0, 0, None,
            f"push={push_res.get('ok')} | pull={pull_res.get('ok')}",
        )
    else:
        console.print(f"[{now_str()}] 5/5 Ujian F26 Push/Pull dilangkau (tambah --push-dataset untuk uji live).")
        outputs["5b_f26_push_pull"] = {"skipped": True, "reason": "Guna --push-dataset untuk uji push/pull live."}
        add_row("5B_F26_PUSH_PULL", "F26_dataset_vault", True, 0.0, None, 0, 0, None, "skipped (--push-dataset tidak aktif)")

    total_elapsed = round(time.perf_counter() - t_start_all, 2)
    run_end = now_str()

    # Papar Jadual Rich
    table = Table(title=f"EXP02 MCP Readiness Summary ({run_end}) | Total: {total_elapsed}s")
    table.add_column("Step", style="cyan")
    table.add_column("Model", style="magenta")
    table.add_column("OK", justify="center")
    table.add_column("Elapsed (s)", justify="right")
    table.add_column("Infer (s)", justify="right")
    table.add_column("Tokens (P/C)", justify="right")
    table.add_column("Note", style="green")

    for r in summary_rows:
        table.add_row(
            r["step"],
            r["model"],
            "✅" if r["ok"] else "❌",
            str(r["elapsed_sec"]),
            fmt_infer(r["infer_sec"]),
            f"{r['prompt_tokens']}/{r['completion_tokens']}",
            r["note"],
        )
    console.print(table)

    # Simpan 3 fail laporan dalam qwen_coder_exp/temp/
    summary_payload = {
        "run_at": run_end,
        "mode": "live",
        "total_elapsed_sec": total_elapsed,
        "benchmarks": summary_rows,
    }
    (TEMP_DIR / "exp02_benchmark_summary.json").write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    (TEMP_DIR / "exp02_model_outputs.json").write_text(json.dumps(outputs, indent=2, ensure_ascii=False), encoding="utf-8")

    report_lines = [
        f"EXP02 MCP & TOOLS READINESS REPORT ({run_end})",
        f"Mode: live | Total Elapsed: {total_elapsed}s | Push Dataset: {args.push_dataset}",
        "-" * 72,
    ]
    for r in summary_rows:
        report_lines.append(
            f"[{r['step']}] {r['model']} | ok={r['ok']} | elapsed={r['elapsed_sec']}s | "
            f"infer={fmt_infer(r['infer_sec'])}s | tokens={r['prompt_tokens']}/{r['completion_tokens']} | note={r['note']}"
        )
    (TEMP_DIR / "exp02_report.txt").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    console.print(f"[bold green][{now_str()}] Output disimpan di: {TEMP_DIR}[/bold green]")


if __name__ == "__main__":
    main()
