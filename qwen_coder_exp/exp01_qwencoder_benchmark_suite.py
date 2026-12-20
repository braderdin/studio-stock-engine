#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE - EKSPERIMEN & BENCHMARK QWEN2.5-CODER (EXP01)
# LOKASI: /home/braderdin/studio-stock-engine/qwen_coder_exp/exp01_qwencoder_benchmark_suite.py
# FUNGSI:
#   Menguji dan menanda aras kesemua modul F01, F24, F25 & F26 pada HF Space:
#   1. Health check 32 model (F01)
#   2. 7B Q4_K_M Python bugfix + semakan AST (F24)
#   3. Ujian KV Cache reuse (session_id sama, reset_kv=False)
#   4. 7B Q8_0 HTML/CSS/JS component (F24)
#   5. 3B Q8_0 ringkasan log ralat (F24)
#   6. 1.5B Q8_0 routing JSON ketat (F24)
#   7. Embedding Qwen3 (1024 dim) & Nomic (768 dim) + rank_top_k (F25)
#   8. Simpan rekod error->fix ke gudang JSONL tempatan (F26)
# ==============================================================================

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

EXP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXP_DIR.parent
PROMPT_DIR = EXP_DIR / "prompt"
TEMP_DIR = EXP_DIR / "temp"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core_mini_engine.F01_hf_mini_space_guard import get_mini_space_guard
from core_mini_engine.F24_hf_qwen_coder_engine import (
    coder_3b_helper,
    coder_7b_fast,
    coder_7b_pro,
    get_mini_coder_engine,
)
from core_mini_engine.F25_hf_coder_embed_engine import get_mini_embed_engine, rank_top_k
from core_mini_engine.F26_hf_coder_dataset_vault import get_coder_dataset_vault

console = Console()
_PY_FENCE_RE = re.compile(r"```python\s*([\s\S]*?)```", flags=re.IGNORECASE)


def _ts() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _extract_python_code(raw_text: str) -> str:
    match = _PY_FENCE_RE.search(raw_text or "")
    return (match.group(1) if match else raw_text or "").strip()


def _check_python_ast(code_text: str) -> Dict[str, Any]:
    snippet = _extract_python_code(code_text)
    if not snippet:
        return {"syntax_ok": False, "error": "Kod Python kosong"}
    try:
        ast.parse(snippet)
        return {"syntax_ok": True, "error": ""}
    except SyntaxError as exc:
        return {"syntax_ok": False, "error": f"Line {exc.lineno}: {exc.msg}"}


def _read_prompt(filename: str) -> str:
    fp = PROMPT_DIR / filename
    if not fp.exists():
        raise FileNotFoundError(f"Fail prompt tidak ditemui: {fp}")
    return fp.read_text(encoding="utf-8").strip()


def _save_outputs(summary: Dict[str, Any], outputs: Dict[str, Any]) -> None:
    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = TEMP_DIR / "exp01_benchmark_summary.json"
    outputs_path = TEMP_DIR / "exp01_model_outputs.json"
    report_path = TEMP_DIR / "exp01_report.txt"

    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    outputs_path.write_text(json.dumps(outputs, indent=2, ensure_ascii=False), encoding="utf-8")

    lines: List[str] = [
        f"EXP01 QWEN2.5-CODER BENCHMARK REPORT ({summary.get('run_at')})",
        f"Mode: {summary.get('mode')} | Total Elapsed: {summary.get('total_elapsed_sec')}s",
        "-" * 72,
    ]
    for row in summary.get("benchmarks", []):
        lines.append(
            f"[{row.get('step')}] {row.get('model')} | ok={row.get('ok')} | "
            f"elapsed={row.get('elapsed_sec')}s | infer={row.get('infer_sec')}s | "
            f"tokens={row.get('prompt_tokens')}/{row.get('completion_tokens')} | "
            f"note={row.get('note')}"
        )
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    console.print(f"[dim][{_ts()}][/dim] [green]Output disimpan di:[/green] {TEMP_DIR}")


def run_experiment(dry_run: bool = False, push_dataset: bool = False) -> None:
    t_total = time.perf_counter()
    console.print(
        Panel.fit(
            f"[bold cyan]EXP01 :: Qwen2.5-Coder & Embedding Benchmark Suite[/bold cyan]\n"
            f"Timestamp: {_ts()} | Dry-Run: [bold]{dry_run}[/bold] | Push Dataset: [bold]{push_dataset}[/bold]",
            border_style="cyan",
        )
    )

    guard = get_mini_space_guard()
    coder = get_mini_coder_engine()
    embed = get_mini_embed_engine()
    vault = get_coder_dataset_vault()

    prompts = {
        "p01": _read_prompt("p01_python_bugfix.txt"),
        "p02": _read_prompt("p02_web_card_ui.txt"),
        "p03": _read_prompt("p03_log_summary.txt"),
        "p04": _read_prompt("p04_route_task.txt"),
        "p05": _read_prompt("p05_kv_followup.txt"),
    }

    if dry_run:
        summary = {
            "run_at": _ts(),
            "mode": "dry_run",
            "total_elapsed_sec": round(time.perf_counter() - t_total, 2),
            "prompts_loaded": {k: len(v) for k, v in prompts.items()},
            "f01_summary": guard.get_summary(),
            "f24_summary": coder.get_settings_summary(),
            "f25_summary": embed.get_settings_summary(),
            "f26_summary": vault.get_settings_summary(),
            "benchmarks": [],
        }
        _save_outputs(summary, {"mode": "dry_run", "note": "Tiada panggilan rangkaian dibuat."})
        console.print(f"[dim][{_ts()}][/dim] [bold green]DRY-RUN LULUS![/bold green] Semua modul & 5 fail prompt sedia.")
        return

    benchmarks: List[Dict[str, Any]] = []
    model_outputs: Dict[str, Any] = {}

    def _record_step(
        step: str,
        model: str,
        res: Dict[str, Any],
        elapsed_fallback: float,
        note: str = "",
    ) -> None:
        raw_metrics = res.get("space_metrics")
        s_metrics: Dict[str, Any] = raw_metrics if isinstance(raw_metrics, dict) else {}
        benchmarks.append({
            "timestamp": _ts(),
            "step": step,
            "model": model,
            "ok": bool(res.get("ok")),
            "elapsed_sec": round(float(res.get("elapsed_sec") or elapsed_fallback), 2),
            "infer_sec": s_metrics.get("infer_sec"),
            "queue_wait_sec": s_metrics.get("queue_wait_sec"),
            "prompt_tokens": int(res.get("prompt_tokens") or 0),
            "completion_tokens": int(res.get("completion_tokens") or 0),
            "kv_was_reset": res.get("kv_was_reset"),
            "note": note or str(res.get("error") or ""),
        })

    # 1. Health Check 32 Model (F01)
    console.print(f"[dim][{_ts()}][/dim] [cyan]1/8 Menyemak /health (32 model) melalui F01...[/cyan]")
    t0 = time.perf_counter()
    health = guard.check_health()
    _record_step(
        "1_HEALTH_32",
        "F01_space_guard",
        health,
        time.perf_counter() - t0,
        f"32_ready={health.get('all_32_models_ready')} | cached={health.get('total_32_models_cached')} | ram_free={health.get('ram_free_gb')}GB",
    )
    model_outputs["health"] = {
        "total_32_models_cached": health.get("total_32_models_cached"),
        "all_32_models_ready": health.get("all_32_models_ready"),
        "ram_free_gb": health.get("ram_free_gb"),
        "missing_files": health.get("missing_files"),
        "coder_missing_files": health.get("coder_missing_files"),
    }

    # 2. 7B Q4_K_M Python Bugfix + AST Syntax Check
    kv_session = f"exp01_py_{int(time.time())}"
    console.print(f"[dim][{_ts()}][/dim] [cyan]2/8 Ujian 7B Q4_K_M Python bugfix (session={kv_session})...[/cyan]")
    t0 = time.perf_counter()
    r1 = coder_7b_fast(prompts["p01"], system_prompt="You are an expert Python engineer.", session_id=kv_session, reset_kv=True)
    ast_chk = _check_python_ast(str(r1.get("text") or "")) if r1.get("ok") else {"syntax_ok": False, "error": "API error"}
    _record_step(
        "2_7B_Q4_BUGFIX",
        "7b_q4",
        r1,
        time.perf_counter() - t0,
        f"ast_ok={ast_chk['syntax_ok']} | kv_reset={r1.get('kv_was_reset')}",
    )
    model_outputs["2_7b_q4_bugfix"] = {"response": r1, "ast_check": ast_chk}

    # 3. Ujian KV Cache Reuse (Same session_id, reset_kv=False)
    console.print(f"[dim][{_ts()}][/dim] [cyan]3/8 Ujian KV Cache Reuse (7B Q4_K_M, session sama)...[/cyan]")
    t0 = time.perf_counter()
    follow_messages = [
        {"role": "system", "content": "You are an expert Python engineer."},
        {"role": "user", "content": prompts["p01"]},
        {"role": "assistant", "content": str(r1.get("text") or "")},
        {"role": "user", "content": prompts["p05"]},
    ]
    r2 = coder.generate_code(
        messages=follow_messages,
        preset_code="C1_BUGFIX_STRICT",
        model="7b_q4",
        session_id=kv_session,
        reset_kv=False,
        max_tokens=2048,
        task_tag="EXP01_KV_REUSE",
    )
    ast_chk2 = _check_python_ast(str(r2.get("text") or "")) if r2.get("ok") else {"syntax_ok": False, "error": "API error"}
    _record_step(
        "3_KV_CACHE_REUSE",
        "7b_q4",
        r2,
        time.perf_counter() - t0,
        f"ast_ok={ast_chk2['syntax_ok']} | kv_reset={r2.get('kv_was_reset')}",
    )
    model_outputs["3_kv_cache_reuse"] = {"response": r2, "ast_check": ast_chk2}

    # 4. 7B Q8_0 HTML/CSS/JS Component
    console.print(f"[dim][{_ts()}][/dim] [cyan]4/8 Ujian 7B Q8_0 HTML/CSS/JS UI card...[/cyan]")
    t0 = time.perf_counter()
    r3 = coder_7b_pro(prompts["p02"], system_prompt="You are a senior frontend engineer.", max_tokens=2048, reset_kv=True)
    web_ok = all(tag in str(r3.get("text") or "").lower() for tag in ("<style", "<script", "button"))
    _record_step("4_7B_Q8_WEB_UI", "7b_q8", r3, time.perf_counter() - t0, f"has_html_css_js={web_ok}")
    model_outputs["4_7b_q8_web_ui"] = {"response": r3, "has_html_css_js": web_ok}

    # 5. 3B Q8_0 Ringkasan Log Ralat
    console.print(f"[dim][{_ts()}][/dim] [cyan]5/8 Ujian 3B Q8_0 ringkasan traceback...[/cyan]")
    t0 = time.perf_counter()
    r4 = coder_3b_helper(prompts["p03"], system_prompt="Be concise and factual.", max_tokens=512, reset_kv=True)
    _record_step("5_3B_Q8_SUMMARY", "3b_q8", r4, time.perf_counter() - t0, f"words={len(str(r4.get('text') or '').split())}")
    model_outputs["5_3b_q8_summary"] = r4

    # 6. 1.5B Q8_0 JSON Routing Ketat
    console.print(f"[dim][{_ts()}][/dim] [cyan]6/8 Ujian 1.5B Q8_0 JSON routing ketat...[/cyan]")
    t0 = time.perf_counter()
    r5 = coder.generate_json_strict(
        user_prompt=prompts["p04"],
        system_prompt="Return valid JSON only.",
        preset_code="C5_MICRO_ROUTER",
        model="1.5b_q8",
        n_ctx=8192,
        max_tokens=512,
        reset_kv=True,
        task_tag="EXP01_15B_ROUTE",
    )
    _record_step(
        "6_15B_JSON_ROUTE",
        "1.5b_q8",
        r5,
        time.perf_counter() - t0,
        f"json_ok={isinstance(r5.get('data'), dict)} | tries={r5.get('json_attempts')}",
    )
    model_outputs["6_15b_json_route"] = r5

    # 7. Embedding Benchmark (Qwen3 1024 dim & Nomic 768 dim)
    docs = [
        ("doc_py_div", "def safe_avg(xs): return sum(xs)/len(xs) if xs else 0.0"),
        ("doc_html_btn", "<button onclick='copyJson()'>Copy JSON</button>"),
        ("doc_hf_size", "qwen2.5-coder-7b-instruct-q8_0.gguf actual size is 7723.36 MB"),
        ("doc_bm_tip", "Gunakan KV cache Q8_0 supaya RAM lebih jimat pada konteks 32K."),
    ]
    query_txt = "how to avoid ZeroDivisionError when averaging a Python list"
    doc_ids = [d[0] for d in docs]
    doc_texts = [d[1] for d in docs]

    for e_alias, step_name in (("qwen3_embed", "7A_EMBED_QWEN3"), ("nomic", "7B_EMBED_NOMIC")):
        console.print(f"[dim][{_ts()}][/dim] [cyan]7/8 Ujian Embedding {e_alias}...[/cyan]")
        t0 = time.perf_counter()
        d_res = embed.embed_texts(texts=doc_texts, model=e_alias, task_type="document")
        q_res = embed.embed_single(text=query_txt, model=e_alias, task_type="query")
        ranked: List[Any] = []
        if d_res.get("ok") and q_res.get("ok"):
            cands = list(zip(doc_ids, d_res.get("embeddings") or []))
            ranked = rank_top_k(q_res.get("vector") or [], cands, top_k=2)
        emb_elapsed = round(time.perf_counter() - t0, 2)
        top1_id = ranked[0][0] if ranked else "NONE"
        top1_score = round(ranked[0][1], 4) if ranked else 0.0
        _record_step(
            step_name,
            e_alias,
            {"ok": bool(d_res.get("ok") and q_res.get("ok")), "elapsed_sec": emb_elapsed, "space_metrics": q_res.get("space_metrics")},
            emb_elapsed,
            f"dim={d_res.get('dimensions')} | top1={top1_id} ({top1_score})",
        )
        model_outputs[step_name.lower()] = {
            "dimensions": d_res.get("dimensions"),
            "top_ranked": [(cid, round(sc, 4)) for cid, sc in ranked],
            "doc_error": d_res.get("error"),
            "query_error": q_res.get("error"),
        }

    # 8. Rekod Dataset Vault Tempatan (F26)
    console.print(f"[dim][{_ts()}][/dim] [cyan]8/8 Ujian simpanan F26 Dataset Vault (push={push_dataset})...[/cyan]")
    t0 = time.perf_counter()
    ds_res = vault.record_error_fix(
        language="python",
        error_text="ZeroDivisionError & mutable default arg in calc_avg",
        root_cause="Empty list division and mutable default list scores=[]",
        fixed_code=_extract_python_code(str(r1.get("text") or "")),
        project_tag="exp01_benchmark",
        push_now=push_dataset,
    )
    _record_step(
        "8_F26_DATASET",
        "F26_dataset_vault",
        {"ok": bool(ds_res.get("ok")), "elapsed_sec": round(time.perf_counter() - t0, 2)},
        time.perf_counter() - t0,
        f"saved={Path(str(ds_res.get('saved_to'))).name} | pushed={ds_res.get('pushed')}",
    )
    model_outputs["8_f26_dataset"] = ds_res

    total_elapsed = round(time.perf_counter() - t_total, 2)
    table = Table(title=f"EXP01 Benchmark Summary ({_ts()}) | Total: {total_elapsed}s", header_style="bold magenta")
    table.add_column("Step", style="cyan")
    table.add_column("Model", style="yellow")
    table.add_column("OK", justify="center")
    table.add_column("Elapsed (s)", justify="right")
    table.add_column("Infer (s)", justify="right")
    table.add_column("Tokens (P/C)", justify="right")
    table.add_column("Note", style="green")

    for row in benchmarks:
        table.add_row(
            str(row["step"]),
            str(row["model"]),
            "✅" if row["ok"] else "❌",
            str(row["elapsed_sec"]),
            str(row["infer_sec"] if row["infer_sec"] is not None else "-"),
            f"{row['prompt_tokens']}/{row['completion_tokens']}",
            str(row["note"]),
        )
    console.print(table)

    summary = {
        "run_at": _ts(),
        "mode": "live",
        "total_elapsed_sec": total_elapsed,
        "benchmarks": benchmarks,
    }
    _save_outputs(summary, model_outputs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="EXP01: Benchmark Suite Qwen2.5-Coder, Embedding & Dataset")
    parser.add_argument("--dry-run", action="store_true", help="Semak fail prompt & konfigurasi tanpa panggil Space.")
    parser.add_argument("--push-dataset", action="store_true", help="Muat naik rekod ujian F26 ke HF Dataset private.")
    args = parser.parse_args()
    run_experiment(dry_run=args.dry_run, push_dataset=args.push_dataset)
