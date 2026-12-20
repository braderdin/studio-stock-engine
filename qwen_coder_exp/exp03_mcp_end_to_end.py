#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE - EXP03 UJIAN END-TO-END MCP AGENT (F24-F29)
# LOKASI: /home/braderdin/studio-stock-engine/qwen_coder_exp/exp03_mcp_end_to_end.py
#
# ALIRAN UJIAN:
#   1. Bina fail buggy `metrics_demo.py` + `test_metrics_demo.py` dalam sandbox.
#   2. Indeks semantik sandbox melalui F29 (qwen3_embed).
#   3. Jalankan pytest awal (jangkaan: GAGAL TypeError kerana nilai None).
#   4. Jalankan ejen MCP F28 (7b_q4, n_ctx=16384, session_id kekal).
#   5. Sahkan semula pytest secara bebas & simpan laporan ke qwen_coder_exp/temp/.
# ==============================================================================

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from core_mini_engine.F27_hf_coder_tools_registry import execute_tool
from core_mini_engine.F28_hf_coder_mcp_agent import get_mcp_agent
from core_mini_engine.F29_hf_coder_codebase_index import index_directory, search_codebase

TEMP_DIR = ROOT_DIR / "qwen_coder_exp" / "temp"
SANDBOX_DIR = TEMP_DIR / "exp03_sandbox"
BUGGY_FILE = SANDBOX_DIR / "metrics_demo.py"
TEST_FILE = SANDBOX_DIR / "test_metrics_demo.py"

BUGGY_CODE = """def calc_avg(scores=None):
    if scores is None:
        scores = []
    if not scores:
        return 0
    total = 0
    for s in scores:
        total += s
    return total / len(scores)
"""

TEST_CODE = """from metrics_demo import calc_avg


def test_calc_avg_normal():
    assert calc_avg([1, 2, 3, 4, 5]) == 3.0


def test_calc_avg_empty():
    assert calc_avg([]) == 0


def test_calc_avg_with_none():
    assert calc_avg([1, None, 3, 4, None]) == 8 / 3


def test_calc_avg_all_none():
    assert calc_avg([None, None]) == 0
"""

console = Console()


def now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def prepare_sandbox() -> None:
    SANDBOX_DIR.mkdir(parents=True, exist_ok=True)
    BUGGY_FILE.write_text(BUGGY_CODE, encoding="utf-8")
    TEST_FILE.write_text(TEST_CODE, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="EXP03 End-to-End MCP Agent Benchmark")
    parser.add_argument("--dry-run", action="store_true", help="Sediakan fail sandbox & semak modul tanpa panggil Space.")
    parser.add_argument("--push-dataset", action="store_true", help="Hantar rekod error->fix ke HF dataset repo (F26).")
    parser.add_argument("--max-steps", type=int, default=6)
    args = parser.parse_args()

    t0_all = time.perf_counter()
    ts = now_str()
    prepare_sandbox()

    console.print(Panel.fit(
        f"[bold cyan]EXP03 :: End-to-End MCP Agent Verification (F24-F29)[/bold cyan]\n"
        f"Timestamp: {ts} | Dry-Run: {args.dry_run} | Max Steps: {args.max_steps} | Push Dataset: {args.push_dataset}",
        border_style="cyan",
    ))

    rel_buggy = str(BUGGY_FILE.relative_to(ROOT_DIR))
    rel_test = str(TEST_FILE.relative_to(ROOT_DIR))

    # Semakan pytest awal (lokal, pantas, tiada panggilan HF)
    pre_test = execute_tool("run_pytest", {"test_path": rel_test}, repo_root=ROOT_DIR)
    if args.dry_run:
        console.print(f"[{now_str()}] Sandbox sedia: {rel_buggy} & {rel_test}")
        console.print(f"[{now_str()}] Baseline pytest ok={pre_test.get('ok')} (dijangka False kerana bug None).")
        console.print(f"[bold green][{now_str()}] DRY-RUN LULUS! Sedia untuk larian live EXP03.[/bold green]")
        return

    # 1. Indeks sandbox dengan F29 (qwen3_embed)
    console.print(f"[{now_str()}] 1/4 Indeks sandbox melalui F29 (qwen3_embed)...")
    idx_res = index_directory(SANDBOX_DIR, repo_root=ROOT_DIR)
    search_res = search_codebase("calc_avg NoneType bug", top_k=2, repo_root=ROOT_DIR)

    # 2. Jalankan ejen MCP F28 (7b_q4, n_ctx=16384, session_id kekal)
    task_prompt = (
        f"Fix the function `calc_avg` inside `{rel_buggy}` so that it safely ignores `None` values "
        f"(and returns `0` if empty or all values are `None`). "
        f"Test file: `{rel_test}`. "
        f"Verify with `check_python_syntax` and `run_pytest`, then call `finish`."
    )
    console.print(f"[{now_str()}] 2/4 Menjalankan ejen MCP F28 (7b_q4, n_ctx=16384)...")
    agent = get_mcp_agent(model="7b_q4", repo_root=ROOT_DIR, max_steps=args.max_steps)
    agent_res = agent.run_task(
        task_prompt,
        session_id=f"exp03_mcp_{int(time.time())}",
        auto_log_dataset=True,
        push_dataset=args.push_dataset,
        verbose=True,
    )

    # 3. Pengesahan bebas pytest selepas ejen tamat
    console.print(f"[{now_str()}] 3/4 Pengesahan bebas pytest selepas tampalan...")
    post_test = execute_tool("run_pytest", {"test_path": rel_test}, repo_root=ROOT_DIR)
    patched_code = BUGGY_FILE.read_text(encoding="utf-8")

    total_sec = round(time.perf_counter() - t0_all, 2)
    run_end = now_str()

    # 4. Papar jadual rich
    table = Table(title=f"EXP03 End-to-End Summary ({run_end}) | Total: {total_sec}s")
    table.add_column("Stage", style="cyan")
    table.add_column("OK", justify="center")
    table.add_column("Detail", style="green")

    table.add_row("1_BASELINE_PYTEST", "✅" if not pre_test.get("ok") else "⚠️", f"expected_fail=True | actual_ok={pre_test.get('ok')}")
    table.add_row("2_F29_INDEX_QWEN3", "✅" if idx_res.get("ok") else "❌", f"chunks={idx_res.get('chunks_found')} | embedded={idx_res.get('chunks_embedded_new_or_changed')} | {idx_res.get('elapsed_sec')}s")
    top_match = (search_res.get("matches") or [{}])[0]
    table.add_row("2B_F29_SEARCH", "✅" if search_res.get("ok") else "❌", f"top1={top_match.get('path', '?')} ({top_match.get('score', 0)})")
    table.add_row("3_F28_MCP_AGENT", "✅" if agent_res.get("ok") else "❌", f"steps={agent_res.get('steps_taken')} | finished={agent_res.get('finished')} | {agent_res.get('elapsed_sec')}s")
    table.add_row("4_POST_PYTEST_VERIFY", "✅" if post_test.get("ok") else "❌", f"passed={post_test.get('ok')} | {(post_test.get('result') or {}).get('stdout', '')[:80]}")
    console.print(table)

    payload: Dict[str, Any] = {
        "run_at": run_end,
        "total_elapsed_sec": total_sec,
        "baseline_pytest": pre_test,
        "f29_index": idx_res,
        "f29_search": search_res,
        "f28_agent": agent_res,
        "post_pytest": post_test,
        "patched_code_final": patched_code,
    }
    (TEMP_DIR / "exp03_mcp_report.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        f"EXP03 END-TO-END MCP REPORT ({run_end}) | Total: {total_sec}s",
        "-" * 72,
        f"Baseline pytest ok: {pre_test.get('ok')} (dijangka False)",
        f"F29 index ok: {idx_res.get('ok')} | chunks={idx_res.get('chunks_found')} | embedded={idx_res.get('chunks_embedded_new_or_changed')}",
        f"F29 search top1: {top_match.get('path')} (score={top_match.get('score')})",
        f"F28 agent ok: {agent_res.get('ok')} | steps={agent_res.get('steps_taken')} | elapsed={agent_res.get('elapsed_sec')}s",
        f"Post pytest ok: {post_test.get('ok')}",
        "-" * 72,
        "Final patched code:",
        patched_code.strip(),
    ]
    (TEMP_DIR / "exp03_mcp_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    console.print(f"[bold green][{now_str()}] Laporan disimpan di: {TEMP_DIR}/exp03_mcp_report.json & .txt[/bold green]")


if __name__ == "__main__":
    main()
