#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich import box

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core_mini_engine.F02_hf_qwen35_llm_engine import get_mini_llm_engine

console = Console()

SYS_BM_STORY = (
    "Anda ialah penulis Bahasa Melayu yang mahir, semula jadi dan puitis. "
    "Tulis terus dalam Bahasa Melayu Malaysia yang gramatis, mengalir lancar, tanpa bahasa rojak."
)
SYS_BM_TRANS = (
    "Anda ialah penterjemah profesional Bahasa Inggeris ke Bahasa Melayu Malaysia. "
    "Terjemahkan secara tepat, semula jadi dan kemas. Berikan terjemahan sahaja tanpa ulasan tambahan."
)

EN_SHORT = (
    "Good morning, everyone. Please remember that the server maintenance window "
    "starts tonight at 11:30 PM and should finish within forty minutes."
)

EN_MEDIUM = (
    "Although artificial intelligence tools can draft emails and summarize long reports "
    "within seconds, human judgment still matters when nuance, tone, and local cultural "
    "context are involved. Teams that combine fast automation with careful review tend "
    "to deliver clearer, more trustworthy work than those who rely on machines blindly."
)

EN_LONG = (
    "When building a reliable backend service on limited hardware, stability matters far "
    "more than chasing peak benchmark numbers. Queueing requests politely, applying clear "
    "retry rules with backoff, and logging exact latency per step make debugging vastly "
    "easier when traffic spikes unexpectedly. Over several months, developers notice that "
    "small, predictable models tuned for a single responsibility often outperform giant "
    "generalist models because cold starts stay brief, memory stays within budget, and "
    "output tone remains consistent across thousands of daily requests."
)

EN_VERY_LONG = (
    "At dusk along the quiet coastal town, the old lighthouse keeper checked the brass "
    "pressure gauge one last time before climbing the narrow spiral staircase. Rain had "
    "begun to tap steadily against the curved glass panes, carrying the sharp scent of salt "
    "and wet iron. Far beyond the breakwater, two cargo vessels blinked their amber mast "
    "lights as they navigated toward the shelter of the bay. For thirty years, he had kept "
    "a handwritten ledger recording every storm, every foghorn test, and every passing ship. "
    "Now, with the automated beacon scheduled to take over at dawn, he wondered whether a "
    "machine could ever read the restless rhythm of the sea the way his eyes and ears did. "
    "He brewed a small pot of dark coffee, opened his leather notebook, and began writing "
    "detailed instructions for whoever might climb those eighty-four iron steps after him. "
    "Each line carried patience earned through decades of solitude: check the gasket before "
    "monsoon winds turn northeast, wipe the lens with dry linen rather than coarse cloth, "
    "and never trust a silent horizon without listening to the gulls first."
)

CASES: List[Dict[str, Any]] = [
    # --- 100 token ---
    {"tag": "T01", "group": "100", "kind": "Trans EN->BM", "mood": "M4_ULASAN_SEIMBANG", "temp": 0.38, "think": False, "max_tokens": 100, "sys": SYS_BM_TRANS, "prompt": EN_SHORT},
    {"tag": "T02", "group": "100", "kind": "Trans EN->BM", "mood": "M5_SEMBANG_KOMUNITI", "temp": 0.45, "think": False, "max_tokens": 100, "sys": SYS_BM_TRANS, "prompt": EN_SHORT},
    {"tag": "T03", "group": "100", "kind": "Sembang BM", "mood": "M4_ULASAN_SEIMBANG", "temp": 0.38, "think": False, "max_tokens": 100, "sys": SYS_BM_STORY, "prompt": "Tulis dua ayat pembuka cerita tentang kedai kopi lama di tepi pantai waktu pagi."},
    {"tag": "T04", "group": "100", "kind": "Sembang BM", "mood": "M5_SEMBANG_KOMUNITI", "temp": 0.45, "think": False, "max_tokens": 100, "sys": SYS_BM_STORY, "prompt": "Tulis ucapan selamat pagi yang ringkas, mesra dan semangat untuk rakan sekerja."},
    # --- 500 token ---
    {"tag": "T05", "group": "500", "kind": "Trans EN->BM", "mood": "M4_ULASAN_SEIMBANG", "temp": 0.38, "think": False, "max_tokens": 500, "sys": SYS_BM_TRANS, "prompt": EN_MEDIUM},
    {"tag": "T06", "group": "500", "kind": "Trans EN->BM", "mood": "M5_SEMBANG_KOMUNITI", "temp": 0.45, "think": False, "max_tokens": 500, "sys": SYS_BM_TRANS, "prompt": EN_MEDIUM},
    {"tag": "T07", "group": "500", "kind": "Cerita BM", "mood": "M4_ULASAN_SEIMBANG", "temp": 0.38, "think": False, "max_tokens": 500, "sys": SYS_BM_STORY, "prompt": "Tulis cerita pendek tiga perenggan tentang seorang mekanik basikal yang membaiki basikal arwah datuknya."},
    {"tag": "T08", "group": "500", "kind": "Cerita BM", "mood": "M5_SEMBANG_KOMUNITI", "temp": 0.45, "think": False, "max_tokens": 500, "sys": SYS_BM_STORY, "prompt": "Tulis cerita pendek tiga perenggan tentang hujan petang di pasar malam kampung."},
    # --- 1000 token ---
    {"tag": "T09", "group": "1000", "kind": "Trans EN->BM", "mood": "M4_ULASAN_SEIMBANG", "temp": 0.38, "think": False, "max_tokens": 1000, "sys": SYS_BM_TRANS, "prompt": EN_LONG},
    {"tag": "T10", "group": "1000", "kind": "Cerita BM", "mood": "M5_SEMBANG_KOMUNITI", "temp": 0.45, "think": False, "max_tokens": 1000, "sys": SYS_BM_STORY, "prompt": "Tulis sebuah cerita pendek lengkap dalam Bahasa Melayu tentang seorang pemandu bot sungai di waktu senja yang menemui sebuah kotak kayu lama."},
    {"tag": "T11", "group": "1000", "kind": "Cerita BM (Think)", "mood": "M4_ULASAN_SEIMBANG", "temp": 0.38, "think": True, "max_tokens": 1000, "sys": SYS_BM_STORY, "prompt": "Tulis cerita ringkas bertemakan persahabatan dua orang jiran di flat lama yang bekerjasama menyelamatkan kucing terperangkap."},
    {"tag": "T12", "group": "1000", "kind": "Trans EN->BM (Think)", "mood": "M5_SEMBANG_KOMUNITI", "temp": 0.45, "think": True, "max_tokens": 1000, "sys": SYS_BM_TRANS, "prompt": EN_LONG},
    # --- 5000 token ---
    {"tag": "T13", "group": "5000", "kind": "Cerita Panjang BM", "mood": "M4_ULASAN_SEIMBANG", "temp": 0.38, "think": False, "max_tokens": 5000, "sys": SYS_BM_STORY, "prompt": "Tulis sebuah cerita panjang dan mendalam dalam Bahasa Melayu (sekurang-kurangnya 8 hingga 12 perenggan dengan dialog) tentang seorang pemuda bandar yang pulang ke kampung neneknya untuk menguruskan kebun kelapa dan menemui semula erti ketenangan hidup."},
    {"tag": "T14", "group": "5000", "kind": "Cerita Panjang BM", "mood": "M5_SEMBANG_KOMUNITI", "temp": 0.45, "think": False, "max_tokens": 5000, "sys": SYS_BM_STORY, "prompt": "Tulis sebuah cerita panjang dalam Bahasa Melayu (8 hingga 12 perenggan dengan dialog semula jadi) tentang pengembaraan malam seorang jurutera muda mencari punca isyarat radio misteri di sebuah bukit berkabus."},
    {"tag": "T15", "group": "5000", "kind": "Trans Panjang EN->BM", "mood": "M4_ULASAN_SEIMBANG", "temp": 0.38, "think": False, "max_tokens": 5000, "sys": SYS_BM_TRANS, "prompt": EN_VERY_LONG},
    {"tag": "T16", "group": "5000", "kind": "Cerita + Dialog BM", "mood": "M5_SEMBANG_KOMUNITI", "temp": 0.45, "think": False, "max_tokens": 5000, "sys": SYS_BM_STORY, "prompt": "Tulis sebuah cerpen lengkap Bahasa Melayu dengan pengenalan, konflik, kemuncak, dan penutup tentang sebuah perpustakaan komuniti kecil yang hampir ditutup tetapi berjaya diselamatkan oleh kanak-kanak kampung."},
]


def now_ts() -> str:
    return datetime.now().strftime("%H:%M:%S.%f")[:-3]


def main() -> None:
    engine = get_mini_llm_engine()
    console.print(
        Panel.fit(
            f"[bold cyan]Benchmark F02 Qwen3.5-4B (Bahasa Melayu & Terjemahan EN→BM)[/bold cyan]\n"
            f"Space: [green]{engine.space_id}[/green] | Jumlah ujian: [yellow]{len(CASES)}[/yellow] | "
            f"Suhu: [yellow]0.38 / 0.45[/yellow] | Token: [yellow]100 / 500 / 1000 / 5000[/yellow]",
            border_style="cyan",
        )
    )

    results: List[Dict[str, Any]] = []
    t_suite_start = time.perf_counter()

    for idx, c in enumerate(CASES, 1):
        ts_start = now_ts()
        console.print(
            f"[dim]{ts_start}[/dim] [bold blue][{idx:02d}/{len(CASES)} {c['tag']}][/bold blue] "
            f"Mula: {c['kind']} | temp={c['temp']} | think={c['think']} | max={c['max_tokens']} ..."
        )
        t0 = time.perf_counter()
        res = engine.generate_stateless(
            user_prompt=c["prompt"],
            system_prompt=c["sys"],
            mood_code=c["mood"],
            temperature=c["temp"],
            n_ctx=8192,
            max_tokens=c["max_tokens"],
            enable_thinking=c["think"],
            task_tag=c["tag"],
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        ts_end = now_ts()

        out_tok = int(res.get("completion_tokens") or 0)
        in_tok = int(res.get("prompt_tokens") or 0)
        tok_s = (out_tok / (elapsed_ms / 1000.0)) if (elapsed_ms > 0 and out_tok > 0) else 0.0
        ok = bool(res.get("ok"))
        status_str = "[green]OK[/green]" if ok else f"[red]GAGAL[/red]"
        clean_text = str(res.get("text") or "")

        console.print(
            f"[dim]{ts_end}[/dim]   ↳ Siap {status_str} | "
            f"[bold yellow]{elapsed_ms:,.1f} ms[/bold yellow] | "
            f"in={in_tok} out={out_tok} | [cyan]{tok_s:.2f} tok/s[/cyan] | "
            f"chars={len(clean_text)}"
        )
        if not ok:
            console.print(f"    [red]Ralat: {res.get('error')}[/red]")

        results.append({
            **{k: c[k] for k in ("tag", "group", "kind", "mood", "temp", "think", "max_tokens")},
            "ts_start": ts_start,
            "ts_end": ts_end,
            "ok": ok,
            "elapsed_ms": round(elapsed_ms, 1),
            "prompt_tokens": in_tok,
            "completion_tokens": out_tok,
            "tok_per_sec": round(tok_s, 2),
            "chars": len(clean_text),
            "thinking_chars": len(str(res.get("thinking_text") or "")),
            "text": clean_text,
            "error": res.get("error"),
        })

    total_ms = (time.perf_counter() - t_suite_start) * 1000.0

    table = Table(
        title=f"Jadual Benchmark F02 Qwen3.5-4B ({len(results)} panggilan | jumlah {total_ms:,.1f} ms)",
        box=box.ROUNDED,
        header_style="bold magenta",
    )
    for col, justify in [
        ("Tag", "left"),
        ("Tugas", "left"),
        ("Temp", "right"),
        ("Think", "center"),
        ("MaxTok", "right"),
        ("InTok", "right"),
        ("OutTok", "right"),
        ("Masa (ms)", "right"),
        ("tok/s", "right"),
        ("Status", "center"),
    ]:
        table.add_column(col, justify=justify)

    for r in results:
        table.add_row(
            r["tag"],
            r["kind"],
            f"{r['temp']:.2f}",
            "ON" if r["think"] else "OFF",
            str(r["max_tokens"]),
            str(r["prompt_tokens"]),
            str(r["completion_tokens"]),
            f"{r['elapsed_ms']:,.1f}",
            f"{r['tok_per_sec']:.2f}",
            "[green]OK[/green]" if r["ok"] else "[red]ERR[/red]",
        )
    console.print()
    console.print(table)

    ok_rows = [r for r in results if r["ok"]]
    summary_lines: List[str] = []
    for grp in ("100", "500", "1000", "5000"):
        g = [r for r in ok_rows if r["group"] == grp]
        if g:
            summary_lines.append(
                f"max_tokens={grp:>4} | n={len(g)} | avg={mean(r['elapsed_ms'] for r in g):,.1f} ms | "
                f"avg_out={mean(r['completion_tokens'] for r in g):.1f} tok | "
                f"avg_speed={mean(r['tok_per_sec'] for r in g):.2f} tok/s"
            )
    for tval in (0.38, 0.45):
        g = [r for r in ok_rows if r["temp"] == tval and not r["think"]]
        if g:
            summary_lines.append(
                f"temp={tval:.2f} (think OFF) | n={len(g)} | avg={mean(r['elapsed_ms'] for r in g):,.1f} ms | "
                f"avg_speed={mean(r['tok_per_sec'] for r in g):.2f} tok/s"
            )
    for th in (False, True):
        g = [r for r in ok_rows if r["think"] is th]
        if g:
            summary_lines.append(
                f"thinking={'ON ' if th else 'OFF'} | n={len(g)} | avg={mean(r['elapsed_ms'] for r in g):,.1f} ms | "
                f"avg_speed={mean(r['tok_per_sec'] for r in g):.2f} tok/s"
            )

    console.print(
        Panel(
            "\n".join(summary_lines) or "Tiada panggilan berjaya.",
            title="[bold green]Ringkasan Kelajuan[/bold green]",
            border_style="green",
        )
    )

    out_path = PROJECT_ROOT / "core_mini_engine" / "bench_f02_qwen35_bm_result.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    console.print(f"\n[bold]Hasil penuh disimpan di:[/bold] {out_path}")

    for sample_tag in ("T05", "T10", "T15"):
        match = next((r for r in ok_rows if r["tag"] == sample_tag), None)
        if match:
            preview = match["text"][:650] + ("..." if len(match["text"]) > 650 else "")
            console.print(
                Panel(
                    preview,
                    title=f"Pratonton Kualiti BM :: {sample_tag} ({match['kind']} | temp={match['temp']} | {match['elapsed_ms']:,.1f} ms)",
                    border_style="yellow",
                )
            )


if __name__ == "__main__":
    main()
