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

SYS_BM_TRANS_STRICT = (
    "Anda ialah penterjemah profesional Bahasa Inggeris ke Bahasa Melayu Malaysia (bukan Bahasa Indonesia). "
    "Gunakan ejaan dan istilah rasmi DBP Malaysia: 'pasukan' (bukan tim/timah), 'pesara' (bukan retret), "
    "'penyahpepijatan' (bukan penebusan masalah), 'giliran/baris gilir' (bukan antrian), "
    "'boleh dipercayai' (bukan dapat dipercaya/diandalkan), 'pembangun' (bukan pengembang), "
    "'rumah api' (bukan lighthouse), 'suar' (bukan bekal), 'burung camar' (bukan gagak), "
    "'juruwang' (bukan kasir), 'berbeza' (bukan berbeda), 'boleh' (bukan bisa). "
    "Untuk 'PM' lewat malam guna 'malam'. Berikan terjemahan akhir yang bersih sahaja tanpa ulasan."
)

SYS_BM_STORY_STRICT = (
    "Anda ialah penulis kreatif Bahasa Melayu Malaysia yang asli, gramatis dan mengalir lancar. "
    "Wajib guna ejaan dan kosa kata Malaysia sahaja (bukan Bahasa Indonesia): guna 'berbeza' bukan 'berbeda', "
    "'boleh' bukan 'bisa', 'lembap' bukan 'lembab', 'titisan' bukan 'tetes-tetes', 'seluar' bukan 'celana', "
    "'fiksyen' bukan 'fiksi', 'kuiz' bukan 'kuis', 'juruwang' bukan 'kasir', 'pesara' bukan 'retret'. "
    "Pastikan panggilan watak konsisten dari awal hingga akhir cerita (jangan panggil pemuda sebagai Pak Cik). "
    "Tulis cerita akhir sahaja tanpa ulasan tambahan."
)

EN_1 = (
    "Good morning, everyone. Please remember that the server maintenance window "
    "starts tonight at 11:30 PM and should finish within forty minutes."
)
EN_2 = (
    "Although artificial intelligence tools can draft emails and summarize long reports "
    "within seconds, human judgment still matters when nuance, tone, and local cultural "
    "context are involved. Teams that combine fast automation with careful review tend "
    "to deliver clearer, more trustworthy work than those who rely on machines blindly."
)
EN_3 = (
    "When building a reliable backend service on limited hardware, stability matters far "
    "more than chasing peak benchmark numbers. Queueing requests politely, applying clear "
    "retry rules with backoff, and logging exact latency per step make debugging vastly "
    "easier when traffic spikes unexpectedly. Over several months, developers notice that "
    "small, predictable models tuned for a single responsibility often outperform giant "
    "generalist models because cold starts stay brief, memory stays within budget, and "
    "output tone remains consistent across thousands of daily requests."
)
EN_4 = (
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
EN_5 = (
    "The retired teacher stood outside the small village library, holding a box of worn "
    "poetry books. Despite leaking roofs and rising monthly costs, the children refused to "
    "let the space close. Together, they organized weekly reading quizzes, invited parents "
    "to help repair the wooden shelves, and set up a simple digital catalog."
)

CASES: List[Dict[str, Any]] = [
    # --- Terjemahan EN -> BM (8 ujian) ---
    {"tag": "K01", "kind": "Trans EN->BM", "mood": "M3_FAKTA_KETAT", "temp": 0.30, "max_tokens": 4096, "sys": SYS_BM_TRANS_STRICT, "prompt": EN_1},
    {"tag": "K02", "kind": "Trans EN->BM", "mood": "M4_ULASAN_SEIMBANG", "temp": 0.38, "max_tokens": 4096, "sys": SYS_BM_TRANS_STRICT, "prompt": EN_1},
    {"tag": "K03", "kind": "Trans EN->BM", "mood": "M3_FAKTA_KETAT", "temp": 0.30, "max_tokens": 4096, "sys": SYS_BM_TRANS_STRICT, "prompt": EN_2},
    {"tag": "K04", "kind": "Trans EN->BM", "mood": "M4_ULASAN_SEIMBANG", "temp": 0.38, "max_tokens": 4096, "sys": SYS_BM_TRANS_STRICT, "prompt": EN_2},
    {"tag": "K05", "kind": "Trans EN->BM", "mood": "M3_FAKTA_KETAT", "temp": 0.30, "max_tokens": 4096, "sys": SYS_BM_TRANS_STRICT, "prompt": EN_3},
    {"tag": "K06", "kind": "Trans EN->BM", "mood": "M4_ULASAN_SEIMBANG", "temp": 0.38, "max_tokens": 4096, "sys": SYS_BM_TRANS_STRICT, "prompt": EN_3},
    {"tag": "K07", "kind": "Trans EN->BM", "mood": "M3_FAKTA_KETAT", "temp": 0.30, "max_tokens": 6000, "sys": SYS_BM_TRANS_STRICT, "prompt": EN_4},
    {"tag": "K08", "kind": "Trans EN->BM", "mood": "M4_ULASAN_SEIMBANG", "temp": 0.38, "max_tokens": 4096, "sys": SYS_BM_TRANS_STRICT, "prompt": EN_5},
    # --- Penceritaan BM (7 ujian) ---
    {"tag": "K09", "kind": "Cerita Pendek BM", "mood": "M3_FAKTA_KETAT", "temp": 0.30, "max_tokens": 4096, "sys": SYS_BM_STORY_STRICT, "prompt": "Tulis cerita pendek tiga perenggan tentang seorang pemuda bandar yang pulang melawat kebun kelapa neneknya."},
    {"tag": "K10", "kind": "Cerita Pendek BM", "mood": "M4_ULASAN_SEIMBANG", "temp": 0.38, "max_tokens": 4096, "sys": SYS_BM_STORY_STRICT, "prompt": "Tulis cerita pendek tiga perenggan tentang hujan petang di pasar malam kampung."},
    {"tag": "K11", "kind": "Cerita Pendek BM", "mood": "M3_FAKTA_KETAT", "temp": 0.30, "max_tokens": 4096, "sys": SYS_BM_STORY_STRICT, "prompt": "Tulis cerita pendek tiga perenggan tentang seorang pesara guru yang menjaga perpustakaan kecil kampung."},
    {"tag": "K12", "kind": "Cerita + Dialog BM", "mood": "M4_ULASAN_SEIMBANG", "temp": 0.38, "max_tokens": 6000, "sys": SYS_BM_STORY_STRICT, "prompt": "Tulis cerita pendek lima perenggan dengan dialog semula jadi tentang dua sahabat menyelamatkan anak kucing semasa hujan lebat."},
    {"tag": "K13", "kind": "Cerita Panjang BM", "mood": "M3_FAKTA_KETAT", "temp": 0.30, "max_tokens": 6000, "sys": SYS_BM_STORY_STRICT, "prompt": "Tulis sebuah cerita panjang (7 hingga 9 perenggan dengan dialog) tentang penjaga rumah api tua yang menulis nota terakhir sebelum sistem automatik mengambil alih."},
    {"tag": "K14", "kind": "Cerita Panjang BM", "mood": "M4_ULASAN_SEIMBANG", "temp": 0.38, "max_tokens": 6000, "sys": SYS_BM_STORY_STRICT, "prompt": "Tulis sebuah cerita panjang (7 hingga 9 perenggan dengan dialog) tentang seorang jurutera muda bernama Azman yang menjejaki isyarat radio misteri di atas bukit berkabus."},
    {"tag": "K15", "kind": "Cerita + Dialog BM", "mood": "M4_ULASAN_SEIMBANG", "temp": 0.38, "max_tokens": 6000, "sys": SYS_BM_STORY_STRICT, "prompt": "Tulis cerpen lengkap Bahasa Melayu tentang seorang pemandu bot sungai di Perak yang menemui kotak kayu berisi surat lama arwah ayahnya."},
]

ID_SLIP_WORDS = [
    "dapat dipercaya", "dapat diandalkan", "berbeda", "pengembang",
    "antrian", "celana", "lembab", "tetes-tetes", "fiksi",
    "kasir", "kuis", "retret", "lighthouse", "timah",
]


def now_ts() -> str:
    return datetime.now().strftime("%H:%M:%S.%f")[:-3]


def find_slips(text: str) -> List[str]:
    low = text.lower()
    return [w for w in ID_SLIP_WORDS if w in low]


def main() -> None:
    engine = get_mini_llm_engine()
    console.print(
        Panel.fit(
            f"[bold cyan]Benchmark F02 Qwen3.5-4B — THINKING MODE SAHAJA (EN→BM & Cerita BM)[/bold cyan]\n"
            f"Space: [green]{engine.space_id}[/green] | Ujian: [yellow]{len(CASES)}[/yellow] | "
            f"Suhu: [yellow]0.30 / 0.38[/yellow] | Token: [yellow]4096 / 6000[/yellow] | n_ctx: [yellow]8192[/yellow]",
            border_style="cyan",
        )
    )

    results: List[Dict[str, Any]] = []
    t_suite_start = time.perf_counter()

    for idx, c in enumerate(CASES, 1):
        ts_start = now_ts()
        console.print(
            f"[dim]{ts_start}[/dim] [bold blue][{idx:02d}/{len(CASES)} {c['tag']}][/bold blue] "
            f"{c['kind']} | temp={c['temp']:.2f} | max={c['max_tokens']} | think=ON ..."
        )
        t0 = time.perf_counter()
        res = engine.generate_stateless(
            user_prompt=c["prompt"],
            system_prompt=c["sys"],
            mood_code=c["mood"],
            temperature=c["temp"],
            n_ctx=8192,
            max_tokens=c["max_tokens"],
            enable_thinking=True,
            task_tag=c["tag"],
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        ts_end = now_ts()

        ok = bool(res.get("ok"))
        in_tok = int(res.get("prompt_tokens") or 0)
        out_tok = int(res.get("completion_tokens") or 0)
        tok_s = (out_tok / (elapsed_ms / 1000.0)) if (elapsed_ms > 0 and out_tok > 0) else 0.0
        clean_text = str(res.get("text") or "")
        think_text = str(res.get("thinking_text") or "")
        slips = find_slips(clean_text)

        slip_tag = f"[red]slip:{','.join(slips)}[/red]" if slips else "[green]bersih[/green]"
        console.print(
            f"[dim]{ts_end}[/dim]   ↳ {'[green]OK[/green]' if ok else '[red]ERR[/red]'} | "
            f"[bold yellow]{elapsed_ms:,.1f} ms[/bold yellow] | "
            f"in={in_tok} out={out_tok} | [cyan]{tok_s:.2f} tok/s[/cyan] | "
            f"think_ch={len(think_text)} | {slip_tag}"
        )
        if not ok:
            console.print(f"    [red]Ralat: {res.get('error')}[/red]")

        results.append({
            **{k: c[k] for k in ("tag", "kind", "mood", "temp", "max_tokens")},
            "ts_start": ts_start,
            "ts_end": ts_end,
            "ok": ok,
            "elapsed_ms": round(elapsed_ms, 1),
            "prompt_tokens": in_tok,
            "completion_tokens": out_tok,
            "tok_per_sec": round(tok_s, 2),
            "chars": len(clean_text),
            "thinking_chars": len(think_text),
            "slips": slips,
            "text": clean_text,
            "thinking_text": think_text,
            "error": res.get("error"),
        })

    total_ms = (time.perf_counter() - t_suite_start) * 1000.0

    table = Table(
        title=f"Jadual Thinking Mode F02 Qwen3.5-4B ({len(results)} panggilan | jumlah {total_ms:,.1f} ms)",
        box=box.ROUNDED,
        header_style="bold magenta",
    )
    for col, justify in [
        ("Tag", "left"),
        ("Tugas", "left"),
        ("Temp", "right"),
        ("MaxTok", "right"),
        ("InTok", "right"),
        ("OutTok", "right"),
        ("ThinkCh", "right"),
        ("Masa (ms)", "right"),
        ("tok/s", "right"),
        ("Semak ID", "left"),
    ]:
        table.add_column(col, justify=justify)

    for r in results:
        table.add_row(
            r["tag"],
            r["kind"],
            f"{r['temp']:.2f}",
            str(r["max_tokens"]),
            str(r["prompt_tokens"]),
            str(r["completion_tokens"]),
            str(r["thinking_chars"]),
            f"{r['elapsed_ms']:,.1f}",
            f"{r['tok_per_sec']:.2f}",
            "[green]BERSIH[/green]" if not r["slips"] else f"[red]{','.join(r['slips'])}[/red]",
        )
    console.print()
    console.print(table)

    ok_rows = [r for r in results if r["ok"]]
    lines: List[str] = []
    for tval in (0.30, 0.38):
        g = [r for r in ok_rows if r["temp"] == tval]
        if g:
            clean_cnt = sum(1 for r in g if not r["slips"])
            lines.append(
                f"temp={tval:.2f} | n={len(g)} | avg={mean(r['elapsed_ms'] for r in g):,.1f} ms | "
                f"avg_speed={mean(r['tok_per_sec'] for r in g):.2f} tok/s | "
                f"avg_think_ch={mean(r['thinking_chars'] for r in g):.0f} | bersih={clean_cnt}/{len(g)}"
            )
    for label, cond in [
        ("Trans EN->BM", lambda r: "Trans" in r["kind"]),
        ("Cerita BM   ", lambda r: "Cerita" in r["kind"]),
    ]:
        g = [r for r in ok_rows if cond(r)]
        if g:
            clean_cnt = sum(1 for r in g if not r["slips"])
            lines.append(
                f"{label} | n={len(g)} | avg={mean(r['elapsed_ms'] for r in g):,.1f} ms | "
                f"avg_out={mean(r['completion_tokens'] for r in g):.1f} tok | "
                f"avg_speed={mean(r['tok_per_sec'] for r in g):.2f} tok/s | bersih={clean_cnt}/{len(g)}"
            )
    console.print(Panel("\n".join(lines) or "Tiada panggilan berjaya.", title="[bold green]Ringkasan Thinking Mode[/bold green]", border_style="green"))

    out_path = PROJECT_ROOT / "core_mini_engine" / "bench_f02_qwen35_bm_think_result.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    console.print(f"\n[bold]Hasil penuh disimpan di:[/bold] {out_path}\n")

    for tag in ("K01", "K03", "K05", "K07", "K08", "K09"):
        m = next((r for r in ok_rows if r["tag"] == tag), None)
        if m:
            preview = m["text"][:500] + ("..." if len(m["text"]) > 500 else "")
            console.print(Panel(preview, title=f"{m['tag']} ({m['kind']} | temp={m['temp']:.2f} | {m['elapsed_ms']:,.1f} ms | think_ch={m['thinking_chars']})", border_style="yellow"))


if __name__ == "__main__":
    main()
