#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE (EXP BENCHMARK)
# MODUL : exp09_flux_t2i_i2i_benchmark.py
# FUNGSI:
#   Penanda aras kelajuan FLUX.2-klein-4B Q8_0 (F04) pada braderdin007/mini-engine:
#     1. T2I  (4 steps)
#     2. I2I  (4 steps)
#     3. I2I  (6 steps)
#   - Pilihan `--with-upscale` untuk mengukur masa pembesaran 4x (ultrasharp/anime).
#   - Paparan timestamp UTC & masa pemprosesan setiap mod + ringkasan jadual.
#   - SELAMAT: Tanpa Telegram, tanpa Redis, dan tanpa menulis ke mana-mana .db.
# ==============================================================================

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from rich.console import Console
from rich.table import Table

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core_mini_engine.F01_hf_mini_space_guard import unload_mini_space_ram
from core_mini_engine.F04_hf_flux2_klein_t2i_engine import (
    DEFAULT_I2I_STRENGTH,
    get_mini_flux_base_engine,
)
from live_engine_creative.G04_flux_lora_upscale_renderer import (
    FLUX_COMPACT_RATIOS,
    _upscale_via_endpoint,
)

OUT_DIR = PROJECT_ROOT / "temp" / "exp09_benchmark"
REPORT_JSON = PROJECT_ROOT / "temp" / "exp09_benchmark_report.json"

DEFAULT_T2I_PROMPT = (
    "Full-bleed minimalist winter forest background at soft dawn, layered pine trees "
    "with gentle snowfall, pastel blue and warm cream watercolor wash texture, clean "
    "edge-to-edge artwork filling the entire frame, no text, no borders."
)
DEFAULT_I2I_PROMPT = (
    "Full-bleed festive papercut illustration restyle with rich layered indigo and gold "
    "paper textures, warm ambient lighting, crisp clean edges filling the entire canvas, "
    "no white borders, no watermark."
)
DEFAULT_NEG_PROMPT = (
    "watermark, signature, logo, stock stamp, white borders, letterboxing, pillarboxing, "
    "blank half canvas, blurry, low quality, realistic human face"
)

console = Console()


# [PENANDA FUNGSI: EXP09_01_UTILITI_LOG_DAN_MASA]
def _utc_now_str() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def log_exp09(msg: str) -> None:
    console.print(f"[dim]{_utc_now_str()}[/dim] [bold cyan]EXP09-BENCH[/bold cyan] {msg}")


def _resolve_dims(aspect_ratio: str) -> tuple[int, int]:
    cfg = FLUX_COMPACT_RATIOS.get(aspect_ratio) or FLUX_COMPACT_RATIOS["16:9"]
    return int(cfg["flux_w"]), int(cfg["flux_h"])


# [PENANDA FUNGSI: EXP09_02_JALANKAN_SATU_UJIAN_BENCHMARK]
def run_single_case(
    *,
    label: str,
    mode: str,
    steps: int,
    prompt: str,
    negative_prompt: str,
    aspect_ratio: str,
    width: int,
    height: int,
    output_path: Path,
    seed: int,
    init_image_path: Optional[Path] = None,
    strength: float = DEFAULT_I2I_STRENGTH,
    with_upscale: bool = False,
    upscaler_alias: str = "ultrasharp",
) -> Dict[str, Any]:
    flux = get_mini_flux_base_engine()
    started_utc = _utc_now_str()
    t_start = time.perf_counter()

    log_exp09(
        f"Mula [{label}] | mode={mode} | steps={steps} | {width}x{height} ({aspect_ratio})"
        + (f" | strength={strength:.2f} | ref={init_image_path.name}" if init_image_path else "")
    )

    kwargs: Dict[str, Any] = {
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "output_path": output_path,
        "aspect_ratio": aspect_ratio,
        "width": width,
        "height": height,
        "steps": steps,
        "cfg_scale": 1.0,
        "seed": seed,
        "output_format": "PNG",
        "task_tag": f"EXP09_{label}",
    }
    if mode == "I2I" and init_image_path is not None:
        kwargs["init_image_path"] = init_image_path
        kwargs["strength"] = strength

    gen_res = flux.generate_image(**kwargs)
    flux_sec = round(float(gen_res.get("elapsed_sec") or (time.perf_counter() - t_start)), 2)

    upscale_sec = 0.0
    upscaled_path = ""
    upscaled_dims = ""
    upscale_ok = True

    if gen_res.get("ok") and with_upscale:
        up_out = output_path.with_name(f"{output_path.stem}_4x_{upscaler_alias}.png")
        log_exp09(f"  Upscale 4x [{label}] -> {upscaler_alias}...")
        up_res = _upscale_via_endpoint(
            input_path=output_path,
            output_path=up_out,
            upscaler_alias=upscaler_alias,
        )
        upscale_ok = bool(up_res.get("ok"))
        upscale_sec = round(float(up_res.get("elapsed_sec") or 0.0), 2)
        if upscale_ok:
            upscaled_path = str(up_out)
            upscaled_dims = str(up_res.get("output_dimensions") or "")

    total_sec = round(time.perf_counter() - t_start, 2)
    finished_utc = _utc_now_str()
    ok_all = bool(gen_res.get("ok")) and upscale_ok
    size_kb = round(output_path.stat().st_size / 1024.0, 1) if output_path.exists() else 0.0

    log_exp09(
        f"Siap [{label}] | ok={ok_all} | flux={flux_sec}s"
        + (f" | upscale={upscale_sec}s" if with_upscale else "")
        + f" | jumlah={total_sec}s | {size_kb} KB"
    )

    return {
        "label": label,
        "mode": mode,
        "steps": steps,
        "ok": ok_all,
        "started_at_utc": started_utc,
        "finished_at_utc": finished_utc,
        "dimensions": f"{width}x{height}",
        "aspect_ratio": aspect_ratio,
        "strength": round(strength, 2) if mode == "I2I" else None,
        "ref_image": str(init_image_path) if init_image_path else "",
        "output_path": str(output_path),
        "output_kb": size_kb,
        "flux_elapsed_sec": flux_sec,
        "upscale_elapsed_sec": upscale_sec if with_upscale else 0.0,
        "upscaled_dims": upscaled_dims,
        "upscaled_path": upscaled_path,
        "total_elapsed_sec": total_sec,
        "error": gen_res.get("error"),
    }


# [PENANDA FUNGSI: EXP09_03_ORKESTRASI_BENCHMARK_DAN_JADUAL]
def main() -> None:
    parser = argparse.ArgumentParser(
        description="EXP09: Benchmark T2I (4s), I2I (4s) & I2I (6s) — Tanpa Telegram/Redis/DB"
    )
    parser.add_argument("--dry-run", action="store_true", help="Semak pelan ujian tanpa memanggil HF Space.")
    parser.add_argument("--ratio", type=str, default="16:9", help="Nisbah aspek kompak G04 (lalai: 16:9).")
    parser.add_argument("--strength", type=float, default=0.68, help="Kekuatan I2I (lalai: 0.68).")
    parser.add_argument("--ref-image", type=str, default="", help="Laluan imej rujukan I2I (pilihan).")
    parser.add_argument("--seed", type=int, default=20261218, help="Seed tetap untuk perbandingan adil.")
    parser.add_argument("--with-upscale", action="store_true", help="Ukur sekali masa upscale 4x.")
    parser.add_argument("--upscaler", type=str, default="ultrasharp", choices=["ultrasharp", "anime"])
    parser.add_argument("--no-unload", action="store_true", help="Jangan panggil /unload di akhir ujian.")
    args = parser.parse_args()

    ratio = args.ratio.strip()
    if ratio not in FLUX_COMPACT_RATIOS:
        ratio = "16:9"
    w, h = _resolve_dims(ratio)
    ref_arg = Path(args.ref_image).resolve() if args.ref_image.strip() else None

    if args.dry_run:
        summary = {
            "ok": True,
            "module": "exp09_flux_t2i_i2i_benchmark",
            "mode": "DRY_RUN",
            "ratio": ratio,
            "base_dims": f"{w}x{h}",
            "strength": args.strength,
            "seed": args.seed,
            "with_upscale": args.with_upscale,
            "upscaler": args.upscaler,
            "ref_image_override": str(ref_arg) if ref_arg else "AUTO_USE_T2I_OUTPUT",
            "output_dir": str(OUT_DIR),
            "report_json": str(REPORT_JSON),
            "cases": [
                "T2I_4STEPS",
                "I2I_4STEPS",
                "I2I_6STEPS",
            ],
            "side_effects": {
                "telegram": False,
                "redis": False,
                "sqlite_db": False,
            },
        }
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    run_ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_started_utc = _utc_now_str()
    t_all = time.perf_counter()
    results: List[Dict[str, Any]] = []

    # 1. T2I — 4 steps
    t2i_out = OUT_DIR / f"exp09_{run_ts}_t2i_4steps.png"
    res_t2i = run_single_case(
        label="T2I_4STEPS",
        mode="T2I",
        steps=4,
        prompt=DEFAULT_T2I_PROMPT,
        negative_prompt=DEFAULT_NEG_PROMPT,
        aspect_ratio=ratio,
        width=w,
        height=h,
        output_path=t2i_out,
        seed=args.seed,
        with_upscale=args.with_upscale,
        upscaler_alias=args.upscaler,
    )
    results.append(res_t2i)

    # Tentukan imej rujukan I2I
    active_ref = ref_arg if (ref_arg and ref_arg.exists()) else (t2i_out if t2i_out.exists() else None)
    if active_ref is None:
        log_exp09("Amaran: Imej rujukan I2I tiada; ujian I2I dilangkau.")
    else:
        # 2. I2I — 4 steps
        i2i4_out = OUT_DIR / f"exp09_{run_ts}_i2i_4steps.png"
        results.append(
            run_single_case(
                label="I2I_4STEPS",
                mode="I2I",
                steps=4,
                prompt=DEFAULT_I2I_PROMPT,
                negative_prompt=DEFAULT_NEG_PROMPT,
                aspect_ratio=ratio,
                width=w,
                height=h,
                output_path=i2i4_out,
                seed=args.seed,
                init_image_path=active_ref,
                strength=args.strength,
                with_upscale=args.with_upscale,
                upscaler_alias=args.upscaler,
            )
        )

        # 3. I2I — 6 steps
        i2i6_out = OUT_DIR / f"exp09_{run_ts}_i2i_6steps.png"
        results.append(
            run_single_case(
                label="I2I_6STEPS",
                mode="I2I",
                steps=6,
                prompt=DEFAULT_I2I_PROMPT,
                negative_prompt=DEFAULT_NEG_PROMPT,
                aspect_ratio=ratio,
                width=w,
                height=h,
                output_path=i2i6_out,
                seed=args.seed,
                init_image_path=active_ref,
                strength=args.strength,
                with_upscale=args.with_upscale,
                upscaler_alias=args.upscaler,
            )
        )

    total_run_sec = round(time.perf_counter() - t_all, 2)
    run_finished_utc = _utc_now_str()

    unload_res: Optional[Dict[str, Any]] = None
    if not args.no_unload:
        log_exp09("Menyahmuat RAM melahu HF Space (/unload)...")
        unload_res = unload_mini_space_ram()

    # Papar jadual ringkasan di terminal
    tbl = Table(title="Ringkasan Penanda Aras EXP09 (Tanpa Telegram/Redis/DB)")
    tbl.add_column("Ujian", style="bold cyan")
    tbl.add_column("Status")
    tbl.add_column("Steps", justify="right")
    tbl.add_column("FLUX (s)", justify="right")
    if args.with_upscale:
        tbl.add_column("4x Upscale (s)", justify="right")
    tbl.add_column("Jumlah (s)", justify="right", style="bold green")
    tbl.add_column("Tamat (UTC)")

    for r in results:
        row = [
            r["label"],
            "OK" if r["ok"] else "FAIL",
            str(r["steps"]),
            f"{r['flux_elapsed_sec']:.2f}",
        ]
        if args.with_upscale:
            row.append(f"{r['upscale_elapsed_sec']:.2f}")
        row.extend([f"{r['total_elapsed_sec']:.2f}", r["finished_at_utc"]])
        tbl.add_row(*row)
    console.print(tbl)

    report = {
        "ok": all(r["ok"] for r in results) if results else False,
        "module": "exp09_flux_t2i_i2i_benchmark",
        "run_started_at_utc": run_started_utc,
        "run_finished_at_utc": run_finished_utc,
        "total_run_elapsed_sec": total_run_sec,
        "ratio": ratio,
        "base_dims": f"{w}x{h}",
        "strength": args.strength,
        "seed": args.seed,
        "with_upscale": args.with_upscale,
        "upscaler": args.upscaler if args.with_upscale else None,
        "results": results,
        "space_unload": unload_res,
    }
    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    log_exp09(f"Laporan disimpan ke {REPORT_JSON} (jumlah keseluruhan: {total_run_sec}s)")


if __name__ == "__main__":
    main()
