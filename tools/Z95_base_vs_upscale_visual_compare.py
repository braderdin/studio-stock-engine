#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE
# MODUL : tools/Z95_base_vs_upscale_visual_compare.py
# FUNGSI:
#   1. Menjalankan aliran B01 -> B02 -> B03 untuk menjana 5 set imej ujian:
#      - 5 imej asal Flux (`temp/z95_01_base.png` .. `z95_05_base.png`)
#      - 5 imej selepas upscale 4x 300 DPI (`temp/z95_01_upscaled_300dpi.png` ..)
#      - 5 salinan mampatan ringan untuk rujukan Gemini (`temp/z95_01_upscaled_gemini.jpg` ..)
#   2. Mengira persamaan struktur (dHash 64-bit) & ketepatan piksel antara
#      imej base dengan imej selepas upscale.
#   3. Bersifat ujian tulen: tidak menulis ke .db, tidak menghantar ke Telegram,
#      dan tidak mengunci sumber 180 hari di Redis.
# ==============================================================================

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType
from typing import Any, Dict, Iterator, List, Optional

import numpy as np
from PIL import Image
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

ENGINE_DIR = PROJECT_ROOT / "live-engine-reddit"
TEMP_DIR = PROJECT_ROOT / "temp"
REPORT_PATH = TEMP_DIR / "z95_base_vs_upscale_report.json"

console = Console()


def log_z95(msg: str, elapsed: Optional[float] = None) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    dur = f" [bold yellow]({elapsed:.2f}s)[/bold yellow]" if elapsed is not None else ""
    console.print(f"[dim][{ts}][/dim] [bold cyan][Z95-COMPARE][/bold cyan] {msg}{dur}", highlight=False)


def _load_module(alias: str, path: Path) -> ModuleType:
    if not path.exists():
        raise FileNotFoundError(f"Modul tidak ditemui: {path}")
    spec = importlib.util.spec_from_file_location(alias, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Gagal memuatkan modul: {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


@contextlib.contextmanager
def preserve_base_png_files() -> Iterator[None]:
    """Menghalang B03 daripada memadam `*_base.png` supaya boleh dibandingkan."""
    orig_unlink = Path.unlink

    def _guarded_unlink(self: Path, missing_ok: bool = False) -> None:
        if self.name.endswith("_base.png"):
            return
        orig_unlink(self, missing_ok=missing_ok)

    Path.unlink = _guarded_unlink  # type: ignore[method-assign]
    try:
        yield
    finally:
        Path.unlink = orig_unlink  # type: ignore[method-assign]


def compare_base_and_upscale(base_path: Path, upscaled_path: Path) -> Dict[str, Any]:
    """Mengukur persamaan struktur & warna antara imej asal Flux dan hasil upscale."""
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

        def _dhash_bits(img: Image.Image) -> str:
            g = img.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
            px = list(g.getdata())
            bits: List[str] = []
            for r in range(8):
                off = r * 9
                for c in range(8):
                    bits.append("1" if px[off + c] > px[off + c + 1] else "0")
            return "".join(bits)

        bits_b = _dhash_bits(rgb_b)
        bits_u = _dhash_bits(rgb_u)
        hamming_dist = sum(1 for a, b in zip(bits_b, bits_u) if a != b)
        structure_match_pct = round(((64 - hamming_dist) / 64.0) * 100.0, 2)

    return {
        "base_dims": f"{bw}x{bh}",
        "upscaled_dims": f"{uw}x{uh}",
        "pixel_fidelity_pct": pixel_fidelity_pct,
        "structure_match_pct": structure_match_pct,
        "hamming_distance_64bit": hamming_dist,
    }


def run_z95_visual_comparison(
    sample_count: int = 5,
    backend: str = "HF_SPACE_API",
    thinking_tokens: int = 5500,
) -> Dict[str, Any]:
    t_start = time.perf_counter()
    TEMP_DIR.mkdir(parents=True, exist_ok=True)

    console.print(
        Panel.fit(
            f"[bold cyan]STUDIO-STOCK-ENGINE :: UJIAN PERBANDINGAN BASE VS UPSCALE (Z95)[/bold cyan]\n"
            f"Sasaran: [bold green]{sample_count} Set[/bold green] ({sample_count} Base + {sample_count} Upscale 300DPI + {sample_count} Versi Gemini)\n"
            f"Folder Simpanan: [bold]{TEMP_DIR}[/bold] | Backend: [bold]{backend}[/bold]",
            border_style="cyan",
        )
    )

    b01_mod = _load_module("z95_b01", ENGINE_DIR / "B01_reddit_source_harvester.py")
    b02_mod = _load_module("z95_b02", ENGINE_DIR / "B02_english_prompt_synthesizer.py")
    b03_mod = _load_module("z95_b03", ENGINE_DIR / "B03_visual_render_upscaler.py")

    log_z95(f"Langkah 1/3: Menuai {sample_count} sumber inspirasi via B01 (tanpa kunci Redis)...")
    b01_res: Dict[str, Any] = b01_mod.harvest_unique_sources(
        target_sources=sample_count,
        use_vlm_ocr=False,
        max_vlm_checks=0,
        mark_redis=False,
        output_json_path=TEMP_DIR / "z95_b01_sources.json",
    )

    log_z95(f"Langkah 2/3: Menjana {sample_count} calon prompt Bahasa Inggeris via B02...")
    b02_res: Dict[str, Any] = b02_mod.synthesize_english_prompts(
        batch_count=sample_count,
        b01_bundle=b01_res,
        output_json_path=TEMP_DIR / "z95_b02_candidates.json",
        thinking_max_tokens=thinking_tokens,
    )
    candidates: List[Dict[str, Any]] = b02_res.get("candidates", [])
    if not candidates:
        raise RuntimeError("B02 tidak memulangkan calon prompt untuk ujian Z95.")

    log_z95(f"Langkah 3/3: Menjana {len(candidates)} pasangan imej Base + Upscale 4x + Versi Gemini...")
    pairs_report: List[Dict[str, Any]] = []

    for idx, cand in enumerate(candidates, start=1):
        log_z95(f"--- Set [{idx}/{len(candidates)}] ({cand['aspect_ratio']} | {cand['concept_title_en']}) ---")
        with preserve_base_png_files():
            rendered: Dict[str, Any] = b03_mod.render_and_upscale_candidate(
                candidate=cand,
                backend=backend,
                gemini_preview=True,
                output_json_path=TEMP_DIR / f"z95_{idx:02d}_meta.json",
            )

        asset_id = str(rendered["asset_id"])
        raw_base = TEMP_DIR / f"{asset_id}_base.png"
        raw_master = Path(str(rendered["master_image_path"]))
        raw_gemini = Path(str(rendered["gemini_preview_path"]))

        out_base = TEMP_DIR / f"z95_{idx:02d}_base.png"
        out_upscaled = TEMP_DIR / f"z95_{idx:02d}_upscaled_300dpi.png"
        out_gemini = TEMP_DIR / f"z95_{idx:02d}_upscaled_gemini.jpg"

        if raw_base.exists():
            shutil.move(str(raw_base), str(out_base))
        if raw_master.exists():
            shutil.move(str(raw_master), str(out_upscaled))
        if raw_gemini.exists():
            shutil.move(str(raw_gemini), str(out_gemini))

        sim_metrics = compare_base_and_upscale(out_base, out_upscaled)
        base_kb = round(out_base.stat().st_size / 1024.0, 1)
        up_mb = round(out_upscaled.stat().st_size / (1024.0 * 1024.0), 2)
        gem_kb = round(out_gemini.stat().st_size / 1024.0, 1)

        pairs_report.append(
            {
                "set_number": idx,
                "aspect_ratio": rendered["aspect_ratio"],
                "title_en": rendered["concept_title_en"],
                "lora_used": rendered["lora_used"],
                "base_file": str(out_base),
                "base_size_kb": base_kb,
                "upscaled_file": str(out_upscaled),
                "upscaled_size_mb": up_mb,
                "gemini_preview_file": str(out_gemini),
                "gemini_preview_kb": gem_kb,
                **sim_metrics,
                "final_prompt_en": rendered["final_prompt_en"],
            }
        )
        log_z95(
            f"Set {idx:02d} siap | Struktur={sim_metrics['structure_match_pct']}% | "
            f"Piksel={sim_metrics['pixel_fidelity_pct']}% | Base={base_kb}KB -> Upscale={up_mb}MB (Gemini={gem_kb}KB)"
        )

    total_sec = round(time.perf_counter() - t_start, 2)
    full_report: Dict[str, Any] = {
        "ok": len(pairs_report) == sample_count,
        "test_id": "Z95_base_vs_upscale_visual_compare",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_elapsed_sec": total_sec,
        "pairs": pairs_report,
    }
    REPORT_PATH.write_text(json.dumps(full_report, indent=2, ensure_ascii=False), encoding="utf-8")

    tbl = Table(title="Perbandingan Imej Base Flux vs Upscale 4x RealESRGAN (Z95)", border_style="green")
    tbl.add_column("Set", style="bold cyan")
    tbl.add_column("Ratio & Dimensi", style="yellow")
    tbl.add_column("Persamaan Struktur / Piksel", style="green")
    tbl.add_column("Fail Base & Versi Gemini (temp/)", style="white")
    for p in pairs_report:
        tbl.add_row(
            f"#{p['set_number']:02d}",
            f"{p['aspect_ratio']}\n{p['base_dims']} -> {p['upscaled_dims']}",
            f"Struktur: {p['structure_match_pct']}%\nPiksel: {p['pixel_fidelity_pct']}%",
            f"1) {Path(p['base_file']).name} ({p['base_size_kb']} KB)\n"
            f"2) {Path(p['gemini_preview_file']).name} ({p['gemini_preview_kb']} KB)",
        )
    console.print(tbl)
    log_z95(f"Semua {len(pairs_report)} set ujian disimpan di {TEMP_DIR}", elapsed=total_sec)
    return full_report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Z95: Ujian Perbandingan 5 Imej Base vs 5 Upscale + Versi Gemini")
    parser.add_argument("--count", type=int, default=5, help="Bilangan pasangan imej untuk dijana (lalai 5).")
    parser.add_argument("--backend", type=str, default="HF_SPACE_API", help="HF_SPACE_API atau LOCAL_CPU")
    parser.add_argument("--thinking-tokens", type=int, default=5500, help="Bajet token berfikir B02 (5000-6500).")
    args = parser.parse_args()

    run_z95_visual_comparison(
        sample_count=args.count,
        backend=args.backend,
        thinking_tokens=args.thinking_tokens,
    )
