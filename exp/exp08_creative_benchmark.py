#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE (EXP08)
# FAIL  : /home/braderdin/studio-stock-engine/exp/exp08_creative_benchmark.py
# FUNGSI:
#   Penanda aras menyeluruh model-model `live_engine_creative` pada
#   `braderdin007/mini-engine`:
#     1. LLM (/llm_chat) : no_thinking vs thinking (1000, 2000, 5000 max_tokens)
#     2. VLM (/vlm_chat) : no_thinking (2500 max_tokens) pada 384px & 512px
#                          (ulasan English padat 40-60 patah perkataan)
#     3. FLUX.2 Base     : 1 ujian base image 3:2 (4 steps, tanpa teks)
#     4. Upscalers 4x    : photo, ultrasharp, anime (RealESRGAN_x4plus_anime_6B.pth)
#   Menyimpan laporan `.json` lengkap ke `temp/exp08_creative_benchmark/exp08_report.json`.
# ==============================================================================

from __future__ import annotations

import argparse
import base64
import json
import re
import sys
import time
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image, ImageDraw, ImageFilter, ImageOps
from rich.console import Console

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core_mini_engine.F01_hf_mini_space_guard import (
    get_mini_space_guard,
    unload_mini_space_ram,
)
from core_mini_engine.F04_hf_flux2_klein_t2i_engine import get_mini_flux_base_engine
from live_engine_creative.G04_flux_lora_upscale_renderer import (
    UPSCALER_MODEL_MAP,
    _upscale_via_endpoint,
)

OUT_DIR = PROJECT_ROOT / "temp" / "exp08_creative_benchmark"
REPORT_JSON = OUT_DIR / "exp08_report.json"
SOURCES_DIR = PROJECT_ROOT / "temp" / "g01_sources"

LLM_MATRIX = [
    {"label": "llm_no_think_1000", "enable_thinking": False, "max_tokens": 1000},
    {"label": "llm_no_think_2000", "enable_thinking": False, "max_tokens": 2000},
    {"label": "llm_no_think_5000", "enable_thinking": False, "max_tokens": 5000},
    {"label": "llm_think_1000", "enable_thinking": True, "max_tokens": 1000},
    {"label": "llm_think_2000", "enable_thinking": True, "max_tokens": 2000},
    {"label": "llm_think_5000", "enable_thinking": True, "max_tokens": 5000},
]

VLM_MATRIX = [
    {"label": "vlm_no_think_384px_2500", "max_dim": 384, "max_tokens": 2500},
    {"label": "vlm_no_think_512px_2500", "max_dim": 512, "max_tokens": 2500},
]

LLM_SYSTEM_PROMPT = (
    "You are a senior commercial stock art director. "
    "Output VALID JSON ONLY with keys: title_en, description_en, final_prompt_en, "
    "negative_prompt_en, style_family, recommended_upscaler, aspect_ratio, keywords. "
    "Never put text/letters inside the generated image (design clean copy space instead). "
    "Avoid realistic humans, watermarks, signatures, and AI buzzwords."
)

LLM_USER_PROMPT = (
    "Theme: happy holidays.\n"
    "VLM Reference Summary (English): Deep navy festive background featuring gold fireworks bursts, "
    "soft bokeh light circles, pine needles at the corners, and wide uncluttered copy space in the center.\n"
    "Redesign this into a fresh, text-free commercial stock illustration with 35 unique lowercase keywords."
)

VLM_SYSTEM_PROMPT = (
    "You are a precision commercial stock visual analyst. "
    "Describe the image in clear English between 40 and 60 words covering: "
    "main objects, layout/copy space, colors, lighting, artistic style, and any visible watermark/signmark to strip. "
    "Return plain English text only."
)

VLM_USER_PROMPT = (
    "Analyze this reference image in 40 to 60 English words. "
    "List concrete objects, background colors, style, copy space, and any watermark or stock agency number."
)

console = Console()


# [PENANDA FUNGSI: EXP08_01_UTILITI_LOG_DAN_IMEJ_RUJUKAN]
def _now_ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def log_exp(msg: str) -> None:
    console.print(f"[dim]{_now_ts()}[/dim] [bold magenta]EXP08[/bold magenta] {msg}")


def _resolve_reference_image(explicit_path: str = "") -> Path:
    if explicit_path:
        p = Path(explicit_path)
        if p.exists() and p.is_file():
            return p
    if SOURCES_DIR.exists():
        cands = sorted(SOURCES_DIR.glob("*.jpg")) + sorted(SOURCES_DIR.glob("*.png"))
        if cands:
            return cands[-1]
    fallback = OUT_DIR / "exp08_fallback_ref.jpg"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", (640, 420), (14, 28, 56))
    dr = ImageDraw.Draw(im)
    dr.ellipse((80, 60, 260, 240), fill=(218, 172, 62))
    dr.ellipse((380, 120, 560, 300), fill=(186, 44, 48))
    dr.text((22, 392), "SAMPLE STOCK WATERMARK 123456", fill=(210, 210, 210))
    im.save(fallback, format="JPEG", quality=90)
    return fallback


def _compress_vlm_image_b64(src_path: Path, max_dim: int) -> Dict[str, Any]:
    with Image.open(src_path) as im:
        rgb = im.convert("RGB")
        rgb.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
        rgb = ImageOps.autocontrast(rgb, cutoff=1)
        rgb = rgb.filter(ImageFilter.UnsharpMask(radius=1.0, percent=120, threshold=2))
        buf = BytesIO()
        rgb.save(buf, format="JPEG", quality=84, optimize=True)
        raw = buf.getvalue()
        w, h = rgb.size
    return {
        "b64": base64.b64encode(raw).decode("ascii"),
        "dimensions": f"{w}x{h}",
        "size_kb": round(len(raw) / 1024.0, 2),
    }


def _try_parse_json(txt: str) -> bool:
    cleaned = re.sub(r"<think>[\s\S]*?(?:</think>|$)", "", txt or "", flags=re.IGNORECASE)
    cleaned = re.sub(r"```json\s*|```\s*", "", cleaned).strip()
    try:
        return isinstance(json.loads(cleaned), dict)
    except Exception:
        m = re.search(r"\{[\s\S]*\}", cleaned)
        if m:
            try:
                return isinstance(json.loads(m.group(0)), dict)
            except Exception:
                return False
        return False


# [PENANDA FUNGSI: EXP08_02_PENANDA_ARAS_UTAMA]
def run_exp08(
    *,
    ref_image: str = "",
    skip_heavy: bool = False,
    steps: int = 4,
    no_unload: bool = False,
    dry_run: bool = False,
) -> Dict[str, Any]:
    t_all = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ref_path = _resolve_reference_image(ref_image)

    if dry_run:
        return {
            "ok": True,
            "experiment": "exp08_creative_benchmark",
            "mode": "DRY_RUN",
            "reference_image": str(ref_path),
            "report_json": str(REPORT_JSON),
            "llm_matrix": LLM_MATRIX,
            "vlm_matrix": VLM_MATRIX,
            "heavy_models_enabled": not skip_heavy,
            "upscalers_to_test": list(UPSCALER_MODEL_MAP.keys()) if not skip_heavy else [],
            "flux_steps": int(steps),
            "auto_unload_ram": not no_unload,
        }

    guard = get_mini_space_guard()
    report: Dict[str, Any] = {
        "ok": True,
        "experiment": "exp08_creative_benchmark",
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "reference_image": str(ref_path),
        "llm_results": [],
        "vlm_results": [],
        "flux_result": None,
        "upscaler_results": [],
        "space_unload": None,
    }

    # 1. Penanda aras LLM (no_thinking vs thinking, 1000 / 2000 / 5000 token)
    log_exp(f"Memulakan benchmark LLM ({len(LLM_MATRIX)} tetapan)...")
    for cfg in LLM_MATRIX:
        t0 = time.perf_counter()
        log_exp(f"  [LLM] {cfg['label']} (thinking={cfg['enable_thinking']}, max_tokens={cfg['max_tokens']})...")
        payload = {
            "system_prompt": LLM_SYSTEM_PROMPT,
            "prompt": LLM_USER_PROMPT,
            "temperature": 0.25 if cfg["enable_thinking"] else 0.20,
            "top_p": 0.82,
            "top_k": 25,
            "repeat_penalty": 1.12,
            "max_tokens": cfg["max_tokens"],
            "enable_thinking": cfg["enable_thinking"],
            "strip_think": True,
            "json_mode": True,
        }
        res = guard.predict_json_endpoint(api_name="/llm_chat", payload=payload, max_retries=1)
        elapsed = round(time.perf_counter() - t0, 2)
        out_txt = str(res.get("text") or "")
        raw_metrics = res.get("metrics")
        metrics: Dict[str, Any] = raw_metrics if isinstance(raw_metrics, dict) else {}
        raw_usage = res.get("usage")
        usage: Dict[str, Any] = raw_usage if isinstance(raw_usage, dict) else {}
        row = {
            "label": cfg["label"],
            "enable_thinking": cfg["enable_thinking"],
            "max_tokens": cfg["max_tokens"],
            "ok": bool(res.get("ok")),
            "valid_json": _try_parse_json(out_txt),
            "elapsed_sec": elapsed,
            "server_infer_sec": metrics.get("infer_sec"),
            "queue_wait_sec": metrics.get("queue_wait_sec"),
            "usage": usage,
            "output_chars": len(out_txt),
            "output_preview": out_txt[:400],
            "error": res.get("error"),
        }
        report["llm_results"].append(row)
        log_exp(
            f"  [LLM] {cfg['label']} siap {elapsed}s | ok={row['ok']} | "
            f"valid_json={row['valid_json']} | out_tokens={usage.get('completion_tokens')}"
        )

    # 2. Penanda aras VLM (no_thinking, 2500 token, 384px & 512px, 40-60 perkataan)
    log_exp(f"Memulakan benchmark VLM ({len(VLM_MATRIX)} resolusi)...")
    for cfg in VLM_MATRIX:
        img_info = _compress_vlm_image_b64(ref_path, max_dim=cfg["max_dim"])
        t0 = time.perf_counter()
        log_exp(f"  [VLM] {cfg['label']} ({img_info['dimensions']} | {img_info['size_kb']} KB)...")
        payload = {
            "system_prompt": VLM_SYSTEM_PROMPT,
            "prompt": VLM_USER_PROMPT,
            "image_b64": img_info["b64"],
            "temperature": 0.20,
            "top_p": 0.85,
            "top_k": 25,
            "repeat_penalty": 1.10,
            "max_tokens": cfg["max_tokens"],
            "enable_thinking": False,
            "strip_think": True,
        }
        res = guard.predict_json_endpoint(api_name="/vlm_chat", payload=payload, max_retries=1)
        elapsed = round(time.perf_counter() - t0, 2)
        out_txt = str(res.get("text") or "").strip()
        raw_metrics = res.get("metrics")
        metrics: Dict[str, Any] = raw_metrics if isinstance(raw_metrics, dict) else {}
        raw_usage = res.get("usage")
        usage: Dict[str, Any] = raw_usage if isinstance(raw_usage, dict) else {}
        word_cnt = len(out_txt.split())
        row = {
            "label": cfg["label"],
            "max_dim": cfg["max_dim"],
            "dimensions_sent": img_info["dimensions"],
            "compressed_kb": img_info["size_kb"],
            "max_tokens": cfg["max_tokens"],
            "ok": bool(res.get("ok")),
            "word_count": word_cnt,
            "in_40_60_range": 40 <= word_cnt <= 60,
            "elapsed_sec": elapsed,
            "server_infer_sec": metrics.get("infer_sec"),
            "queue_wait_sec": metrics.get("queue_wait_sec"),
            "usage": usage,
            "output_text": out_txt,
            "error": res.get("error"),
        }
        report["vlm_results"].append(row)
        log_exp(
            f"  [VLM] {cfg['label']} siap {elapsed}s | words={word_cnt} "
            f"(40-60={row['in_40_60_range']}) | ok={row['ok']}"
        )

    # 3. Penanda aras FLUX.2 Base & 3 Upscalers (jika --skip-heavy tidak diaktifkan)
    if not skip_heavy:
        base_png = OUT_DIR / "exp08_flux_base_3x2.png"
        t_fx = time.perf_counter()
        log_exp(f"  [FLUX] Menjana base 3:2 ({steps} steps, tanpa teks)...")
        fx_res = get_mini_flux_base_engine().generate_image(
            prompt=(
                "Minimalist commercial holiday background illustration on deep midnight navy paper texture, "
                "delicate golden starbursts and soft bokeh circles framing the corners, subtle pine sprigs, "
                "generous clean empty copy space in the center, no text, no letters, balanced flat graphic lighting."
            ),
            negative_prompt="text, letters, words, watermark, signature, logo, realistic human, collage, blurry",
            output_path=base_png,
            aspect_ratio="3:2",
            steps=steps,
            cfg_scale=1.0,
            output_format="PNG",
            task_tag="EXP08_FLUX_BASE",
        )
        fx_elapsed = round(time.perf_counter() - t_fx, 2)
        report["flux_result"] = {
            "ok": bool(fx_res.get("ok")),
            "dimensions": fx_res.get("dimensions"),
            "elapsed_sec": fx_elapsed,
            "output_path": str(base_png),
            "error": fx_res.get("error"),
        }
        log_exp(f"  [FLUX] Siap {fx_elapsed}s | ok={fx_res.get('ok')} | dims={fx_res.get('dimensions')}")

        if fx_res.get("ok") and base_png.exists():
            for alias, model_file in UPSCALER_MODEL_MAP.items():
                up_out = OUT_DIR / f"exp08_upscale_{alias}.png"
                t_up = time.perf_counter()
                log_exp(f"  [UPSCALE] Menguji [{alias}] ({model_file})...")
                up_res = _upscale_via_endpoint(
                    input_path=base_png,
                    output_path=up_out,
                    upscaler_alias=alias,
                    tile_size=512,
                )
                up_elapsed = round(time.perf_counter() - t_up, 2)
                row_up = {
                    "alias": alias,
                    "model_file": model_file,
                    "ok": bool(up_res.get("ok")),
                    "elapsed_sec": up_elapsed,
                    "output_dimensions": up_res.get("output_dimensions"),
                    "megapixels": up_res.get("output_megapixels"),
                    "file_size_mb": round(float(up_res.get("file_size_bytes") or 0) / (1024.0 * 1024.0), 3),
                    "error": up_res.get("error"),
                }
                report["upscaler_results"].append(row_up)
                log_exp(f"  [UPSCALE] {alias} siap {up_elapsed}s | ok={row_up['ok']} | {row_up['output_dimensions']}")

    if not no_unload:
        log_exp("Menyahmuat RAM melahu HF Space (/unload)...")
        ul = unload_mini_space_ram()
        report["space_unload"] = {
            "ok": ul.get("ok"),
            "elapsed_sec": ul.get("elapsed_sec"),
            "ram_used_gb": ul.get("ram_used_gb"),
            "ram_free_gb": ul.get("ram_free_gb"),
        }

    report["total_elapsed_sec"] = round(time.perf_counter() - t_all, 2)
    report["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    REPORT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    log_exp(f"SELESAI EXP08 ({report['total_elapsed_sec']}s) -> {REPORT_JSON}")
    return report


# [PENANDA FUNGSI: EXP08_03_CLI_DAN_DRY_RUN]
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="EXP08: Benchmark LLM (no_think vs think), VLM (384/512px), FLUX & Upscalers")
    parser.add_argument("--dry-run", action="store_true", help="Semak pelan benchmark tanpa memanggil HF Space.")
    parser.add_argument("--ref-image", type=str, default="", help="Laluan imej rujukan VLM (pilihan).")
    parser.add_argument("--skip-heavy", action="store_true", help="Uji LLM & VLM sahaja (langkau FLUX & 3 Upscalers).")
    parser.add_argument("--steps", type=int, default=4, help="Bilangan langkah FLUX.2.")
    parser.add_argument("--no-unload", action="store_true", help="Jangan panggil /unload selepas siap.")
    args = parser.parse_args()

    out = run_exp08(
        ref_image=args.ref_image,
        skip_heavy=args.skip_heavy,
        steps=args.steps,
        no_unload=args.no_unload,
        dry_run=args.dry_run,
    )
    print(json.dumps(out, indent=2, ensure_ascii=False))
