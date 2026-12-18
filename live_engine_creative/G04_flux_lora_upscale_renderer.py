#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE (LIVE_ENGINE_CREATIVE)
# MODUL : G04_flux_lora_upscale_renderer.py
# FUNGSI:
#   1. Menjana imej asas pelbagai nisbah aspek menggunakan `F04`
#      (`MiniFlux2KleinBaseEngine`) melalui `/flux_generate`.
#   2. Menyokong suntikan 0 hingga 2 LoRA terpilih daripada G03:
#      - comic           (weight lalai 0.85)
#      - koni_animestyle (weight lalai 0.85)
#      - scribbly-doodle (weight lalai 0.85)
#      - pixelart        (weight lalai 0.85)
#   3. Membesarkan resolusi 4x ke atas >= 4.0 MP:
#      - photo      -> `F09` (RealESRGAN_x4plus.safetensors)
#      - ultrasharp -> `/upscale_image` (4x-UltraSharp.pth)
#      - anime      -> `/upscale_image` (RealESRGAN_x4plus_anime_6B.pth)
#   4. Menyimpan hasil sementara ke `temp/g04_renders/` & manifest JSON ke
#      `temp/g04_rendered_assets.json` (tanpa menulis ke `.db`).
# ==============================================================================

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image
from rich.console import Console

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENGINE_DIR = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from core_mini_engine.F01_hf_mini_space_guard import get_mini_space_guard
from core_mini_engine.F04_hf_flux2_klein_t2i_engine import (
    ASPECT_RATIO_BASE_DIMS,
    get_mini_flux_base_engine,
)
from G06_creative_db_vector_store import load_creative_policy

TEMP_RENDERS_DIR = PROJECT_ROOT / "temp" / "g04_renders"
DEFAULT_G03_JSON = PROJECT_ROOT / "temp" / "g03_restyled_prompts.json"
DEFAULT_G04_JSON = PROJECT_ROOT / "temp" / "g04_rendered_assets.json"

LORA_REGISTRY: Dict[str, Dict[str, Any]] = {
    "comic": {
        "alias": "comic",
        "filename": "flux2-klein-4b_comic-illustration-lora.safetensors",
        "default_weight": 0.85,
        "recommended_upscaler": "anime",
    },
    "koni_animestyle": {
        "alias": "koni_animestyle",
        "filename": "flux2-klein-4B_koni_animestyle-lora.safetensors",
        "default_weight": 0.85,
        "recommended_upscaler": "anime",
    },
    "scribbly-doodle": {
        "alias": "scribbly-doodle",
        "filename": "flux2-klein-4B_scribbly-doodle-lora.safetensors",
        "default_weight": 0.85,
        "recommended_upscaler": "anime",
    },
    "pixelart": {
        "alias": "pixelart",
        "filename": "flux2-klein-4B_pixelart_lora.safetensors",
        "default_weight": 0.85,
        "recommended_upscaler": "anime",
    },
}

UPSCALER_MODEL_MAP: Dict[str, str] = {
    "ultrasharp": "4x-UltraSharp.pth",
    "anime": "RealESRGAN_x4plus_anime_6B.pth",
}

FLUX_COMPACT_RATIOS: Dict[str, Dict[str, Any]] = {
    "16:9": {"flux_w": 704, "flux_h": 400, "target_w": 3200, "target_h": 1800, "target_mp": 5.76},
    "9:16": {"flux_w": 400, "flux_h": 704, "target_w": 1800, "target_h": 3200, "target_mp": 5.76},
    "3:2":  {"flux_w": 624, "flux_h": 416, "target_w": 3000, "target_h": 2000, "target_mp": 6.00},
    "2:3":  {"flux_w": 416, "flux_h": 624, "target_w": 2000, "target_h": 3000, "target_mp": 6.00},
    "4:3":  {"flux_w": 640, "flux_h": 480, "target_w": 2880, "target_h": 2160, "target_mp": 6.22},
    "3:4":  {"flux_w": 480, "flux_h": 640, "target_w": 2160, "target_h": 2880, "target_mp": 6.22},
    "1:1":  {"flux_w": 512, "flux_h": 512, "target_w": 2560, "target_h": 2560, "target_mp": 6.55},
    "2:1":  {"flux_w": 736, "flux_h": 368, "target_w": 3200, "target_h": 1600, "target_mp": 5.12},
    "21:9": {"flux_w": 768, "flux_h": 336, "target_w": 3360, "target_h": 1440, "target_mp": 4.84},
    "5:4":  {"flux_w": 640, "flux_h": 512, "target_w": 2560, "target_h": 2048, "target_mp": 5.24},
    "4:5":  {"flux_w": 512, "flux_h": 640, "target_w": 2048, "target_h": 2560, "target_mp": 5.24},
}

console = Console()


# [PENANDA FUNGSI: G04_01_UTILITI_LOG_DAN_PEMETAAN_LORA]
def log_g04(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    console.print(f"[dim]{ts}[/dim] [bold blue]G04-FLUX-UPSCALE[/bold blue] {msg}")


def _build_asset_id(source_id: str) -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    digest = hashlib.sha1(f"{source_id}:{time.time_ns()}".encode("utf-8")).hexdigest()[:8]
    return f"gast_{ts}_{digest}"


def _build_lora_payload(lora_names: List[str], max_loras: int = 2) -> List[Dict[str, Any]]:
    selected: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for raw in lora_names:
        key = str(raw or "").strip()
        if not key or key in seen or key not in LORA_REGISTRY:
            continue
        spec = LORA_REGISTRY[key]
        selected.append({
            "name": spec["filename"],
            "alias": spec["alias"],
            "weight": float(spec["default_weight"]),
        })
        seen.add(key)
        if len(selected) >= max(0, min(2, int(max_loras))):
            break
    return selected


def _upscale_via_endpoint(
    *,
    input_path: Path,
    output_path: Path,
    upscaler_alias: str,
    tile_size: int = 512,
) -> Dict[str, Any]:
    """Pembesaran 4x melalui F09 (untuk `photo`) atau `/upscale_image` terus (untuk `ultrasharp`/`anime`)."""
    alias = upscaler_alias if upscaler_alias in UPSCALER_MODEL_MAP else "anime"
    model_file = UPSCALER_MODEL_MAP[alias]

    guard = get_mini_space_guard()
    payload: Dict[str, Any] = {
        "image_b64": guard.encode_image_file_to_b64(input_path),
        "upscaler_model": model_file,
        "tile_size": max(128, min(1024, int(tile_size))),
        "repeats": 1,
        "output_format": "PNG",
    }
    t0 = time.perf_counter()
    raw_res = guard.predict_json_endpoint(
        api_name="/upscale_image",
        payload=payload,
        max_retries=2,
    )
    elapsed = round(time.perf_counter() - t0, 2)
    if not raw_res.get("ok"):
        return {
            "ok": False,
            "upscaler_alias": alias,
            "upscaler_model": model_file,
            "elapsed_sec": elapsed,
            "error": raw_res.get("error") or "Gagal memanggil /upscale_image.",
        }

    b64_img = str(raw_res.get("image_b64") or "").strip()
    if not b64_img:
        return {
            "ok": False,
            "upscaler_alias": alias,
            "upscaler_model": model_file,
            "elapsed_sec": elapsed,
            "error": "Respons /upscale_image tidak mengandungi image_b64.",
        }

    sha256_hex, file_size = guard.save_b64_image_to_file(b64_img, output_path)
    with Image.open(output_path) as im:
        w, h = im.size
    mp = round((w * h) / 1_000_000.0, 2)
    return {
        "ok": True,
        "upscaler_alias": alias,
        "upscaler_model": model_file,
        "output_path": str(output_path),
        "output_width": int(w),
        "output_height": int(h),
        "output_dimensions": f"{w}x{h}",
        "output_megapixels": mp,
        "meets_4mp_stock_standard": mp >= 4.0,
        "file_size_bytes": file_size,
        "sha256_hash": sha256_hex,
        "elapsed_sec": elapsed,
        "error": None,
    }


# [PENANDA FUNGSI: G04_02_PENJANAAN_DAN_UPSCALE_SATU_ASET]
def render_and_upscale_item(
    g03_item: Dict[str, Any],
    *,
    steps: int = 4,
    i2i_steps: int = 6,
    cfg_scale: float = 1.0,
    tile_size: int = 512,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Menjana imej asas FLUX + 0–2 LoRA, kemudian membesarkan 4x ke PNG induk."""
    pol = load_creative_policy()
    max_loras = int(pol.get("MAX_LORAS_PER_IMAGE", "2"))
    TEMP_RENDERS_DIR.mkdir(parents=True, exist_ok=True)

    source_id = str(g03_item.get("source_id") or "gsrc_unknown")
    asset_id = _build_asset_id(source_id)
    ratio = str(g03_item.get("aspect_ratio") or "3:2").strip()
    if ratio not in FLUX_COMPACT_RATIOS:
        ratio = "3:2"

    raw_loras = g03_item.get("recommended_loras") or []
    lora_payload = _build_lora_payload(raw_loras, max_loras=max_loras)
    lora_label = ",".join(x["alias"] for x in lora_payload) if lora_payload else "NONE"

    upscaler_alias = str(g03_item.get("recommended_upscaler") or "").strip().lower()
    if upscaler_alias not in UPSCALER_MODEL_MAP:
        upscaler_alias = "anime"

    base_png = TEMP_RENDERS_DIR / f"{asset_id}_base.png"
    upscaled_png = TEMP_RENDERS_DIR / f"{asset_id}_upscaled.png"

    if dry_run:
        _r = FLUX_COMPACT_RATIOS[ratio]
        bw, bh = int(_r["flux_w"]), int(_r["flux_h"])
        return {
            "ok": True,
            "mode": "DRY_RUN",
            "asset_id": asset_id,
            "source_id": source_id,
            "aspect_ratio": ratio,
            "base_dims": f"{bw}x{bh}",
            "expected_4x_dims": f"{bw * 4}x{bh * 4}",
            "render_mode": str(g03_item.get("render_mode") or "T2I").strip().upper(),
            "render_mode": render_mode,
        "i2i_strength": round(i2i_strength, 2),
        "lora_used": lora_label,
            "upscaler_alias": upscaler_alias,
            "upscaler_model": UPSCALER_MODEL_MAP[upscaler_alias],
            "base_png_path": str(base_png),
            "upscaled_png_path": str(upscaled_png),
        }

    prompt_en = str(g03_item.get("final_prompt_en") or "").strip()
    neg_prompt = str(g03_item.get("negative_prompt_en") or "").strip()
    if not prompt_en:
        return {"ok": False, "asset_id": asset_id, "source_id": source_id, "error": "final_prompt_en kosong."}

    t_all = time.perf_counter()
    log_g04(f"[{asset_id}] Menjana base FLUX ({ratio} | loras={lora_label})...")
    flux = get_mini_flux_base_engine()
    _r_cfg = FLUX_COMPACT_RATIOS[ratio]
    _flux_kwargs: Dict[str, Any] = {
        "prompt": prompt_en,
        "negative_prompt": neg_prompt,
        "output_path": base_png,
        "aspect_ratio": ratio,
        "steps": steps,
        "cfg_scale": cfg_scale,
        "loras": lora_payload if lora_payload else None,
        "output_format": "PNG",
        "task_tag": f"G04_FLUX_{asset_id}",
    }
    _sig_params = inspect.signature(flux.generate_image).parameters
    if "width" in _sig_params and "height" in _sig_params:
        _flux_kwargs["width"] = int(_r_cfg["flux_w"])
        _flux_kwargs["height"] = int(_r_cfg["flux_h"])
        log_g04(f"[{asset_id}] Guna base kompak FLUX: {_r_cfg['flux_w']}x{_r_cfg['flux_h']} ({ratio})")

    render_mode = str(g03_item.get("render_mode") or "T2I").strip().upper()
    init_img_str = str(g03_item.get("init_image_path") or "").strip()
    i2i_strength = 0.0
    if render_mode == "I2I" and init_img_str and Path(init_img_str).exists() and "init_image_path" in _sig_params:
        try:
            i2i_strength = max(0.55, min(0.80, float(g03_item.get("i2i_strength") or 0.68)))
        except Exception:
            i2i_strength = 0.68
        _flux_kwargs["init_image_path"] = init_img_str
        _flux_kwargs["strength"] = i2i_strength
        _flux_kwargs["steps"] = max(1, min(30, int(i2i_steps)))
        log_g04(f"[{asset_id}] Mod I2I aktif (steps={_flux_kwargs['steps']}, strength={i2i_strength:.2f}, ref={Path(init_img_str).name})")
    else:
        render_mode = "T2I"

    gen_res = flux.generate_image(**_flux_kwargs)
    if not gen_res.get("ok"):
        return {
            "ok": False,
            "asset_id": asset_id,
            "source_id": source_id,
            "error": gen_res.get("error") or "Gagal menjana base image FLUX.",
        }

    log_g04(f"[{asset_id}] Membesarkan 4x menggunakan [{upscaler_alias}] ({UPSCALER_MODEL_MAP[upscaler_alias]})...")
    up_res = _upscale_via_endpoint(
        input_path=base_png,
        output_path=upscaled_png,
        upscaler_alias=upscaler_alias,
        tile_size=tile_size,
    )
    if not up_res.get("ok"):
        return {
            "ok": False,
            "asset_id": asset_id,
            "source_id": source_id,
            "base_png_path": str(base_png),
            "error": up_res.get("error") or "Gagal membesarkan imej 4x.",
        }

    total_sec = round(time.perf_counter() - t_all, 2)
    out: Dict[str, Any] = {
        "ok": True,
        "asset_id": asset_id,
        "source_id": source_id,
        "keyword": str(g03_item.get("keyword") or ""),
        "title_en": str(g03_item.get("title_en") or ""),
        "description_en": str(g03_item.get("description_en") or ""),
        "keywords": g03_item.get("keywords") or [],
        "keywords_csv": str(g03_item.get("keywords_csv") or ""),
        "final_prompt_en": prompt_en,
        "kept_greeting_text": str(g03_item.get("kept_greeting_text") or "NONE"),
        "stripped_signmark": str(g03_item.get("stripped_signmark") or "NONE"),
        "style_family": str(g03_item.get("style_family") or ""),
        "lora_used": lora_label,
        "upscaler_used": up_res.get("upscaler_model") or UPSCALER_MODEL_MAP[upscaler_alias],
        "upscaler_alias": upscaler_alias,
        "aspect_ratio": ratio,
        "seed": gen_res.get("seed"),
        "base_png_path": str(base_png),
        "upscaled_png_path": str(upscaled_png),
        "pixel_dimensions": up_res.get("output_dimensions"),
        "megapixels": up_res.get("output_megapixels"),
        "upscaled_size_mb": round(float(up_res.get("file_size_bytes") or 0) / (1024.0 * 1024.0), 3),
        "flux_elapsed_sec": gen_res.get("elapsed_sec"),
        "upscale_elapsed_sec": up_res.get("elapsed_sec"),
        "total_elapsed_sec": total_sec,
        "error": None,
    }
    log_g04(
        f"Selesai [{asset_id}] ({total_sec}s | {out['pixel_dimensions']} | "
        f"{out['megapixels']} MP | LoRA={lora_label} | up={upscaler_alias})"
    )
    return out


# [PENANDA FUNGSI: G04_03_PEMPROSESAN_BATCH_DARI_G03]
def render_batch_from_g03(
    *,
    g03_json_path: Path = DEFAULT_G03_JSON,
    output_json_path: Path = DEFAULT_G04_JSON,
    steps: int = 4,
    i2i_steps: int = 6,
    cfg_scale: float = 1.0,
) -> Dict[str, Any]:
    if not g03_json_path.exists():
        return {"ok": False, "error": f"Fail output G03 tidak ditemui: {g03_json_path}"}

    g03_data = json.loads(g03_json_path.read_text(encoding="utf-8"))
    items = g03_data.get("items") or []
    results: List[Dict[str, Any]] = []
    failed = 0

    for item in items:
        if not item.get("ok"):
            continue
        r = render_and_upscale_item(item, steps=steps, i2i_steps=i2i_steps, cfg_scale=cfg_scale)
        results.append(r)
        if not r.get("ok"):
            failed += 1

    payload = {
        "ok": True,
        "module": "G04_flux_lora_upscale_renderer",
        "total_processed": len(results),
        "rendered_ok": len(results) - failed,
        "failed_count": failed,
        "items": results,
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    output_json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


# [PENANDA FUNGSI: G04_04_CLI_DAN_DRY_RUN]
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="G04: FLUX.2-klein-4B + 0-2 LoRA + 4x Upscale Renderer")
    parser.add_argument("--dry-run", action="store_true", help="Semak konfigurasi LoRA, nisbah aspek & upscaler tanpa memanggil HF Space.")
    parser.add_argument("--input-json", type=str, default=str(DEFAULT_G03_JSON), help="Laluan JSON output G03.")
    parser.add_argument("--output-json", type=str, default=str(DEFAULT_G04_JSON), help="Laluan JSON output G04.")
    parser.add_argument("--steps", type=int, default=4, help="Bilangan langkah difusi FLUX.2 untuk T2I.")
    parser.add_argument("--i2i-steps", type=int, default=6, help="Bilangan langkah difusi FLUX.2 untuk I2I.")
    args = parser.parse_args()

    if args.dry_run:
        summary = {
            "ok": True,
            "module": "G04_flux_lora_upscale_renderer",
            "mode": "DRY_RUN",
            "flux_module": "core_mini_engine.F04_hf_flux2_klein_t2i_engine",
            "supported_loras": list(LORA_REGISTRY.keys()),
            "upscaler_model_map": UPSCALER_MODEL_MAP,
            "aspect_ratio_presets": {k: f"{v['flux_w']}x{v['flux_h']} -> {v['target_w']}x{v['target_h']} ({v['target_mp']} MP)" for k, v in FLUX_COMPACT_RATIOS.items()},
            "temp_renders_dir": str(TEMP_RENDERS_DIR),
            "default_input_json": str(DEFAULT_G03_JSON),
            "default_output_json": str(DEFAULT_G04_JSON),
        }
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    else:
        res = render_batch_from_g03(
            g03_json_path=Path(args.input_json),
            output_json_path=Path(args.output_json),
            steps=args.steps,
            i2i_steps=args.i2i_steps,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
