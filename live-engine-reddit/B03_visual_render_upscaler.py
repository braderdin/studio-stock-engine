#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE (LIVE-ENGINE-REDDIT)
# MODUL : B03_visual_render_upscaler.py (Stateless — Tiada Tulis .db)
# FUNGSI:
#   1. Menjana imej T2I bersih (`core.A07`) atau T2I + Style LoRA (`core.A11`)
#      mengikut profil dalam `prompts/B03_aspect_quality_profiles.txt`.
#   2. Membesarkan imej 4x (`core.A12` / `core.A09`) kepada kelas komersial
#      5.7 MP - 8.3 MP pada 300 DPI merentasi 7 nisbah aspek pilihan.
#   3. Menyokong bendera `--gemini` untuk menjana salinan mampatan ringan di
#      `temp/` bagi rujukan visual tempatan tanpa menghantarnya ke GitHub Actions.
# ==============================================================================

from __future__ import annotations

import argparse
import hashlib
import importlib
import inspect
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from PIL import Image
from rich.console import Console
from rich.table import Table

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

PROFILES_PATH = PROJECT_ROOT / "live-engine-reddit" / "prompts" / "B03_aspect_quality_profiles.txt"
TEMP_DIR = PROJECT_ROOT / "temp"
DEFAULT_B02_JSON = TEMP_DIR / "b02_prompt_candidates.json"
DEFAULT_B03_JSON = TEMP_DIR / "b03_rendered_asset.json"

console = Console()


def now_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def log_b03(msg: str, elapsed: Optional[float] = None) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    dur = f" [bold yellow]({elapsed:.2f}s)[/bold yellow]" if elapsed is not None else ""
    console.print(f"[dim][{ts}][/dim] [bold green][B03-RENDER][/bold green] {msg}{dur}", highlight=False)


def load_b03_profiles(profiles_path: Path = PROFILES_PATH) -> Dict[str, Any]:
    cfg: Dict[str, Any] = {
        "default_backend": "HF_SPACE_API",
        "flux_steps": 4,
        "flux_cfg_scale": 1.0,
        "lora_weight": 0.85,
        "upscale_factor": 4,
        "target_dpi": 300,
        "gemini_preview_max_side": 1280,
        "gemini_preview_quality": 82,
        "ratios": {
            "16:9": {"flux_w": 640, "flux_h": 368, "target_w": 3200, "target_h": 1800, "target_mp": 5.76},
            "9:16": {"flux_w": 368, "flux_h": 640, "target_w": 1800, "target_h": 3200, "target_mp": 5.76},
            "3:2": {"flux_w": 624, "flux_h": 416, "target_w": 3000, "target_h": 2000, "target_mp": 6.00},
            "2:3": {"flux_w": 416, "flux_h": 624, "target_w": 2000, "target_h": 3000, "target_mp": 6.00},
            "4:3": {"flux_w": 576, "flux_h": 432, "target_w": 2880, "target_h": 2160, "target_mp": 6.22},
            "3:4": {"flux_w": 432, "flux_h": 576, "target_w": 2160, "target_h": 2880, "target_mp": 6.22},
            "1:1": {"flux_w": 512, "flux_h": 512, "target_w": 2560, "target_h": 2560, "target_mp": 6.55},
        },
    }
    if not profiles_path.exists():
        return cfg

    for raw_line in profiles_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k_raw, v_raw = line.split("=", 1)
        k = k_raw.strip()
        v = v_raw.strip()
        if k.startswith("RATIO|"):
            ratio_name = k.split("|", 1)[1].strip()
            parts = [p.strip() for p in v.split("|")]
            if len(parts) >= 3 and "x" in parts[0] and "x" in parts[1]:
                fw, fh = [int(x) for x in parts[0].lower().split("x", 1)]
                tw, th = [int(x) for x in parts[1].lower().split("x", 1)]
                cfg["ratios"][ratio_name] = {
                    "flux_w": fw,
                    "flux_h": fh,
                    "target_w": tw,
                    "target_h": th,
                    "target_mp": float(parts[2]),
                }
        elif k == "DEFAULT_BACKEND":
            cfg["default_backend"] = v.upper()
        elif k == "FLUX_STEPS":
            cfg["flux_steps"] = int(v)
        elif k == "FLUX_CFG_SCALE":
            cfg["flux_cfg_scale"] = float(v)
        elif k == "LORA_WEIGHT":
            cfg["lora_weight"] = float(v)
        elif k == "UPSCALE_FACTOR":
            cfg["upscale_factor"] = int(v)
        elif k == "TARGET_DPI":
            cfg["target_dpi"] = int(v)
        elif k == "GEMINI_PREVIEW_MAX_SIDE":
            cfg["gemini_preview_max_side"] = int(v)
        elif k == "GEMINI_PREVIEW_QUALITY":
            cfg["gemini_preview_quality"] = int(v)
    return cfg


def _invoke_flexible_callable(fn: Any, candidate_kwargs: Dict[str, Any]) -> Any:
    """Memanggil fungsi/kaedah teras secara dinamik mengikut tandatangan parameter sebenar."""
    try:
        sig = inspect.signature(fn)
        params = sig.parameters
        accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        if accepts_var_kw:
            return fn(**candidate_kwargs)
        filtered = {k: v for k, v in candidate_kwargs.items() if k in params}
        return fn(**filtered)
    except ValueError:
        return fn(**candidate_kwargs)


def _resolve_engine_callable(module_name: str, method_candidates: Tuple[str, ...]) -> Tuple[Any, Callable[..., Any]]:
    mod: Any = importlib.import_module(module_name)
    targets: List[Any] = [mod]
    for attr in dir(mod):
        val = getattr(mod, attr)
        if attr.startswith("get_") and callable(val):
            try:
                targets.insert(0, val())
            except Exception:
                pass
        elif isinstance(val, type) and getattr(val, "__module__", "") == mod.__name__:
            try:
                targets.append(val())
            except Exception:
                pass

    for tgt in targets:
        for m_name in method_candidates:
            fn = getattr(tgt, m_name, None)
            if callable(fn):
                return tgt, fn

    # Imbasan dinamik mengikut kata kunci fungsi jika nama berbeza
    keywords = ("upscale", "package", "stock", "generate", "render", "run")
    for tgt in targets:
        for attr in dir(tgt):
            if attr.startswith("_") or attr.startswith("get_"):
                continue
            fn = getattr(tgt, attr, None)
            if callable(fn) and any(kw in attr.lower() for kw in keywords):
                return tgt, fn

    raise AttributeError(f"Tiada kaedah serasi {method_candidates} ditemui dalam {module_name}")


def _extract_output_image_path(result: Any, fallback_path: Path) -> Path:
    if isinstance(result, (str, Path)):
        p = Path(result)
        if p.exists():
            return p
    if isinstance(result, dict):
        for k in ("output_path", "image_path", "master_path", "file_path", "path", "saved_path"):
            val = result.get(k)
            if val and Path(str(val)).exists():
                return Path(str(val))
    if fallback_path.exists():
        return fallback_path
    raise FileNotFoundError(f"Fail imej hasil tidak ditemui (respons={result})")


def _compute_image_hashes_and_dims(img_path: Path) -> Dict[str, Any]:
    raw_bytes = img_path.read_bytes()
    sha256_hex = hashlib.sha256(raw_bytes).hexdigest()
    size_mb = round(len(raw_bytes) / (1024 * 1024), 2)

    with Image.open(img_path) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        mp = round((w * h) / 1_000_000.0, 2)
        # Perceptual difference hash (64-bit dHash) ringan & pantas
        small = rgb.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
        pixels = list(small.getdata())
        bits = []
        for row in range(8):
            offset = row * 9
            for col in range(8):
                bits.append("1" if pixels[offset + col] > pixels[offset + col + 1] else "0")
        phash_hex = f"{int(''.join(bits), 2):016x}"

    return {
        "width": w,
        "height": h,
        "pixel_dimensions": f"{w}x{h}",
        "megapixels": mp,
        "file_size_mb": size_mb,
        "sha256_hash": sha256_hex,
        "phash_hex": phash_hex,
    }


def create_gemini_compressed_preview(
    master_img_path: Path,
    asset_id: str,
    max_side: int = 1280,
    jpeg_quality: int = 82,
) -> Path:
    """Menjana salinan mampatan JPEG ringan dalam `temp/` khusus untuk semakan visual Gemini."""
    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    preview_path = TEMP_DIR / f"{asset_id}_gemini_preview.jpg"
    with Image.open(master_img_path) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        scale = min(1.0, float(max_side) / float(max(w, h)))
        if scale < 1.0:
            new_w = max(64, int(round(w * scale)))
            new_h = max(64, int(round(h * scale)))
            rgb = rgb.resize((new_w, new_h), Image.Resampling.LANCZOS)
        rgb.save(preview_path, format="JPEG", quality=jpeg_quality, optimize=True)
    return preview_path


def render_and_upscale_candidate(
    candidate: Dict[str, Any],
    backend: Optional[str] = None,
    gemini_preview: bool = False,
    output_json_path: Optional[Path] = DEFAULT_B03_JSON,
) -> Dict[str, Any]:
    """Menjalankan T2I (+ Style LoRA jika dipilih) -> Upscale 4x (300 DPI, 5.7-8.3 MP)."""
    t0 = time.perf_counter()
    cfg = load_b03_profiles()
    active_backend = (backend or cfg["default_backend"]).upper()

    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    prompt_id = str(candidate.get("prompt_id") or f"prm_{int(time.time())}")
    aspect_ratio = str(candidate.get("aspect_ratio") or "3:2").strip()
    ratio_spec = cfg["ratios"].get(aspect_ratio, cfg["ratios"]["3:2"])

    flux_w = int(candidate.get("flux_width") or ratio_spec["flux_w"])
    flux_h = int(candidate.get("flux_height") or ratio_spec["flux_h"])
    target_w = int(candidate.get("target_width") or ratio_spec["target_w"])
    target_h = int(candidate.get("target_height") or ratio_spec["target_h"])
    dpi_val = int(cfg["target_dpi"])

    prompt_en = str(candidate.get("final_prompt_en") or "").strip()
    if not prompt_en:
        raise ValueError("Calon prompt daripada B02 tidak mempunyai `final_prompt_en`.")
    neg_prompt_en = str(
        candidate.get("negative_prompt_en")
        or "people, human, person, portrait, face, crowd, blurry, watermark, signature, text, low quality"
    ).strip()

    lora_key = str(candidate.get("style_lora_key") or "NONE").strip().upper()
    seed_val = int(candidate.get("seed") or random.randint(100000, 2147483640))
    ts_tag = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    asset_id = f"ast_{ts_tag}_{hashlib.sha1(prompt_id.encode('utf-8')).hexdigest()[:8]}"

    base_png = TEMP_DIR / f"{asset_id}_base.png"
    master_png = TEMP_DIR / f"{asset_id}_master_300dpi.png"

    log_b03(
        f"Menjana imej asas T2I [{asset_id}] | Ratio={aspect_ratio} ({flux_w}x{flux_h}) | "
        f"LoRA={lora_key} | Backend={active_backend}..."
    )

    t_gen = time.perf_counter()
    if lora_key in ("COMIC", "PIXEL_ART"):
        _, gen_fn = _resolve_engine_callable(
            "core.A11_flux_style_lora_studio",
            ("generate_styled_t2i", "generate_style_image", "generate_t2i_with_style", "generate"),
        )
        gen_res = _invoke_flexible_callable(
            gen_fn,
            {
                "prompt": prompt_en,
                "negative_prompt": neg_prompt_en,
                "style_key": lora_key,
                "style_code": lora_key,
                "lora_key": lora_key,
                "lora_weight": float(cfg["lora_weight"]),
                "width": flux_w,
                "height": flux_h,
                "steps": int(cfg["flux_steps"]),
                "cfg_scale": float(cfg["flux_cfg_scale"]),
                "seed": seed_val,
                "backend": active_backend,
                "output_path": base_png,
            },
        )
    else:
        lora_key = "NONE"
        _, gen_fn = _resolve_engine_callable(
            "core.A07_flux_t2i_engine",
            ("generate_t2i", "generate_image", "run_t2i", "generate"),
        )
        gen_res = _invoke_flexible_callable(
            gen_fn,
            {
                "prompt": prompt_en,
                "negative_prompt": neg_prompt_en,
                "width": flux_w,
                "height": flux_h,
                "steps": int(cfg["flux_steps"]),
                "cfg_scale": float(cfg["flux_cfg_scale"]),
                "seed": seed_val,
                "backend": active_backend,
                "output_path": base_png,
            },
        )

    actual_base_path = _extract_output_image_path(gen_res, base_png)
    gen_sec = round(time.perf_counter() - t_gen, 2)
    log_b03(f"Imej asas siap ({actual_base_path.name})", elapsed=gen_sec)

    # Fasa Upscale 4x Komersial (300 DPI, 5.7 - 8.3 MP)
    log_b03(f"Membesarkan 4x ke sasaran {target_w}x{target_h} @ {dpi_val} DPI...")
    t_up = time.perf_counter()
    _, up_fn = _resolve_engine_callable(
        "core.A12_stock_upscale_packager",
        (
            "package_stock_asset",
            "upscale_and_package",
            "process_stock_image",
            "upscale_image",
            "upscale_to_stock",
            "upscale_4x",
            "upscale",
            "package",
        ),
    )
    up_res = _invoke_flexible_callable(
        up_fn,
        {
            "input_path": actual_base_path,
            "src_path": actual_base_path,
            "source_path": actual_base_path,
            "image_path": actual_base_path,
            "input_image_path": actual_base_path,
            "output_path": master_png,
            "target_width": target_w,
            "target_height": target_h,
            "dpi": dpi_val,
            "backend": active_backend,
        },
    )
    upscaled_raw_path = _extract_output_image_path(up_res, master_png)

    # Kekalkan piksel asli 4x RealESRGAN jika sudah >= 4.0 MP; simpan PNG pantas (compress_level=3)
    with Image.open(upscaled_raw_path) as im_up:
        rgb_master = im_up.convert("RGB")
        cur_w, cur_h = rgb_master.size
        if (cur_w * cur_h) < 4_000_000 and (cur_w, cur_h) != (target_w, target_h):
            rgb_master = rgb_master.resize((target_w, target_h), Image.Resampling.LANCZOS)
        rgb_master.save(master_png, format="PNG", dpi=(dpi_val, dpi_val), compress_level=3)

    # Padam imej asas sementara supaya cakera kekal bersih
    if actual_base_path.exists() and actual_base_path != master_png:
        actual_base_path.unlink(missing_ok=True)
    if upscaled_raw_path.exists() and upscaled_raw_path != master_png:
        upscaled_raw_path.unlink(missing_ok=True)

    up_sec = round(time.perf_counter() - t_up, 2)
    metrics = _compute_image_hashes_and_dims(master_png)

    gemini_preview_path: Optional[Path] = None
    if gemini_preview:
        gemini_preview_path = create_gemini_compressed_preview(
            master_img_path=master_png,
            asset_id=asset_id,
            max_side=int(cfg["gemini_preview_max_side"]),
            jpeg_quality=int(cfg["gemini_preview_quality"]),
        )
        prev_kb = round(gemini_preview_path.stat().st_size / 1024.0, 1)
        log_b03(f"Pratonton --gemini disimpan: {gemini_preview_path.name} ({prev_kb} KB)")

    total_sec = round(time.perf_counter() - t0, 2)
    bundle: Dict[str, Any] = {
        "ok": True,
        "module": "B03_visual_render_upscaler",
        "asset_id": asset_id,
        "prompt_id": prompt_id,
        "source_id": str(candidate.get("source_id") or ""),
        "concept_title_en": str(candidate.get("concept_title_en") or "Scenic Masterpiece"),
        "art_medium_style": str(candidate.get("art_medium_style") or "Impasto Oil Painting"),
        "lora_used": lora_key,
        "seed": seed_val,
        "backend_used": active_backend,
        "aspect_ratio": aspect_ratio,
        "dpi": dpi_val,
        "master_image_path": str(master_png),
        "gemini_preview_path": str(gemini_preview_path) if gemini_preview_path else "",
        **metrics,
        "final_prompt_en": prompt_en,
        "timings": {
            "gen_sec": gen_sec,
            "upscale_sec": up_sec,
            "total_sec": total_sec,
        },
        "rendered_at_utc": now_utc_iso(),
    }

    if output_json_path is not None:
        output_json_path.parent.mkdir(parents=True, exist_ok=True)
        output_json_path.write_text(json.dumps(bundle, indent=2, ensure_ascii=False), encoding="utf-8")

    log_b03(
        f"Selesai render & upscale [{asset_id}]: {metrics['pixel_dimensions']} "
        f"({metrics['megapixels']} MP | {metrics['file_size_mb']} MB | {dpi_val} DPI)",
        elapsed=total_sec,
    )
    return bundle


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="B03: Visual Render T2I + Style LoRA + 4x Commercial Upscaler")
    parser.add_argument("--candidate-index", type=int, default=0, help="Indeks calon dalam temp/b02_prompt_candidates.json")
    parser.add_argument("--backend", type=str, default="HF_SPACE_API", help="HF_SPACE_API atau LOCAL_CPU")
    parser.add_argument("--gemini", action="store_true", help="Jana salinan mampatan ringan di temp/ untuk rujukan Gemini.")
    args = parser.parse_args()

    if not DEFAULT_B02_JSON.exists():
        raise FileNotFoundError(f"Fail calon B02 tidak ditemui: {DEFAULT_B02_JSON}")
    b02_data: Dict[str, Any] = json.loads(DEFAULT_B02_JSON.read_text(encoding="utf-8"))
    cands = b02_data.get("candidates", [])
    if not cands:
        raise ValueError("Tiada calon prompt dalam temp/b02_prompt_candidates.json")
    idx = max(0, min(args.candidate_index, len(cands) - 1))

    res = render_and_upscale_candidate(
        candidate=cands[idx],
        backend=args.backend,
        gemini_preview=args.gemini,
    )
    tbl = Table(title="Ringkasan Aset Visual Dijana (B03)", border_style="green")
    tbl.add_column("Asset ID", style="bold cyan")
    tbl.add_column("Dimensi / MP", style="yellow")
    tbl.add_column("Saiz / DPI", style="green")
    tbl.add_column("SHA256 / pHash", style="magenta")
    tbl.add_column("Fail Master & Gemini", style="white")
    tbl.add_row(
        res["asset_id"],
        f"{res['aspect_ratio']} | {res['pixel_dimensions']} ({res['megapixels']} MP)",
        f"{res['file_size_mb']} MB | {res['dpi']} DPI",
        f"{res['sha256_hash'][:12]}... | {res['phash_hex']}",
        f"{Path(res['master_image_path']).name}\n{Path(res['gemini_preview_path']).name if res['gemini_preview_path'] else '-'}",
    )
    console.print(tbl)
