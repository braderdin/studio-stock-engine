#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE (LIVE-ENGINE-PIXEL)
# MODUL : E03_pixel_qwen_photo_renderer.py (Stateless — Tiada Tulis .db)
# FUNGSI:
#   1. Menjana imej asas realistik Google Pixel 9 Pro XL melalui `core_qwen_turbo`:
#      - `T2I_SINGLE` & `I2I_BURST_ANCHOR` -> `D04_qwen_realism_photo_engine`
#      - `I2I_BURST_FOLLOWUP` -> `D03_qwen_i2i_vision_editor` / `D08_qwen_relight_studio_engine`
#        berpandukan imej induk kumpulan (`burst_group_id`) di lokasi yang sama.
#   2. Menjalankan audit visual VLM (`core.A05`) ke atas imej asas; jika dikesan
#      tulisan, tanda bawah gambar, atau wajah manusia, LLM (`core.A04`) akan
#      membaiki prom dalam Bahasa Inggeris dan menjana semula imej secara automatik.
#   3. Membesarkan imej 4x (`D09` RealESRGAN / `D10` UltraSharp) & menyelaraskan
#      resolusi kepada kelas asli Pixel 9 Pro XL (~12.53 MP), serta menjana
#      salinan mampat ringan `--gemini` jika diaktifkan.
# ==============================================================================

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import random
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image
from rich.console import Console
from rich.table import Table

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core_qwen_turbo.D03_qwen_i2i_vision_editor import get_qwen_i2i_editor
from core_qwen_turbo.D04_qwen_realism_photo_engine import get_qwen_realism_engine
from core_qwen_turbo.D08_qwen_relight_studio_engine import get_qwen_relight_engine
from core_qwen_turbo.D09_realesrgan_photo_upscaler import get_realesrgan_photo_upscaler
from core_qwen_turbo.D10_ultrasharp_detail_upscaler import get_ultrasharp_upscaler

OPTICS_CONFIG_PATH = PROJECT_ROOT / "live-engine-pixel" / "prompts" / "E03_pixel_camera_optics.txt"
TEMP_DIR = PROJECT_ROOT / "temp"
DEFAULT_E02_JSON = TEMP_DIR / "e02_shot_plan.json"
DEFAULT_E03_JSON = TEMP_DIR / "e03_rendered_shot.json"

FORBIDDEN_VLM_AUDIT_WORDS: Tuple[str, ...] = (
    "man", "men", "woman", "women", "person", "people", "human", "face",
    "portrait", "crowd", "pedestrian", "selfie", "hand", "fingers",
    "watermark", "signature", "logo", "text", "caption", "subtitle",
    "signboard", "license plate", "number plate", "stamp", "border", "frame",
)

console = Console()


# [PENANDA FUNGSI: E03_01_UTILITI_LOG_DAN_KONFIGURASI_OPTIK]
def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def log_e03(msg: str, elapsed: Optional[float] = None) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    dur = f" [bold yellow]({elapsed:.2f}s)[/bold yellow]" if elapsed is not None else ""
    console.print(f"[dim][{ts}][/dim] [bold green][E03-PIXEL-RENDER][/bold green] {msg}{dur}", highlight=False)


def load_e03_optics_settings(cfg_path: Path = OPTICS_CONFIG_PATH) -> Dict[str, Any]:
    cfg: Dict[str, Any] = {
        "default_backend": "HF_SPACE_API",
        "qwen_steps": 8,
        "qwen_cfg_scale": 1.0,
        "realism_lora_weight": 0.85,
        "i2i_strength": 0.58,
        "relight_lora_weight": 0.82,
        "gemini_preview_max_side": 960,
        "gemini_preview_quality": 82,
        "target_dpi": 300,
    }
    if not cfg_path.exists():
        return cfg

    for raw_line in cfg_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k_raw, v_raw = line.split("=", 1)
        k = k_raw.strip().upper()
        v = v_raw.strip()
        if k == "DEFAULT_BACKEND":
            cfg["default_backend"] = v.upper()
        elif k == "QWEN_STEPS":
            cfg["qwen_steps"] = int(v)
        elif k == "QWEN_CFG_SCALE":
            cfg["qwen_cfg_scale"] = float(v)
        elif k == "REALISM_LORA_WEIGHT":
            cfg["realism_lora_weight"] = float(v)
        elif k == "I2I_STRENGTH":
            cfg["i2i_strength"] = float(v)
        elif k == "RELIGHT_LORA_WEIGHT":
            cfg["relight_lora_weight"] = float(v)
        elif k == "GEMINI_PREVIEW_MAX_SIDE":
            cfg["gemini_preview_max_side"] = int(v)
        elif k == "GEMINI_PREVIEW_QUALITY":
            cfg["gemini_preview_quality"] = int(v)
        elif k == "TARGET_DPI":
            cfg["target_dpi"] = int(v)
    return cfg


def _compute_sha256_and_dhash(img_path: Path) -> Tuple[str, str]:
    raw_bytes = img_path.read_bytes()
    sha256_hex = hashlib.sha256(raw_bytes).hexdigest()
    with Image.open(img_path) as im:
        small = im.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
        pixels = list(small.getdata())
        bits: List[str] = []
        for row in range(8):
            offset = row * 9
            for col in range(8):
                bits.append("1" if pixels[offset + col] > pixels[offset + col + 1] else "0")
        dhash_hex = f"{int(''.join(bits), 2):016x}"
    return sha256_hex, dhash_hex


def create_gemini_compressed_preview(
    src_img_path: Path,
    asset_tag: str,
    max_side: int = 960,
    jpeg_quality: int = 82,
) -> Path:
    """Menjana salinan JPEG mampat ringan (< 300 KB) di temp/ untuk rujukan visual Gemini."""
    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    preview_path = TEMP_DIR / f"{asset_tag}_gemini_ref.jpg"
    with Image.open(src_img_path) as im:
        rgb = im.convert("RGB")
        rgb.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        rgb.save(preview_path, format="JPEG", quality=jpeg_quality, optimize=True)
    return preview_path


# [PENANDA FUNGSI: E03_02_GELUNG_AUDIT_VLM_DAN_PEMBAIKAN_PROM_LLM]
def audit_base_image_with_vlm(base_img_path: Path, title_en: str) -> Dict[str, Any]:
    """Mengaudit imej asas menggunakan VLM (`core.A05`) untuk tulisan, tanda sudut, atau wajah manusia."""
    try:
        a05_mod: Any = importlib.import_module("core.A05_vlm_ocr_engine")
        vlm_res = a05_mod.vlm_ocr_single_image(
            image_source=str(base_img_path),
            image_index=1,
            lang="EN",
            topic_hint=(
                f"Audit this field photograph ({title_en}). List any visible text, signs, numbers, "
                f"bottom watermarks/signatures, or human faces/people."
            ),
            auto_unload=True,
        )
        if not isinstance(vlm_res, dict) or not vlm_res.get("ok"):
            return {"ok": True, "passed": True, "issues": [], "vlm_notes": ""}

        vis_text = str(vlm_res.get("visible_text") or "").strip()
        objs_list = [str(x).lower().strip() for x in (vlm_res.get("objects_list") or [])]
        commentary = str(vlm_res.get("detailed_commentary") or vlm_res.get("ocr_report") or "").strip()

        issues: List[str] = []
        if vis_text and vis_text.lower() not in ("none", "no visible text", "n/a", "tiada", ""):
            issues.append(f"Detected visible text/mark: '{vis_text}'")

        joined_check = f"{' '.join(objs_list)} {commentary.lower()}"
        for bad_w in FORBIDDEN_VLM_AUDIT_WORDS:
            if re.search(rf"\b{re.escape(bad_w)}\b", joined_check):
                if bad_w in ("man", "men", "woman", "women", "person", "people", "human", "face", "portrait", "crowd", "pedestrian"):
                    issues.append(f"Detected human presence keyword: '{bad_w}'")
                elif bad_w in ("watermark", "signature", "logo", "signboard", "license plate", "number plate", "stamp"):
                    issues.append(f"Detected unwanted text/watermark artifact: '{bad_w}'")

        return {
            "ok": True,
            "passed": len(issues) == 0,
            "issues": issues,
            "vlm_notes": commentary,
            "visible_text": vis_text,
            "objects_list": objs_list,
        }
    except Exception as exc:
        return {"ok": False, "passed": True, "issues": [], "vlm_notes": "", "error": str(exc)}


def repair_prompt_with_llm(original_prompt: str, audit_issues: List[str], lens_model: str) -> str:
    """Memanggil LLM (`core.A04`) untuk membaiki prom Bahasa Inggeris apabila VLM mengesan isu."""
    try:
        a04_mod: Any = importlib.import_module("core.A04_llm_stateless_engine")
        sys_p = (
            "You are a senior photography prompt editor. Rewrite the given camera prompt in clean, natural English "
            "(65-90 words) to completely eliminate any text, signs, watermarks, bottom corner marks, human figures, "
            "or painterly/brushstroke/grid artifacts detected in the previous render. Emphasize genuine unedited "
            "smartphone sensor photograph texture. NEVER use AI buzzwords like '8k', 'photorealistic', "
            "'hyperrealistic', or 'AI'. Output ONLY the revised prompt paragraph."
        )
        usr_p = (
            f"Camera Lens: {lens_model}\n"
            f"Issues detected in previous image: {'; '.join(audit_issues)}\n"
            f"Original Prompt: {original_prompt}\n\n"
            f"Write the improved clean prompt paragraph now:"
        )
        res = a04_mod.llm_generate_stateless(
            system_prompt=sys_p,
            user_prompt=usr_p,
            mood_code="M2_ANALISIS_TEPAT",
            max_tokens=1600,
            parse_json=False,
            auto_unload=True,
        )
        repaired = str(res.get("text") or "").strip()
        repaired = re.sub(r"<think>.*?</think>", "", repaired, flags=re.DOTALL | re.IGNORECASE).strip()
        if len(repaired) >= 50:
            return repaired
    except Exception:
        pass

    return (
        f"{original_prompt}, pure untouched nature scenery, completely empty of people or human figures, "
        f"zero text, zero signs, clean borderless full-bleed photographic frame with unmarked edges"
    )


# [PENANDA FUNGSI: E03_03_PENJANAAN_ASAS_T2I_DAN_I2I_BURST]
def _generate_base_frame(
    *,
    shot: Dict[str, Any],
    prompt_en: str,
    neg_prompt_en: str,
    out_base_png: Path,
    seed_val: int,
    backend: str,
    cfg: Dict[str, Any],
    anchor_image_path: Optional[Path] = None,
    anchor_lighting: Optional[str] = None,
) -> Dict[str, Any]:
    shot_mode = str(shot.get("shot_mode") or "T2I_SINGLE").strip().upper()
    qwen_w = int(shot.get("qwen_width") or 768)
    qwen_h = int(shot.get("qwen_height") or 576)
    steps = int(cfg["qwen_steps"])
    cfg_scale = float(cfg["qwen_cfg_scale"])

    if shot_mode == "I2I_BURST_FOLLOWUP" and anchor_image_path is not None and anchor_image_path.exists():
        cur_light = str(shot.get("lighting_period") or "").strip().upper()
        if anchor_lighting and cur_light != anchor_lighting and cur_light in ("GOLDEN_HOUR", "BLUE_HOUR", "MORNING"):
            preset_map = {
                "GOLDEN_HOUR": "GOLDEN_HOUR",
                "BLUE_HOUR": "NEON_NIGHT",
                "MORNING": "MORNING_SUNLIGHT",
            }
            return get_qwen_relight_engine().relight_image(
                reference_image_path=anchor_image_path,
                output_path=out_base_png,
                lighting_prompt=prompt_en,
                lighting_preset=preset_map.get(cur_light, "GOLDEN_HOUR"),
                relight_variant="RELIGHT_2511",
                negative_prompt=neg_prompt_en,
                width=qwen_w,
                height=qwen_h,
                steps=steps,
                cfg_scale=cfg_scale,
                lora_weight=float(cfg["relight_lora_weight"]),
                strength=float(cfg["i2i_strength"]),
                seed=seed_val,
                backend=backend,
            )

        return get_qwen_i2i_editor().edit_image_vision(
            reference_image_path=anchor_image_path,
            edit_prompt=prompt_en,
            output_path=out_base_png,
            negative_prompt=neg_prompt_en,
            width=qwen_w,
            height=qwen_h,
            steps=steps,
            cfg_scale=cfg_scale,
            strength=float(cfg["i2i_strength"]),
            seed=seed_val,
            backend=backend,
        )

    return get_qwen_realism_engine().generate_realism_photo(
        prompt=prompt_en,
        output_path=out_base_png,
        negative_prompt=neg_prompt_en,
        width=qwen_w,
        height=qwen_h,
        steps=steps,
        cfg_scale=cfg_scale,
        lora_weight=float(cfg["realism_lora_weight"]),
        apply_photo_enhancers=True,
        seed=seed_val,
        backend=backend,
    )


# [PENANDA FUNGSI: E03_04_ORKESTRASI_RENDER_AUDIT_DAN_UPSCALE_12MP]
def render_and_upscale_pixel_shot(
    shot: Dict[str, Any],
    *,
    anchor_registry: Optional[Dict[str, Dict[str, Any]]] = None,
    backend: Optional[str] = None,
    enable_vlm_audit: bool = True,
    gemini_preview: bool = False,
    output_json_path: Optional[Path] = DEFAULT_E03_JSON,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Menjalankan penjanaan Pixel -> Audit VLM/Pembaikan LLM -> Upscale 4x (~12.53 MP)."""
    t0 = time.perf_counter()
    cfg = load_e03_optics_settings()
    active_backend = (backend or str(cfg["default_backend"])).strip().upper()
    TEMP_DIR.mkdir(parents=True, exist_ok=True)

    shot_id = str(shot.get("shot_id") or f"pshot_{int(time.time())}")
    shot_mode = str(shot.get("shot_mode") or "T2I_SINGLE").strip().upper()
    burst_grp = str(shot.get("burst_group_id") or "single_01")
    title_en = str(shot.get("title_en") or "Field Nature Photograph").strip()
    lens_profile = str(shot.get("lens_profile") or "MAIN_WIDE_24MM").strip().upper()
    lighting_period = str(shot.get("lighting_period") or "MORNING").strip().upper()
    aspect_ratio = str(shot.get("aspect_ratio") or "4:3").strip()

    qwen_w = int(shot.get("qwen_width") or 768)
    qwen_h = int(shot.get("qwen_height") or 576)
    target_w = int(shot.get("target_width") or 4080)
    target_h = int(shot.get("target_height") or 3072)
    upscaler_choice = str(shot.get("recommended_upscaler") or "REALESRGAN_PHOTO").strip().upper()
    prompt_en = str(shot.get("final_prompt_en") or "").strip()
    neg_prompt_en = str(shot.get("negative_prompt_en") or "").strip()
    seed_val = int(shot.get("seed") or random.randint(100000, 2_147_483_640))

    anchor_entry = (anchor_registry or {}).get(burst_grp)
    anchor_img_path = Path(str(anchor_entry["base_png_path"])) if (anchor_entry and anchor_entry.get("base_png_path")) else None
    anchor_light = str(anchor_entry.get("lighting_period") or "") if anchor_entry else None

    if dry_run:
        return {
            "ok": True,
            "mode": "DRY_RUN",
            "shot_id": shot_id,
            "shot_mode": shot_mode,
            "burst_group_id": burst_grp,
            "title_en": title_en,
            "lens_profile": lens_profile,
            "lighting_period": lighting_period,
            "aspect_ratio": aspect_ratio,
            "base_dimensions": f"{qwen_w}x{qwen_h}",
            "target_dimensions": f"{target_w}x{target_h}",
            "target_megapixels": round((target_w * target_h) / 1_000_000.0, 2),
            "upscaler_selected": upscaler_choice,
            "uses_anchor_i2i": bool(shot_mode == "I2I_BURST_FOLLOWUP"),
            "backend": active_backend,
        }

    base_png = TEMP_DIR / f"{shot_id}_base.png"
    upscaled_raw_png = TEMP_DIR / f"{shot_id}_up4x_raw.png"
    master_12mp_png = TEMP_DIR / f"{shot_id}_master_12mp.png"

    log_e03(
        f"Menjana syot [{shot_id}] | Mod={shot_mode} | Lensa={lens_profile} | "
        f"Ratio={aspect_ratio} ({qwen_w}x{qwen_h} -> {target_w}x{target_h})..."
    )

    t_gen = time.perf_counter()
    gen_res = _generate_base_frame(
        shot=shot,
        prompt_en=prompt_en,
        neg_prompt_en=neg_prompt_en,
        out_base_png=base_png,
        seed_val=seed_val,
        backend=active_backend,
        cfg=cfg,
        anchor_image_path=anchor_img_path,
        anchor_lighting=anchor_light,
    )
    if not gen_res.get("ok") or not base_png.exists():
        raise RuntimeError(f"Penjanaan asas gagal untuk {shot_id}: {gen_res.get('error')}")

    audit_info: Dict[str, Any] = {"skipped": not enable_vlm_audit, "repaired": False}
    active_prompt = prompt_en

    if enable_vlm_audit:
        audit_res = audit_base_image_with_vlm(base_png, title_en=title_en)
        audit_info = {**audit_res, "repaired": False}
        if not audit_res.get("passed", True):
            issues_found = audit_res.get("issues") or ["Unwanted artifact detected"]
            log_e03(f"Audit VLM mengesan isu ({issues_found}); meminta LLM membaiki prom & jana semula...")
            repaired_prompt = repair_prompt_with_llm(
                original_prompt=prompt_en,
                audit_issues=issues_found,
                lens_model=str(shot.get("lens_model") or "Pixel 9 Pro XL"),
            )
            active_prompt = repaired_prompt
            new_seed = random.randint(100000, 2_147_483_640)
            regen_res = _generate_base_frame(
                shot=shot,
                prompt_en=repaired_prompt,
                neg_prompt_en=neg_prompt_en,
                out_base_png=base_png,
                seed_val=new_seed,
                backend=active_backend,
                cfg=cfg,
                anchor_image_path=anchor_img_path,
                anchor_lighting=anchor_light,
            )
            if regen_res.get("ok") and base_png.exists():
                seed_val = new_seed
                audit_info["repaired"] = True
                audit_info["repaired_prompt_en"] = repaired_prompt

    gen_sec = round(time.perf_counter() - t_gen, 2)
    log_e03(f"Imej asas siap ({base_png.name})", elapsed=gen_sec)

    # Langkah 2: Pembesaran 4x menggunakan D10 (UltraSharp) atau D09 (RealESRGAN Photo)
    log_e03(f"Membesarkan 4x menggunakan {upscaler_choice} ke sasaran {target_w}x{target_h}...")
    t_up = time.perf_counter()
    if upscaler_choice == "ULTRASHARP":
        up_res = get_ultrasharp_upscaler().upscale_ultrasharp_4x(
            input_image_path=base_png,
            output_path=upscaled_raw_png,
            tile_size=512,
            backend=active_backend,
        )
    else:
        up_res = get_realesrgan_photo_upscaler().upscale_photo_4x(
            input_image_path=base_png,
            output_path=upscaled_raw_png,
            tile_size=512,
            backend=active_backend,
        )

    if not up_res.get("ok") or not upscaled_raw_png.exists():
        upscaled_raw_png.unlink(missing_ok=True)
        raise RuntimeError(f"Upscale 4x gagal untuk {shot_id}: {up_res.get('error')}")

    # Selaraskan kepada dimensi sasaran Pixel 9 Pro XL (~12.53 MP)
    with Image.open(upscaled_raw_png) as im_up:
        rgb_final = im_up.convert("RGB")
        if rgb_final.size != (target_w, target_h):
            rgb_final = rgb_final.resize((target_w, target_h), Image.Resampling.LANCZOS)
        rgb_final.save(master_12mp_png, format="PNG", compress_level=2)

    upscaled_raw_png.unlink(missing_ok=True)
    up_sec = round(time.perf_counter() - t_up, 2)

    sha256_hex, dhash_hex = _compute_sha256_and_dhash(master_12mp_png)
    final_mp = round((target_w * target_h) / 1_000_000.0, 2)
    size_mb = round(master_12mp_png.stat().st_size / (1024.0 * 1024.0), 2)

    gemini_prev_path: Optional[Path] = None
    if gemini_preview:
        gemini_prev_path = create_gemini_compressed_preview(
            src_img_path=master_12mp_png,
            asset_tag=shot_id,
            max_side=int(cfg["gemini_preview_max_side"]),
            jpeg_quality=int(cfg["gemini_preview_quality"]),
        )
        prev_kb = round(gemini_prev_path.stat().st_size / 1024.0, 1)
        log_e03(f"Salinan rujukan --gemini disimpan: {gemini_prev_path.name} ({prev_kb} KB)")

    # Kekalkan base_png hanya jika syot ini ialah I2I_BURST_ANCHOR supaya syot berikutnya dapat merujuknya
    keep_base_for_burst = bool(shot_mode == "I2I_BURST_ANCHOR")
    if not keep_base_for_burst:
        base_png.unlink(missing_ok=True)

    total_sec = round(time.perf_counter() - t0, 2)
    bundle: Dict[str, Any] = {
        "ok": True,
        "module": "E03_pixel_qwen_photo_renderer",
        "shot_id": shot_id,
        "slot_index": int(shot.get("slot_index") or 1),
        "source_id": str(shot.get("source_id") or ""),
        "shot_mode": shot_mode,
        "burst_group_id": burst_grp,
        "title_en": title_en,
        "theme_category": str(shot.get("theme_category") or ""),
        "lens_profile": lens_profile,
        "lens_model": str(shot.get("lens_model") or "Pixel 9 Pro XL back camera 6.9mm f/1.68"),
        "focal_35mm": int(shot.get("focal_35mm") or 24),
        "lighting_period": lighting_period,
        "aspect_ratio": aspect_ratio,
        "width": target_w,
        "height": target_h,
        "pixel_dimensions": f"{target_w}x{target_h}",
        "megapixels": final_mp,
        "upscaler_used": upscaler_choice,
        "seed": seed_val,
        "backend_used": active_backend,
        "master_png_path": str(master_12mp_png),
        "base_png_path": str(base_png) if keep_base_for_burst else "",
        "gemini_preview_path": str(gemini_prev_path) if gemini_prev_path else "",
        "sha256_hash": sha256_hex,
        "phash_hex": dhash_hex,
        "file_size_mb": size_mb,
        "final_prompt_en": active_prompt,
        "vlm_audit": audit_info,
        "timings": {
            "gen_and_audit_sec": gen_sec,
            "upscale_12mp_sec": up_sec,
            "total_sec": total_sec,
        },
        "rendered_at_utc": now_utc().isoformat(),
    }

    if output_json_path is not None:
        output_json_path.parent.mkdir(parents=True, exist_ok=True)
        output_json_path.write_text(json.dumps(bundle, indent=2, ensure_ascii=False), encoding="utf-8")

    log_e03(
        f"Selesai render 12MP [{shot_id}]: {target_w}x{target_h} ({final_mp} MP | {upscaler_choice})",
        elapsed=total_sec,
    )
    return bundle


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="E03: Pixel 9 Pro XL Qwen-Turbo Photo Renderer & 12MP Upscaler")
    parser.add_argument("--shot-index", type=int, default=0, help="Indeks syot dalam temp/e02_shot_plan.json")
    parser.add_argument("--backend", type=str, default="HF_SPACE_API", help="HF_SPACE_API atau LOCAL_SD_CLI")
    parser.add_argument("--dry-run", action="store_true", help="Uji konfigurasi syot tanpa memanggil API.")
    parser.add_argument("--gemini", action="store_true", help="Jana salinan mampatan ringan untuk rujukan Gemini.")
    args = parser.parse_args()

    if not DEFAULT_E02_JSON.exists():
        raise FileNotFoundError(f"Fail pelan E02 tidak ditemui: {DEFAULT_E02_JSON}")
    e02_data = json.loads(DEFAULT_E02_JSON.read_text(encoding="utf-8"))
    shots_list = e02_data.get("shots", [])
    if not shots_list:
        raise ValueError("Tiada syot dalam temp/e02_shot_plan.json")
    idx = max(0, min(args.shot_index, len(shots_list) - 1))

    res = render_and_upscale_pixel_shot(
        shot=shots_list[idx],
        backend=args.backend,
        gemini_preview=args.gemini,
        dry_run=args.dry_run,
    )
    tbl = Table(title="Semakan Konfigurasi Render Pixel (E03)", border_style="green")
    tbl.add_column("Shot ID", style="bold cyan")
    tbl.add_column("Mod / Kumpulan", style="yellow")
    tbl.add_column("Resolusi Asas -> Sasaran", style="green")
    tbl.add_column("Upscaler", style="magenta")
    tbl.add_row(
        res["shot_id"],
        f"{res['shot_mode']} ({res['burst_group_id']})",
        f"{res.get('base_dimensions', '-')} -> {res.get('target_dimensions', res.get('pixel_dimensions', '-'))}",
        res.get("upscaler_selected", res.get("upscaler_used", "-")),
    )
    console.print(tbl)
