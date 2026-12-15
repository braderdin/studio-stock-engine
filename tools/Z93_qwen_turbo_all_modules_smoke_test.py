#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE - UJIAN BERSEPADU 14 MODUL QWEN-TURBO (Z93)
# LOKASI: /home/braderdin/studio-stock-engine/tools/Z93_qwen_turbo_all_modules_smoke_test.py
#
# FUNGSI MODUL:
# 1. Mengimport dan menguji kesemua 14 modul baharu (`D01` - `D14`) dalam
#    `core_qwen_turbo/` bersama `A04_llm_stateless_engine` & `A05_vlm_ocr_engine`.
# 2. Menggunakan dimensi asas kecil (`512x512`) untuk ujian pantas di HF Space.
# 3. Menjana salinan JPEG mampat ringan (`*_gemini_ref.jpg`, <= 960px, < 300 KB)
#    bagi setiap imej besar selepas upscale 4x sebagai rujukan visual Gemini.
# 4. Menyimpan semua hasil imej dan laporan `.json` di `/home/braderdin/studio-stock-engine/temp/z93_qwen_smoke/`.
# ==============================================================================

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# [PENANDA FUNGSI: Z93_01_IMPORT_A04_A05_DAN_14_MODUL_D01_D14]
from core.A04_llm_stateless_engine import get_llm_engine, llm_generate_stateless
from core.A05_vlm_ocr_engine import get_vlm_ocr_engine, vlm_ocr_single_image

from core_qwen_turbo.D01_qwen_vault_cache_manager import (
    check_qwen_space_health,
    get_qwen_vault_manager,
)
from core_qwen_turbo.D02_qwen_t2i_engine import get_qwen_t2i_engine, qwen_generate_t2i
from core_qwen_turbo.D03_qwen_i2i_vision_editor import get_qwen_i2i_editor, qwen_edit_image_vision
from core_qwen_turbo.D04_qwen_realism_photo_engine import get_qwen_realism_engine, qwen_generate_realism_photo
from core_qwen_turbo.D05_qwen_hyper_portrait_engine import get_qwen_portrait_engine, qwen_generate_hyper_portrait
from core_qwen_turbo.D06_qwen_isometric_3d_engine import get_qwen_isometric_engine, qwen_generate_isometric_3d
from core_qwen_turbo.D07_qwen_flat_illustration_engine import get_qwen_illustration_engine, qwen_generate_flat_illustration
from core_qwen_turbo.D08_qwen_relight_studio_engine import get_qwen_relight_engine, qwen_relight_image
from core_qwen_turbo.D09_realesrgan_photo_upscaler import get_realesrgan_photo_upscaler, qwen_upscale_photo_4x
from core_qwen_turbo.D10_ultrasharp_detail_upscaler import get_ultrasharp_upscaler, qwen_upscale_ultrasharp_4x
from core_qwen_turbo.D11_rmbg2_background_remover import get_rmbg2_remover, qwen_remove_bg_rmbg2
from core_qwen_turbo.D12_birefnet_precision_cutout import get_birefnet_cutout, qwen_cutout_birefnet
from core_qwen_turbo.D13_qwen_stock_commercial_packager import (
    get_qwen_stock_packager,
    qwen_package_commercial_stock,
)
from core_qwen_turbo.D14_qwen_pipeline_router import get_qwen_pipeline_router, run_qwen_stock_pipeline

PROMPTS_DIR = PROJECT_ROOT / "tools" / "prompts"
SYSTEM_PROMPT_FILE = PROMPTS_DIR / "z93_qwen_system_prompt.txt"
USER_PROMPT_FILE = PROMPTS_DIR / "z93_qwen_user_prompts.txt"
TEMP_OUT_DIR = PROJECT_ROOT / "temp" / "z93_qwen_smoke"


# [PENANDA FUNGSI: Z93_02_HELPER_MAMPATAN_RUJUKAN_GEMINI]
def make_gemini_compressed_ref(src_image: Path, ref_out_path: Path, max_dim: int = 960, quality: int = 80) -> Dict[str, Any]:
    """Menjana salinan JPEG mampat ringan (< 300 KB) selepas upscale untuk rujukan Gemini."""
    if not src_image.exists():
        return {"ok": False, "error": f"Sumber tiada: {src_image}"}

    ref_out_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src_image) as im:
        if im.mode == "RGBA":
            white_bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
            rgb = Image.alpha_composite(white_bg, im).convert("RGB")
        else:
            rgb = im.convert("RGB")
        rgb.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
        rgb.save(ref_out_path, format="JPEG", quality=quality, optimize=True)

    return {
        "ok": True,
        "gemini_ref_path": str(ref_out_path),
        "gemini_ref_kb": round(ref_out_path.stat().st_size / 1024.0, 2),
        "dimensions": f"{rgb.width}x{rgb.height}",
    }


def _sanitize_result(res: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in res.items() if k != "image_b64"}


# [PENANDA FUNGSI: Z93_03_SEMAKAN_DRY_RUN_14_MODUL]
def run_dry_run_check(check_space: bool = True) -> Dict[str, Any]:
    TEMP_OUT_DIR.mkdir(parents=True, exist_ok=True)

    modules_caps: Dict[str, Any] = {
        "A04_llm": get_llm_engine().get_settings_summary(),
        "A05_vlm": get_vlm_ocr_engine().get_settings_summary(),
        "D01_vault": {
            "total_vault_items": get_qwen_vault_manager().get_inventory_status()["total_vault_items"],
            "space_id": get_qwen_vault_manager().space_id,
            "hf_token_configured": get_qwen_vault_manager().get_inventory_status()["hf_token_configured"],
        },
        "D02_t2i": get_qwen_t2i_engine().get_capabilities(),
        "D03_i2i_vision": get_qwen_i2i_editor().get_capabilities(),
        "D04_realism": get_qwen_realism_engine().get_capabilities(),
        "D05_hyper_portrait": get_qwen_portrait_engine().get_capabilities(),
        "D06_isometric_3d": get_qwen_isometric_engine().get_capabilities(),
        "D07_flat_illustration": get_qwen_illustration_engine().get_capabilities(),
        "D08_relight_studio": get_qwen_relight_engine().get_capabilities(),
        "D09_realesrgan_photo": get_realesrgan_photo_upscaler().get_capabilities(),
        "D10_ultrasharp_detail": get_ultrasharp_upscaler().get_capabilities(),
        "D11_rmbg2_bg_remover": get_rmbg2_remover().get_capabilities(),
        "D12_birefnet_cutout": get_birefnet_cutout().get_capabilities(),
        "D13_stock_packager": get_qwen_stock_packager().get_capabilities(),
        "D14_pipeline_router": get_qwen_pipeline_router().get_system_overview(),
    }

    space_health = check_qwen_space_health() if check_space else {"skipped": True}
    report = {
        "ok": True,
        "mode": "DRY_RUN",
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "prompts_found": {
            "system_prompt": SYSTEM_PROMPT_FILE.exists(),
            "user_prompt": USER_PROMPT_FILE.exists(),
        },
        "imported_modules_count": 16,
        "hf_space_health": space_health,
        "modules": modules_caps,
    }

    out_json = TEMP_OUT_DIR / "Z93_dry_run_report.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


# [PENANDA FUNGSI: Z93_04_UJIAN_LANGSUNG_END_TO_END]
def run_live_smoke_test(backend: str = "AUTO", skip_local_llm: bool = False) -> Dict[str, Any]:
    t0 = time.perf_counter()
    TEMP_OUT_DIR.mkdir(parents=True, exist_ok=True)
    results: Dict[str, Any] = {}
    gemini_refs: List[Dict[str, Any]] = []

    sys_prompt = SYSTEM_PROMPT_FILE.read_text(encoding="utf-8").strip() if SYSTEM_PROMPT_FILE.exists() else (
        "Return JSON with keys t2i_prompt, i2i_edit_prompt, stock_title, stock_keywords."
    )
    usr_prompt = USER_PROMPT_FILE.read_text(encoding="utf-8").strip() if USER_PROMPT_FILE.exists() else (
        "Minimalist ceramic coffee cup on warm wooden table, soft morning sunlight, isolated clean background"
    )

    # 1. Uji A04 LLM 4B untuk menjana prom & metadata SEO (atau fallback pantas jika --skip-local-llm)
    t2i_prompt = "minimalist ceramic coffee cup on warm oak table, soft morning sunlight, clean studio background"
    i2i_prompt = "change table surface to white Carrara marble with warm golden afternoon sunbeams"
    stock_title = "Minimalist Ceramic Coffee Cup on Warm Wood Desk"
    stock_keywords = ["coffee", "cup", "ceramic", "minimalist", "morning", "table", "studio", "isolated"]

    if not skip_local_llm:
        print("[01/12] Menguji A04_llm_stateless_engine (Qwen3.5-4B) ...", flush=True)
        llm_res = llm_generate_stateless(
            system_prompt=sys_prompt,
            user_prompt=usr_prompt,
            mood_code="M1_JSON_METADATA",
            max_tokens=1200,
            parse_json=True,
            auto_unload=True,
        )
        results["A04_llm_prompt_gen"] = {k: v for k, v in llm_res.items() if k != "raw_text"}
        parsed = llm_res.get("parsed_json")
        if isinstance(parsed, dict):
            t2i_prompt = str(parsed.get("t2i_prompt") or t2i_prompt).strip()
            i2i_prompt = str(parsed.get("i2i_edit_prompt") or i2i_prompt).strip()
            stock_title = str(parsed.get("stock_title") or stock_title).strip()
            if isinstance(parsed.get("stock_keywords"), list):
                stock_keywords = [str(x).strip() for x in parsed["stock_keywords"] if str(x).strip()][:12]
    else:
        results["A04_llm_prompt_gen"] = {"skipped": True}

    # 2. Uji D02 T2I Asas (512x512 kecil untuk ujian pantas)
    print("[02/12] Menguji D02_qwen_t2i_engine (512x512) ...", flush=True)
    p_d02 = TEMP_OUT_DIR / "D02_base_t2i_512.png"
    res_d02 = qwen_generate_t2i(
        prompt=t2i_prompt,
        output_path=p_d02,
        width=512,
        height=512,
        steps=8,
        seed=101,
        backend=backend,
    )
    results["D02_t2i"] = _sanitize_result(res_d02)
    if not res_d02.get("ok"):
        raise RuntimeError(f"Ujian D02 T2I gagal: {res_d02.get('error')}")

    # 3. Uji D03 I2I Vision Editor (512x512)
    print("[03/12] Menguji D03_qwen_i2i_vision_editor (512x512) ...", flush=True)
    p_d03 = TEMP_OUT_DIR / "D03_i2i_vision_512.png"
    res_d03 = qwen_edit_image_vision(
        reference_image_path=p_d02,
        edit_prompt=i2i_prompt,
        output_path=p_d03,
        width=512,
        height=512,
        steps=8,
        seed=102,
        backend=backend,
    )
    results["D03_i2i_vision"] = _sanitize_result(res_d03)

    # 4. Uji D04 Realism Photo LoRA (512x512)
    print("[04/12] Menguji D04_qwen_realism_photo_engine (512x512) ...", flush=True)
    p_d04 = TEMP_OUT_DIR / "D04_realism_512.png"
    res_d04 = qwen_generate_realism_photo(
        prompt="fresh croissant and espresso cup on linen tablecloth, morning cafe light",
        output_path=p_d04,
        width=512,
        height=512,
        seed=103,
        backend=backend,
    )
    results["D04_realism"] = _sanitize_result(res_d04)

    # 5. Uji D05 Hyper Portrait LoRA (512x640)
    print("[05/12] Menguji D05_qwen_hyper_portrait_engine (512x640) ...", flush=True)
    p_d05 = TEMP_OUT_DIR / "D05_hyper_portrait_512x640.png"
    res_d05 = qwen_generate_hyper_portrait(
        prompt="confident young Southeast Asian architect smiling in modern sunlit studio",
        output_path=p_d05,
        width=512,
        height=640,
        seed=104,
        backend=backend,
    )
    results["D05_hyper_portrait"] = _sanitize_result(res_d05)

    # 6. Uji D06 Isometric 3D LoRA (512x512)
    print("[06/12] Menguji D06_qwen_isometric_3d_engine (512x512) ...", flush=True)
    p_d06 = TEMP_OUT_DIR / "D06_isometric_3d_512.png"
    res_d06 = qwen_generate_isometric_3d(
        prompt="isometric 3d cloud server rack with glowing data cubes, white background",
        output_path=p_d06,
        width=512,
        height=512,
        seed=105,
        backend=backend,
    )
    results["D06_isometric_3d"] = _sanitize_result(res_d06)

    # 7. Uji D07 Flat Illustration LoRA (576x448)
    print("[07/12] Menguji D07_qwen_flat_illustration_engine (576x448) ...", flush=True)
    p_d07 = TEMP_OUT_DIR / "D07_flat_illustration_576x448.png"
    res_d07 = qwen_generate_flat_illustration(
        prompt="minimalist team collaborating around analytics dashboard, clean vector art",
        output_path=p_d07,
        width=576,
        height=448,
        seed=106,
        backend=backend,
    )
    results["D07_flat_illustration"] = _sanitize_result(res_d07)

    # 8. Uji D08 Relight Studio LoRA (512x512)
    print("[08/12] Menguji D08_qwen_relight_studio_engine (512x512) ...", flush=True)
    p_d08 = TEMP_OUT_DIR / "D08_relight_golden_512.png"
    res_d08 = qwen_relight_image(
        reference_image_path=p_d02,
        output_path=p_d08,
        lighting_preset="GOLDEN_HOUR",
        relight_variant="RELIGHT_2511",
        seed=107,
        backend=backend,
    )
    results["D08_relight_studio"] = _sanitize_result(res_d08)

    # 9. Uji D09 RealESRGAN Photo Upscaler 4x (512x512 -> 2048x2048) + Salinan Mampat Gemini
    print("[09/12] Menguji D09_realesrgan_photo_upscaler (4x) + Gemini ref ...", flush=True)
    p_d09 = TEMP_OUT_DIR / "D09_realesrgan_4x_2048.png"
    res_d09 = qwen_upscale_photo_4x(
        input_image_path=p_d02,
        output_path=p_d09,
        backend=backend,
    )
    results["D09_realesrgan_photo_4x"] = _sanitize_result(res_d09)
    if res_d09.get("ok"):
        ref_d09 = make_gemini_compressed_ref(p_d09, TEMP_OUT_DIR / "D09_realesrgan_4x_gemini_ref.jpg")
        results["D09_gemini_ref"] = ref_d09
        gemini_refs.append(ref_d09)

    # 10. Uji D10 UltraSharp Detail Upscaler 4x + D11 RMBG-2.0 + D12 BiRefNet Cutout
    print("[10/12] Menguji D10 UltraSharp, D11 RMBG-2.0 & D12 BiRefNet ...", flush=True)
    p_d10 = TEMP_OUT_DIR / "D10_ultrasharp_4x_2048.png"
    res_d10 = qwen_upscale_ultrasharp_4x(
        input_image_path=p_d06 if p_d06.exists() else p_d02,
        output_path=p_d10,
        backend=backend,
    )
    results["D10_ultrasharp_4x"] = _sanitize_result(res_d10)
    if res_d10.get("ok"):
        ref_d10 = make_gemini_compressed_ref(p_d10, TEMP_OUT_DIR / "D10_ultrasharp_4x_gemini_ref.jpg")
        results["D10_gemini_ref"] = ref_d10
        gemini_refs.append(ref_d10)

    p_d11_rgba = TEMP_OUT_DIR / "D11_rmbg2_cutout_rgba.png"
    p_d11_white = TEMP_OUT_DIR / "D11_rmbg2_white_bg.jpg"
    res_d11 = qwen_remove_bg_rmbg2(
        input_image_path=p_d02,
        output_path=p_d11_rgba,
        variant="RMBG2_FP16",
        white_bg_output_path=p_d11_white,
        backend=backend,
    )
    results["D11_rmbg2_cutout"] = _sanitize_result(res_d11)

    p_d12_rgba = TEMP_OUT_DIR / "D12_birefnet_cutout_rgba.png"
    res_d12 = qwen_cutout_birefnet(
        input_image_path=p_d06 if p_d06.exists() else p_d02,
        output_path=p_d12_rgba,
        variant="BIREFNET_FP16",
        backend=backend,
    )
    results["D12_birefnet_cutout"] = _sanitize_result(res_d12)

    # 11. Uji D13 Commercial Stock Packager (300 DPI >= 4.2 MP) & D14 Pipeline Router
    print("[11/12] Menguji D13 Commercial Packager & D14 Pipeline Router ...", flush=True)
    p_d13_final = TEMP_OUT_DIR / "D13_stock_commercial_300dpi.png"
    p_d13_prev = TEMP_OUT_DIR / "D13_stock_gemini_ref.jpg"
    res_d13 = qwen_package_commercial_stock(
        input_image_path=p_d09 if p_d09.exists() else p_d02,
        output_path=p_d13_final,
        preview_path=p_d13_prev,
        upscale_mode="NONE",
        min_megapixels=4.2,
        dpi=300,
        title=stock_title,
        description=t2i_prompt,
        keywords=stock_keywords,
        backend=backend,
    )
    results["D13_commercial_packager"] = _sanitize_result(res_d13)
    if res_d13.get("ok") and p_d13_prev.exists():
        gemini_refs.append({
            "ok": True,
            "gemini_ref_path": str(p_d13_prev),
            "gemini_ref_kb": res_d13.get("preview_kb"),
        })

    p_d14_final = TEMP_OUT_DIR / "D14_router_isolated_300dpi.png"
    p_d14_white = TEMP_OUT_DIR / "D14_router_white_bg.jpg"
    p_d14_prev = TEMP_OUT_DIR / "D14_router_gemini_ref.jpg"
    res_d14 = run_qwen_stock_pipeline(
        prompt="minimalist wireless headphones on clean light gray studio surface",
        output_path=p_d14_final,
        generation_mode="REALISM",
        upscale_mode="ULTRASHARP",
        bg_removal_mode="RMBG2_FP16",
        white_bg_output_path=p_d14_white,
        preview_path=p_d14_prev,
        width=512,
        height=512,
        title="Minimalist Wireless Headphones Isolated",
        keywords=stock_keywords,
        seed=108,
        backend=backend,
    )
    results["D14_pipeline_router"] = _sanitize_result(res_d14)
    if res_d14.get("ok") and p_d14_prev.exists():
        gemini_refs.append({
            "ok": True,
            "gemini_ref_path": str(p_d14_prev),
            "gemini_ref_kb": round(p_d14_prev.stat().st_size / 1024.0, 2),
        })

    # 12. Uji A05 VLM OCR 384px terhadap imej hasil D02 & salinan mampat D09
    if not skip_local_llm:
        print("[12/12] Menguji A05_vlm_ocr_engine (Qwen3.5-4B + mmproj) ...", flush=True)
        vlm_target = (TEMP_OUT_DIR / "D09_realesrgan_4x_gemini_ref.jpg") if (
            TEMP_OUT_DIR / "D09_realesrgan_4x_gemini_ref.jpg"
        ).exists() else p_d02
        vlm_res = vlm_ocr_single_image(
            image_source=vlm_target,
            image_index=1,
            lang="BM",
            topic_hint=stock_title,
            auto_unload=True,
        )
        results["A05_vlm_ocr_check"] = vlm_res
    else:
        results["A05_vlm_ocr_check"] = {"skipped": True}

    final_report = {
        "ok": True,
        "mode": "LIVE_SMOKE_TEST",
        "tested_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_elapsed_sec": round(time.perf_counter() - t0, 2),
        "temp_output_dir": str(TEMP_OUT_DIR),
        "gemini_compressed_references": gemini_refs,
        "results": results,
    }
    report_path = TEMP_OUT_DIR / "Z93_live_smoke_report.json"
    report_path.write_text(json.dumps(final_report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[SELESAI Z93] Laporan penuh disimpan di: {report_path}", flush=True)
    return final_report


# [PENANDA FUNGSI: Z93_05_TITIK_MASUK_CLI]
def main() -> int:
    parser = argparse.ArgumentParser(description="Z93: Ujian Bersepadu 14 Modul Qwen-Turbo (D01-D14) + A04/A05")
    parser.add_argument("--dry-run", action="store_true", help="Sahkan import 14 modul & kesihatan Space sahaja.")
    parser.add_argument("--live", action="store_true", help="Jalankan ujian langsung T2I, I2I, LoRA, Upscale & Cutout.")
    parser.add_argument("--backend", default="AUTO", help="Pilihan backend: AUTO, LOCAL_SD_CLI, HF_SPACE_API.")
    parser.add_argument("--skip-local-llm", action="store_true", help="Langkau A04/A05 GGUF lokal jika mahu uji HF Space sahaja.")
    args = parser.parse_args()

    try:
        if args.live:
            rep = run_live_smoke_test(backend=args.backend, skip_local_llm=args.skip_local_llm)
        else:
            rep = run_dry_run_check(check_space=True)
        print(json.dumps(rep, indent=2, ensure_ascii=False))
        return 0 if rep.get("ok") else 1
    except Exception as exc:
        print(f"[RALAT Z93] {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
