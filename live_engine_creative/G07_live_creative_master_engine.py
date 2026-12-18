#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE (LIVE_ENGINE_CREATIVE)
# MODUL : G07_live_creative_master_engine.py
# FUNGSI:
#   Enjin induk orkestrasi penuh yang menyambungkan G01 -> G06:
#     1. G01 : Tuai imej rujukan dari https://www.shutterstock.com/ (sesi Redis)
#     2. G02 : Terjemahan visual penuh VLM 512px (F03), pisahkan signmark vs ucapan
#     3. G03 : Olah gaya & tapisan prom English via LLM (F02) + Vector enrich (A02)
#     4. G04 : Jana base FLUX + 0-2 LoRA (F04) & upscale 4x (F09 / ultrasharp / anime)
#     5. G05 : Bungkus JPEG 100% (300 DPI) + profil metadata komputer + Telegram (A03)
#     6. G06 : Rekod 4 jadual SQLite (data/G_creative/), Redis (A01) & Vector (A02)
#   - Diakhiri dengan panggilan `/unload` (F01) supaya RAM HF Space kembali lapang.
# ==============================================================================

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from rich.console import Console

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENGINE_DIR = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from core_mini_engine.F01_hf_mini_space_guard import unload_mini_space_ram
from G01_ss_www_session_harvester import (
    harvest_reference_images,
    load_seed_keywords,
    mark_shutterstock_source_status,
)
from G08_pexels_fallback_harvester import (
    LEDGER_DB_PATH as G08_LEDGER_DB_PATH,
    harvest_pexels_fallback_images,
    load_pexels_seed_keywords,
    mark_pexels_source_status,
)
from G02_vlm_scene_translator import translate_reference_image
from G03_llm_creative_restyle import restyle_from_vlm_item
from G04_flux_lora_upscale_renderer import render_and_upscale_item
from G05_metadata_profile_packager import load_metadata_profiles, package_and_upload_item
from G06_creative_db_vector_store import (
    get_creative_cloud_store,
    get_creative_db,
    load_creative_policy,
)

console = Console()


# [PENANDA FUNGSI: G07_01_UTILITI_LOG_DAN_ID_LARIAN]
def log_g07(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    console.print(f"[dim]{ts}[/dim] [bold white on blue] G07-MASTER [/bold white on blue] {msg}")


def _new_run_id() -> str:
    return f"grun_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"


def _new_pointer_id(asset_id: str) -> str:
    digest = hashlib.sha1(f"ptr:{asset_id}:{time.time_ns()}".encode("utf-8")).hexdigest()[:6]
    return f"gptr_{asset_id}_{digest}"


# [PENANDA FUNGSI: G07_02_ORKESTRASI_PAIP_PENUH_G01_HINGGA_G06]
def run_live_creative_pipeline(
    *,
    keyword: Optional[str] = None,
    limit: int = 3,
    profile_id: Optional[str] = None,
    steps: int = 4,
    i2i_steps: int = 6,
    headless: Optional[bool] = None,
    skip_telegram: bool = False,
    no_vector: bool = False,
    no_unload: bool = False,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Menjalankan satu sesi penuh `live_engine_creative` (G01 -> G06)."""
    t_run = time.perf_counter()
    pol = load_creative_policy()
    db = get_creative_db(read_only=bool(dry_run))
    cloud = get_creative_cloud_store()
    run_id = _new_run_id()
    theme_label = (keyword or "AUTO_ROTATE_SEED").strip()

    if dry_run:
        kws = load_seed_keywords()
        profiles = load_metadata_profiles()
        return {
            "ok": True,
            "module": "G07_live_creative_master_engine",
            "mode": "DRY_RUN",
            "run_id": run_id,
            "theme_label": theme_label,
            "requested_limit": int(limit),
            "steps": int(steps),
            "i2i_steps": int(i2i_steps),
            "active_db": str(db.active_db_path),
            "manifest_path": str(db.manifest_path),
            "table_counts": db.get_table_counts(),
            "seed_keywords_count": len(kws),
            "pexels_fallback_enabled": True,
            "pexels_api_key_set": bool(os.getenv("SSE_PEXELS_API_KEY", "").strip()),
            "pexels_seed_keywords_count": len(load_pexels_seed_keywords()),
            "pexels_ledger_db": str(G08_LEDGER_DB_PATH),
            "metadata_profiles_count": len(profiles),
            "profile_override": profile_id or "AUTO_RANDOM",
            "redis_www_session_key": pol.get("REDIS_WWW_SESSION_KEY"),
            "redis_key_prefix": pol.get("REDIS_KEY_PREFIX"),
            "vector_namespace": pol.get("VECTOR_NAMESPACE"),
            "vector_enabled": not no_vector,
            "telegram_enabled": not skip_telegram,
            "jpeg_quality": int(pol.get("JPEG_QUALITY", "100")),
            "min_output_mb": float(pol.get("MIN_OUTPUT_MB", "5.0")),
            "auto_unload_space_ram": not no_unload,
            "pipeline_order": [
                "G01_ss_www_session_harvester",
                "G08_pexels_fallback_harvester (fallback if G01 fails or returns 0)",
                "G02_vlm_scene_translator (512px)",
                "G03_llm_creative_restyle (F02 + Vector enrich)",
                "G04_flux_lora_upscale_renderer (F04 + 0-2 LoRA + 4x Upscale)",
                "G05_metadata_profile_packager (JPEG Q100 + EXIF/IPTC/XMP + Telegram)",
                "G06_creative_db_vector_store (SQLite 4 tables + Redis + Vector)",
            ],
        }

    log_g07(f"Memulakan sesi {run_id} | tema='{theme_label}' | limit={limit} | steps={steps} | i2i_steps={i2i_steps}")
    db.record_run_start(run_id=run_id, theme_label=theme_label, requested_count=limit)

    completed_assets: List[Dict[str, Any]] = []
    failed_count = 0

    try:
        # 1. G01 — Tuai rujukan daripada www.shutterstock.com
        t_s1 = time.perf_counter()
        g01_res = harvest_reference_images(
            keyword=keyword or None,
            limit=limit,
            headless=True if headless is None else headless,
        )
        log_g07(f"Langkah G01 selesai dalam {time.perf_counter() - t_s1:.2f}s")
        src_items = list(g01_res.get("items") or []) if g01_res.get("ok") else []
        source_stage_used = "G01"
        if not g01_res.get("ok") or not src_items:
            reason_g01 = str(g01_res.get("error") or "0 imej rujukan dituai")
            log_g07(f"G01 tidak memulangkan calon ({reason_g01}). Mengaktifkan fallback G08 (Pexels)...")
            t_fb = time.perf_counter()
            g08_res = harvest_pexels_fallback_images(
                keyword=keyword or None,
                limit=limit,
                per_page=80,
            )
            log_g07(f"Langkah fallback G08 selesai dalam {time.perf_counter() - t_fb:.2f}s")
            if not g08_res.get("ok") or not (g08_res.get("items") or []):
                err_msg = (
                    f"G01 ({reason_g01}) & G08 fallback gagal: "
                    f"{g08_res.get('error') or '0 imej Pexels dituai.'}"
                )
                log_g07(err_msg)
                db.record_run_finish(run_id, 0, limit, time.perf_counter() - t_run, status="FAILED_G01_G08")
                return {"ok": False, "run_id": run_id, "stage": "G01_G08", "error": err_msg}
            src_items = list(g08_res.get("items") or [])
            source_stage_used = "G08_PEXELS"

        total_src = len(src_items)
        log_g07(f"{source_stage_used} selesai: {total_src} imej rujukan sedia diproses.")

        _g07_ok_count = 0
        _g07_target_limit = max(1, int(limit))
        for idx, src in enumerate(src_items, start=1):
            if _g07_ok_count >= _g07_target_limit:
                log_g07(f"Had limit={_g07_target_limit} tercapai; calon simpanan dilangkau.")
                break
            source_id = str(src.get("source_id") or f"gsrc_{idx}")
            log_g07(f"--- Memproses aset [{idx}/{total_src}] ({source_id}) ---")

            # 2. G02 — VLM 512px (teks penuh tanpa pemotongan)
            t_s2 = time.perf_counter()
            g02_res = translate_reference_image(
                image_path=src.get("local_image_path", ""),
                source_meta=src,
                image_index=idx,
                total_images=total_src,
            )
            log_g07(f"Langkah G02 selesai ({time.perf_counter() - t_s2:.2f}s)")
            if not g02_res.get("ok"):
                failed_count += 1
                if src.get("source_origin") == "pexels":
                    mark_pexels_source_status(src, status="rejected", stage_note="G02_FAILED")
                elif src.get("source_origin") == "shutterstock":
                    mark_shutterstock_source_status(src, status="rejected", stage_note="G02_FAILED")
                log_g07(f"G02 gagal untuk {source_id}: {g02_res.get('error')}")
                continue

            db.record_source({
                "source_id": source_id,
                "run_id": run_id,
                "keyword": g02_res.get("keyword", ""),
                "source_url": g02_res.get("source_url", ""),
                "source_hash": g02_res.get("source_hash", ""),
                "vlm_full_notes": g02_res.get("vlm_full_notes", ""),
                "kept_greeting_text": g02_res.get("detected_greeting_text", "NONE"),
                "stripped_signmark": g02_res.get("detected_signmarks", "NONE"),
                "has_realistic_human": g02_res.get("has_realistic_human", False),
                "redis_dedup_key": src.get("redis_dedup_key", ""),
                "redis_account_used": src.get("redis_account_used", ""),
            })

            # 3. G03 — LLM Restyle (buang signmark, kekalkan ucapan, Vector enrich tidak menyekat)
            t_s3 = time.perf_counter()
            g03_res = restyle_from_vlm_item(g02_res, use_vector_enrich=not no_vector)
            log_g07(f"Langkah G03 selesai ({time.perf_counter() - t_s3:.2f}s)")
            if not g03_res.get("ok"):
                failed_count += 1
                if src.get("source_origin") == "pexels":
                    mark_pexels_source_status(src, status="rejected", stage_note="G03_FAILED")
                elif src.get("source_origin") == "shutterstock":
                    mark_shutterstock_source_status(src, status="rejected", stage_note="G03_FAILED")
                log_g07(f"G03 gagal untuk {source_id}: {g03_res.get('error')}")
                continue

            # 4. G04 — Base FLUX + 0-2 LoRA + Upscale 4x
            t_s4 = time.perf_counter()
            g04_res = render_and_upscale_item(g03_res, steps=steps, i2i_steps=i2i_steps)
            log_g07(f"Langkah G04 selesai ({time.perf_counter() - t_s4:.2f}s)")
            if not g04_res.get("ok"):
                failed_count += 1
                if src.get("source_origin") == "pexels":
                    mark_pexels_source_status(src, status="rejected", stage_note="G04_FAILED")
                elif src.get("source_origin") == "shutterstock":
                    mark_shutterstock_source_status(src, status="rejected", stage_note="G04_FAILED")
                log_g07(f"G04 gagal untuk {source_id}: {g04_res.get('error')}")
                continue

            # 5. G05 — JPEG 100% (300 DPI) + Profil Metadata Komputer + Telegram
            t_s5 = time.perf_counter()
            g05_res = package_and_upload_item(
                g04_res,
                profile_id=profile_id or None,
                skip_telegram=skip_telegram,
            )
            log_g07(f"Langkah G05 selesai ({time.perf_counter() - t_s5:.2f}s)")
            if not g05_res.get("ok"):
                failed_count += 1
                if src.get("source_origin") == "pexels":
                    mark_pexels_source_status(src, status="rejected", stage_note="G05_FAILED")
                elif src.get("source_origin") == "shutterstock":
                    mark_shutterstock_source_status(src, status="rejected", stage_note="G05_FAILED")
                log_g07(f"G05 gagal untuk {g04_res.get('asset_id')}: {g05_res.get('error')}")
                continue

            asset_id = str(g05_res["asset_id"])

            # 6. G06 — Rekod Redis ringkas, Vector Dense & SQLite (4 jadual)
            r_meta = cloud.save_compact_redis(
                f"asset:{asset_id}",
                {
                    "asset_id": asset_id,
                    "title": g05_res.get("title_en", ""),
                    "profile": g05_res.get("metadata_profile_id", ""),
                    "mb": g05_res.get("file_size_mb", 0.0),
                    "dims": g05_res.get("pixel_dimensions", ""),
                },
            )

            vec_info: Dict[str, Any] = {
                "vector_namespace": pol.get("VECTOR_NAMESPACE", "g_creative_styles"),
                "vector_doc_id": "",
                "vector_account_used": "skipped" if no_vector else "unavailable",
            }
            if not no_vector:
                vec_text = (
                    f"{g05_res.get('title_en', '')}. "
                    f"Theme: {g05_res.get('keyword', '')}. "
                    f"Style: {g05_res.get('style_family', '')} (LoRA: {g05_res.get('lora_used', 'NONE')}). "
                    f"{g05_res.get('description_en', '')}"
                )
                vec_info = cloud.upsert_asset_style_vector(
                    asset_id=asset_id,
                    summary_text=vec_text,
                    metadata={
                        "asset_id": asset_id,
                        "theme": g05_res.get("keyword", ""),
                        "title_en": g05_res.get("title_en", ""),
                        "style_family": g05_res.get("style_family", ""),
                        "lora_used": g05_res.get("lora_used", "NONE"),
                        "metadata_profile_id": g05_res.get("metadata_profile_id", ""),
                    },
                )

            db.record_master_asset({
                "asset_id": asset_id,
                "run_id": run_id,
                "source_id": source_id,
                "theme": g05_res.get("keyword", ""),
                "title_en": g05_res.get("title_en", ""),
                "description_en": g05_res.get("description_en", ""),
                "keywords_csv": g05_res.get("keywords_csv", ""),
                "final_prompt_en": g05_res.get("final_prompt_en", ""),
                "lora_used": g05_res.get("lora_used", "NONE"),
                "upscaler_used": g05_res.get("upscaler_used", ""),
                "aspect_ratio": g05_res.get("aspect_ratio", ""),
                "pixel_dimensions": g05_res.get("pixel_dimensions", ""),
                "megapixels": g05_res.get("megapixels", 0.0),
                "file_size_mb": g05_res.get("file_size_mb", 0.0),
                "jpeg_quality": g05_res.get("jpeg_quality", 100),
                "metadata_profile_id": g05_res.get("metadata_profile_id", ""),
                "sha256_hash": g05_res.get("sha256_hash", ""),
            })

            tg = g05_res.get("telegram") or {}
            db.record_cloud_pointer({
                "pointer_id": _new_pointer_id(asset_id),
                "asset_id": asset_id,
                "telegram_channel_id": tg.get("channel_id", ""),
                "telegram_message_id": tg.get("message_id", ""),
                "telegram_file_id": tg.get("file_id", ""),
                "telegram_file_name": tg.get("file_name", g05_res.get("jpeg_filename", "")),
                "telegram_bot_alias": tg.get("bot_alias", "@studio_stock_engine_bot"),
                "redis_meta_key": r_meta.get("key", ""),
                "redis_account_used": r_meta.get("redis_account_used", ""),
                "vector_namespace": vec_info.get("vector_namespace", ""),
                "vector_doc_id": vec_info.get("vector_doc_id", ""),
                "vector_account_used": vec_info.get("vector_account_used", ""),
                "asset_status": "VERIFIED_ARCHIVED",
                "ss_review_status": "PENDING_SUBMIT",
                "ss_reject_reason": "",
            })

            completed_assets.append({
                "asset_id": asset_id,
                "source_id": source_id,
                "title_en": g05_res.get("title_en"),
                "jpeg_filename": g05_res.get("jpeg_filename"),
                "file_size_mb": g05_res.get("file_size_mb"),
                "pixel_dimensions": g05_res.get("pixel_dimensions"),
                "metadata_profile_id": g05_res.get("metadata_profile_id"),
                "lora_used": g05_res.get("lora_used"),
            })
            log_g07(
                f"ARKIB SELESAI [{asset_id}] | {g05_res.get('file_size_mb')} MB | "
                f"profil={g05_res.get('metadata_profile_id')}"
            )
            if src.get("source_origin") == "pexels":
                mark_pexels_source_status(src, status="used", stage_note="G05_COMPLETED")
            elif src.get("source_origin") == "shutterstock":
                mark_shutterstock_source_status(src, status="used", stage_note="G05_COMPLETED")
            _g07_ok_count += 1

        status = "SUCCESS" if completed_assets and failed_count == 0 else (
            "PARTIAL_SUCCESS" if completed_assets else "FAILED"
        )
        elapsed_all = round(time.perf_counter() - t_run, 2)
        db.record_run_finish(run_id, len(completed_assets), failed_count, elapsed_all, status=status)

        unload_res: Optional[Dict[str, Any]] = None
        if not no_unload:
            log_g07("Menyahmuat RAM melahu HF Space (/unload)...")
            unload_res = unload_mini_space_ram()

        return {
            "ok": len(completed_assets) > 0,
            "run_id": run_id,
            "status": status,
            "completed_count": len(completed_assets),
            "failed_count": failed_count,
            "elapsed_sec": elapsed_all,
            "active_db": str(db.active_db_path),
            "assets": completed_assets,
            "space_unload": unload_res,
        }

    except Exception as exc:
        elapsed_all = round(time.perf_counter() - t_run, 2)
        db.record_run_finish(run_id, len(completed_assets), failed_count + 1, elapsed_all, status="ERROR")
        return {
            "ok": False,
            "run_id": run_id,
            "completed_count": len(completed_assets),
            "failed_count": failed_count + 1,
            "elapsed_sec": elapsed_all,
            "error": str(exc),
        }


# [PENANDA FUNGSI: G07_03_CLI_DAN_DRY_RUN]
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="G07: Master Orchestrator live_engine_creative (G01 -> G06)")
    parser.add_argument("--dry-run", action="store_true", help="Semak sambungan & konfigurasi penuh tanpa menjalankan paip.")
    parser.add_argument("--keyword", type=str, default="", help="Tema carian khusus (kosong = pilih rawak daripada G01_seed_keywords.txt).")
    parser.add_argument("--limit", type=int, default=3, help="Bilangan imej rujukan untuk diproses per sesi.")
    parser.add_argument("--profile", type=str, default="", help="Pilih PROFILE_ID metadata tertentu (pilihan).")
    parser.add_argument("--steps", type=int, default=4, help="Bilangan langkah difusi FLUX.2 untuk T2I.")
    parser.add_argument("--i2i-steps", type=int, default=6, help="Bilangan langkah difusi FLUX.2 untuk I2I.")
    parser.add_argument("--headless", action="store_true", help="Jalankan pelayar G01 di latar belakang.")
    parser.add_argument("--skip-telegram", action="store_true", help="Langkau muat naik Telegram (ujian lokal).")
    parser.add_argument("--no-vector", action="store_true", help="Langkau carian & simpanan Vector.")
    parser.add_argument("--no-unload", action="store_true", help="Jangan panggil /unload selepas siap.")
    args = parser.parse_args()
    if int(args.limit) <= 0:
        print("SKIP G07: --limit 0 diterima — melangkau enjin G07.", flush=True)
        raise SystemExit(0)

    result = run_live_creative_pipeline(
        keyword=args.keyword or None,
        limit=args.limit,
        profile_id=args.profile or None,
        steps=args.steps,
        i2i_steps=args.i2i_steps,
        headless=True,
        skip_telegram=args.skip_telegram,
        no_vector=args.no_vector,
        no_unload=args.no_unload,
        dry_run=args.dry_run,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
