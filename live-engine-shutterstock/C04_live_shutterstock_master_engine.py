#!/usr/bin/env python3
"""
C04_live_shutterstock_master_engine.py
Orkestrator induk live-engine-shutterstock:
1. Membaca katalog B05 secara READ-ONLY (?mode=ro) & menapis pendua (C04 DB + Redis A01).
2. Memuat turun fail induk PNG 300 DPI dari saluran Telegram dengan pengesahan SHA-256.
3. Menukar salinan sementara ke JPEG RGB 300 DPI & menyuntik metadata IPTC + XMP + EXIF.
4. Menghantar JPEG bermetadata ke ftps.shutterstock.com:21 melalui Explicit FTPS (AUTH TLS).
5. Merekod jejak ke data/C04/C04_shutterstock_archive_001.db & memadam fail sementara temp/.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from dotenv import load_dotenv
from rich.console import Console

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENG_DIR = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(ENG_DIR) not in sys.path:
    sys.path.insert(0, str(ENG_DIR))

load_dotenv(PROJECT_ROOT / ".env.local")

from C01_b05_catalog_telegram_fetcher import (  # noqa: E402
    C04LedgerManager,
    DATA_C04_DIR,
    TEMP_DIR,
    TelethonBatchSession,
    fetch_pending_b05_candidates,
    load_c04_policy,
)
from C02_jpeg_metadata_synthesizer import (  # noqa: E402
    convert_png_to_shutterstock_jpeg,
    export_shutterstock_csv,
    synthesize_shutterstock_metadata,
)
from C05_shutterstock_portal_submitter import auto_submit_shutterstock_portal  # noqa: E402
from C03_shutterstock_ftps_uploader import (  # noqa: E402
    upload_jpeg_via_ftps,
    verify_ftps_connection,
)

console = Console()


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def log_c04(msg: str) -> None:
    ts = now_utc().strftime("%Y-%m-%d %H:%M:%S")
    console.print(f"[dim]{ts}[/dim] [bold magenta]C04-MASTER[/bold magenta] {msg}")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def _resolve_batch_count(cli_count: Optional[int], policy: Dict[str, str], dry_run: bool) -> int:
    min_b = int(policy.get("MIN_BATCH_COUNT", "1"))
    max_b = int(policy.get("MAX_BATCH_COUNT", "20"))
    default_b = int(policy.get("DEFAULT_BATCH_COUNT", "15"))

    if cli_count is not None:
        raw_val = int(cli_count)
    else:
        env_raw = os.getenv("C04_UPLOAD_COUNT", "").strip()
        raw_val = int(env_raw) if env_raw.isdigit() else default_b

    return max(min_b, min(raw_val, max_b))


def _detect_myt_slot_label() -> str:
    myt_hour = (now_utc().hour + 8) % 24
    slot_map = {
        1: "01:10_MYT_NIGHT",
        4: "04:10_MYT_DAWN",
        10: "10:10_MYT_MORNING",
        13: "13:10_MYT_AFTERNOON",
    }
    return slot_map.get(myt_hour, f"MANUAL_{myt_hour:02d}H_MYT")


def run_shutterstock_batch(
    requested_count: Optional[int] = None,
    use_llm: bool = False,
    dry_run: bool = False,
    auto_submit: bool = False,
) -> Dict[str, Any]:
    t0 = time.monotonic()
    policy = load_c04_policy()
    batch_limit = _resolve_batch_count(requested_count, policy, dry_run=dry_run)
    max_minutes = float(policy.get("MAX_RUNNER_MINUTES", "55"))
    upload_delay = float(policy.get("FTPS_UPLOAD_DELAY_SEC", "3.5"))
    redis_prefix = policy.get("REDIS_DEDUP_PREFIX", "sse:c04:ss:uploaded:")
    redis_ttl_sec = int(policy.get("REDIS_DEDUP_TTL_DAYS", "3650")) * 86400

    env_name = "GITHUB_ACTIONS" if os.getenv("GITHUB_ACTIONS") == "true" else "LOCAL_WSL"
    slot_label = _detect_myt_slot_label()
    session_id = f"c04_{now_utc().strftime('%Y%m%d_%H%M%S')}"

    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    ledger = C04LedgerManager(max_size_mb=float(policy.get("DB_SHARD_MAX_MB", "30.0")))

    r_mgr = None
    try:
        a01 = importlib.import_module("core.A01_redis_shard_manager")
        r_mgr = a01.get_redis_manager()
    except Exception:
        r_mgr = None

    log_c04(
        f"Mula sesi={session_id} | Mod={'DRY_RUN' if dry_run else 'LIVE_FTPS'} | "
        f"Sasaran={batch_limit} gambar | Slot={slot_label} | DB={ledger.active_db_path.name}"
    )

    ftps_check = verify_ftps_connection()
    log_c04(
        f"FTPS Sedia: {ftps_check['host']}:{ftps_check['port']} | "
        f"User={ftps_check['user']} | Dir={ftps_check['remote_dir']}"
    )

    candidates = fetch_pending_b05_candidates(limit=batch_limit, ledger=ledger, policy=policy)
    if not candidates:
        log_c04("Tiada calon baharu dalam B05 yang belum dimuat naik ke Shutterstock.")
        return {
            "session_id": session_id,
            "uploaded": 0,
            "skipped": 0,
            "failed": 0,
            "elapsed_sec": round(time.monotonic() - t0, 2),
        }

    if not dry_run:
        ledger.record_session_start(
            session_id=session_id,
            myt_slot_label=slot_label,
            environment=env_name,
            requested_count=len(candidates),
        )

    uploaded_cnt = 0
    skipped_cnt = 0
    failed_cnt = 0
    csv_records: list[Dict[str, Any]] = []

    with TelethonBatchSession() as tg_batch:
        for idx, asset in enumerate(candidates, 1):
            elapsed_min = (time.monotonic() - t0) / 60.0
            if elapsed_min >= max_minutes:
                log_c04(f"Had masa runner {max_minutes} minit dicapai; henti batch dengan selamat.")
                break

            aid = str(asset["asset_id"])
            png_tmp: Optional[Path] = None
            jpg_tmp: Optional[Path] = None

            try:
                log_c04(f"[{idx}/{len(candidates)}] Memproses {aid} ({asset.get('title_en')})...")
                png_tmp = tg_batch.download_asset_png(asset, dest_dir=TEMP_DIR)
                tg_png_sha = _sha256_file(png_tmp)
                b05_sha = str(asset.get("sha256_hash") or "").strip().lower()
                b05_phash = str(asset.get("phash_hex") or "").strip().lower()

                _, known_hashes = ledger.list_all_uploaded_fingerprints()
                if tg_png_sha in known_hashes or (b05_sha and b05_sha in known_hashes):
                    skipped_cnt += 1
                    log_c04(f"LANGKAU PENDUA HASH: {aid} sudah pernah dimuat naik sebelum ini.")
                    continue

                meta = synthesize_shutterstock_metadata(asset, policy=policy, use_llm=use_llm)
                jpg_name = f"braderdin_studio_{aid}.jpg"
                jpg_tmp = TEMP_DIR / jpg_name

                conv_info = convert_png_to_shutterstock_jpeg(
                    png_path=png_tmp,
                    out_jpeg_path=jpg_tmp,
                    meta=meta,
                    policy=policy,
                )
                jpg_sha = _sha256_file(jpg_tmp)

                if dry_run:
                    log_c04(
                        f"[DRY-RUN] Sedia muat naik: {jpg_name} | {conv_info['pixel_dimensions']} "
                        f"({conv_info['megapixels']} MP, {conv_info['jpeg_size_mb']} MB, {conv_info['dpi']} DPI) | "
                        f"Desc ({len(meta['description_en'])} aksara): {meta['description_en']} | "
                        f"KW={len(meta['keywords'])} tag | Cat={meta['categories_csv']}"
                    )
                    uploaded_cnt += 1
                    continue

                ftps_res = upload_jpeg_via_ftps(local_jpeg_path=jpg_tmp, remote_filename=jpg_name)
                dedup_key = f"{redis_prefix}{aid}"
                redis_shard_used = ""

                if r_mgr is not None:
                    try:
                        set_res = r_mgr.set_value(
                            key=dedup_key,
                            value=f"{session_id}|{jpg_name}|{ftps_res['remote_path']}",
                            ex=redis_ttl_sec,
                        )
                        redis_shard_used = str(set_res.get("shard") or "")
                        for h_val in {b05_sha, tg_png_sha, jpg_sha}:
                            if h_val:
                                r_mgr.set_value(
                                    key=f"{redis_prefix}sha:{h_val}",
                                    value=f"{aid}|{jpg_name}",
                                    ex=redis_ttl_sec,
                                )
                    except Exception:
                        redis_shard_used = ""

                ledger.record_submission(
                    {
                        "submission_id": f"sub_{aid}",
                        "session_id": session_id,
                        "b05_asset_id": aid,
                        "b05_telegram_msg_id": str(asset.get("telegram_message_id") or ""),
                        "b05_telegram_file_id": str(asset.get("telegram_file_id") or ""),
                        "jpeg_filename": jpg_name,
                        "jpeg_sha256": jpg_sha,
                        "jpeg_size_mb": conv_info["jpeg_size_mb"],
                        "pixel_dimensions": conv_info["pixel_dimensions"],
                        "megapixels": conv_info["megapixels"],
                        "shutterstock_desc_en": meta["description_en"],
                        "shutterstock_keywords_csv": meta["keywords_csv"],
                        "suggested_categories": meta["categories_csv"],
                        "ftps_remote_path": ftps_res["remote_path"],
                        "redis_dedup_key": dedup_key,
                        "redis_shard_used": redis_shard_used,
                        "b05_sha256": b05_sha,
                        "tg_png_sha256": tg_png_sha,
                        "phash_hex": b05_phash,
                        "submission_status": "FTPS_UPLOADED",
                    }
                )
                csv_records.append(
                    {
                        "jpeg_filename": jpg_name,
                        "description_en": meta["description_en"],
                        "keywords_csv": meta["keywords_csv"],
                        "categories_csv": meta["categories_csv"],
                    }
                )
                uploaded_cnt += 1
                log_c04(
                    f"BERJAYA [{uploaded_cnt}/{len(candidates)}]: {jpg_name} -> {ftps_res['remote_path']} "
                    f"({conv_info['jpeg_size_mb']} MB | {len(meta['keywords'])} KW)"
                )

                if idx < len(candidates) and upload_delay > 0:
                    time.sleep(upload_delay)

            except Exception as exc:
                failed_cnt += 1
                log_c04(f"[bold red]RALAT[/bold red] pada {aid}: {exc}")
            finally:
                if png_tmp is not None and png_tmp.exists():
                    png_tmp.unlink(missing_ok=True)
                if jpg_tmp is not None and jpg_tmp.exists():
                    jpg_tmp.unlink(missing_ok=True)

    if not dry_run and csv_records:
        batch_csv = DATA_C04_DIR / f"C04_shutterstock_batch_{session_id}.csv"
        latest_csv = DATA_C04_DIR / "C04_latest_shutterstock_upload.csv"
        export_shutterstock_csv(csv_records, batch_csv)
        export_shutterstock_csv(csv_records, latest_csv)
        log_c04(f"Fail CSV Shutterstock dijana: {latest_csv.name} ({len(csv_records)} baris)")

        env_auto = os.getenv("AUTO_SUBMIT_SHUTTERSTOCK", "").strip().lower() in ("1", "true", "yes")
        pol_auto = policy.get("AUTO_SUBMIT_SHUTTERSTOCK", "false").strip().lower() in ("1", "true", "yes")
        if auto_submit or env_auto or pol_auto:
            log_c04("Menjalankan --auto-submit portal Shutterstock (CSV Category 1/2 + Illustration + Submit)...")
            sub_res = auto_submit_shutterstock_portal(latest_csv, expected_count=len(csv_records))
            if sub_res.get("ok"):
                log_c04("[bold green]AUTO-SUBMIT BERJAYA:[/bold green] Semua aset dihantar ke barisan Pending.")
            else:
                log_c04(f"[bold yellow]AUTO-SUBMIT DITANGGUH:[/bold yellow] {sub_res.get('error')}")

    total_sec = round(time.monotonic() - t0, 2)
    if not dry_run:
        status_final = "SUCCESS" if failed_cnt == 0 else ("PARTIAL_SUCCESS" if uploaded_cnt > 0 else "FAILED")
        ledger.record_session_finish(
            session_id=session_id,
            uploaded_count=uploaded_cnt,
            skipped_count=skipped_cnt,
            failed_count=failed_cnt,
            total_elapsed_sec=total_sec,
            status=status_final,
        )

    log_c04(
        f"Tamat sesi={session_id} | Berjaya={uploaded_cnt} | Gagal={failed_cnt} | Masa={total_sec}s"
    )
    return {
        "session_id": session_id,
        "uploaded": uploaded_cnt,
        "skipped": skipped_cnt,
        "failed": failed_cnt,
        "elapsed_sec": total_sec,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="C04 Live Shutterstock FTPS Batch Engine")
    parser.add_argument(
        "--count",
        type=int,
        default=None,
        help="Bilangan gambar untuk dimuat naik setiap larian (boleh laras 10-20).",
    )
    parser.add_argument(
        "--use-llm",
        action="store_true",
        help="Gunakan model LLM tempatan (GGUF) jika tersedia di cache.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Uji aliran muat turun & sintesis JPEG/IPTC/XMP tanpa menghantar ke FTPS.",
    )
    parser.add_argument(
        "--auto-submit",
        action="store_true",
        help="Muat naik CSV Category 1/2 & Illustration lalu tekan Submit di portal Shutterstock.",
    )
    args = parser.parse_args()
    run_shutterstock_batch(
        requested_count=args.count,
        use_llm=args.use_llm,
        dry_run=args.dry_run,
        auto_submit=args.auto_submit,
    )


if __name__ == "__main__":
    main()
