#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE (LIVE-ENGINE-PIXEL)
# MODUL : E05_live_pixel_master_engine.py (Enjin Induk & Pemilik Tunggal .db)
# FUNGSI:
#   1. Mengorkestrasi aliran penuh Klon Fotografer Google Pixel 9 Pro XL:
#      E01 (Tuaian Sumber) -> E02 (Koreografi T2I & I2I Burst + LLM) ->
#      E03 (Render 12.53 MP + Audit VLM/Pembaikan LLM + Salinan --gemini) ->
#      E04 (Suntik EXIF/IPTC/XMP Pixel & Muat Naik Terus ke Telegram).
#   2. Menyokong pelarasan bilangan gambar `--count` (`1, 5, 10, 15, 20`) untuk
#      GitHub Actions dan ujian tempatan WSL Ubuntu.
#   3. Satu-satunya modul yang menulis ke SQLite di `data/E05/` (4 jadual,
#      <= 15 kolum per jadual) dengan pecahan automatik 30 MB (`_001.db`,
#      `_002.db`) dan penanda `E05_active_manifest.json`.
#   4. Menyokong bendera `--gemini` untuk menyimpan salinan mampatan ringan
#      selepas upscale di `temp/` sebagai rujukan visual Gemini.
# ==============================================================================

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import random
import sqlite3
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import ModuleType
from typing import Any, Dict, List, Optional

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

ENGINE_DIR = PROJECT_ROOT / "live-engine-pixel"
POLICY_PATH = ENGINE_DIR / "prompts" / "E05_pixel_master_policy.txt"
DB_FOLDER = PROJECT_ROOT / "data" / "E05"
TEMP_DIR = PROJECT_ROOT / "temp"
REPORT_JSON_PATH = TEMP_DIR / "e05_pixel_run_report.json"

MYT_TZ = timezone(timedelta(hours=8))
console = Console()


# [PENANDA FUNGSI: E05_01_UTILITI_LOG_DAN_KONFIGURASI]
def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def now_myt() -> datetime:
    return datetime.now(MYT_TZ)


def log_e05(msg: str, elapsed: Optional[float] = None) -> None:
    ts = now_myt().strftime("%Y-%m-%d %H:%M:%S MYT")
    dur = f" [bold yellow]({elapsed:.2f}s)[/bold yellow]" if elapsed is not None else ""
    console.print(f"[dim][{ts}][/dim] [bold white on green] E05-PIXEL-MASTER [/bold white on green] {msg}{dur}", highlight=False)


def _load_sibling_module(alias: str, file_path: Path) -> ModuleType:
    if not file_path.exists():
        raise FileNotFoundError(f"Fail modul tidak ditemui: {file_path}")
    spec = importlib.util.spec_from_file_location(alias, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Gagal memuatkan modul daripada {file_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


def load_e05_policy() -> Dict[str, Any]:
    cfg: Dict[str, Any] = {
        "default_batch_count": 10,
        "allowed_batch_counts": [1, 5, 10, 15, 20],
        "min_batch_count": 1,
        "max_batch_count": 20,
        "llm_thinking_tokens": 6000,
        "max_db_size_mb": 30.0,
        "max_runner_minutes": 240,
        "cleanup_temp_after_upload": True,
        "manifest_filename": "E05_active_manifest.json",
        "db_file_prefix": "E05_pixel_archive",
    }
    if not POLICY_PATH.exists():
        return cfg

    for raw_line in POLICY_PATH.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k_raw, v_raw = line.split("=", 1)
        k = k_raw.strip().upper()
        v = v_raw.strip()
        if k == "DEFAULT_BATCH_COUNT":
            cfg["default_batch_count"] = int(v)
        elif k == "ALLOWED_BATCH_COUNTS":
            cfg["allowed_batch_counts"] = [int(x.strip()) for x in v.split(",") if x.strip().isdigit()]
        elif k == "MIN_BATCH_COUNT":
            cfg["min_batch_count"] = int(v)
        elif k == "MAX_BATCH_COUNT":
            cfg["max_batch_count"] = int(v)
        elif k == "LLM_THINKING_TOKENS":
            cfg["llm_thinking_tokens"] = max(5000, min(6500, int(v)))
        elif k == "MAX_DB_SIZE_MB":
            cfg["max_db_size_mb"] = float(v)
        elif k == "MAX_RUNNER_MINUTES":
            cfg["max_runner_minutes"] = int(v)
        elif k == "CLEANUP_TEMP_AFTER_UPLOAD":
            cfg["cleanup_temp_after_upload"] = v.lower() in ("1", "true", "yes")
        elif k == "MANIFEST_FILENAME":
            cfg["manifest_filename"] = v
        elif k == "DB_FILE_PREFIX":
            cfg["db_file_prefix"] = v
    return cfg


def detect_myt_slot(dt_myt: datetime) -> str:
    if os.getenv("GITHUB_EVENT_NAME") == "workflow_dispatch":
        return f"MANUAL_DISPATCH_{dt_myt.strftime('%H:%M_MYT')}"
    if os.getenv("GITHUB_ACTIONS") != "true":
        return f"LOCAL_RUN_{dt_myt.strftime('%H:%M_MYT')}"
    return f"CRON_{dt_myt.strftime('%H:%M_MYT')}"


# [PENANDA FUNGSI: E05_02_PENGURUS_SQLITE_TUNGGAL_4_JADUAL_AUTO_SPLIT_30MB]
class E05PixelDatabaseManager:
    """Pengurus SQLite tunggal E05 (4 jadual <= 15 kolum, auto-split 30 MB + manifest JSON)."""

    def __init__(self, db_dir: Path, manifest_name: str, db_prefix: str, max_size_mb: float = 30.0) -> None:
        self.db_dir = db_dir
        self.db_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.db_dir / manifest_name
        self.db_prefix = db_prefix
        self.max_size_bytes = int(max_size_mb * 1024 * 1024)
        self.shard_number: int = 1
        self.active_db_name: str = f"{self.db_prefix}_001.db"
        self.conn: Optional[sqlite3.Connection] = None
        self._load_or_init_manifest()
        self._open_active_db()

    def _load_or_init_manifest(self) -> None:
        if self.manifest_path.exists():
            try:
                data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
                self.shard_number = max(1, int(data.get("shard_number", 1)))
                self.active_db_name = str(data.get("active_db") or f"{self.db_prefix}_{self.shard_number:03d}.db")
                return
            except Exception:
                pass
        self._write_manifest()

    def _write_manifest(self) -> None:
        active_path = self.db_dir / self.active_db_name
        size_mb = round(active_path.stat().st_size / (1024.0 * 1024.0), 3) if active_path.exists() else 0.0
        total_assets = 0
        if self.conn is not None:
            try:
                row = self.conn.execute("SELECT COUNT(*) FROM e05_pixel_assets;").fetchone()
                total_assets = int(row[0]) if row else 0
            except Exception:
                pass
        payload: Dict[str, Any] = {
            "engine": "E05",
            "active_db": self.active_db_name,
            "shard_number": self.shard_number,
            "max_size_mb": round(self.max_size_bytes / (1024.0 * 1024.0), 1),
            "current_size_mb": size_mb,
            "assets_in_active_shard": total_assets,
            "updated_at_utc": now_utc().isoformat(),
        }
        self.manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _init_schema(self, conn: sqlite3.Connection) -> None:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")

        # Jadual 1 (12 kolum <= 15): Rekod sesi larian E05
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS e05_run_sessions (
                run_id TEXT PRIMARY KEY,
                started_at_utc TEXT NOT NULL,
                finished_at_utc TEXT,
                myt_slot_label TEXT,
                environment TEXT,
                db_shard_name TEXT,
                requested_count INTEGER,
                completed_count INTEGER,
                failed_count INTEGER,
                avg_iso_used REAL,
                total_elapsed_sec REAL,
                status TEXT
            );
            """
        )

        # Jadual 2 (11 kolum <= 15): Rekod sumber inspirasi & kunci Redis 180 hari
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS e05_source_ledger (
                source_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                platform TEXT,
                feed_name TEXT,
                external_post_id TEXT,
                source_url_hash TEXT,
                raw_excerpt_1400 TEXT,
                vlm_visual_notes TEXT,
                redis_dedup_key TEXT,
                redis_account_used TEXT,
                harvested_at_utc TEXT
            );
            """
        )

        # Jadual 3 (15 kolum <= 15): Katalog induk gambar .jpg Pixel 9 Pro XL
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS e05_pixel_assets (
                asset_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                source_id TEXT,
                jpeg_filename TEXT,
                shot_mode TEXT,
                lens_profile TEXT,
                aspect_ratio TEXT,
                pixel_dimensions TEXT,
                megapixels REAL,
                file_size_mb REAL,
                sha256_hash TEXT,
                phash_hex TEXT,
                title_en TEXT,
                description_en TEXT,
                keywords_csv TEXT
            );
            """
        )

        # Jadual 4 (13 kolum <= 15): Penunjuk Telegram & storan awan (sedia untuk enjin stok)
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS e05_cloud_pointers (
                pointer_id TEXT PRIMARY KEY,
                asset_id TEXT NOT NULL,
                telegram_channel_id TEXT,
                telegram_message_id TEXT,
                telegram_file_id TEXT,
                telegram_file_name TEXT,
                redis_meta_key TEXT,
                redis_account_used TEXT,
                vector_doc_id TEXT,
                vector_account_used TEXT,
                asset_status TEXT,
                downstream_ready INTEGER,
                archived_at_utc TEXT
            );
            """
        )
        conn.commit()

    def _open_active_db(self) -> None:
        db_path = self.db_dir / self.active_db_name
        conn = sqlite3.connect(str(db_path))
        self._init_schema(conn)
        self.conn = conn
        self._write_manifest()

    def _close_and_checkpoint(self) -> None:
        if self.conn is not None:
            try:
                self.conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
                self.conn.commit()
                self.conn.close()
            except Exception:
                pass
            self.conn = None
        db_path = self.db_dir / self.active_db_name
        for ext in ("-wal", "-shm"):
            sidecar = Path(f"{db_path}{ext}")
            sidecar.unlink(missing_ok=True)

    def ensure_under_30mb_limit(self) -> None:
        db_path = self.db_dir / self.active_db_name
        if not db_path.exists():
            return
        if db_path.stat().st_size >= self.max_size_bytes:
            old_name = self.active_db_name
            self._close_and_checkpoint()
            self.shard_number += 1
            self.active_db_name = f"{self.db_prefix}_{self.shard_number:03d}.db"
            log_e05(f"AUTO-SPLIT 30MB: {old_name} mencapai had -> membuka shard baharu {self.active_db_name}")
            self._open_active_db()

    def upsert_run_session(self, row: Dict[str, Any]) -> None:
        self.ensure_under_30mb_limit()
        if self.conn is None:
            self._open_active_db()
        assert self.conn is not None
        self.conn.execute(
            """
            INSERT OR REPLACE INTO e05_run_sessions (
                run_id, started_at_utc, finished_at_utc, myt_slot_label, environment,
                db_shard_name, requested_count, completed_count, failed_count,
                avg_iso_used, total_elapsed_sec, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                row["run_id"],
                row["started_at_utc"],
                row.get("finished_at_utc", ""),
                row.get("myt_slot_label", ""),
                row.get("environment", ""),
                self.active_db_name,
                int(row.get("requested_count", 0)),
                int(row.get("completed_count", 0)),
                int(row.get("failed_count", 0)),
                float(row.get("avg_iso_used", 0.0)),
                float(row.get("total_elapsed_sec", 0.0)),
                row.get("status", "RUNNING"),
            ),
        )
        self.conn.commit()
        self._write_manifest()

    def insert_source_row(self, run_id: str, src: Dict[str, Any]) -> None:
        self.ensure_under_30mb_limit()
        if self.conn is None:
            self._open_active_db()
        assert self.conn is not None
        self.conn.execute(
            """
            INSERT OR IGNORE INTO e05_source_ledger (
                source_id, run_id, platform, feed_name, external_post_id,
                source_url_hash, raw_excerpt_1400, vlm_visual_notes,
                redis_dedup_key, redis_account_used, harvested_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                src["source_id"],
                run_id,
                src.get("platform", ""),
                src.get("feed_name", ""),
                src.get("external_post_id", ""),
                src.get("source_url_hash", ""),
                src.get("raw_excerpt_1400", ""),
                src.get("vlm_visual_notes", ""),
                src.get("redis_dedup_key", ""),
                src.get("redis_account_used", ""),
                src.get("harvested_at_utc", now_utc().isoformat()),
            ),
        )
        self.conn.commit()
        self._write_manifest()

    def insert_published_pixel_asset(self, run_id: str, pub: Dict[str, Any]) -> None:
        self.ensure_under_30mb_limit()
        if self.conn is None:
            self._open_active_db()
        assert self.conn is not None

        asset_id = pub["asset_id"]
        self.conn.execute(
            """
            INSERT OR REPLACE INTO e05_pixel_assets (
                asset_id, run_id, source_id, jpeg_filename, shot_mode,
                lens_profile, aspect_ratio, pixel_dimensions, megapixels,
                file_size_mb, sha256_hash, phash_hex, title_en,
                description_en, keywords_csv
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                asset_id,
                run_id,
                pub.get("source_id", ""),
                pub.get("jpeg_filename", ""),
                pub.get("shot_mode", "T2I_SINGLE"),
                pub.get("lens_profile", "MAIN_WIDE_24MM"),
                pub.get("aspect_ratio", "4:3"),
                pub.get("pixel_dimensions", ""),
                float(pub.get("megapixels", 0.0)),
                float(pub.get("file_size_mb", 0.0)),
                pub.get("sha256_hash", ""),
                pub.get("phash_hex", ""),
                pub.get("title_en", ""),
                pub.get("description_en", ""),
                pub.get("keywords_csv", ""),
            ),
        )

        tg = pub.get("telegram", {})
        rd = pub.get("redis", {})
        vc = pub.get("vector", {})
        self.conn.execute(
            """
            INSERT OR REPLACE INTO e05_cloud_pointers (
                pointer_id, asset_id, telegram_channel_id, telegram_message_id,
                telegram_file_id, telegram_file_name, redis_meta_key,
                redis_account_used, vector_doc_id, vector_account_used,
                asset_status, downstream_ready, archived_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                f"pptr_{asset_id}",
                asset_id,
                str(tg.get("channel_id", "")),
                str(tg.get("message_id", "")),
                str(tg.get("file_id", "")),
                str(tg.get("file_name") or pub.get("jpeg_filename", "")),
                str(rd.get("redis_meta_key", "")),
                str(rd.get("redis_account_used", "")),
                str(vc.get("vector_doc_id", "")),
                str(vc.get("vector_account_used", "")),
                str(pub.get("asset_status", "VERIFIED_ARCHIVED")),
                int(pub.get("downstream_ready", 1)),
                str(pub.get("archived_at_utc") or now_utc().isoformat()),
            ),
        )
        self.conn.commit()
        self._write_manifest()

    def finalize(self) -> Dict[str, Any]:
        self._write_manifest()
        self._close_and_checkpoint()
        if self.manifest_path.exists():
            return json.loads(self.manifest_path.read_text(encoding="utf-8"))
        return {"active_db": self.active_db_name, "shard_number": self.shard_number}


# [PENANDA FUNGSI: E05_03_ORKESTRASI_ALIRAN_INDUK_PIXEL]
def run_pixel_master_pipeline(
    batch_count: Optional[int] = None,
    backend: str = "HF_SPACE_API",
    thinking_tokens: Optional[int] = None,
    gemini_preview: bool = False,
    skip_telegram: bool = False,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Menjalankan saluran penuh E01 -> E02 -> E03 -> E04 -> SQLite data/E05/."""
    t_start = time.perf_counter()
    cfg = load_e05_policy()

    req_count = batch_count if batch_count is not None else int(cfg["default_batch_count"])
    req_count = max(int(cfg["min_batch_count"]), min(int(cfg["max_batch_count"]), int(req_count)))
    think_tok = int(thinking_tokens) if thinking_tokens is not None else (2200 if req_count <= 2 else int(cfg["llm_thinking_tokens"]))
    max_runner_sec = float(int(cfg["max_runner_minutes"]) * 60)

    dt_utc = now_utc()
    dt_myt = now_myt()
    env_name = "GITHUB_ACTIONS" if os.getenv("GITHUB_ACTIONS") == "true" else "WSL_LOCAL"
    myt_slot = detect_myt_slot(dt_myt)
    run_id = f"e05_{dt_utc.strftime('%Y%m%d_%H%M%S')}"

    console.print(
        Panel.fit(
            f"[bold green]STUDIO-STOCK-ENGINE :: ENJIN INDUK PIXEL 9 PRO XL (E05)[/bold green]\n"
            f"Run ID: [bold]{run_id}[/bold] | Slot: [bold yellow]{myt_slot}[/bold yellow] | "
            f"Persekitaran: [bold]{env_name}[/bold]\n"
            f"Sasaran Foto: [bold cyan]{req_count}[/bold cyan] | Backend: [bold]{backend}[/bold] | "
            f"Flag --gemini: [bold]{gemini_preview}[/bold] | Dry-Run: [bold]{dry_run}[/bold]",
            border_style="green",
        )
    )

    e01_mod = _load_sibling_module("e01_harvester", ENGINE_DIR / "E01_pixel_source_harvester.py")
    e02_mod = _load_sibling_module("e02_choreographer", ENGINE_DIR / "E02_pixel_prompt_choreographer.py")
    e03_mod = _load_sibling_module("e03_renderer", ENGINE_DIR / "E03_pixel_qwen_photo_renderer.py")
    e04_mod = _load_sibling_module("e04_publisher", ENGINE_DIR / "E04_pixel_jpeg_exif_publisher.py")

    if dry_run:
        target_sources = max(2, min(8, (req_count + 1) // 2))
        b1 = e01_mod.harvest_pixel_sources(target_sources=target_sources, use_vlm_ocr=False, mark_redis=False)
        b2 = e02_mod.choreograph_pixel_shot_plan(batch_count=req_count, e01_bundle=b1, dry_run=True)
        preview_rows: List[Dict[str, Any]] = []
        for idx_s, sh in enumerate(b2["shots"], start=1):
            r3 = e03_mod.render_and_upscale_pixel_shot(shot=sh, backend=backend, gemini_preview=gemini_preview, dry_run=True)
            r4 = e04_mod.publish_pixel_jpeg_asset(shot_info=sh, dry_run=True)
            preview_rows.append({**r3, **r4})

        summary_rep = {
            "ok": True,
            "mode": "DRY_RUN",
            "run_id": run_id,
            "requested_count": req_count,
            "gemini_preview_enabled": gemini_preview,
            "db_target_folder": str(DB_FOLDER),
            "shots_preview": preview_rows,
            "total_elapsed_sec": round(time.perf_counter() - t_start, 2),
        }
        TEMP_DIR.mkdir(parents=True, exist_ok=True)
        REPORT_JSON_PATH.write_text(json.dumps(summary_rep, indent=2, ensure_ascii=False), encoding="utf-8")
        log_e05(f"Dry-run E05 selesai ({len(preview_rows)} pelan syot disahkan).", elapsed=summary_rep["total_elapsed_sec"])
        return summary_rep

    db_mgr = E05PixelDatabaseManager(
        db_dir=DB_FOLDER,
        manifest_name=str(cfg["manifest_filename"]),
        db_prefix=str(cfg["db_file_prefix"]),
        max_size_mb=float(cfg["max_db_size_mb"]),
    )

    session_row: Dict[str, Any] = {
        "run_id": run_id,
        "started_at_utc": dt_utc.isoformat(),
        "finished_at_utc": "",
        "myt_slot_label": myt_slot,
        "environment": env_name,
        "requested_count": req_count,
        "completed_count": 0,
        "failed_count": 0,
        "avg_iso_used": 0.0,
        "total_elapsed_sec": 0.0,
        "status": "RUNNING",
    }
    db_mgr.upsert_run_session(session_row)

    completed_assets: List[Dict[str, Any]] = []
    errors_log: List[Dict[str, str]] = []
    anchor_registry: Dict[str, Dict[str, Any]] = {}
    anchor_files_to_clean: List[Path] = []
    expedition_clock_myt = dt_myt

    try:
        target_sources = max(2, min(8, (req_count + 1) // 2))
        log_e05(f"FASA 1A: Menuai sumber inspirasi fotografi unik (sasaran={target_sources})...")
        e01_res = e01_mod.harvest_pixel_sources(
            target_sources=target_sources,
            use_vlm_ocr=True,
            max_vlm_checks=min(2, target_sources),
            mark_redis=True,
        )
        for src in e01_res.get("sources", []):
            db_mgr.insert_source_row(run_id, src)

        log_e05(f"FASA 1B: Menyusun {req_count} koreografi syot Pixel 9 Pro XL melalui LLM...")
        e02_res = e02_mod.choreograph_pixel_shot_plan(
            batch_count=req_count,
            e01_bundle=e01_res,
            thinking_max_tokens=think_tok,
            dry_run=False,
        )
        shots_plan: List[Dict[str, Any]] = e02_res.get("shots", [])
        if not shots_plan:
            raise RuntimeError("E02 gagal menjana pelan syot fotografi.")

        log_e05(f"FASA 2: Memulakan pengeluaran & pengarkiban untuk {len(shots_plan)} gambar...")
        for idx, shot in enumerate(shots_plan, start=1):
            elapsed_now = time.perf_counter() - t_start
            if elapsed_now >= max_runner_sec:
                log_e05(f"PENGAWAL MASA: Mencapai had {max_runner_sec:.0f}s; berhenti secara selamat.")
                break

            log_e05(f"--- Gambar [{idx}/{len(shots_plan)}] ({shot['shot_mode']} | {shot['aspect_ratio']} | {shot['title_en']}) ---")
            try:
                rendered = e03_mod.render_and_upscale_pixel_shot(
                    shot=shot,
                    anchor_registry=anchor_registry,
                    backend=backend,
                    enable_vlm_audit=True,
                    gemini_preview=gemini_preview,
                )
                if shot.get("shot_mode") == "I2I_BURST_ANCHOR" and rendered.get("base_png_path"):
                    b_grp = str(shot.get("burst_group_id") or "")
                    anchor_registry[b_grp] = {
                        "base_png_path": rendered["base_png_path"],
                        "lighting_period": shot.get("lighting_period"),
                    }
                    anchor_files_to_clean.append(Path(str(rendered["base_png_path"])))

                # Selang masa manusiawi antara tangkapan (2 hingga 5 minit)
                expedition_clock_myt = expedition_clock_myt + timedelta(minutes=random.randint(2, 5), seconds=random.randint(5, 45))
                published = e04_mod.publish_pixel_jpeg_asset(
                    shot_info=rendered,
                    capture_dt_myt=expedition_clock_myt,
                    skip_telegram=skip_telegram,
                )

                db_mgr.insert_published_pixel_asset(run_id, published)
                completed_assets.append(published)

                avg_iso = round(sum(float(x.get("iso_used", 50)) for x in completed_assets) / len(completed_assets), 1)
                session_row["completed_count"] = len(completed_assets)
                session_row["avg_iso_used"] = avg_iso
                session_row["total_elapsed_sec"] = round(time.perf_counter() - t_start, 2)
                db_mgr.upsert_run_session(session_row)

                if bool(cfg["cleanup_temp_after_upload"]):
                    Path(str(rendered.get("master_png_path") or "")).unlink(missing_ok=True)
                    Path(str(published.get("jpeg_path") or "")).unlink(missing_ok=True)
                    # Salinan --gemini sengaja dikekalkan dalam temp/ jika bendera --gemini diaktifkan

            except Exception as item_exc:
                errors_log.append({"item": str(idx), "error": str(item_exc)})
                log_e05(f"[bold red]RALAT GAMBAR {idx}:[/bold red] {item_exc}")
                session_row["failed_count"] = len(errors_log)
                db_mgr.upsert_run_session(session_row)

        for anc_p in anchor_files_to_clean:
            anc_p.unlink(missing_ok=True)

        total_sec = round(time.perf_counter() - t_start, 2)
        final_status = "SUCCESS" if len(completed_assets) > 0 else "FAILED"
        session_row.update(
            {
                "finished_at_utc": now_utc().isoformat(),
                "completed_count": len(completed_assets),
                "failed_count": len(errors_log),
                "total_elapsed_sec": total_sec,
                "status": final_status,
            }
        )
        db_mgr.upsert_run_session(session_row)
        manifest_state = db_mgr.finalize()

        report_payload: Dict[str, Any] = {
            "ok": len(completed_assets) > 0,
            "run_id": run_id,
            "myt_slot_label": myt_slot,
            "environment": env_name,
            "backend_used": backend,
            "gemini_preview_enabled": gemini_preview,
            "requested_count": req_count,
            "completed_count": len(completed_assets),
            "failed_count": len(errors_log),
            "total_elapsed_sec": total_sec,
            "database_manifest": manifest_state,
            "gemini_references": [
                a["gemini_preview_path"] for a in completed_assets if a.get("gemini_preview_path")
            ],
            "assets_summary": [
                {
                    "asset_id": a["asset_id"],
                    "jpeg_filename": a["jpeg_filename"],
                    "title_en": a["title_en"],
                    "shot_mode": a["shot_mode"],
                    "lens_profile": a["lens_profile"],
                    "iso_used": a["iso_used"],
                    "aspect_ratio": a["aspect_ratio"],
                    "pixel_dimensions": a["pixel_dimensions"],
                    "megapixels": a["megapixels"],
                    "telegram_message_id": a.get("telegram", {}).get("message_id", ""),
                    "gemini_preview_path": a.get("gemini_preview_path", ""),
                }
                for a in completed_assets
            ],
            "errors": errors_log,
        }
        TEMP_DIR.mkdir(parents=True, exist_ok=True)
        REPORT_JSON_PATH.write_text(json.dumps(report_payload, indent=2, ensure_ascii=False), encoding="utf-8")

        tbl = Table(title=f"Ringkasan Larian Pixel 9 Pro XL ({run_id})", border_style="green")
        tbl.add_column("Fail Pixel (.jpg)", style="bold cyan")
        tbl.add_column("Tajuk Unik (EN)", style="green")
        tbl.add_column("Mod / Lensa / ISO", style="yellow")
        tbl.add_column("Dimensi / MP", style="magenta")
        tbl.add_column("Telegram / DB", style="white")
        for a in completed_assets:
            tbl.add_row(
                a["jpeg_filename"],
                a["title_en"],
                f"{a['shot_mode']}\n{a['lens_profile']} (ISO {a['iso_used']})",
                f"{a['aspect_ratio']} | {a['pixel_dimensions']} ({a['megapixels']} MP)",
                f"Msg:{a.get('telegram', {}).get('message_id') or 'OK'} | {manifest_state.get('active_db', '')}",
            )
        console.print(tbl)
        log_e05(f"SELESAI PENUH: {len(completed_assets)}/{req_count} foto direkod ke {manifest_state.get('active_db')}", elapsed=total_sec)
        return report_payload

    except Exception as fatal_exc:
        session_row.update(
            {
                "finished_at_utc": now_utc().isoformat(),
                "failed_count": len(errors_log) + 1,
                "total_elapsed_sec": round(time.perf_counter() - t_start, 2),
                "status": f"ERROR: {str(fatal_exc)[:120]}",
            }
        )
        db_mgr.upsert_run_session(session_row)
        db_mgr.finalize()
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="E05: Master Google Pixel 9 Pro XL Photography Engine")
    parser.add_argument("--count", type=int, default=None, help="Bilangan gambar untuk dijana (1, 5, 10, 15, 20).")
    parser.add_argument("--backend", type=str, default="HF_SPACE_API", help="HF_SPACE_API atau LOCAL_SD_CLI")
    parser.add_argument("--thinking-tokens", type=int, default=6000, help="Had token berfikir LLM (5000-6500).")
    parser.add_argument("--gemini", action="store_true", help="Simpan salinan mampat ringan selepas upscale di temp/ untuk rujukan Gemini.")
    parser.add_argument("--skip-telegram", action="store_true", help="Uji tanpa memuat naik ke Telegram.")
    parser.add_argument("--dry-run", action="store_true", help="Uji keseluruhan aliran 1-20 syot tanpa memanggil GPU/Space.")
    args = parser.parse_args()

    run_pixel_master_pipeline(
        batch_count=args.count,
        backend=args.backend,
        thinking_tokens=args.thinking_tokens,
        gemini_preview=args.gemini,
        skip_telegram=args.skip_telegram,
        dry_run=args.dry_run,
    )
