#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE (LIVE-ENGINE-REDDIT)
# MODUL : B05_live_reddit_master_engine.py (Enjin Induk & Pemilik Tunggal .db)
# FUNGSI:
#   1. Mengorkestrasi B01 -> B02 (Fasa 1: Tuaian sumber & sintesis kelompok
#      prompt Bahasa Inggeris 5,000-6,500 thinking tokens, kemudian unload LLM)
#      diikuti B03 -> B04 (Fasa 2: Aliran "Siap 1 Gambar -> Terus Muat Naik").
#   2. Satu-satunya modul yang menulis ke pangkalan data SQLite sendiri di
#      `data/B05/` (4 jadual, 11-15 kolum per jadual) dengan mekanisme auto-split
#      pada had 30 MB (`_001.db`, `_002.db`) dan penanda `B05_active_manifest.json`.
#   3. Merekodkan nama kunci & akaun Redis yang digunakan, rujukan Telegram,
#      serta indeks Vector 5 hari ke dalam SQLite secara berperingkat selepas
#      setiap muat naik supaya tiada rekod tercicir.
#   4. Menyokong bendera `--gemini` untuk ujian tempatan (mengekalkan pratonton
#      ringan di `temp/`) dan pengawal masa larian GitHub Actions.
# ==============================================================================

from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
import importlib.util
import json
import os
import sqlite3
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import ModuleType
from typing import Any, Dict, List, Optional, Tuple

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

ENGINE_DIR = PROJECT_ROOT / "live-engine-reddit"
PROMPTS_DIR = ENGINE_DIR / "prompts"
POLICY_TXT_PATH = PROMPTS_DIR / "B05_master_pipeline_policy.txt"
GUARDRAILS_TXT_PATH = PROMPTS_DIR / "B05_blacklist_guardrails.txt"

DB_FOLDER = PROJECT_ROOT / "data" / "B05"
TEMP_DIR = PROJECT_ROOT / "temp"
REPORT_JSON_PATH = TEMP_DIR / "b05_run_report.json"

MYT_TZ = timezone(timedelta(hours=8))
console = Console()


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def now_myt() -> datetime:
    return datetime.now(MYT_TZ)


def log_b05(msg: str, elapsed: Optional[float] = None) -> None:
    ts = now_myt().strftime("%Y-%m-%d %H:%M:%S MYT")
    dur = f" [bold yellow]({elapsed:.2f}s)[/bold yellow]" if elapsed is not None else ""
    console.print(f"[dim][{ts}][/dim] [bold white on blue] B05-MASTER [/bold white on blue] {msg}{dur}", highlight=False)


def _load_sibling_module(module_alias: str, file_path: Path) -> ModuleType:
    if not file_path.exists():
        raise FileNotFoundError(f"Fail modul tidak ditemui: {file_path}")
    spec = importlib.util.spec_from_file_location(module_alias, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Gagal memuatkan spesifikasi modul daripada {file_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_alias] = mod
    spec.loader.exec_module(mod)
    return mod


def load_b05_configs() -> Dict[str, Any]:
    cfg: Dict[str, Any] = {
        "default_batch_count": 10,
        "min_batch_count": 1,
        "max_batch_count": 20,
        "llm_thinking_tokens": 6000,
        "max_db_size_mb": 30.0,
        "max_runner_minutes": 36,
        "cleanup_master_after_upload": True,
        "manifest_filename": "B05_active_manifest.json",
        "db_file_prefix": "B05_reddit_archive",
        "mandatory_credit_line": "Visual Archive by Braderdin Studio",
        "blocked_public_terms": [
            "ai", "a.i.", "artificial intelligence", "ai generated", "ai-generated",
            "machine learning", "neural", "flux", "stable diffusion", "midjourney",
            "lora", "gguf", "prompt", "text-to-image", "t2i",
        ],
    }

    for path in (POLICY_TXT_PATH, GUARDRAILS_TXT_PATH):
        if not path.exists():
            continue
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k_raw, v_raw = line.split("=", 1)
            k = k_raw.strip().upper()
            v = v_raw.strip()
            if k == "DEFAULT_BATCH_COUNT":
                cfg["default_batch_count"] = int(v)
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
            elif k == "CLEANUP_MASTER_AFTER_UPLOAD":
                cfg["cleanup_master_after_upload"] = v.lower() in ("1", "true", "yes")
            elif k == "MANIFEST_FILENAME":
                cfg["manifest_filename"] = v
            elif k == "DB_FILE_PREFIX":
                cfg["db_file_prefix"] = v
            elif k == "MANDATORY_CREDIT_LINE":
                cfg["mandatory_credit_line"] = v
            elif k == "BLOCKED_PUBLIC_TERMS":
                cfg["blocked_public_terms"] = [t.strip().lower() for t in v.split(",") if t.strip()]
    return cfg


def detect_myt_schedule_slot(dt_myt: datetime) -> str:
    """Mengenal pasti slot jadual 4x sehari MYT (00:05, 03:05, 06:05, 12:05 MYT)."""
    if os.getenv("GITHUB_EVENT_NAME") == "workflow_dispatch":
        return f"MANUAL_DISPATCH_{dt_myt.strftime('%H:%M_MYT')}"
    if os.getenv("GITHUB_ACTIONS") != "true":
        return f"LOCAL_RUN_{dt_myt.strftime('%H:%M_MYT')}"
    hr = dt_myt.hour
    if hr == 0:
        return "CRON_00:05_MYT"
    if hr == 3:
        return "CRON_03:05_MYT"
    if hr == 6:
        return "CRON_06:05_MYT"
    if hr == 12:
        return "CRON_12:05_MYT"
    return f"CRON_{dt_myt.strftime('%H:%M_MYT')}"


class B05ArchiveDatabaseManager:
    """Pengurus SQLite tunggal B05: 4 jadual (11-15 kolum), auto-split 30 MB + manifest JSON."""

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
                data: Dict[str, Any] = json.loads(self.manifest_path.read_text(encoding="utf-8"))
                self.shard_number = max(1, int(data.get("shard_number", 1)))
                self.active_db_name = str(data.get("active_db") or f"{self.db_prefix}_{self.shard_number:03d}.db")
                return
            except Exception:
                pass
        self._write_manifest()

    def _write_manifest(self) -> None:
        active_path = self.db_dir / self.active_db_name
        size_mb = round(active_path.stat().st_size / (1024 * 1024), 3) if active_path.exists() else 0.0
        manifest_payload: Dict[str, Any] = {
            "engine": "B05",
            "active_db": self.active_db_name,
            "shard_number": self.shard_number,
            "max_size_mb": round(self.max_size_bytes / (1024 * 1024), 1),
            "current_size_mb": size_mb,
            "updated_at_utc": now_utc().isoformat(),
        }
        self.manifest_path.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")

    def _migrate_existing_schema(self, conn: sqlite3.Connection) -> None:
        """Menambah kolum baharu pada .db sedia ada tanpa memadam rekod lama (had <= 20 kolum/jadual)."""
        migrations: Dict[str, List[Tuple[str, str]]] = {
            "b05_run_sessions": [
                ("db_shard_name", "TEXT DEFAULT 'B05_reddit_archive_001.db'"),
                ("llm_model_used", "TEXT DEFAULT 'Qwen3.5-4B-Q4_K_M'"),
                ("t2i_model_used", "TEXT DEFAULT 'flux-2-klein-4b-Q4_K_M'"),
            ],
            "b05_source_ledger": [
                ("source_language", "TEXT DEFAULT 'en'"),
                ("redis_ttl_days", "INTEGER DEFAULT 180"),
            ],
            "b05_master_assets": [
                ("dpi", "INTEGER DEFAULT 300"),
                ("color_mode", "TEXT DEFAULT 'RGB'"),
                ("file_format", "TEXT DEFAULT 'PNG'"),
                ("credit_line", "TEXT DEFAULT 'Visual Archive by Braderdin Studio'"),
                ("created_at_utc", "TEXT DEFAULT ''"),
            ],
            "b05_cloud_pointers": [
                ("telegram_file_name", "TEXT DEFAULT ''"),
                ("telegram_bot_alias", "TEXT DEFAULT '@studio_stock_engine_bot'"),
                ("vector_account_used", "TEXT DEFAULT 'upstash_vector_default'"),
                ("asset_status", "TEXT DEFAULT 'VERIFIED_ARCHIVED'"),
                ("downstream_ready", "INTEGER DEFAULT 1"),
            ],
        }
        for tbl_name, cols_to_add in migrations.items():
            cur = conn.execute(f"PRAGMA table_info({tbl_name});")
            existing_cols = {row[1] for row in cur.fetchall()}
            for col_name, col_def in cols_to_add:
                if col_name not in existing_cols:
                    conn.execute(f"ALTER TABLE {tbl_name} ADD COLUMN {col_name} {col_def};")

        conn.execute(
            """
            UPDATE b05_cloud_pointers
               SET telegram_file_name = asset_id || '_master_300dpi.png'
             WHERE telegram_file_name IS NULL OR telegram_file_name = '';
            """
        )
        conn.execute(
            """
            UPDATE b05_master_assets
               SET created_at_utc = COALESCE(
                   (SELECT archived_at_utc FROM b05_cloud_pointers p WHERE p.asset_id = b05_master_assets.asset_id),
                   ''
               )
             WHERE created_at_utc IS NULL OR created_at_utc = '';
            """
        )

    def _init_schema(self, conn: sqlite3.Connection) -> None:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")

        # Jadual 1 (14 kolum <= 20): Rekod sesi larian B05
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS b05_run_sessions (
                run_id TEXT PRIMARY KEY,
                started_at_utc TEXT NOT NULL,
                finished_at_utc TEXT,
                myt_slot_label TEXT,
                environment TEXT,
                backend_used TEXT,
                db_shard_name TEXT,
                llm_model_used TEXT,
                t2i_model_used TEXT,
                requested_count INTEGER,
                completed_count INTEGER,
                failed_count INTEGER,
                total_elapsed_sec REAL,
                status TEXT
            );
            """
        )

        # Jadual 2 (14 kolum <= 20): Rekod sumber tuaian + kunci & akaun Redis 180 hari
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS b05_source_ledger (
                source_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                platform TEXT,
                subreddit_or_feed TEXT,
                external_post_id TEXT,
                source_url TEXT,
                source_url_hash TEXT,
                source_language TEXT,
                raw_excerpt_1400 TEXT,
                vlm_full_ocr_notes TEXT,
                redis_dedup_key TEXT,
                redis_account_used TEXT,
                redis_ttl_days INTEGER,
                harvested_at_utc TEXT
            );
            """
        )

        # Jadual 3 (20 kolum <= 20): Katalog induk aset visual & metadata 100% Bahasa Inggeris
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS b05_master_assets (
                asset_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                source_id TEXT,
                title_en TEXT,
                description_en TEXT,
                hashtags_en TEXT,
                final_prompt_en TEXT,
                art_medium_style TEXT,
                lora_used TEXT,
                aspect_ratio TEXT,
                pixel_dimensions TEXT,
                megapixels REAL,
                dpi INTEGER,
                color_mode TEXT,
                file_format TEXT,
                file_size_mb REAL,
                sha256_hash TEXT,
                phash_hex TEXT,
                credit_line TEXT,
                created_at_utc TEXT
            );
            """
        )

        # Jadual 4 (17 kolum <= 20): Penunjuk storan awan (Telegram, Redis & Vector + status read-only)
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS b05_cloud_pointers (
                pointer_id TEXT PRIMARY KEY,
                asset_id TEXT NOT NULL,
                prompt_id TEXT,
                telegram_channel_id TEXT,
                telegram_message_id TEXT,
                telegram_file_id TEXT,
                telegram_file_name TEXT,
                telegram_bot_alias TEXT,
                redis_meta_key TEXT,
                redis_account_used TEXT,
                vector_namespace TEXT,
                vector_doc_id TEXT,
                vector_account_used TEXT,
                vector_expires_at_utc TEXT,
                asset_status TEXT,
                downstream_ready INTEGER,
                archived_at_utc TEXT
            );
            """
        )
        self._migrate_existing_schema(conn)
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
            if sidecar.exists():
                sidecar.unlink(missing_ok=True)

    def ensure_under_30mb_limit(self) -> None:
        """Menyemak saiz .db aktif; jika >= 30 MB, splitkan ke _002.db, _003.db dan kemaskini JSON."""
        db_path = self.db_dir / self.active_db_name
        if not db_path.exists():
            return
        if db_path.stat().st_size >= self.max_size_bytes:
            old_name = self.active_db_name
            self._close_and_checkpoint()
            self.shard_number += 1
            self.active_db_name = f"{self.db_prefix}_{self.shard_number:03d}.db"
            log_b05(f"AUTO-SPLIT 30MB: {old_name} mencapai had -> membuka shard baharu {self.active_db_name}")
            self._open_active_db()

    def upsert_run_session(self, row: Dict[str, Any]) -> None:
        self.ensure_under_30mb_limit()
        if self.conn is None:
            self._open_active_db()
        assert self.conn is not None
        self.conn.execute(
            """
            INSERT OR REPLACE INTO b05_run_sessions (
                run_id, started_at_utc, finished_at_utc, myt_slot_label, environment,
                backend_used, db_shard_name, llm_model_used, t2i_model_used,
                requested_count, completed_count, failed_count,
                total_elapsed_sec, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                row["run_id"],
                row["started_at_utc"],
                row.get("finished_at_utc", ""),
                row.get("myt_slot_label", ""),
                row.get("environment", ""),
                row.get("backend_used", ""),
                self.active_db_name,
                row.get("llm_model_used", "Qwen3.5-4B-Q4_K_M"),
                row.get("t2i_model_used", "flux-2-klein-4b-Q4_K_M"),
                int(row.get("requested_count", 0)),
                int(row.get("completed_count", 0)),
                int(row.get("failed_count", 0)),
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
            INSERT OR IGNORE INTO b05_source_ledger (
                source_id, run_id, platform, subreddit_or_feed, external_post_id,
                source_url, source_url_hash, source_language, raw_excerpt_1400,
                vlm_full_ocr_notes, redis_dedup_key, redis_account_used,
                redis_ttl_days, harvested_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                src["source_id"],
                run_id,
                src.get("platform", ""),
                src.get("subreddit_or_feed", ""),
                src.get("external_post_id", ""),
                src.get("source_url", ""),
                src.get("source_url_hash", ""),
                "en",
                src.get("raw_excerpt_1400", ""),
                src.get("vlm_full_ocr_notes", ""),
                src.get("redis_dedup_key", ""),
                src.get("redis_account_used", ""),
                int(src.get("redis_ttl_days", 180)),
                src.get("harvested_at_utc", now_utc().isoformat()),
            ),
        )
        self.conn.commit()
        self._write_manifest()

    def insert_published_asset(self, run_id: str, pub: Dict[str, Any]) -> None:
        self.ensure_under_30mb_limit()
        if self.conn is None:
            self._open_active_db()
        assert self.conn is not None

        asset_id = pub["asset_id"]
        archived_ts = str(pub.get("archived_at_utc") or now_utc().isoformat())
        self.conn.execute(
            """
            INSERT OR REPLACE INTO b05_master_assets (
                asset_id, run_id, source_id, title_en, description_en,
                hashtags_en, final_prompt_en, art_medium_style, lora_used,
                aspect_ratio, pixel_dimensions, megapixels, dpi, color_mode,
                file_format, file_size_mb, sha256_hash, phash_hex,
                credit_line, created_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                asset_id,
                run_id,
                pub.get("source_id", ""),
                pub.get("title_en", ""),
                pub.get("description_en", ""),
                pub.get("hashtags_en", ""),
                pub.get("final_prompt_en", ""),
                pub.get("art_medium_style", ""),
                pub.get("lora_used", "NONE"),
                pub.get("aspect_ratio", ""),
                pub.get("pixel_dimensions", ""),
                float(pub.get("megapixels", 0.0)),
                int(pub.get("dpi", 300)),
                str(pub.get("color_mode", "RGB")),
                str(pub.get("file_format", "PNG")),
                float(pub.get("file_size_mb", 0.0)),
                pub.get("sha256_hash", ""),
                pub.get("phash_hex", ""),
                str(pub.get("credit_line", "Visual Archive by Braderdin Studio")),
                archived_ts,
            ),
        )

        tg: Dict[str, Any] = pub.get("telegram", {})
        rd: Dict[str, Any] = pub.get("redis", {})
        vc: Dict[str, Any] = pub.get("vector", {})
        pointer_id = f"ptr_{asset_id}"

        self.conn.execute(
            """
            INSERT OR REPLACE INTO b05_cloud_pointers (
                pointer_id, asset_id, prompt_id, telegram_channel_id,
                telegram_message_id, telegram_file_id, telegram_file_name,
                telegram_bot_alias, redis_meta_key, redis_account_used,
                vector_namespace, vector_doc_id, vector_account_used,
                vector_expires_at_utc, asset_status, downstream_ready,
                archived_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                pointer_id,
                asset_id,
                pub.get("prompt_id", ""),
                str(tg.get("channel_id", "")),
                str(tg.get("message_id", "")),
                str(tg.get("file_id", "")),
                str(tg.get("file_name") or f"{asset_id}_master_300dpi.png"),
                str(tg.get("bot_alias") or "@studio_stock_engine_bot"),
                str(rd.get("redis_meta_key", "")),
                str(rd.get("redis_account_used", "")),
                str(vc.get("vector_namespace", "")),
                str(vc.get("vector_doc_id", "")),
                str(vc.get("vector_account_used", "")),
                str(vc.get("vector_expires_at_utc", "")),
                str(pub.get("asset_status", "VERIFIED_ARCHIVED")),
                int(pub.get("downstream_ready", 1)),
                archived_ts,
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


def run_b05_master_pipeline(
    batch_count: Optional[int] = None,
    backend: str = "HF_SPACE_API",
    thinking_tokens: Optional[int] = None,
    gemini_preview: bool = False,
    skip_telegram: bool = False,
) -> Dict[str, Any]:
    """Menjalankan enjin induk B05 secara penuh (Fasa 1 Kelompok + Fasa 2 Streaming 1-by-1)."""
    t_start = time.perf_counter()
    cfg = load_b05_configs()

    req_count = batch_count if batch_count is not None else int(cfg["default_batch_count"])
    req_count = max(int(cfg["min_batch_count"]), min(int(cfg["max_batch_count"]), int(req_count)))
    think_tok = int(thinking_tokens) if thinking_tokens is not None else int(cfg["llm_thinking_tokens"])
    think_tok = max(5000, min(6500, think_tok))
    max_runner_sec = float(int(cfg["max_runner_minutes"]) * 60)

    dt_utc = now_utc()
    dt_myt = now_myt()
    env_name = "GITHUB_ACTIONS" if os.getenv("GITHUB_ACTIONS") == "true" else "WSL_LOCAL"
    myt_slot = detect_myt_schedule_slot(dt_myt)
    run_id = f"b05_{dt_utc.strftime('%Y%m%d_%H%M%S')}"

    console.print(
        Panel.fit(
            f"[bold cyan]STUDIO-STOCK-ENGINE :: ENJIN INDUK B05 (LIVE-ENGINE-REDDIT)[/bold cyan]\n"
            f"Run ID: [bold]{run_id}[/bold] | Slot: [bold yellow]{myt_slot}[/bold yellow] | "
            f"Persekitaran: [bold]{env_name}[/bold]\n"
            f"Sasaran Gambar: [bold green]{req_count}[/bold green] | Backend: [bold]{backend}[/bold] | "
            f"Flag --gemini: [bold]{gemini_preview}[/bold]",
            border_style="cyan",
        )
    )

    b01_mod = _load_sibling_module("b01_harvester", ENGINE_DIR / "B01_reddit_source_harvester.py")
    b02_mod = _load_sibling_module("b02_synthesizer", ENGINE_DIR / "B02_english_prompt_synthesizer.py")
    b03_mod = _load_sibling_module("b03_renderer", ENGINE_DIR / "B03_visual_render_upscaler.py")
    b04_mod = _load_sibling_module("b04_publisher", ENGINE_DIR / "B04_curator_telegram_publisher.py")

    db_mgr = B05ArchiveDatabaseManager(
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
        "backend_used": backend,
        "requested_count": req_count,
        "completed_count": 0,
        "failed_count": 0,
        "total_elapsed_sec": 0.0,
        "status": "RUNNING",
    }
    db_mgr.upsert_run_session(session_row)

    completed_assets: List[Dict[str, Any]] = []
    errors_log: List[Dict[str, str]] = []

    try:
        # ======================================================================
        # FASA 1: TUAIAN SUMBER UNIK (B01) & SINTESIS KELOMPOK PROMPT EN (B02)
        # ======================================================================
        target_sources = max(2, min(10, (req_count + 1) // 2))
        log_b05(f"FASA 1A: Menjalankan B01 tuaian sumber unik (sasaran={target_sources}, sekatan Redis 180 hari)...")
        b01_res: Dict[str, Any] = b01_mod.harvest_unique_sources(
            target_sources=target_sources,
            use_vlm_ocr=True,
            max_vlm_checks=min(2, target_sources),
            mark_redis=True,
        )
        sources_list: List[Dict[str, Any]] = b01_res.get("sources", [])
        if not sources_list:
            raise RuntimeError("B01 gagal memperoleh sebarang sumber baharu.")

        for src in sources_list:
            db_mgr.insert_source_row(run_id, src)

        log_b05(f"FASA 1B: Menjalankan B02 sintesis {req_count} prompt Bahasa Inggeris ({think_tok} thinking tokens)...")
        b02_res: Dict[str, Any] = b02_mod.synthesize_english_prompts(
            batch_count=req_count,
            b01_bundle=b01_res,
            thinking_max_tokens=think_tok,
        )
        candidates: List[Dict[str, Any]] = b02_res.get("candidates", [])
        if not candidates:
            raise RuntimeError("B02 gagal menjana calon prompt Bahasa Inggeris.")

        # ======================================================================
        # FASA 2: ALIRAN STREAMING BERTINDIH ("SIAP 1 GAMBAR -> TERUS MUAT NAIK")
        # B04 (VLM + Telegram + Jeda 3.5s) berjalan selari semasa B03 menjana imej seterusnya
        # ======================================================================
        log_b05(f"FASA 2: Memulakan aliran streaming bertindih untuk {len(candidates)} calon visual...")

        def _harvest_pending_b04(
            task_tuple: Optional[Tuple[int, Dict[str, Any], Future[Dict[str, Any]]]],
        ) -> None:
            if task_tuple is None:
                return
            p_idx, p_cand, p_fut = task_tuple
            try:
                published: Dict[str, Any] = p_fut.result()
                db_mgr.insert_published_asset(run_id, published)
                completed_assets.append(published)

                session_row["completed_count"] = len(completed_assets)
                session_row["total_elapsed_sec"] = round(time.perf_counter() - t_start, 2)
                db_mgr.upsert_run_session(session_row)

                if bool(cfg["cleanup_master_after_upload"]):
                    master_file = Path(str(published.get("master_image_path") or ""))
                    if master_file.exists():
                        master_file.unlink(missing_ok=True)
            except Exception as pub_exc:
                err_msg = f"Item {p_idx} ({p_cand.get('prompt_id')}): {pub_exc}"
                errors_log.append({"item": str(p_idx), "error": str(pub_exc)})
                log_b05(f"[bold red]RALAT ARKIB B04:[/bold red] {err_msg}")
                session_row["failed_count"] = len(errors_log)
                db_mgr.upsert_run_session(session_row)

        pending_b04: Optional[Tuple[int, Dict[str, Any], Future[Dict[str, Any]]]] = None
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="b04_stream") as b04_pool:
            for idx, cand in enumerate(candidates, start=1):
                elapsed_now = time.perf_counter() - t_start
                if elapsed_now >= max_runner_sec:
                    log_b05(
                        f"PENGAWAL MASA: Masa larian mencapai {elapsed_now:.1f}s (had {max_runner_sec:.0f}s). "
                        f"Berhenti secara selamat sebelum timeout runner."
                    )
                    break

                log_b05(f"--- Kitaran Gambar [{idx}/{len(candidates)}] ({cand['aspect_ratio']} | {cand['concept_title_en']}) ---")
                try:
                    rendered: Dict[str, Any] = b03_mod.render_and_upscale_candidate(
                        candidate=cand,
                        backend=backend,
                        gemini_preview=gemini_preview,
                    )
                    # Tuai hasil B04 gambar terdahulu & rekod ke SQLite sebelum hantar tugas B04 baharu
                    _harvest_pending_b04(pending_b04)
                    pending_b04 = None

                    fut_b04: Future[Dict[str, Any]] = b04_pool.submit(
                        b04_mod.curate_and_publish_asset,
                        asset_info=rendered,
                        skip_telegram=skip_telegram,
                    )
                    pending_b04 = (idx, cand, fut_b04)

                except Exception as item_exc:
                    err_msg = f"Item {idx} ({cand.get('prompt_id')}): {item_exc}"
                    errors_log.append({"item": str(idx), "error": str(item_exc)})
                    log_b05(f"[bold red]RALAT RENDER B03:[/bold red] {err_msg}")
                    session_row["failed_count"] = len(errors_log)
                    db_mgr.upsert_run_session(session_row)

            # Selesaikan & rekod gambar terakhir yang sedang dimuat naik di latar belakang
            _harvest_pending_b04(pending_b04)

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
            "assets_summary": [
                {
                    "asset_id": a["asset_id"],
                    "title_en": a["title_en"],
                    "aspect_ratio": a["aspect_ratio"],
                    "pixel_dimensions": a["pixel_dimensions"],
                    "megapixels": a["megapixels"],
                    "file_size_mb": a["file_size_mb"],
                    "telegram_message_id": a.get("telegram", {}).get("message_id", ""),
                    "redis_meta_key": a.get("redis", {}).get("redis_meta_key", ""),
                    "redis_account_used": a.get("redis", {}).get("redis_account_used", ""),
                    "gemini_preview_path": a.get("gemini_preview_path", ""),
                }
                for a in completed_assets
            ],
            "errors": errors_log,
        }
        TEMP_DIR.mkdir(parents=True, exist_ok=True)
        REPORT_JSON_PATH.write_text(json.dumps(report_payload, indent=2, ensure_ascii=False), encoding="utf-8")

        summary_tbl = Table(title=f"Ringkasan Larian Enjin Induk B05 ({run_id})", border_style="green")
        summary_tbl.add_column("Asset ID", style="bold cyan")
        summary_tbl.add_column("Tajuk Karya (100% EN)", style="green")
        summary_tbl.add_column("Ratio / Dimensi", style="yellow")
        summary_tbl.add_column("Telegram Msg", style="magenta")
        summary_tbl.add_column("DB Aktif", style="white")
        for a in completed_assets:
            summary_tbl.add_row(
                a["asset_id"],
                a["title_en"],
                f"{a['aspect_ratio']} | {a['pixel_dimensions']} ({a['megapixels']} MP)",
                str(a.get("telegram", {}).get("message_id") or "OK"),
                str(manifest_state.get("active_db", "")),
            )
        console.print(summary_tbl)
        log_b05(
            f"SELESAI PENUH: {len(completed_assets)}/{req_count} aset direkod ke {manifest_state.get('active_db')}",
            elapsed=total_sec,
        )
        return report_payload

    except Exception as fatal_exc:
        total_sec = round(time.perf_counter() - t_start, 2)
        session_row.update(
            {
                "finished_at_utc": now_utc().isoformat(),
                "failed_count": len(errors_log) + 1,
                "total_elapsed_sec": total_sec,
                "status": f"ERROR: {str(fatal_exc)[:120]}",
            }
        )
        db_mgr.upsert_run_session(session_row)
        db_mgr.finalize()
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="B05: Master Scenic & Fine Art Production Engine (Reddit/Open Art -> Telegram -> SQLite)")
    parser.add_argument("--count", type=int, default=None, help="Bilangan gambar T2I untuk dijana (1-20; lalai 10).")
    parser.add_argument("--backend", type=str, default="HF_SPACE_API", help="HF_SPACE_API atau LOCAL_CPU")
    parser.add_argument("--thinking-tokens", type=int, default=6000, help="Had token berfikir LLM (5000-6500).")
    parser.add_argument("--gemini", action="store_true", help="Simpan salinan mampatan ringan di temp/ untuk semakan Gemini (tempatan sahaja).")
    parser.add_argument("--skip-telegram", action="store_true", help="Uji tanpa memuat naik ke Telegram.")
    args = parser.parse_args()

    run_b05_master_pipeline(
        batch_count=args.count,
        backend=args.backend,
        thinking_tokens=args.thinking_tokens,
        gemini_preview=args.gemini,
        skip_telegram=args.skip_telegram,
    )
