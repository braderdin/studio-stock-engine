#!/usr/bin/env python3
"""
C01_b05_catalog_telegram_fetcher.py
Membaca katalog aset B05 dalam mod READ-ONLY (?mode=ro), menapis pendua melalui
pangkalan data C04 (auto-split 30 MB) serta Upstash Redis (A01), dan memuat turun
fail induk PNG dari saluran Telegram dengan pengesahan SHA-256.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import sqlite3
import sys
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv
from rich.console import Console

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv(PROJECT_ROOT / ".env.local")

DATA_C04_DIR = PROJECT_ROOT / "data" / "C04"
MANIFEST_PATH = DATA_C04_DIR / "C04_active_manifest.json"
POLICY_PATH = Path(__file__).resolve().parent / "prompts" / "C04_shutterstock_policy.txt"
TEMP_DIR = PROJECT_ROOT / "temp"

console = Console()


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def log_c01(msg: str) -> None:
    ts = now_utc().strftime("%Y-%m-%d %H:%M:%S")
    console.print(f"[dim]{ts}[/dim] [bold cyan]C01-CATALOG[/bold cyan] {msg}")


def load_c04_policy() -> Dict[str, str]:
    cfg: Dict[str, str] = {
        "DEFAULT_BATCH_COUNT": "15",
        "MIN_BATCH_COUNT": "10",
        "MAX_BATCH_COUNT": "20",
        "MAX_RUNNER_MINUTES": "55",
        "DB_SHARD_MAX_MB": "30.0",
        "SOURCE_DB_READONLY_PATH": "data/B05/B05_reddit_archive_001.db",
        "JPEG_QUALITY": "96",
        "TARGET_DPI": "300",
        "MIN_MEGAPIXELS": "4.0",
        "DESC_MIN_CHARS": "110",
        "DESC_MAX_CHARS": "198",
        "KEYWORDS_MIN": "30",
        "KEYWORDS_MAX": "42",
        "FTPS_UPLOAD_DELAY_SEC": "3.5",
        "REDIS_DEDUP_PREFIX": "sse:c04:ss:uploaded:",
        "REDIS_DEDUP_TTL_DAYS": "3650",
        "CREDIT_LINE_EN": "Visual Archive by Braderdin Studio",
    }
    if POLICY_PATH.exists():
        for raw_line in POLICY_PATH.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            cfg[k.strip()] = v.strip()
    return cfg


class C04LedgerManager:
    """Pengurus SQLite baca/tulis C04 dengan pecahan automatik 30.0 MB."""

    def __init__(self, max_size_mb: float = 30.0) -> None:
        DATA_C04_DIR.mkdir(parents=True, exist_ok=True)
        self.max_size_mb = float(max_size_mb)
        self.active_db_path, self.shard_number = self._resolve_active_shard()
        self._ensure_schema(self.active_db_path)
        self._update_manifest()

    def _resolve_active_shard(self) -> Tuple[Path, int]:
        shard_num = 1
        if MANIFEST_PATH.exists():
            try:
                data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
                shard_num = max(1, int(data.get("shard_number", 1)))
            except Exception:
                shard_num = 1

        while True:
            candidate = DATA_C04_DIR / f"C04_shutterstock_archive_{shard_num:03d}.db"
            if candidate.exists():
                size_mb = candidate.stat().st_size / (1024 * 1024)
                if size_mb >= self.max_size_mb:
                    shard_num += 1
                    continue
            return candidate, shard_num

    def _ensure_schema(self, db_path: Path) -> None:
        conn = sqlite3.connect(str(db_path))
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS c04_upload_sessions (
                session_id TEXT PRIMARY KEY,
                started_at_utc TEXT NOT NULL,
                finished_at_utc TEXT,
                myt_slot_label TEXT,
                environment TEXT,
                requested_count INTEGER,
                uploaded_count INTEGER,
                skipped_count INTEGER,
                failed_count INTEGER,
                total_elapsed_sec REAL,
                db_shard_name TEXT,
                status TEXT
            );

            CREATE TABLE IF NOT EXISTS c04_shutterstock_submissions (
                submission_id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                b05_asset_id TEXT NOT NULL UNIQUE,
                b05_telegram_msg_id TEXT,
                b05_telegram_file_id TEXT,
                jpeg_filename TEXT NOT NULL,
                jpeg_sha256 TEXT,
                jpeg_size_mb REAL,
                pixel_dimensions TEXT,
                megapixels REAL,
                shutterstock_desc_en TEXT,
                shutterstock_keywords_csv TEXT,
                suggested_categories TEXT,
                ftps_remote_path TEXT,
                redis_dedup_key TEXT,
                redis_shard_used TEXT,
                b05_sha256 TEXT,
                tg_png_sha256 TEXT,
                phash_hex TEXT,
                uploaded_at_utc TEXT,
                submission_status TEXT DEFAULT 'FTPS_UPLOADED'
            );
            """
        )
        existing_cols = {
            row[1] for row in conn.execute("PRAGMA table_info(c04_shutterstock_submissions)").fetchall()
        }
        for col_name, col_type in (
            ("b05_sha256", "TEXT"),
            ("tg_png_sha256", "TEXT"),
            ("phash_hex", "TEXT"),
        ):
            if col_name not in existing_cols:
                conn.execute(f"ALTER TABLE c04_shutterstock_submissions ADD COLUMN {col_name} {col_type};")
        conn.commit()
        conn.close()

    def _update_manifest(self) -> None:
        size_mb = round(self.active_db_path.stat().st_size / (1024 * 1024), 4) if self.active_db_path.exists() else 0.0
        manifest = {
            "engine": "C04",
            "active_db": self.active_db_path.name,
            "shard_number": self.shard_number,
            "max_size_mb": self.max_size_mb,
            "current_size_mb": size_mb,
            "updated_at_utc": now_utc().isoformat(),
        }
        MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    def list_all_uploaded_fingerprints(self) -> Tuple[set[str], set[str]]:
        uploaded_ids: set[str] = set()
        uploaded_hashes: set[str] = set()
        for db_file in sorted(DATA_C04_DIR.glob("C04_shutterstock_archive_*.db")):
            try:
                conn = sqlite3.connect(f"file:{db_file.resolve()}?mode=ro", uri=True)
                cols = {
                    r[1] for r in conn.execute("PRAGMA table_info(c04_shutterstock_submissions)").fetchall()
                }
                sel_cols = ["b05_asset_id", "jpeg_sha256"]
                for extra in ("b05_sha256", "tg_png_sha256", "phash_hex"):
                    if extra in cols:
                        sel_cols.append(extra)
                rows = conn.execute(
                    f"SELECT {', '.join(sel_cols)} FROM c04_shutterstock_submissions "
                    "WHERE submission_status IN ('FTPS_UPLOADED', 'SUBMITTED')"
                ).fetchall()
                conn.close()
                for row in rows:
                    if row[0]:
                        uploaded_ids.add(str(row[0]).strip())
                    for val in row[1:]:
                        if val and str(val).strip():
                            uploaded_hashes.add(str(val).strip().lower())
            except Exception:
                continue
        return uploaded_ids, uploaded_hashes

    def list_all_uploaded_asset_ids(self) -> set[str]:
        ids, _ = self.list_all_uploaded_fingerprints()
        return ids

    def record_session_start(
        self,
        session_id: str,
        myt_slot_label: str,
        environment: str,
        requested_count: int,
    ) -> None:
        conn = sqlite3.connect(str(self.active_db_path))
        conn.execute(
            """
            INSERT OR REPLACE INTO c04_upload_sessions (
                session_id, started_at_utc, myt_slot_label, environment,
                requested_count, uploaded_count, skipped_count, failed_count,
                total_elapsed_sec, db_shard_name, status
            ) VALUES (?, ?, ?, ?, ?, 0, 0, 0, 0.0, ?, 'RUNNING')
            """,
            (session_id, now_utc().isoformat(), myt_slot_label, environment, requested_count, self.active_db_path.name),
        )
        conn.commit()
        conn.close()

    def record_submission(self, row: Dict[str, Any]) -> None:
        self.active_db_path, self.shard_number = self._resolve_active_shard()
        self._ensure_schema(self.active_db_path)
        conn = sqlite3.connect(str(self.active_db_path))
        conn.execute(
            """
            INSERT OR REPLACE INTO c04_shutterstock_submissions (
                submission_id, session_id, b05_asset_id, b05_telegram_msg_id,
                b05_telegram_file_id, jpeg_filename, jpeg_sha256, jpeg_size_mb,
                pixel_dimensions, megapixels, shutterstock_desc_en,
                shutterstock_keywords_csv, suggested_categories, ftps_remote_path,
                redis_dedup_key, redis_shard_used, b05_sha256, tg_png_sha256, phash_hex,
                uploaded_at_utc, submission_status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                row["submission_id"],
                row["session_id"],
                row["b05_asset_id"],
                row.get("b05_telegram_msg_id", ""),
                row.get("b05_telegram_file_id", ""),
                row["jpeg_filename"],
                row.get("jpeg_sha256", ""),
                float(row.get("jpeg_size_mb", 0.0)),
                row.get("pixel_dimensions", ""),
                float(row.get("megapixels", 0.0)),
                row.get("shutterstock_desc_en", ""),
                row.get("shutterstock_keywords_csv", ""),
                row.get("suggested_categories", ""),
                row.get("ftps_remote_path", ""),
                row.get("redis_dedup_key", ""),
                row.get("redis_shard_used", ""),
                row.get("b05_sha256", ""),
                row.get("tg_png_sha256", ""),
                row.get("phash_hex", ""),
                now_utc().isoformat(),
                row.get("submission_status", "FTPS_UPLOADED"),
            ),
        )
        conn.commit()
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        conn.close()
        self._update_manifest()

    def record_session_finish(
        self,
        session_id: str,
        uploaded_count: int,
        skipped_count: int,
        failed_count: int,
        total_elapsed_sec: float,
        status: str = "SUCCESS",
    ) -> None:
        conn = sqlite3.connect(str(self.active_db_path))
        conn.execute(
            """
            UPDATE c04_upload_sessions
               SET finished_at_utc = ?,
                   uploaded_count = ?,
                   skipped_count = ?,
                   failed_count = ?,
                   total_elapsed_sec = ?,
                   status = ?
             WHERE session_id = ?
            """,
            (
                now_utc().isoformat(),
                uploaded_count,
                skipped_count,
                failed_count,
                round(total_elapsed_sec, 2),
                status,
                session_id,
            ),
        )
        conn.commit()
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        conn.close()
        self._update_manifest()


def _resolve_telegram_bot_token() -> str:
    """Mengesan token bot secara pintar dari ENV (GitHub Actions) atau .env.local melalui A03."""
    try:
        a03 = importlib.import_module("core.A03_telegram_channel_storage")
        return str(a03.get_telegram_storage().bot_token).strip()
    except Exception:
        pass
    env_tok = os.getenv("SSE_TG_BOT_TOKEN", "").strip()
    if env_tok:
        return env_tok
    raw = os.getenv("TELEGRAM_ALL_KEY_JSON", "").strip()
    if raw:
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                bot_obj = parsed.get("bot")
                if isinstance(bot_obj, dict) and bot_obj.get("bot_token"):
                    return str(bot_obj["bot_token"]).strip()
        except Exception:
            pass
    return ""

def fetch_pending_b05_candidates(
    limit: int,
    ledger: C04LedgerManager,
    policy: Optional[Dict[str, str]] = None,
) -> List[Dict[str, Any]]:
    """Membaca semua shard B05 dalam mod READ-ONLY (?mode=ro) dan menapis aset baharu."""
    cfg = policy or load_c04_policy()
    min_mp = float(cfg.get("MIN_MEGAPIXELS", "4.0"))
    redis_prefix = cfg.get("REDIS_DEDUP_PREFIX", "sse:c04:ss:uploaded:")

    already_local, already_hashes = ledger.list_all_uploaded_fingerprints()
    r_mgr = None
    try:
        a01 = importlib.import_module("core.A01_redis_shard_manager")
        r_mgr = a01.get_redis_manager()
    except Exception:
        r_mgr = None

    b05_dir = PROJECT_ROOT / "data" / "B05"
    b05_dbs = sorted(b05_dir.glob("B05_reddit_archive_*.db"))
    if not b05_dbs:
        default_b05 = PROJECT_ROOT / cfg.get("SOURCE_DB_READONLY_PATH", "data/B05/B05_reddit_archive_001.db")
        if default_b05.exists():
            b05_dbs = [default_b05]

    candidates: List[Dict[str, Any]] = []
    for db_file in b05_dbs:
        ro_uri = f"file:{db_file.resolve()}?mode=ro"
        conn = sqlite3.connect(ro_uri, uri=True)
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT a.asset_id, a.title_en, a.description_en, a.hashtags_en,
                   a.final_prompt_en, a.art_medium_style, a.lora_used, a.aspect_ratio,
                   a.credit_line, a.pixel_dimensions, a.megapixels, a.sha256_hash, a.phash_hex,
                   p.telegram_channel_id, p.telegram_message_id, p.telegram_file_id
              FROM b05_master_assets a
              JOIN b05_cloud_pointers p ON p.asset_id = a.asset_id
             WHERE p.asset_status = 'VERIFIED_ARCHIVED'
               AND COALESCE(p.downstream_ready, 1) = 1
               AND COALESCE(a.megapixels, 0) >= ?
             ORDER BY a.created_at_utc ASC
            """,
            (min_mp,),
        ).fetchall()
        conn.close()

        for row in rows:
            aid = str(row["asset_id"]).strip()
            b05_sha = str(row["sha256_hash"] or "").strip().lower()
            b05_phash = str(row["phash_hex"] or "").strip().lower()
            if aid in already_local:
                continue
            if (b05_sha and b05_sha in already_hashes) or (b05_phash and b05_phash in already_hashes):
                continue
            msg_id_raw = str(row["telegram_message_id"] or "").strip()
            if not msg_id_raw.isdigit():
                continue

            if r_mgr is not None:
                try:
                    ex = r_mgr.exists_key(key=f"{redis_prefix}{aid}")
                    if ex.get("ok") and int(ex.get("data") or 0) > 0:
                        continue
                    if b05_sha:
                        ex_sha = r_mgr.exists_key(key=f"{redis_prefix}sha:{b05_sha}")
                        if ex_sha.get("ok") and int(ex_sha.get("data") or 0) > 0:
                            continue
                except Exception:
                    pass

            item = dict(row)
            item["source_db_file"] = db_file.name
            candidates.append(item)
            if len(candidates) >= limit:
                return candidates

    return candidates


class TelethonBatchSession:
    """Pengurus muat turun pintar: Bot API HTTPS sebagai laluan utama (sifar FloodWait),
    dengan sandaran Telethon MTProto hanya jika fail > 19 MB."""

    def __init__(self) -> None:
        self._loop: Any = None
        self._client: Any = None
        self._mtproto_ready: bool = False
        self._entity_cache: Dict[str, Any] = {}
        self._tg_storage: Any = None

    def __enter__(self) -> "TelethonBatchSession":
        a03 = importlib.import_module("core.A03_telegram_channel_storage")
        self._tg_storage = a03.get_telegram_storage()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._client is not None and self._loop is not None:
            try:
                self._loop.run_until_complete(self._client.disconnect())
            except Exception:
                pass
        if self._loop is not None:
            try:
                self._loop.close()
            except Exception:
                pass

    def _ensure_mtproto(self) -> bool:
        if self._mtproto_ready:
            return True
        import asyncio
        from telethon import TelegramClient
        from telethon.sessions import MemorySession

        api_app = self._tg_storage.config.get("api_app", {})
        api_id = int(api_app.get("api_id") or 0)
        api_hash = str(api_app.get("api_hash") or "").strip()
        if not api_id or not api_hash:
            return False
        try:
            self._loop = asyncio.new_event_loop()
            self._client = TelegramClient(MemorySession(), api_id, api_hash, loop=self._loop)
            self._loop.run_until_complete(self._client.start(bot_token=self._tg_storage.bot_token))
            self._mtproto_ready = True
            return True
        except Exception as mt_exc:
            log_c01(f"Info: MTProto tidak tersedia ({mt_exc}).")
            return False

    def download_asset_png(self, asset_row: Dict[str, Any], dest_dir: Path = TEMP_DIR) -> Path:
        import time
        from PIL import Image

        dest_dir.mkdir(parents=True, exist_ok=True)
        aid = str(asset_row["asset_id"])
        file_id = str(asset_row.get("telegram_file_id") or "").strip()
        msg_id_str = str(asset_row.get("telegram_message_id") or "").strip()
        out_path = dest_dir / f"{aid}_master.png"

        last_err = "Tidak diketahui"
        for attempt in range(1, 4):
            out_path.unlink(missing_ok=True)
            try:
                if file_id:
                    res = self._tg_storage.download_by_file_id(
                        file_id=file_id,
                        dest_path=out_path,
                        expected_sha256=None,
                    )
                    if res.get("ok") and out_path.exists():
                        with Image.open(out_path) as im_chk:
                            im_chk.verify()
                        return out_path
                    last_err = str(res.get("error") or "Bot API gagal")
                else:
                    last_err = "telegram_file_id kosong"

                # Sandaran MTProto hanya jika Bot API gagal (cth: fail > 20 MB)
                if msg_id_str.isdigit() and self._ensure_mtproto():
                    chat_id_raw = str(asset_row.get("telegram_channel_id") or "").strip() or None
                    target = self._tg_storage.resolve_channel(
                        channel_alias="storage_01",
                        chat_id_override=chat_id_raw,
                    )
                    cid_key = str(target["chat_id"]).strip()
                    peer_id: Any = int(cid_key) if cid_key.lstrip("-").isdigit() else cid_key

                    async def _pull_mt() -> Optional[str]:
                        if cid_key not in self._entity_cache:
                            self._entity_cache[cid_key] = await self._client.get_input_entity(peer_id)
                        msg = await self._client.get_messages(self._entity_cache[cid_key], ids=int(msg_id_str))
                        if not msg or not getattr(msg, "media", None):
                            return None
                        saved = await self._client.download_media(msg, file=str(out_path))
                        return str(saved) if saved else None

                    saved_file = self._loop.run_until_complete(_pull_mt())
                    if saved_file and out_path.exists():
                        with Image.open(out_path) as im_chk:
                            im_chk.verify()
                        return out_path
            except Exception as exc:
                last_err = str(exc)

            if attempt < 3:
                time.sleep(2 * attempt)

        out_path.unlink(missing_ok=True)
        raise RuntimeError(f"Muat turun Telegram gagal untuk {aid}: {last_err}")

def download_master_png_from_telegram(
    asset_row: Dict[str, Any],
    dest_dir: Path = TEMP_DIR,
) -> Path:
    """Memuat turun satu aset melalui TelethonBatchSession."""
    with TelethonBatchSession() as session:
        return session.download_asset_png(asset_row, dest_dir=dest_dir)

if __name__ == "__main__":
    pol = load_c04_policy()
    mgr = C04LedgerManager(max_size_mb=float(pol["DB_SHARD_MAX_MB"]))
    pending = fetch_pending_b05_candidates(limit=20, ledger=mgr, policy=pol)
    log_c01(
        f"DB Aktif={mgr.active_db_path.name} | Calon B05 belum dimuat naik={len(pending)} aset"
    )
    for idx, c in enumerate(pending[:5], 1):
        log_c01(f"  [{idx}] {c['asset_id']} | {c['title_en']} | {c['pixel_dimensions']} ({c['megapixels']} MP)")
