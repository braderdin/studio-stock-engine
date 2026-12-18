#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE (LIVE_ENGINE_CREATIVE)
# MODUL : G06_creative_db_vector_store.py
# FUNGSI:
#   1. Mengurus pangkalan data SQLite khusus di `data/G_creative/` dengan
#      auto-split 30.0 MB (`G_creative_archive_001.db`, `002.db`, ...) dan
#      1 fail manifest JSON ringkas (`G_creative_manifest.json`).
#   2. Mengekalkan 4 jadual ringkas tetapi lengkap:
#      - g_run_sessions   : log setiap sesi larian
#      - g_source_ledger  : sumber www.shutterstock.com + hasil tapisan VLM
#      - g_master_assets  : aset siap (JPEG 100%, profil metadata, dimensi, MB)
#      - g_cloud_pointers : akaun Redis, akaun Vector & butiran storan Telegram
#                           untuk memudahkan aset ditarik semula nanti
#   3. Menyediakan helper Upstash Redis (A01) dan Vector Dense
#      `text-embedding-3-small` (A02) sebagai pengayaan konteks — BUKAN untuk
#      menyekat prom yang dijana oleh LLM.
# ==============================================================================

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENGINE_DIR = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DATA_CREATIVE_DIR = PROJECT_ROOT / "data" / "G_creative"
MANIFEST_PATH = DATA_CREATIVE_DIR / "G_creative_manifest.json"
POLICY_PATH = ENGINE_DIR / "prompts" / "G07_creative_policy.txt"


# [PENANDA FUNGSI: G06_01_UTILITI_DAN_POLISI]
def now_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_creative_policy(policy_path: Path = POLICY_PATH) -> Dict[str, str]:
    cfg: Dict[str, str] = {
        "DB_SHARD_MAX_MB": "30.0",
        "REDIS_KEY_PREFIX": "sse:g_creative:",
        "REDIS_WWW_SESSION_KEY": "sse:g01:ss_www:session_state",
        "REDIS_DEDUP_TTL_DAYS": "365",
        "VECTOR_NAMESPACE": "g_creative_styles",
        "VECTOR_ENRICH_TOP_K": "3",
    }
    if policy_path.exists():
        for raw_line in policy_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            cfg[k.strip()] = v.strip()
    return cfg


def compute_sha256_text(text: str) -> str:
    return hashlib.sha256(str(text or "").encode("utf-8")).hexdigest()


# [PENANDA FUNGSI: G06_02_PENGURUS_SQLITE_4_JADUAL_AUTO_SPLIT]
class CreativeDBManager:
    """Pengurus SQLite baca/tulis di data/G_creative/ dengan auto-split 30.0 MB."""

    def __init__(self, data_dir: Path = DATA_CREATIVE_DIR, max_size_mb: float = 30.0, read_only: bool = False) -> None:
        self.data_dir = data_dir
        self.manifest_path = data_dir / "G_creative_manifest.json"
        self.max_size_mb = float(max_size_mb)
        self.read_only = bool(read_only)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.active_db_path, self.shard_number = self._resolve_active_shard()
        if not self.read_only:
            self._ensure_schema(self.active_db_path)
            self._update_manifest()

    def _resolve_active_shard(self) -> Tuple[Path, int]:
        shard_num = 1
        if self.manifest_path.exists():
            try:
                data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
                shard_num = max(1, int(data.get("shard_number", 1)))
            except Exception:
                shard_num = 1

        while True:
            candidate = self.data_dir / f"G_creative_archive_{shard_num:03d}.db"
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
            CREATE TABLE IF NOT EXISTS g_run_sessions (
                run_id TEXT PRIMARY KEY,
                started_at_utc TEXT NOT NULL,
                finished_at_utc TEXT,
                theme_label TEXT,
                requested_count INTEGER DEFAULT 0,
                completed_count INTEGER DEFAULT 0,
                failed_count INTEGER DEFAULT 0,
                elapsed_sec REAL DEFAULT 0.0,
                db_shard_name TEXT,
                status TEXT DEFAULT 'RUNNING'
            );

            CREATE TABLE IF NOT EXISTS g_source_ledger (
                source_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                keyword TEXT,
                source_url TEXT,
                source_hash TEXT,
                vlm_full_notes TEXT,
                kept_greeting_text TEXT DEFAULT 'NONE',
                stripped_signmark TEXT DEFAULT 'NONE',
                has_realistic_human INTEGER DEFAULT 0,
                redis_dedup_key TEXT,
                redis_account_used TEXT,
                harvested_at_utc TEXT
            );

            CREATE TABLE IF NOT EXISTS g_master_assets (
                asset_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                source_id TEXT,
                theme TEXT,
                title_en TEXT,
                description_en TEXT,
                keywords_csv TEXT,
                final_prompt_en TEXT,
                lora_used TEXT DEFAULT 'NONE',
                upscaler_used TEXT,
                aspect_ratio TEXT,
                pixel_dimensions TEXT,
                megapixels REAL DEFAULT 0.0,
                file_size_mb REAL DEFAULT 0.0,
                jpeg_quality INTEGER DEFAULT 100,
                metadata_profile_id TEXT,
                sha256_hash TEXT,
                created_at_utc TEXT
            );

            CREATE TABLE IF NOT EXISTS g_cloud_pointers (
                pointer_id TEXT PRIMARY KEY,
                asset_id TEXT NOT NULL,
                telegram_channel_id TEXT,
                telegram_message_id TEXT,
                telegram_file_id TEXT,
                telegram_file_name TEXT DEFAULT '',
                telegram_bot_alias TEXT DEFAULT '@studio_stock_engine_bot',
                redis_meta_key TEXT,
                redis_account_used TEXT,
                vector_namespace TEXT,
                vector_doc_id TEXT,
                vector_account_used TEXT,
                asset_status TEXT DEFAULT 'VERIFIED_ARCHIVED',
                ss_review_status TEXT DEFAULT 'PENDING_SUBMIT',
                ss_reject_reason TEXT DEFAULT '',
                archived_at_utc TEXT
            );
            """
        )
        conn.commit()
        conn.close()

    def _update_manifest(self) -> None:
        size_mb = (
            round(self.active_db_path.stat().st_size / (1024 * 1024), 4)
            if self.active_db_path.exists()
            else 0.0
        )
        shards = sorted(p.name for p in self.data_dir.glob("G_creative_archive_*.db"))
        manifest = {
            "engine": "live_engine_creative",
            "active_db": self.active_db_path.name,
            "shard_number": self.shard_number,
            "max_size_mb": self.max_size_mb,
            "current_size_mb": size_mb,
            "total_shards": len(shards),
            "shards": shards,
            "updated_at_utc": now_utc_iso(),
        }
        self.manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    def _rotate_if_needed(self) -> None:
        self.active_db_path, self.shard_number = self._resolve_active_shard()
        self._ensure_schema(self.active_db_path)

    def record_run_start(self, run_id: str, theme_label: str, requested_count: int) -> None:
        self._rotate_if_needed()
        conn = sqlite3.connect(str(self.active_db_path))
        conn.execute(
            """
            INSERT OR REPLACE INTO g_run_sessions (
                run_id, started_at_utc, theme_label, requested_count, db_shard_name, status
            ) VALUES (?, ?, ?, ?, ?, 'RUNNING')
            """,
            (run_id, now_utc_iso(), theme_label, int(requested_count), self.active_db_path.name),
        )
        conn.commit()
        conn.close()
        self._update_manifest()

    def record_run_finish(
        self,
        run_id: str,
        completed_count: int,
        failed_count: int,
        elapsed_sec: float,
        status: str = "SUCCESS",
    ) -> None:
        conn = sqlite3.connect(str(self.active_db_path))
        conn.execute(
            """
            UPDATE g_run_sessions
               SET finished_at_utc = ?,
                   completed_count = ?,
                   failed_count = ?,
                   elapsed_sec = ?,
                   status = ?
             WHERE run_id = ?
            """,
            (now_utc_iso(), int(completed_count), int(failed_count), round(float(elapsed_sec), 2), status, run_id),
        )
        conn.commit()
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        conn.close()
        self._update_manifest()

    def record_source(self, row: Dict[str, Any]) -> None:
        self._rotate_if_needed()
        conn = sqlite3.connect(str(self.active_db_path))
        conn.execute(
            """
            INSERT OR REPLACE INTO g_source_ledger (
                source_id, run_id, keyword, source_url, source_hash,
                vlm_full_notes, kept_greeting_text, stripped_signmark,
                has_realistic_human, redis_dedup_key, redis_account_used, harvested_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                row["source_id"],
                row["run_id"],
                row.get("keyword", ""),
                row.get("source_url", ""),
                row.get("source_hash", ""),
                row.get("vlm_full_notes", ""),
                row.get("kept_greeting_text", "NONE"),
                row.get("stripped_signmark", "NONE"),
                1 if row.get("has_realistic_human") else 0,
                row.get("redis_dedup_key", ""),
                row.get("redis_account_used", ""),
                row.get("harvested_at_utc") or now_utc_iso(),
            ),
        )
        conn.commit()
        conn.close()
        self._update_manifest()

    def record_master_asset(self, row: Dict[str, Any]) -> None:
        self._rotate_if_needed()
        conn = sqlite3.connect(str(self.active_db_path))
        conn.execute(
            """
            INSERT OR REPLACE INTO g_master_assets (
                asset_id, run_id, source_id, theme, title_en, description_en,
                keywords_csv, final_prompt_en, lora_used, upscaler_used,
                aspect_ratio, pixel_dimensions, megapixels, file_size_mb,
                jpeg_quality, metadata_profile_id, sha256_hash, created_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                row["asset_id"],
                row["run_id"],
                row.get("source_id", ""),
                row.get("theme", ""),
                row.get("title_en", ""),
                row.get("description_en", ""),
                row.get("keywords_csv", ""),
                row.get("final_prompt_en", ""),
                row.get("lora_used", "NONE"),
                row.get("upscaler_used", ""),
                row.get("aspect_ratio", ""),
                row.get("pixel_dimensions", ""),
                float(row.get("megapixels", 0.0)),
                float(row.get("file_size_mb", 0.0)),
                int(row.get("jpeg_quality", 100)),
                row.get("metadata_profile_id", ""),
                row.get("sha256_hash", ""),
                row.get("created_at_utc") or now_utc_iso(),
            ),
        )
        conn.commit()
        conn.close()
        self._update_manifest()

    def record_cloud_pointer(self, row: Dict[str, Any]) -> None:
        self._rotate_if_needed()
        conn = sqlite3.connect(str(self.active_db_path))
        conn.execute(
            """
            INSERT OR REPLACE INTO g_cloud_pointers (
                pointer_id, asset_id, telegram_channel_id, telegram_message_id,
                telegram_file_id, telegram_file_name, telegram_bot_alias,
                redis_meta_key, redis_account_used, vector_namespace,
                vector_doc_id, vector_account_used, asset_status,
                ss_review_status, ss_reject_reason, archived_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                row["pointer_id"],
                row["asset_id"],
                str(row.get("telegram_channel_id", "")),
                str(row.get("telegram_message_id", "")),
                str(row.get("telegram_file_id", "")),
                row.get("telegram_file_name", ""),
                row.get("telegram_bot_alias", "@studio_stock_engine_bot"),
                row.get("redis_meta_key", ""),
                row.get("redis_account_used", ""),
                row.get("vector_namespace", "g_creative_styles"),
                row.get("vector_doc_id", ""),
                row.get("vector_account_used", ""),
                row.get("asset_status", "VERIFIED_ARCHIVED"),
                row.get("ss_review_status", "PENDING_SUBMIT"),
                row.get("ss_reject_reason", ""),
                row.get("archived_at_utc") or now_utc_iso(),
            ),
        )
        conn.commit()
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        conn.close()
        self._update_manifest()

    def source_hash_exists(self, source_hash: str) -> bool:
        target = str(source_hash or "").strip().lower()
        if not target:
            return False
        for db_file in sorted(self.data_dir.glob("G_creative_archive_*.db")):
            try:
                conn = sqlite3.connect(f"file:{db_file.resolve()}?mode=ro", uri=True)
                cur = conn.execute(
                    "SELECT 1 FROM g_source_ledger WHERE LOWER(source_hash) = ? LIMIT 1",
                    (target,),
                ).fetchone()
                conn.close()
                if cur:
                    return True
            except Exception:
                continue
        return False

    def get_table_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        conn = sqlite3.connect(str(self.active_db_path))
        for tbl in ("g_run_sessions", "g_source_ledger", "g_master_assets", "g_cloud_pointers"):
            counts[tbl] = int(conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])
        conn.close()
        return counts


# [PENANDA FUNGSI: G06_03_HELPER_REDIS_DAN_VECTOR_PENGAYAAN]
class CreativeCloudStore:
    """Pembungkus ringan Upstash Redis (A01) & Vector Dense (A02) untuk G*."""

    def __init__(self) -> None:
        self.policy = load_creative_policy()
        self.redis_prefix = self.policy.get("REDIS_KEY_PREFIX", "sse:g_creative:")
        self.dedup_ttl_sec = int(self.policy.get("REDIS_DEDUP_TTL_DAYS", "365")) * 86400
        self.vector_namespace = self.policy.get("VECTOR_NAMESPACE", "g_creative_styles")
        self.top_k_default = int(self.policy.get("VECTOR_ENRICH_TOP_K", "3"))

    def _get_redis(self) -> Any:
        a01 = importlib.import_module("core.A01_redis_shard_manager")
        return a01.get_redis_manager()

    def _get_vector(self) -> Any:
        a02 = importlib.import_module("core.A02_vector_shard_manager")
        return a02.get_vector_manager()

    def save_compact_redis(self, sub_key: str, value: Any, ttl_seconds: Optional[int] = None) -> Dict[str, Any]:
        full_key = f"{self.redis_prefix}{sub_key}"
        r_mgr = self._get_redis()
        res = r_mgr.set_value(
            key=full_key,
            value=value,
            ttl_seconds=ttl_seconds if ttl_seconds is not None else self.dedup_ttl_sec,
        )
        return {
            "ok": bool(res.get("ok")),
            "key": full_key,
            "redis_account_used": str(res.get("shard_label") or res.get("account_alias") or "unknown"),
            "error": res.get("error"),
        }

    def check_redis_exists(self, sub_key: str) -> bool:
        try:
            full_key = f"{self.redis_prefix}{sub_key}"
            res = self._get_redis().exists_key(key=full_key)
            return bool(res.get("ok") and int(res.get("data") or 0) > 0)
        except Exception:
            return False

    def enrich_style_context_from_vector(self, query_text: str, top_k: Optional[int] = None) -> List[Dict[str, Any]]:
        """
        Mencari contoh gaya/palet serupa daripada Vector Dense (`text-embedding-3-small`)
        untuk memperkaya variasi prom LLM — TIDAK menyekat sebarang prom baharu.
        """
        q = str(query_text or "").strip()
        if not q:
            return []
        try:
            v_mgr = self._get_vector()
            res = v_mgr.query_scatter_gather(
                data_text=q,
                top_k=int(top_k or self.top_k_default),
                include_metadata=True,
                namespace=self.vector_namespace,
            )
            if not res.get("ok"):
                return []
            hints: List[Dict[str, Any]] = []
            for m in res.get("matches") or []:
                if isinstance(m, dict):
                    hints.append({
                        "id": m.get("id"),
                        "score": round(float(m.get("score", 0.0)), 4),
                        "metadata": m.get("metadata") or {},
                        "vector_account_used": m.get("shard_label") or m.get("account_alias") or "",
                    })
            return hints
        except Exception:
            return []

    def upsert_asset_style_vector(
        self,
        *,
        asset_id: str,
        summary_text: str,
        metadata: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Menyimpan embedding Dense (`text-embedding-3-small`) ke namespace `g_creative_styles`."""
        doc_id = f"g_asset_{asset_id}"
        try:
            v_mgr = self._get_vector()
            res = v_mgr.upsert_record(
                record_id=doc_id,
                data_text=summary_text,
                metadata=metadata,
                namespace=self.vector_namespace,
            )
            return {
                "ok": bool(res.get("ok")),
                "vector_namespace": self.vector_namespace,
                "vector_doc_id": doc_id,
                "vector_account_used": str(res.get("shard_label") or res.get("account_alias") or "unknown"),
                "error": res.get("error"),
            }
        except Exception as exc:
            return {
                "ok": False,
                "vector_namespace": self.vector_namespace,
                "vector_doc_id": doc_id,
                "vector_account_used": "unavailable",
                "error": str(exc),
            }


# [PENANDA FUNGSI: G06_04_SINGLETON_DAN_DRY_RUN]
def get_creative_db(read_only: bool = False) -> CreativeDBManager:
    pol = load_creative_policy()
    return CreativeDBManager(max_size_mb=float(pol.get("DB_SHARD_MAX_MB", "30.0")), read_only=read_only)


def get_creative_cloud_store() -> CreativeCloudStore:
    return CreativeCloudStore()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="G06: Creative SQLite (4 Jadual, 30MB Split) + Redis/Vector Store")
    parser.add_argument("--dry-run", action="store_true", help="Uji penciptaan DB, manifest JSON & semak struktur tanpa rangkaian.")
    args = parser.parse_args()

    db = get_creative_db(read_only=bool(args.dry_run))
    pol = load_creative_policy()
    summary = {
        "ok": True,
        "module": "G06_creative_db_vector_store",
        "mode": "DRY_RUN" if args.dry_run else "INIT",
        "active_db": str(db.active_db_path),
        "manifest_path": str(db.manifest_path),
        "max_size_mb": db.max_size_mb,
        "table_counts": db.get_table_counts(),
        "redis_prefix": pol.get("REDIS_KEY_PREFIX"),
        "vector_namespace": pol.get("VECTOR_NAMESPACE"),
        "vector_model_expected": "Dense -> text-embedding-3-small (1536 dim)",
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
