#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE (LIVE_ENGINE_CREATIVE)
# MODUL : G08_pexels_fallback_harvester.py
# FUNGSI:
#   1. Sumber sandaran (fallback) melalui Pexels API apabila G01 (Shutterstock)
#      gagal, disekat CAPTCHA, atau memulangkan 0 imej rujukan.
#   2. Membuat 1 request carian dengan `per_page=80` menggunakan
#      `SSE_PEXELS_API_KEY` dan memuat turun pratonton ke `temp/g01_sources/`.
#   3. Tiada penguncian awal di Redis semasa memuat turun. Hanya imej yang
#      muktamad `used` atau `rejected` akan dikunci di Redis (TTL 365 hari)
#      melalui `mark_pexels_source_status()` dan direkod ke SQLite ringkas
#      `data/G_creative/G08_pexels_redis_ledger.db` bersama akaun Redis tepat
#      (`redis_account_index` 1..10 & `redis_account_alias`).
# ==============================================================================

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import random
import sqlite3
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from rich.console import Console

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENGINE_DIR = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

load_dotenv(PROJECT_ROOT / ".env.local")

from G06_creative_db_vector_store import (
    DATA_CREATIVE_DIR,
    get_creative_db,
    load_creative_policy,
)

KEYWORDS_PATH = ENGINE_DIR / "prompts" / "G08_pexels_seed_keywords.txt"
TEMP_SOURCES_DIR = PROJECT_ROOT / "temp" / "g01_sources"
DEFAULT_G08_JSON = PROJECT_ROOT / "temp" / "g08_pexels_sources.json"
LEDGER_DB_PATH = DATA_CREATIVE_DIR / "G08_pexels_redis_ledger.db"
PEXELS_API_SEARCH_URL = "https://api.pexels.com/v1/search"
DEFAULT_TTL_DAYS = 365

console = Console()


# [PENANDA FUNGSI: G08_01_UTILITI_LOG_DAN_KATA_KUNCI]
def log_g08(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    console.print(f"[dim]{ts}[/dim] [bold magenta]G08-PEXELS[/bold magenta] {msg}")


def _now_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_pexels_seed_keywords(path: Path = KEYWORDS_PATH) -> List[str]:
    if not path.exists():
        return [
            "christmas background bokeh",
            "minimalist gradient sky",
            "marble gold vein texture",
            "misty mountain sunrise landscape",
            "coffee cup morning wooden table",
        ]
    items: List[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        items.append(line)
    return items


def _get_redis_prefix() -> str:
    pol = load_creative_policy()
    return pol.get("REDIS_KEY_PREFIX", "sse:g_creative:")


def _get_ttl_days() -> int:
    pol = load_creative_policy()
    try:
        return max(1, int(pol.get("REDIS_DEDUP_TTL_DAYS", str(DEFAULT_TTL_DAYS))))
    except Exception:
        return DEFAULT_TTL_DAYS


def _get_redis_manager() -> Any:
    a01 = importlib.import_module("core.A01_redis_shard_manager")
    return a01.get_redis_manager()


# [PENANDA FUNGSI: G08_02_SQLITE_REKOD_AKAUN_REDIS]
class PexelsRedisLedgerDB:
    """SQLite ringkas di data/G_creative/G08_pexels_redis_ledger.db."""

    def __init__(self, db_path: Path = LEDGER_DB_PATH) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._ensure_schema()

    def _ensure_schema(self) -> None:
        conn = sqlite3.connect(str(self.db_path))
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS pexels_redis_ledger (
                source_hash TEXT PRIMARY KEY,
                pexels_photo_id TEXT DEFAULT '',
                keyword TEXT DEFAULT '',
                source_url TEXT DEFAULT '',
                status TEXT NOT NULL,
                stage_note TEXT DEFAULT '',
                redis_key TEXT NOT NULL,
                redis_account_index INTEGER DEFAULT 0,
                redis_account_alias TEXT DEFAULT '',
                redis_shard_label TEXT DEFAULT '',
                ttl_days INTEGER DEFAULT 365,
                updated_at_utc TEXT NOT NULL
            );
            """
        )
        conn.commit()
        conn.close()

    def get_entry(self, source_hash: str) -> Optional[Dict[str, Any]]:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT * FROM pexels_redis_ledger WHERE source_hash = ? LIMIT 1",
            (str(source_hash or "").strip().lower(),),
        ).fetchone()
        conn.close()
        return dict(row) if row else None

    def upsert_entry(self, row: Dict[str, Any]) -> None:
        conn = sqlite3.connect(str(self.db_path))
        conn.execute(
            """
            INSERT OR REPLACE INTO pexels_redis_ledger (
                source_hash, pexels_photo_id, keyword, source_url,
                status, stage_note, redis_key, redis_account_index,
                redis_account_alias, redis_shard_label, ttl_days, updated_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(row["source_hash"]).strip().lower(),
                str(row.get("pexels_photo_id", "")),
                str(row.get("keyword", "")),
                str(row.get("source_url", "")),
                str(row.get("status", "used")),
                str(row.get("stage_note", "")),
                str(row["redis_key"]),
                int(row.get("redis_account_index") or 0),
                str(row.get("redis_account_alias", "")),
                str(row.get("redis_shard_label", "")),
                int(row.get("ttl_days") or DEFAULT_TTL_DAYS),
                str(row.get("updated_at_utc") or _now_utc_iso()),
            ),
        )
        conn.commit()
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        conn.close()

    def count_entries(self) -> Dict[str, int]:
        conn = sqlite3.connect(str(self.db_path))
        total = int(conn.execute("SELECT COUNT(*) FROM pexels_redis_ledger").fetchone()[0])
        used = int(conn.execute("SELECT COUNT(*) FROM pexels_redis_ledger WHERE status = 'used'").fetchone()[0])
        rejected = int(conn.execute("SELECT COUNT(*) FROM pexels_redis_ledger WHERE status = 'rejected'").fetchone()[0])
        conn.close()
        return {"total": total, "used": used, "rejected": rejected}


def get_pexels_ledger_db() -> PexelsRedisLedgerDB:
    return PexelsRedisLedgerDB()


def is_pexels_source_locked(
    source_hash: str,
    *,
    ledger_db: Optional[PexelsRedisLedgerDB] = None,
    verify_redis_account: bool = True,
) -> bool:
    """
    Menyemak sama ada imej Pexels sudah dikunci sebagai `used` atau `rejected`.
    Jika rekod wujud di SQLite bersama `redis_account_index`, semakan tepat dibuat
    pada akaun Redis tersebut menggunakan `force_index`.
    """
    h = str(source_hash or "").strip().lower()
    if not h:
        return False

    ldb = ledger_db or get_pexels_ledger_db()
    entry = ldb.get_entry(h)
    if entry:
        if not verify_redis_account:
            return True
        idx = int(entry.get("redis_account_index") or 0)
        r_key = str(entry.get("redis_key") or f"{_get_redis_prefix()}src:{h}")
        if idx > 0:
            try:
                res = _get_redis_manager().exists_key(key=r_key, force_index=idx)
                if res.get("ok"):
                    return int(res.get("data") or 0) > 0
            except Exception:
                pass
        return True

    # Semakan sandaran merentas sharding deterministik Redis jika tiada dalam DB lokal
    try:
        r_key = f"{_get_redis_prefix()}src:{h}"
        res = _get_redis_manager().exists_key(key=r_key)
        return bool(res.get("ok") and int(res.get("data") or 0) > 0)
    except Exception:
        return False


def mark_pexels_source_status(
    source_meta: Dict[str, Any],
    *,
    status: str,
    stage_note: str = "",
    ttl_days: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Mengunci satu imej Pexels di Redis (TTL lalai 365 hari) dan merekod akaun Redis
    yang tepat ke `data/G_creative/G08_pexels_redis_ledger.db`.
    """
    src_hash = str(source_meta.get("source_hash") or "").strip().lower()
    if not src_hash:
        return {"ok": False, "error": "source_hash kosong."}

    days = int(ttl_days if ttl_days is not None else _get_ttl_days())
    ttl_sec = max(86400, days * 86400)
    redis_key = f"{_get_redis_prefix()}src:{src_hash}"
    payload = {
        "origin": "pexels",
        "id": str(source_meta.get("pexels_photo_id") or source_meta.get("source_id") or ""),
        "status": status,
        "stage": stage_note,
        "kw": str(source_meta.get("keyword") or "")[:60],
        "at": _now_utc_iso(),
    }

    r_res = _get_redis_manager().set_value(
        key=redis_key,
        value=payload,
        ttl_seconds=ttl_sec,
    )
    acc_idx = int(r_res.get("account_index") or 0)
    acc_alias = str(r_res.get("account_alias") or "")
    shard_label = str(r_res.get("shard_label") or acc_alias)

    get_pexels_ledger_db().upsert_entry({
        "source_hash": src_hash,
        "pexels_photo_id": source_meta.get("pexels_photo_id", ""),
        "keyword": source_meta.get("keyword", ""),
        "source_url": source_meta.get("source_url", ""),
        "status": status,
        "stage_note": stage_note,
        "redis_key": redis_key,
        "redis_account_index": acc_idx,
        "redis_account_alias": acc_alias,
        "redis_shard_label": shard_label,
        "ttl_days": days,
        "updated_at_utc": _now_utc_iso(),
    })

    log_g08(
        f"Kunci [{status.upper()}] {src_hash[:8]} ({stage_note or '-'}) -> "
        f"{acc_alias or 'unknown'} (TTL {days} hari)"
    )
    return {
        "ok": bool(r_res.get("ok")),
        "redis_key": redis_key,
        "redis_account_index": acc_idx,
        "redis_account_alias": acc_alias,
        "redis_shard_label": shard_label,
        "ttl_days": days,
        "error": r_res.get("error"),
    }


# [PENANDA FUNGSI: G08_03_PENUAIAN_SATU_REQUEST_PEXELS_80]
def _download_pexels_image(url: str, dest_path: Path) -> bool:
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
        ),
    }
    try:
        req = urllib.request.Request(url, headers=headers, method="GET")
        with urllib.request.urlopen(req, timeout=25) as resp:
            data = resp.read()
        if len(data) < 8192:
            return False
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        dest_path.write_bytes(data)
        return True
    except Exception:
        return False


def harvest_pexels_fallback_images(
    *,
    keyword: Optional[str] = None,
    keywords: Optional[List[str]] = None,
    limit: int = 5,
    buffer_multiplier: int = 2,
    per_page: int = 80,
    max_requests: int = 3,
    save_json_path: Path = DEFAULT_G08_JSON,
) -> Dict[str, Any]:
    """
    Membuat sehingga `max_requests` (lalai 3) request berasingan ke Pexels API
    (`per_page=80` setiap satu = hingga 240 sumber) menggunakan kata kunci
    berbeza sepenuhnya, menggaul calon, menapis `used`/`rejected`, dan memuat
    turun calon baharu tanpa mengunci Redis awal.
    """
    api_key = os.getenv("SSE_PEXELS_API_KEY", "").strip()
    if not api_key:
        return {"ok": False, "error": "SSE_PEXELS_API_KEY tidak ditemui dalam persekitaran / .env.local."}

    req_cap = max(1, int(max_requests))
    per_page_safe = max(1, min(80, int(per_page)))

    base_pool = list(dict.fromkeys(k.strip() for k in load_pexels_seed_keywords() if k.strip()))
    selected_keywords: List[str] = []

    if keywords:
        kw_clean = list(dict.fromkeys(str(k).strip() for k in keywords if str(k).strip()))
        random.shuffle(kw_clean)
        selected_keywords.extend(kw_clean[:req_cap])
    elif keyword and keyword.strip():
        selected_keywords.append(keyword.strip())

    # Lengkapkan sehingga `req_cap` kata kunci berbeza sepenuhnya daripada seed pool
    if len(selected_keywords) < req_cap and base_pool:
        remaining = [k for k in base_pool if k.lower() not in {x.lower() for x in selected_keywords}]
        random.shuffle(remaining)
        selected_keywords.extend(remaining[: req_cap - len(selected_keywords)])

    if not selected_keywords:
        return {"ok": False, "error": "Tiada kata kunci Pexels ditemui."}

    t_g08 = time.perf_counter()
    log_g08(
        f"Fallback Pexels [{len(selected_keywords)} kata kunci unik x per_page={per_page_safe}] "
        f"(limit={limit}): {selected_keywords}"
    )

    seen_ids: set[str] = set()
    candidate_pool: List[tuple[str, Dict[str, Any]]] = []
    pages_used: Dict[str, int] = {}
    api_errors: List[str] = []
    raw_total_returned = 0

    for req_idx, chosen_kw in enumerate(selected_keywords, start=1):
        page_num = random.randint(1, 3)
        pages_used[chosen_kw] = page_num
        query = urllib.parse.urlencode({"query": chosen_kw, "per_page": per_page_safe, "page": page_num})
        search_url = f"{PEXELS_API_SEARCH_URL}?{query}"

        req = urllib.request.Request(
            search_url,
            headers={
                "Authorization": api_key,
                "User-Agent": "studio-stock-engine/1.0",
            },
            method="GET",
        )
        try:
            with urllib.request.urlopen(req, timeout=25) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            err_msg = f"[{req_idx}/{len(selected_keywords)}] '{chosen_kw}': {exc}"
            api_errors.append(err_msg)
            log_g08(f"Amaran Pexels API gagal {err_msg}")
            continue

        batch_photos = payload.get("photos") or []
        raw_total_returned += len(batch_photos)
        added_batch = 0
        for photo in batch_photos:
            pid = str(photo.get("id") or "").strip()
            if not pid or pid in seen_ids:
                continue
            seen_ids.add(pid)
            candidate_pool.append((chosen_kw, photo))
            added_batch += 1
        log_g08(
            f"  Request [{req_idx}/{len(selected_keywords)}] '{chosen_kw}' "
            f"(page={page_num}) -> {len(batch_photos)} foto ({added_batch} unik baharu)."
        )

    if not candidate_pool:
        detail = "; ".join(api_errors) if api_errors else "Semua kata kunci memulangkan 0 gambar."
        return {"ok": False, "error": f"Pexels memulangkan 0 gambar ({detail})."}

    # Gaul semua calon daripada 3 kata kunci supaya pilihan akhir pelbagai
    random.shuffle(candidate_pool)

    ledger_db = get_pexels_ledger_db()
    g06_db = get_creative_db(read_only=True)
    TEMP_SOURCES_DIR.mkdir(parents=True, exist_ok=True)

    target_limit = max(1, int(limit)) * max(1, int(buffer_multiplier))
    harvested: List[Dict[str, Any]] = []
    skipped_locked = 0

    for chosen_kw, photo in candidate_pool:
        if len(harvested) >= target_limit:
            break
        photo_id = str(photo.get("id") or "").strip()
        src_obj = photo.get("src") or {}
        img_url = str(src_obj.get("large") or src_obj.get("large2x") or src_obj.get("medium") or "").strip()
        item_url = str(photo.get("url") or "").strip()
        alt_text = str(photo.get("alt") or chosen_kw).strip()
        if not photo_id or not img_url:
            continue

        src_hash = hashlib.sha256(f"pexels:{photo_id}".encode("utf-8")).hexdigest()[:24]
        if g06_db.source_hash_exists(src_hash) or is_pexels_source_locked(src_hash, ledger_db=ledger_db):
            skipped_locked += 1
            continue

        source_id = f"gpxl_{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}_{photo_id}"
        local_file = TEMP_SOURCES_DIR / f"{source_id}.jpg"
        if not _download_pexels_image(img_url, local_file):
            continue

        # PENTING: Jangan kunci Redis di sini. Kunci hanya selepas muktamad used/rejected di G07/G09.
        harvested.append({
            "source_id": source_id,
            "source_origin": "pexels",
            "pexels_photo_id": photo_id,
            "keyword": chosen_kw,
            "source_url": item_url,
            "preview_image_url": img_url,
            "local_image_path": str(local_file),
            "source_alt": alt_text,
            "source_hash": src_hash,
            "redis_dedup_key": "",
            "redis_account_used": "",
            "harvested_at_utc": _now_utc_iso(),
        })

    result = {
        "ok": len(harvested) > 0,
        "module": "G08_pexels_fallback_harvester",
        "keyword": selected_keywords[0],
        "keywords": selected_keywords,
        "requests_made": len(selected_keywords),
        "pages": pages_used,
        "api_photos_returned": raw_total_returned,
        "unique_candidates_pool": len(candidate_pool),
        "skipped_locked_count": skipped_locked,
        "harvested_count": len(harvested),
        "unpicked_backup_left": max(0, len(candidate_pool) - skipped_locked - len(harvested)),
        "ledger_db_path": str(LEDGER_DB_PATH),
        "items": harvested,
    }
    save_json_path.parent.mkdir(parents=True, exist_ok=True)
    save_json_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    log_g08(
        f"Selesai tuai {len(harvested)} calon Pexels "
        f"(request={len(selected_keywords)}, API={raw_total_returned}, unik={len(candidate_pool)}, "
        f"langkau_kunci={skipped_locked}, baki_bebas={result['unpicked_backup_left']}) "
        f"dalam {time.perf_counter() - t_g08:.2f}s"
    )
    return result


# [PENANDA FUNGSI: G08_04_CLI_DAN_DRY_RUN]
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="G08: Pexels Fallback Harvester (1 Request = max 80, Redis 365d Ledger)")
    parser.add_argument("--dry-run", action="store_true", help="Semak kunci API, kata kunci & DB ledger tanpa panggil API.")
    parser.add_argument("--keyword", type=str, default="", help="Kata kunci carian khusus (pilihan).")
    parser.add_argument("--limit", type=int, default=3, help="Bilangan sasaran imej untuk dituai.")
    parser.add_argument("--per-page", type=int, default=80, help="Bilangan gambar per request Pexels (maks 80).")
    parser.add_argument("--requests", type=int, default=3, help="Bilangan request kata kunci unik (lalai 3).")
    args = parser.parse_args()

    ledger_db = get_pexels_ledger_db()
    if args.dry_run:
        kws = load_pexels_seed_keywords()
        summary = {
            "ok": True,
            "module": "G08_pexels_fallback_harvester",
            "mode": "DRY_RUN",
            "pexels_api_key_set": bool(os.getenv("SSE_PEXELS_API_KEY", "").strip()),
            "keywords_path": str(KEYWORDS_PATH),
            "seed_keywords_count": len(kws),
            "sample_keywords": kws[:5],
            "ledger_db_path": str(LEDGER_DB_PATH),
            "ledger_counts": ledger_db.count_entries(),
            "redis_key_prefix": _get_redis_prefix(),
            "redis_dedup_ttl_days": _get_ttl_days(),
            "temp_sources_dir": str(TEMP_SOURCES_DIR),
        }
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    else:
        out = harvest_pexels_fallback_images(
            keyword=args.keyword or None,
            limit=args.limit,
            per_page=args.per_page,
            max_requests=args.requests,
        )
        print(json.dumps(out, indent=2, ensure_ascii=False))
