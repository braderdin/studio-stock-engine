#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE (LIVE_ENGINE_CREATIVE)
# MODUL : G01_ss_www_session_harvester.py
# FUNGSI:
#   1. Mengurus sesi log masuk khusus untuk `https://www.shutterstock.com/`
#      (berasingan daripada `submit.shutterstock.com` di C05).
#   2. Mod `--capture-session`: Membuka Camoufox/Camoucat untuk log masuk
#      manual pertama (email + password), kemudian memampat & menyimpan semua
#      kuki + localStorage + userAgent secara kekal ke Upstash Redis di bawah
#      kunci `sse:g01:ss_www:session_state` (dikemas kini setiap kali login baru).
#   3. Menuai URL halaman carian dan imej pratonton daripada kata kunci
#      `prompts/G01_seed_keywords.txt` ke `temp/g01_sources/` sambil menyemak
#      nyah-duplikasi pada SQLite (G06) dan Redis (`sse:g_creative:src:*`).
# ==============================================================================

from __future__ import annotations

import argparse
import base64
import hashlib
import importlib
import json
import os
import random
import re
import sqlite3
import sys
import time
import urllib.parse
import urllib.request
import zlib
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
    get_creative_cloud_store,
    get_creative_db,
    load_creative_policy,
)

KEYWORDS_PATH = ENGINE_DIR / "prompts" / "G01_seed_keywords.txt"
STATE_PATH = PROJECT_ROOT / "temp" / "g01_ss_www_state.json"
TEMP_SOURCES_DIR = PROJECT_ROOT / "temp" / "g01_sources"
DEFAULT_G01_JSON = PROJECT_ROOT / "temp" / "g01_harvested_sources.json"
SS_LEDGER_DB_PATH = DATA_CREATIVE_DIR / "G01_ss_redis_ledger.db"
DEFAULT_TTL_DAYS = 365

console = Console()


# [PENANDA FUNGSI: G01_01_UTILITI_LOG_DAN_PELAYAR]
def log_g01(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    console.print(f"[dim]{ts}[/dim] [bold cyan]G01-SS-WWW[/bold cyan] {msg}")


def _get_camoufox() -> Any:
    for mod_name, attr_name in (("camoucat.sync_api", "Camoucat"), ("camoufox.sync_api", "Camoufox")):
        try:
            mod = importlib.import_module(mod_name)
            cls = getattr(mod, attr_name, None)
            if cls is not None:
                return cls
        except Exception:
            continue
    raise RuntimeError("Pakej camoufox / camoucat tidak ditemui dalam venv.")


def _human_delay(min_s: float = 1.4, max_s: float = 3.2) -> None:
    time.sleep(random.uniform(min_s, max_s))


def resolve_cloudflare_turnstile(page: Any, max_retries: int = 10) -> None:
    """Pemeriksaan dan klik cabaran Cloudflare Turnstile jika muncul."""
    for _ in range(max_retries):
        try:
            for frame in page.frames:
                if "challenges.cloudflare.com" in frame.url or "turnstile" in frame.url:
                    chk = frame.query_selector("input[type=checkbox], .ctp-checkbox-label, #challenge-stage")
                    if chk:
                        log_g01("Mengklik cabaran Cloudflare Turnstile...")
                        chk.click()
                        page.wait_for_timeout(3000)
            content = page.content().lower()
            if (
                "just a moment" not in content
                and "attention required" not in content
                and "checking your browser" not in content
            ):
                break
        except Exception:
            pass
        page.wait_for_timeout(2000)


def load_seed_keywords(path: Path = KEYWORDS_PATH) -> List[str]:
    if not path.exists():
        return [
            "holiday background",
            "happy holidays",
            "hanukkah",
            "santa hat",
            "snowflakes",
            "happy new year",
            "merry christmas",
            "christmas tree",
        ]
    items: List[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        items.append(line)
    return items


def keyword_to_search_url(keyword: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", keyword.strip().lower()).strip("-")
    return f"https://www.shutterstock.com/search/{slug}"


def _resolve_www_session_key() -> str:
    pol = load_creative_policy()
    return pol.get("REDIS_WWW_SESSION_KEY", "sse:g01:ss_www:session_state").strip()


# [PENANDA FUNGSI: G01_02_PENYIMPANAN_SESI_REDIS_KEKAL]
def save_www_session_to_redis(state_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Menyimpan kuki + localStorage + userAgent www.shutterstock.com secara kekal ke Redis."""
    session_key = _resolve_www_session_key()
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state_dict, indent=2), encoding="utf-8")

    try:
        raw_bytes = json.dumps(state_dict, separators=(",", ":")).encode("utf-8")
        encoded = base64.b64encode(zlib.compress(raw_bytes, level=9)).decode("ascii")
        a01 = importlib.import_module("core.A01_redis_shard_manager")
        r_mgr = a01.get_redis_manager()
        # Simpan kekal (tanpa ttl_seconds) supaya sesi bertahan dan dikemas kini setiap login baru
        res = r_mgr.set_value(key=session_key, value=encoded, ttl_seconds=None)
        return {
            "ok": bool(res.get("ok")),
            "redis_key": session_key,
            "redis_account_used": str(res.get("shard_label") or res.get("account_alias") or "unknown"),
            "error": res.get("error"),
        }
    except Exception as exc:
        log_g01(f"Amaran simpan sesi ke Redis: {exc}")
        return {
            "ok": False,
            "redis_key": session_key,
            "redis_account_used": "unavailable",
            "error": str(exc),
        }


def load_www_session_from_redis() -> Optional[Dict[str, Any]]:
    """Memuat turun storage_state www.shutterstock.com daripada Redis (atau fallback fail lokal)."""
    session_key = _resolve_www_session_key()
    try:
        a01 = importlib.import_module("core.A01_redis_shard_manager")
        r_mgr = a01.get_redis_manager()
        res = r_mgr.get_value(key=session_key)
        encoded = str(res.get("data") or "").strip()
        if encoded:
            raw_json = zlib.decompress(base64.b64decode(encoded)).decode("utf-8")
            parsed = json.loads(raw_json)
            if isinstance(parsed, dict) and parsed.get("cookies"):
                STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
                STATE_PATH.write_text(json.dumps(parsed, indent=2), encoding="utf-8")
                return parsed
    except Exception as exc:
        log_g01(f"Info baca sesi Redis ({session_key}): {exc}")

    if STATE_PATH.exists():
        try:
            parsed_local = json.loads(STATE_PATH.read_text(encoding="utf-8"))
            if isinstance(parsed_local, dict) and parsed_local.get("cookies"):
                return parsed_local
        except Exception:
            pass
    return None


def _is_www_logged_in(page: Any, context: Any) -> bool:
    """Mengesan log masuk sebenar secara ketat (tiada false positive pelawat awam)."""
    try:
        cur = str(page.evaluate("() => window.location.href") or page.url or "").lower()
        if any(x in cur for x in ("/login", "/signin", "/signup", "accounts.shutterstock.com", "/oauth/")):
            return False
        if "www.shutterstock.com" not in cur:
            return False

        # Jika masih ada medan kata laluan pada halaman, sah belum log masuk
        if page.locator('input[type="password"]').count() > 0:
            return False

        ui_state = page.evaluate(
            """() => {
                const txt = (document.body.innerText || '').toLowerCase();
                const hasLogoutText = txt.includes('log out') || txt.includes('sign out') || txt.includes('account details');
                const hasAccountDom = !!document.querySelector(
                    '[data-automation="AccountMenu"], [data-testid="user-menu"], [data-testid="account-menu"], ' +
                    'a[href*="/account/plans"], a[href*="/account/profile"], a[href*="/account/downloads"], ' +
                    'button[aria-label*="user menu" i], button[aria-label*="account menu" i]'
                );
                const hasExplicitLoginBtn = !!document.querySelector(
                    'a[href*="/login"], a[href*="/signin"], button[data-automation="LoginButton"], ' +
                    'button[data-testid="login-button"]'
                ) || /\blog in\b|\bsign in\b/.test(
                    Array.from(document.querySelectorAll('header a, header button, nav a, nav button'))
                        .map(el => (el.innerText || '').toLowerCase().trim())
                        .join(' | ')
                );
                return { hasLogoutText, hasAccountDom, hasExplicitLoginBtn };
            }"""
        )

        # Wajib ada petanda positif akaun log masuk & tiada butang Log in/Sign in di header
        positive_ui = bool(ui_state.get("hasAccountDom") or ui_state.get("hasLogoutText"))
        no_login_btn = not bool(ui_state.get("hasExplicitLoginBtn"))

        cookies = context.cookies("https://www.shutterstock.com")
        cookie_names = {str(c.get("name") or "").lower() for c in cookies}
        has_strong_auth_cookie = any(
            k in cookie_names
            for k in ("session_id", "ss_token", "sstk_session", "auth_token", "access_token", "ssid")
        )
        return bool((positive_ui and no_login_btn and len(cookies) >= 5) or (positive_ui and has_strong_auth_cookie))
    except Exception:
        return False


def capture_www_session_interactive(min_wait_sec: int = 60, max_wait_sec: int = 300) -> Dict[str, Any]:
    """
    Membuka Camoufox Stealth (geoip=True, locale=en-US) untuk log masuk manual ke
    `https://www.shutterstock.com/`, menunggu sekurang-kurangnya `min_wait_sec` (60s),
    kemudian menyimpan semua kuki & localStorage ke Redis kekal.
    """
    CamoufoxCls = _get_camoufox()
    log_g01("Membuka Camoufox Stealth (geoip=True, locale=en-US) untuk www.shutterstock.com...")

    with CamoufoxCls(headless=False, geoip=True, i_know_what_im_doing=True) as browser:
        context = browser.new_context(
            viewport={"width": 1366, "height": 768},
            locale="en-US",
            extra_http_headers={"Accept-Language": "en-US,en;q=0.9"},
        )
        page = context.new_page()
        try:
            page.goto("https://www.shutterstock.com/", wait_until="domcontentloaded", timeout=45000)
            resolve_cloudflare_turnstile(page)
            log_g01(
                f"Sila log masuk dengan email & password (bahasa en-US). "
                f"Pengesanan auto hanya bermula selepas {min_wait_sec}s..."
            )

            ticks = max(1, max_wait_sec // 2)
            for tick in range(1, ticks + 1):
                time.sleep(2)
                elapsed_s = tick * 2
                if elapsed_s < min_wait_sec:
                    if tick % 5 == 0:
                        log_g01(f"  [Tunggu {elapsed_s}/{min_wait_sec}s] Sila selesaikan log masuk...")
                    continue

                active_page = None
                for p in list(context.pages):
                    if _is_www_logged_in(p, context):
                        active_page = p
                        break

                if active_page is not None:
                    log_g01("[bold green]Log masuk www.shutterstock.com dikesan![/bold green] Mengumpul kuki & localStorage...")
                    time.sleep(3)
                    ua_str = ""
                    try:
                        ua_str = str(active_page.evaluate("() => navigator.userAgent") or "")
                    except Exception:
                        pass

                    state_dict = context.storage_state()
                    state_dict["captured_at_utc"] = datetime.now(timezone.utc).isoformat()
                    state_dict["user_agent"] = ua_str
                    state_dict["site"] = "https://www.shutterstock.com/"

                    save_res = save_www_session_to_redis(state_dict)
                    cookies_cnt = len(state_dict.get("cookies") or [])
                    origins_cnt = len(state_dict.get("origins") or [])
                    log_g01(
                        f"[bold green]SESI DISIMPAN KEKAL:[/bold green] {cookies_cnt} kuki, {origins_cnt} origin -> "
                        f"{save_res['redis_key']} ({save_res['redis_account_used']})"
                    )
                    return {
                        "ok": save_res["ok"],
                        "cookies_count": cookies_cnt,
                        "origins_count": origins_cnt,
                        "redis_key": save_res["redis_key"],
                        "redis_account_used": save_res["redis_account_used"],
                        "local_state_path": str(STATE_PATH),
                        "error": save_res.get("error"),
                    }

                if tick % 5 == 0:
                    log_g01(f"  [Pantau {tick * 2}s] Menunggu log masuk selesai...")

            return {"ok": False, "error": f"Log masuk tidak dikesan dalam tempoh {max_wait_sec}s."}
        finally:
            try:
                for p in list(context.pages):
                    p.close()
                context.close()
            except Exception:
                pass


# [PENANDA FUNGSI: G01_02B_LEDGER_SHUTTERSTOCK_REDIS_365D]
def _now_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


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


def _extract_shutterstock_id(item_url: str, img_url: str) -> str:
    for candidate in (str(item_url or ""), str(img_url or "")):
        m = re.search(r"-(\d{6,12})(?:\.[a-z0-9]+)?(?:\?|$|/)", candidate, flags=re.IGNORECASE)
        if m:
            return m.group(1)
        m2 = re.search(r"/(\d{6,12})(?:\?|$|/)", candidate)
        if m2:
            return m2.group(1)
    return ""


class ShutterstockRedisLedgerDB:
    """SQLite ringkas khas sumber Shutterstock di data/G_creative/G01_ss_redis_ledger.db."""

    def __init__(self, db_path: Path = SS_LEDGER_DB_PATH) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._ensure_schema()

    def _ensure_schema(self) -> None:
        conn = sqlite3.connect(str(self.db_path))
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS ss_redis_ledger (
                source_hash TEXT PRIMARY KEY,
                ss_item_id TEXT DEFAULT '',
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
            "SELECT * FROM ss_redis_ledger WHERE source_hash = ? LIMIT 1",
            (str(source_hash or "").strip().lower(),),
        ).fetchone()
        conn.close()
        return dict(row) if row else None

    def upsert_entry(self, row: Dict[str, Any]) -> None:
        conn = sqlite3.connect(str(self.db_path))
        conn.execute(
            """
            INSERT OR REPLACE INTO ss_redis_ledger (
                source_hash, ss_item_id, keyword, source_url,
                status, stage_note, redis_key, redis_account_index,
                redis_account_alias, redis_shard_label, ttl_days, updated_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(row["source_hash"]).strip().lower(),
                str(row.get("ss_item_id", "")),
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
        total = int(conn.execute("SELECT COUNT(*) FROM ss_redis_ledger").fetchone()[0])
        used = int(conn.execute("SELECT COUNT(*) FROM ss_redis_ledger WHERE status = 'used'").fetchone()[0])
        rejected = int(conn.execute("SELECT COUNT(*) FROM ss_redis_ledger WHERE status = 'rejected'").fetchone()[0])
        conn.close()
        return {"total": total, "used": used, "rejected": rejected}


def get_ss_ledger_db() -> ShutterstockRedisLedgerDB:
    return ShutterstockRedisLedgerDB()


def is_ss_source_locked(
    source_hash: str,
    *,
    ledger_db: Optional[ShutterstockRedisLedgerDB] = None,
    verify_redis_account: bool = True,
) -> bool:
    h = str(source_hash or "").strip().lower()
    if not h:
        return False

    ldb = ledger_db or get_ss_ledger_db()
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

    try:
        r_key = f"{_get_redis_prefix()}src:{h}"
        res = _get_redis_manager().exists_key(key=r_key)
        return bool(res.get("ok") and int(res.get("data") or 0) > 0)
    except Exception:
        return False


def mark_shutterstock_source_status(
    source_meta: Dict[str, Any],
    *,
    status: str,
    stage_note: str = "",
    ttl_days: Optional[int] = None,
) -> Dict[str, Any]:
    """Mengunci ID/hash sumber Shutterstock di Redis (TTL lalai 365 hari) & rekod ke G01_ss_redis_ledger.db."""
    src_hash = str(source_meta.get("source_hash") or "").strip().lower()
    if not src_hash:
        return {"ok": False, "error": "source_hash kosong."}

    days = int(ttl_days if ttl_days is not None else _get_ttl_days())
    ttl_sec = max(86400, days * 86400)
    redis_key = f"{_get_redis_prefix()}src:{src_hash}"
    payload = {
        "origin": "shutterstock",
        "id": str(source_meta.get("ss_item_id") or source_meta.get("source_id") or ""),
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

    get_ss_ledger_db().upsert_entry({
        "source_hash": src_hash,
        "ss_item_id": source_meta.get("ss_item_id", ""),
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

    log_g01(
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


# [PENANDA FUNGSI: G01_03_PENUAIAN_IMEJ_RUJUKAN]
def _upgrade_shutterstock_preview_url(url: str) -> List[str]:
    """Cuba naik taraf URL thumbnail kecil kepada varian resolusi lebih tinggi dahulu."""
    candidates: List[str] = []
    if re.search(r"-(?:150|260|300)nw-", url):
        candidates.append(re.sub(r"-(?:150|260|300)nw-", "-600w-", url))
        candidates.append(re.sub(r"-(?:150|260|300)nw-", "-260nw-", url))
    candidates.append(url)
    seen = set()
    return [u for u in candidates if u and not (u in seen or seen.add(u))]


def _download_preview_image(url: str, dest_path: Path, user_agent: str = "") -> bool:
    headers = {
        "User-Agent": user_agent or (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
        ),
        "Referer": "https://www.shutterstock.com/",
    }
    for cand_url in _upgrade_shutterstock_preview_url(url):
        try:
            req = urllib.request.Request(cand_url, headers=headers, method="GET")
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = resp.read()
            if len(data) < 8192:
                continue
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            dest_path.write_bytes(data)
            return True
        except Exception:
            continue
    return False


def harvest_reference_images(
    *,
    keyword: Optional[str] = None,
    keywords: Optional[List[str]] = None,
    limit: int = 5,
    buffer_multiplier: int = 2,
    headless: Optional[bool] = None,
    save_json_path: Path = DEFAULT_G01_JSON,
) -> Dict[str, Any]:
    """
    Menuai imej rujukan daripada `https://www.shutterstock.com/search/<slug>`.
    Jika `--keyword` kosong dan `limit=N`, `N` kata kunci berbeza akan dipilih
    supaya setiap gambar datang daripada tema unik.
    """
    all_keywords = load_seed_keywords()
    if not keyword and not keywords and not all_keywords:
        return {"ok": False, "error": "Tiada kata kunci ditemui."}

    req_limit = max(1, int(limit))
    per_kw_cap = max(1, int(buffer_multiplier))
    if keyword and keyword.strip():
        selected_keywords = [keyword.strip()]
        target_total = req_limit * per_kw_cap
    elif keywords:
        pool = list(dict.fromkeys(str(k).strip() for k in keywords if str(k).strip()))
        random.shuffle(pool)
        selected_keywords = pool[: min(req_limit, len(pool))]
        target_total = len(selected_keywords) * per_kw_cap
    else:
        pool = list(dict.fromkeys(all_keywords))
        random.shuffle(pool)
        selected_keywords = pool[: min(req_limit, len(pool))]
        target_total = len(selected_keywords) * per_kw_cap

    if headless is None:
        headless = True

    state_dict = load_www_session_from_redis()
    if not state_dict:
        return {
            "ok": False,
            "error": (
                f"Sesi {_resolve_www_session_key()} belum wujud di Redis. "
                "Sila jalankan `python3 live_engine_creative/G01_ss_www_session_harvester.py --capture-session` dahulu."
            ),
        }

    db = get_creative_db(read_only=True)
    ss_ledger_db = get_ss_ledger_db()
    TEMP_SOURCES_DIR.mkdir(parents=True, exist_ok=True)

    CamoufoxCls = _get_camoufox()
    ua_saved = str(state_dict.get("user_agent") or "")
    harvested: List[Dict[str, Any]] = []
    seen_hashes_run: set[str] = set()
    search_urls_used: List[str] = []
    empty_pages_total = 0
    empty_pages_streak = 0
    keywords_checked = 0
    stopped_early_by_block = False

    t_g01 = time.perf_counter()
    log_g01(
        f"Menuai rujukan [{len(selected_keywords)} kata kunci unik] "
        f"(limit={req_limit}, cap_per_kw={per_kw_cap}, headless={headless})"
    )
    with CamoufoxCls(headless=headless, geoip=True, i_know_what_im_doing=True) as browser:
        context = browser.new_context(
            viewport={"width": 1366, "height": 768},
            locale="en-US",
            extra_http_headers={"Accept-Language": "en-US,en;q=0.9"},
            storage_state=state_dict,
        )
        page = context.new_page()
        page.set_default_timeout(45000)

        try:
            for kw_idx, chosen_kw in enumerate(selected_keywords, start=1):
                if len(harvested) >= target_total:
                    break
                keywords_checked += 1
                if kw_idx > 1:
                    try:
                        # Ritme manusia ringkas sebelum bertukar ke kata kunci baharu
                        page.mouse.move(
                            random.randint(240, 1080),
                            random.randint(180, 600),
                            steps=random.randint(8, 16),
                        )
                        _human_delay(0.8, 1.8)
                        page.mouse.wheel(0, -random.randint(250, 600))
                    except Exception:
                        pass
                    pause_s = random.uniform(8.0, 16.0)
                    log_g01(f"  Rehat ritme manusia {pause_s:.1f}s sebelum kata kunci seterusnya...")
                    time.sleep(pause_s)

                search_url = keyword_to_search_url(chosen_kw)
                search_urls_used.append(search_url)
                log_g01(f"[{kw_idx}/{len(selected_keywords)}] Tema '{chosen_kw}' -> {search_url}")

                page.goto(search_url, wait_until="domcontentloaded", timeout=60000)
                _human_delay(3.5, 5.5)
                if "resolve_cloudflare_turnstile" in globals():
                    resolve_cloudflare_turnstile(page)

                try:
                    page.wait_for_selector(
                        'img[src*="shutterstock.com/image-"], img[data-src*="shutterstock.com/image-"], img[srcset*="shutterstock.com/image-"]',
                        timeout=15000,
                    )
                except Exception:
                    pass

                for _ in range(random.randint(2, 4)):
                    page.mouse.wheel(0, random.randint(520, 960))
                    _human_delay(0.9, 2.1)

                raw_items: List[Dict[str, str]] = page.evaluate(
                    """() => {
                        const out = [];
                        const seen = new Set();
                        const imgs = Array.from(document.querySelectorAll('img'));
                        for (const img of imgs) {
                            const srcset = (img.getAttribute('srcset') || '').trim();
                            const srcsetFirst = srcset ? srcset.split(',')[0].trim().split(' ')[0].trim() : '';
                            const src = (
                                img.currentSrc ||
                                img.getAttribute('src') ||
                                img.getAttribute('data-src') ||
                                srcsetFirst ||
                                ''
                            ).trim();
                            if (!src || !src.includes('shutterstock.com/image-') || seen.has(src)) continue;
                            seen.add(src);
                            const alt = (img.getAttribute('alt') || '').trim();
                            const linkEl = img.closest('a');
                            const href = linkEl ? (linkEl.href || '') : '';
                            out.push({ img_url: src, alt: alt, item_url: href });
                        }
                        return out;
                    }"""
                )

                log_g01(f"  Dikesan {len(raw_items)} calon imej untuk '{chosen_kw}'.")
                if len(raw_items) == 0:
                    empty_pages_total += 1
                    empty_pages_streak += 1
                    if empty_pages_total == 1:
                        try:
                            dbg_png = PROJECT_ROOT / "temp" / "g01_debug_empty.png"
                            dbg_html = PROJECT_ROOT / "temp" / "g01_debug_empty.html"
                            page.screenshot(path=str(dbg_png), full_page=False)
                            dbg_html.write_text(page.content()[:200000], encoding="utf-8")
                            log_g01(f"  DEBUG disimpan: {dbg_png.name} & {dbg_html.name}")
                        except Exception as dbg_exc:
                            log_g01(f"  DEBUG gagal disimpan: {dbg_exc}")
                    log_g01(
                        f"  Halaman kosong dikesan (berturut={empty_pages_streak}/3, jumlah={empty_pages_total})."
                    )
                    if empty_pages_streak >= 3:
                        stopped_early_by_block = True
                        log_g01(
                            "  BERHENTI AWAL: 3 kata kunci berturut-turut pulang 0 calon — "
                            "elak burukkan reputasi IP/sesi."
                        )
                        break
                    continue
                else:
                    empty_pages_streak = 0

                kw_cap = target_total if (keyword and keyword.strip()) else per_kw_cap
                kw_taken = 0
                for item in raw_items:
                    if kw_taken >= kw_cap or len(harvested) >= target_total:
                        break
                    img_url = str(item.get("img_url") or "").strip()
                    item_url = str(item.get("item_url") or search_url).strip()
                    if not img_url:
                        continue

                    ss_item_id = _extract_shutterstock_id(item_url, img_url)
                    hash_seed = f"shutterstock:{ss_item_id}" if ss_item_id else img_url
                    src_hash = hashlib.sha256(hash_seed.encode("utf-8")).hexdigest()[:24]
                    if src_hash in seen_hashes_run:
                        continue
                    if db.source_hash_exists(src_hash) or is_ss_source_locked(src_hash, ledger_db=ss_ledger_db):
                        continue

                    source_id = f"gsrc_{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}_{src_hash[:8]}"
                    local_file = TEMP_SOURCES_DIR / f"{source_id}.jpg"
                    if not _download_preview_image(img_url, local_file, user_agent=ua_saved):
                        continue

                    seen_hashes_run.add(src_hash)
                    kw_taken += 1
                    # PENTING: Jangan kunci Redis di sini. Kunci 365 hari dibuat di G07 selepas used/rejected.
                    harvested.append({
                        "source_id": source_id,
                        "source_origin": "shutterstock",
                        "ss_item_id": ss_item_id,
                        "keyword": chosen_kw,
                        "source_url": item_url,
                        "preview_image_url": img_url,
                        "local_image_path": str(local_file),
                        "source_alt": str(item.get("alt") or ""),
                        "source_hash": src_hash,
                        "redis_dedup_key": "",
                        "redis_account_used": "",
                        "harvested_at_utc": _now_utc_iso(),
                    })

            # Kemas kini kuki Redis HANYA jika ada gambar dituai DAN tiada halaman kosong (0 sekatan)
            if harvested and empty_pages_total == 0:
                refreshed = context.storage_state()
                refreshed["captured_at_utc"] = _now_utc_iso()
                refreshed["user_agent"] = ua_saved
                refreshed["site"] = "https://www.shutterstock.com/"
                save_www_session_to_redis(refreshed)
                log_g01(
                    f"Kuki sesi Redis dikemas kini (semua {keywords_checked} kata kunci sihat, "
                    f"{len(harvested)} imej dituai)."
                )
            elif harvested and empty_pages_total > 0:
                log_g01(
                    f"Langkau kemas kini sesi Redis ({empty_pages_total} halaman kosong dikesan; "
                    f"{len(harvested)} imej sedia ada tetap dipulangkan, kuki bersih kekal selamat)."
                )
            else:
                log_g01("Langkau kemas kini sesi Redis (0 imej dituai — elak timpa kuki bersih).")

        finally:
            try:
                page.close()
                context.close()
            except Exception:
                pass

    result = {
        "ok": True,
        "module": "G01_ss_www_session_harvester",
        "keyword": selected_keywords[0] if len(selected_keywords) == 1 else f"MULTI_KW({len(selected_keywords)})",
        "keywords_used": selected_keywords,
        "search_url": search_urls_used[0] if search_urls_used else "",
        "search_urls_used": search_urls_used,
        "harvested_count": len(harvested),
        "keywords_checked": keywords_checked,
        "empty_pages_total": empty_pages_total,
        "stopped_early_by_block": stopped_early_by_block,
        "ss_ledger_db_path": str(SS_LEDGER_DB_PATH),
        "items": harvested,
    }
    save_json_path.parent.mkdir(parents=True, exist_ok=True)
    save_json_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    log_g01(f"Selesai menuai {len(harvested)} imej rujukan daripada {len(selected_keywords)} kata kunci -> {save_json_path.name} ({time.perf_counter() - t_g01:.2f}s)")
    return result


# [PENANDA FUNGSI: G01_04_CLI_DAN_DRY_RUN]
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="G01: Shutterstock WWW Session Manager & Reference Harvester")
    parser.add_argument("--dry-run", action="store_true", help="Semak konfigurasi, kata kunci & kunci Redis tanpa buka pelayar.")
    parser.add_argument("--capture-session", action="store_true", help="Buka Camoufox untuk log masuk www.shutterstock.com & simpan ke Redis kekal.")
    parser.add_argument("--keyword", type=str, default="", help="Kata kunci carian khusus (pilihan).")
    parser.add_argument("--limit", type=int, default=5, help="Bilangan maksimum imej rujukan untuk dituai.")
    parser.add_argument("--headless", action="store_true", help="Jalankan pelayar di latar belakang.")
    args = parser.parse_args()

    if args.capture_session:
        out = capture_www_session_interactive()
        print(json.dumps(out, indent=2, ensure_ascii=False))
    elif args.dry_run:
        kws = load_seed_keywords()
        summary = {
            "ok": True,
            "module": "G01_ss_www_session_harvester",
            "mode": "DRY_RUN",
            "redis_www_session_key": _resolve_www_session_key(),
            "local_state_path": str(STATE_PATH),
            "local_state_exists": STATE_PATH.exists(),
            "temp_sources_dir": str(TEMP_SOURCES_DIR),
            "seed_keywords_count": len(kws),
            "ss_ledger_db_path": str(SS_LEDGER_DB_PATH),
            "ss_ledger_counts": get_ss_ledger_db().count_entries(),
            "sample_search_urls": [keyword_to_search_url(k) for k in kws[:5]],
        }
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    else:
        out = harvest_reference_images(
            keyword=args.keyword or None,
            limit=args.limit,
            headless=True,
        )
        print(json.dumps(out, indent=2, ensure_ascii=False))
