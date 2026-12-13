#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE - UJIAN INTEGRASI PENUH 5 MODUL TERAS (Z98)
# LOKASI: /home/braderdin/studio-stock-engine/tools/Z98_core_pipeline_e2e_test.py
#
# ALIRAN UJIAN:
# 1. Mengambil 1 hantaran bergambar daripada subreddit menarik (Reddit JSON).
# 2. Memampatkan imej kepada 384px & menjalankan VLM OCR (A05) -> unload VLM.
# 3. Menjana ulasan Bahasa Melayu menggunakan LLM Stateless (A04) + 2 fail .txt
#    dari `/home/braderdin/studio-stock-engine/tools/prompts/`.
# 4. Menulis rekod ujian ke Upstash Redis (A01) & Upstash Vector (A02) serta
#    merekod indeks/alias akaun dan nama kunci ke `.db`.
# 5. Menghantar aset media ke Telegram Private Channel (A03) dan merekod
#    `message_id`, `file_id`, `sha256_hash`, dan pautan mesej ke `.db` & `.json`.
# ==============================================================================

import argparse
import hashlib
import json
import math
import random
import sqlite3
import struct
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

PROJECT_ROOT = Path("/home/braderdin/studio-stock-engine")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Import 5 Modul Teras Sahaja (A01 .. A05)
from core.A01_redis_shard_manager import get_redis_manager
from core.A02_vector_shard_manager import get_vector_manager
from core.A03_telegram_channel_storage import get_telegram_storage
from core.A04_llm_stateless_engine import get_llm_engine
from core.A05_vlm_ocr_engine import get_vlm_ocr_engine

TOOLS_DIR = PROJECT_ROOT / "tools"
PROMPTS_DIR = TOOLS_DIR / "prompts"
DATA_SUBDIR = TOOLS_DIR / "data" / "Z98_core_pipeline_e2e_test"

SYS_PROMPT_FILE = PROMPTS_DIR / "Z98_system_prompt.txt"
USR_PROMPT_FILE = PROMPTS_DIR / "Z98_user_prompt.txt"
DB_FILE = DATA_SUBDIR / "z98_e2e_ledger.db"
JSON_SUMMARY_FILE = DATA_SUBDIR / "z98_e2e_summary.json"

TARGET_SUBREDDITS: List[str] = [
    "itookapicture",
    "CozyPlaces",
    "MostBeautiful",
    "NatureIsFuckingLit",
    "pics",
]

REDDIT_HEADERS: Dict[str, str] = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) StudioStockEngineTest/1.0",
    "Accept": "application/json",
}

console = Console()


def now_ts() -> str:
    """Memulangkan cap masa tempatan yang jelas untuk log terminal."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def now_utc_iso() -> str:
    """Memulangkan cap masa ISO UTC untuk rekod pangkalan data."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log_step(step_tag: str, message: str, elapsed: Optional[float] = None) -> None:
    """Memaparkan kemajuan di terminal lengkap dengan timestamp dan tempoh proses."""
    dur_str = f" [bold yellow]({elapsed:.2f}s)[/bold yellow]" if elapsed is not None else ""
    console.print(f"[dim][{now_ts()}][/dim] [bold cyan]{step_tag}[/bold cyan] {message}{dur_str}")


# [PENANDA FUNGSI: Z98_01_INISIALISASI_PANGKALAN_DATA_SQLITE]
def init_sqlite_db(db_path: Path) -> None:
    """Membina struktur jadual SQLite terperinci dalam subfolder Z98."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS z98_runs (
                run_id TEXT PRIMARY KEY,
                started_at_utc TEXT NOT NULL,
                finished_at_utc TEXT,
                total_elapsed_sec REAL,
                subreddit TEXT,
                reddit_post_id TEXT,
                reddit_title TEXT,
                image_url TEXT,
                status TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS z98_ai_inference_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL,
                ocr_word_count INTEGER,
                ocr_object_count INTEGER,
                ocr_visible_text TEXT,
                ocr_report TEXT,
                ocr_elapsed_sec REAL,
                llm_mood_code TEXT,
                llm_temperature REAL,
                llm_bm_review TEXT,
                llm_elapsed_sec REAL,
                created_at_utc TEXT NOT NULL,
                FOREIGN KEY (run_id) REFERENCES z98_runs(run_id)
            );

            CREATE TABLE IF NOT EXISTS z98_cloud_shard_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL,
                service_type TEXT NOT NULL,
                account_index INTEGER NOT NULL,
                account_alias TEXT NOT NULL,
                stored_key_or_id TEXT NOT NULL,
                operation_ok INTEGER NOT NULL,
                detail_json TEXT,
                created_at_utc TEXT NOT NULL,
                FOREIGN KEY (run_id) REFERENCES z98_runs(run_id)
            );

            CREATE TABLE IF NOT EXISTS z98_telegram_archive (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL,
                channel_alias TEXT NOT NULL,
                chat_id TEXT NOT NULL,
                message_id INTEGER,
                message_link TEXT,
                file_id TEXT,
                file_unique_id TEXT,
                local_file_name TEXT,
                file_size_bytes INTEGER,
                sha256_hash TEXT,
                md5_hash TEXT,
                transport_mode TEXT,
                created_at_utc TEXT NOT NULL,
                FOREIGN KEY (run_id) REFERENCES z98_runs(run_id)
            );
            """
        )


# [PENANDA FUNGSI: Z98_02_PENGEKSTRAK_HANTARAN_BERGAMBAR_REDDIT]
def _z98_fetch_text(url: str, headers: Dict[str, str], timeout: float = 16.0) -> Tuple[int, str]:
    """Menarik teks/JSON dengan httpx + fallback requests."""
    import requests as _req
    try:
        with httpx.Client(headers=headers, follow_redirects=True, timeout=timeout) as client:
            r = client.get(url)
            if r.status_code == 200 and r.text:
                return 200, r.text
    except Exception:
        pass
    try:
        r2 = _req.get(url, headers=headers, timeout=timeout, allow_redirects=True)
        return r2.status_code, r2.text
    except Exception as exc:
        return 0, str(exc)


def _z98_download_image_resilient(candidate_urls: List[str]) -> Optional[bytes]:
    """Muat turun imej 3-lapisan: httpx -> requests (+Referer) -> wsrv.nl proxy."""
    import html as _html
    import requests as _req
    from urllib.parse import quote as _quote

    img_headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
        ),
        "Accept": "image/avif,image/webp,image/apng,image/jpeg,image/png,image/*,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    }

    for raw_u in candidate_urls:
        clean_u = _html.unescape(str(raw_u or "")).strip().replace("&amp;", "&")
        if not clean_u.startswith(("http://", "https://")):
            continue

        try:
            with httpx.Client(headers=img_headers, follow_redirects=True, timeout=18.0) as client:
                r = client.get(clean_u)
                if r.status_code == 200 and len(r.content) > 2048:
                    return r.content
        except Exception:
            pass

        try:
            h2 = dict(img_headers)
            h2["Referer"] = "https://www.reddit.com/"
            r2 = _req.get(clean_u, headers=h2, timeout=18.0, allow_redirects=True)
            if r2.status_code == 200 and len(r2.content) > 2048:
                return r2.content
        except Exception:
            pass

        try:
            proxy_u = f"https://wsrv.nl/?url={_quote(clean_u, safe='')}&w=1280&output=jpg"
            with httpx.Client(headers=img_headers, follow_redirects=True, timeout=22.0) as client:
                r3 = client.get(proxy_u)
                if r3.status_code == 200 and len(r3.content) > 2048:
                    return r3.content
        except Exception:
            pass

    return None


def _z98_extract_image_urls(post: Dict[str, Any]) -> List[str]:
    """Mengekstrak URL gambar daripada galeri, pautan terus, atau preview Reddit."""
    import html as _html
    urls: List[str] = []

    def _push(u: Any) -> None:
        c = _html.unescape(str(u or "")).strip().replace("&amp;", "&")
        if c.startswith(("http://", "https://")) and not any(x in c.lower() for x in (".mp4", ".gifv", "v.redd.it")):
            if c not in urls:
                urls.append(c)

    media_meta = post.get("media_metadata")
    if post.get("is_gallery") and isinstance(media_meta, dict):
        for m_info in media_meta.values():
            if not isinstance(m_info, dict) or m_info.get("status") != "valid":
                continue
            previews = m_info.get("p") or []
            if isinstance(previews, list) and previews and isinstance(previews[-1], dict):
                _push(previews[-1].get("u"))
            _push((m_info.get("s") or {}).get("u"))

    direct_u = str(post.get("url_overridden_by_dest") or post.get("url") or "").strip()
    if any(direct_u.lower().endswith(ext) for ext in (".jpg", ".jpeg", ".png", ".webp")) or (
        "i.redd.it" in direct_u or "i.imgur.com" in direct_u
    ):
        _push(direct_u)

    preview_obj = post.get("preview")
    if isinstance(preview_obj, dict):
        imgs = preview_obj.get("images") or []
        if imgs and isinstance(imgs[0], dict):
            res_list = imgs[0].get("resolutions") or []
            if isinstance(res_list, list) and res_list and isinstance(res_list[-1], dict):
                _push(res_list[-1].get("url"))
            _push((imgs[0].get("source") or {}).get("url"))

    return urls


def fetch_reddit_image_post(preferred_sub: Optional[str] = None) -> Tuple[Dict[str, Any], bytes]:
    """Menarik 1 hantaran bergambar Reddit melalui 4 lapisan (Arctic Shift -> PullPush -> JSON -> RSS)."""
    import html as _html
    import re as _re
    import xml.etree.ElementTree as _ET

    subs = [preferred_sub] if preferred_sub else random.sample(TARGET_SUBREDDITS, len(TARGET_SUBREDDITS))
    app_headers = {
        "User-Agent": "linux:studio-stock-engine-z98:v1.0.0 (by /u/braderdin)",
        "Accept": "application/json, application/atom+xml, application/xml, text/xml;q=0.9, */*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    }

    candidates: List[Dict[str, Any]] = []
    seen_ids: set[str] = set()

    def _collect_post(p: Dict[str, Any], fallback_sub: str) -> None:
        if not isinstance(p, dict):
            return
        if p.get("over_18") or p.get("stickied") or p.get("is_video"):
            return
        pid = str(p.get("id") or "").strip()
        title = str(p.get("title") or "").strip()
        if not pid or not title or pid in seen_ids:
            return
        img_urls = _z98_extract_image_urls(p)
        if not img_urls:
            return
        seen_ids.add(pid)
        permalink = str(p.get("permalink") or "")
        if permalink and not permalink.startswith("http"):
            permalink = f"https://www.reddit.com{permalink}"
        candidates.append({
            "subreddit": str(p.get("subreddit") or fallback_sub),
            "post_id": pid,
            "title": title,
            "selftext": str(p.get("selftext") or "").strip(),
            "author": str(p.get("author") or "reddit_user"),
            "permalink": permalink,
            "image_url": img_urls[0],
            "image_urls": img_urls,
        })

    # Lapisan 1: Arctic Shift API
    for sub in subs:
        if not sub:
            continue
        code, body = _z98_fetch_text(
            f"https://arctic-shift.photon-reddit.com/api/posts/search?subreddit={sub}&limit=20&sort=desc",
            app_headers,
        )
        if code == 200 and body:
            try:
                for it in json.loads(body).get("data", []):
                    _collect_post(it, sub)
            except Exception:
                pass
        if len(candidates) >= 8:
            break
        time.sleep(0.25)

    # Lapisan 2: PullPush API
    if len(candidates) < 5:
        for sub in subs:
            if not sub:
                continue
            code, body = _z98_fetch_text(
                f"https://api.pullpush.io/reddit/search/submission/?subreddit={sub}&size=20&sort=desc&sort_type=created_utc",
                app_headers,
            )
            if code == 200 and body:
                try:
                    for it in json.loads(body).get("data", []):
                        _collect_post(it, sub)
                except Exception:
                    pass
            if len(candidates) >= 8:
                break
            time.sleep(0.25)

    # Lapisan 3: Multi-subreddit JSON
    if len(candidates) < 4:
        multi = "+".join([s for s in subs if s])
        for url in (
            f"https://www.reddit.com/r/{multi}/hot.json?limit=30&raw_json=1",
            f"https://old.reddit.com/r/{multi}/hot.json?limit=30&raw_json=1",
        ):
            code, body = _z98_fetch_text(url, app_headers, timeout=12.0)
            if code == 200 and body:
                try:
                    for ch in json.loads(body).get("data", {}).get("children", []):
                        _collect_post(ch.get("data", {}), subs[0] or "itookapicture")
                except Exception:
                    pass
            if candidates:
                break

    # Lapisan 4: Multi-subreddit RSS Feed
    if not candidates:
        multi = "+".join([s for s in subs if s])
        code_r, xml_b = _z98_fetch_text(f"https://www.reddit.com/r/{multi}/hot.rss?limit=30", app_headers, timeout=12.0)
        if code_r == 200 and xml_b:
            try:
                root = _ET.fromstring(xml_b.encode("utf-8", errors="ignore"))
                ns = {"atom": "http://www.w3.org/2005/Atom"}
                for idx, entry in enumerate(root.findall("atom:entry", ns)):
                    t_el = entry.find("atom:title", ns)
                    l_el = entry.find("atom:link", ns)
                    c_el = entry.find("atom:content", ns)
                    id_el = entry.find("atom:id", ns)
                    cat_el = entry.find("atom:category", ns)
                    title = t_el.text.strip() if t_el is not None and t_el.text else ""
                    raw_html = c_el.text if c_el is not None and c_el.text else ""
                    img_urls = _re.findall(r'href="(https?://i\.redd\.it/[^"]+)"', raw_html, _re.I)
                    clean_urls = [_html.unescape(u).replace("&amp;", "&") for u in dict.fromkeys(img_urls)]
                    if title and clean_urls:
                        pid = id_el.text.split("_")[-1] if id_el is not None and id_el.text else f"rss_{idx}"
                        candidates.append({
                            "subreddit": cat_el.attrib.get("term", subs[0] or "pics") if cat_el is not None else "pics",
                            "post_id": pid,
                            "title": title,
                            "selftext": "",
                            "author": "reddit_user",
                            "permalink": l_el.attrib.get("href", "") if l_el is not None else "",
                            "image_url": clean_urls[0],
                            "image_urls": clean_urls,
                        })
            except Exception:
                pass

    random.shuffle(candidates)
    for item in candidates:
        img_bytes = _z98_download_image_resilient(item.get("image_urls") or [item["image_url"]])
        if img_bytes and len(img_bytes) >= 5 * 1024:
            return item, img_bytes

    raise RuntimeError("Gagal mendapatkan hantaran bergambar daripada kesemua 4 lapisan Reddit.")


def build_deterministic_1536_vector(seed_text: str) -> List[float]:
    """Menjana vektor 1536-dimensi ternormalisasi daripada SHA-512 berulang untuk ujian Upstash Vector."""
    raw_floats: List[float] = []
    counter = 0
    while len(raw_floats) < 1536:
        digest = hashlib.sha512(f"{seed_text}:{counter}".encode("utf-8")).digest()
        for offset in range(0, len(digest), 4):
            if len(raw_floats) >= 1536:
                break
            int_val = struct.unpack(">I", digest[offset : offset + 4])[0]
            raw_floats.append((int_val / 2147483647.5) - 1.0)
        counter += 1

    norm = math.sqrt(sum(v * v for v in raw_floats)) or 1.0
    return [round(v / norm, 6) for v in raw_floats]


# [PENANDA FUNGSI: Z98_03_ALIRAN_UTAMA_UJIAN_E2E]
def run_e2e_test(preferred_sub: Optional[str] = None, mood_code: str = "M4_ULASAN_SEIMBANG") -> None:
    t_global_start = time.perf_counter()
    DATA_SUBDIR.mkdir(parents=True, exist_ok=True)
    init_sqlite_db(DB_FILE)

    run_id = f"z98_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    started_utc = now_utc_iso()

    console.print(
        Panel.fit(
            f"[bold cyan]STUDIO-STOCK-ENGINE :: UJIAN INTEGRASI 5 MODUL TERAS (Z98)[/bold cyan]\n"
            f"[dim]Run ID: {run_id} | DB: {DB_FILE.name} | JSON: {JSON_SUMMARY_FILE.name}[/dim]",
            border_style="cyan",
        )
    )

    # Langkah 1: Cari post & gambar menarik daripada subreddit
    t0 = time.perf_counter()
    log_step("[1/6 REDDIT]", "Mencari hantaran bergambar daripada subreddit...")
    post_info, raw_img_bytes = fetch_reddit_image_post(preferred_sub=preferred_sub)
    raw_ext = Path(post_info["image_url"]).suffix.lower() or ".jpg"
    if raw_ext not in (".jpg", ".jpeg", ".png", ".webp"):
        raw_ext = ".jpg"
    raw_img_path = DATA_SUBDIR / f"{run_id}_source{raw_ext}"
    raw_img_path.write_bytes(raw_img_bytes)
    t_reddit = round(time.perf_counter() - t0, 2)
    log_step(
        "[1/6 REDDIT]",
        f"Berjaya dari [green]r/{post_info['subreddit']}[/green] | ID: {post_info['post_id']} | Saiz: {len(raw_img_bytes)/1024:.1f} KB",
        elapsed=t_reddit,
    )

    with sqlite3.connect(str(DB_FILE)) as conn:
        conn.execute(
            """
            INSERT INTO z98_runs (
                run_id, started_at_utc, subreddit, reddit_post_id, reddit_title, image_url, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                started_utc,
                post_info["subreddit"],
                post_info["post_id"],
                post_info["title"],
                post_info["image_url"],
                "RUNNING",
            ),
        )

    # Langkah 2: Kompres 384px & jalankan VLM OCR (A05)
    t0 = time.perf_counter()
    log_step("[2/6 VLM OCR]", "Memampatkan imej ke 384px & memulakan VLM OCR (A05)...")
    compressed_384_path = DATA_SUBDIR / f"{run_id}_ocr384.jpg"
    vlm = get_vlm_ocr_engine()
    ocr_res = vlm.analyze_single_image(
        image_source=raw_img_path,
        image_index=1,
        lang="BM",
        topic_hint=post_info["title"],
        save_compressed_path=compressed_384_path,
        auto_unload=True,
    )
    t_ocr = round(time.perf_counter() - t0, 2)
    if not ocr_res.get("ok"):
        raise RuntimeError(f"VLM OCR gagal: {ocr_res.get('error')}")

    log_step(
        "[2/6 VLM OCR]",
        f"Selesai ({ocr_res['word_count']} patah perkataan | {ocr_res['compressed_kb']} KB | {ocr_res['dimensions']})",
        elapsed=t_ocr,
    )
    console.print(Panel(str(ocr_res["ocr_report"]), title="Hasil Janaan OCR (A05 - BM)", border_style="yellow"))

    # Langkah 3: Gabungkan teks post + OCR dan jana ulasan Bahasa Melayu via LLM (A04)
    t0 = time.perf_counter()
    log_step("[3/6 LLM BM]", f"Menjana ulasan Bahasa Melayu melalui LLM Stateless (A04 | Mood: {mood_code})...")
    sys_prompt = SYS_PROMPT_FILE.read_text(encoding="utf-8").strip()
    usr_template = USR_PROMPT_FILE.read_text(encoding="utf-8").strip()
    selftext_clean = post_info["selftext"][:600] if post_info["selftext"] else "(Tiada teks tambahan, hanya tajuk & gambar)"
    user_prompt = usr_template.format(
        subreddit=post_info["subreddit"],
        post_title=post_info["title"],
        post_selftext=selftext_clean,
        ocr_report=ocr_res["ocr_report"],
    )

    llm = get_llm_engine()
    llm_res = llm.generate_stateless(
        system_prompt=sys_prompt,
        user_prompt=user_prompt,
        mood_code=mood_code,
        auto_unload=True,
    )
    t_llm = round(time.perf_counter() - t0, 2)
    if not llm_res.get("ok"):
        raise RuntimeError(f"LLM gagal: {llm_res.get('error')}")

    log_step(
        "[3/6 LLM BM]",
        f"Selesai (Prompt: {llm_res['prompt_tokens']} tok | Output: {llm_res['completion_tokens']} tok)",
        elapsed=t_llm,
    )
    console.print(
        Panel(
            f"[bold white]Tajuk Asal (r/{post_info['subreddit']}):[/bold white] {post_info['title']}\n\n"
            f"[bold green]Ulasan Bahasa Melayu (A04):[/bold green]\n{llm_res['text']}",
            title="Hasil Ulasan LLM Stateless (A04)",
            border_style="green",
        )
    )

    # Langkah 4: Ujian menulis ke Upstash Redis (A01) & Upstash Vector (A02)
    t0 = time.perf_counter()
    log_step("[4/6 REDIS & VECTOR]", "Menulis rekod ujian ke Upstash Redis (A01) & Upstash Vector (A02)...")
    redis_mgr = get_redis_manager()
    redis_key = f"sse:z98:test:{run_id}:{post_info['post_id']}"
    redis_payload = {
        "run_id": run_id,
        "subreddit": post_info["subreddit"],
        "post_id": post_info["post_id"],
        "title": post_info["title"],
        "ocr_report": ocr_res["ocr_report"],
        "bm_review": llm_res["text"],
        "created_at_utc": now_utc_iso(),
    }
    redis_res = redis_mgr.set_value(key=redis_key, value=redis_payload, ttl_seconds=86400 * 7)

    vector_mgr = get_vector_manager()
    vector_id = f"vec_{run_id}_{post_info['post_id']}"
    embedding_vec = build_deterministic_1536_vector(f"{post_info['title']} | {ocr_res['ocr_report']}")
    vector_res = vector_mgr.upsert_record(
        record_id=vector_id,
        vector=embedding_vec,
        metadata={
            "run_id": run_id,
            "subreddit": post_info["subreddit"],
            "post_id": post_info["post_id"],
            "title": post_info["title"][:200],
            "ocr_report": str(ocr_res["ocr_report"])[:400],
        },
    )
    t_rv = round(time.perf_counter() - t0, 2)
    log_step(
        "[4/6 REDIS & VECTOR]",
        f"Redis -> [yellow]{redis_res['account_alias']}[/yellow] (ok={redis_res['ok']}) | "
        f"Vector -> [yellow]{vector_res['account_alias']}[/yellow] (ok={vector_res['ok']})",
        elapsed=t_rv,
    )

    # Langkah 5: Hantar media ke Telegram Channel (A03) & dapatkan semua metadata terperinci
    t0 = time.perf_counter()
    log_step("[5/6 TELEGRAM]", "Menghantar fail media ke Telegram Private Channel (A03)...")
    tg = get_telegram_storage()
    tg_caption = (
        f"🧪 <b>[Z98 E2E TEST]</b> <code>{run_id}</code>\n"
        f"• <b>Sumber:</b> r/{post_info['subreddit']} (<code>{post_info['post_id']}</code>)\n"
        f"• <b>Redis:</b> {redis_res['account_alias']} | <b>Vector:</b> {vector_res['account_alias']}\n"
        f"• <b>OCR ({ocr_res['word_count']}w):</b> {str(ocr_res['ocr_report'])[:320]}\n\n"
        f"{str(llm_res['text'])[:450]}"
    )
    tg_res = tg.upload_document(file_path=raw_img_path, caption=tg_caption)
    t_tg = round(time.perf_counter() - t0, 2)
    log_step(
        "[5/6 TELEGRAM]",
        f"Status ok={tg_res['ok']} | Channel: {tg_res.get('channel_alias')} | "
        f"Message ID: [bold green]{tg_res.get('message_id')}[/bold green]",
        elapsed=t_tg,
    )

    # Langkah 6: Simpan semua rekod terperinci ke .db dan ringkasan ke .json
    t0 = time.perf_counter()
    total_elapsed = round(time.perf_counter() - t_global_start, 2)
    finished_utc = now_utc_iso()

    with sqlite3.connect(str(DB_FILE)) as conn:
        conn.execute(
            """
            INSERT INTO z98_ai_inference_logs (
                run_id, ocr_word_count, ocr_object_count, ocr_visible_text, ocr_report,
                ocr_elapsed_sec, llm_mood_code, llm_temperature, llm_bm_review, llm_elapsed_sec, created_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                ocr_res["word_count"],
                ocr_res["object_count"],
                ocr_res["visible_text"],
                ocr_res["ocr_report"],
                t_ocr,
                llm_res["mood_code"],
                llm_res["temperature"],
                llm_res["text"],
                t_llm,
                finished_utc,
            ),
        )

        conn.execute(
            """
            INSERT INTO z98_cloud_shard_records (
                run_id, service_type, account_index, account_alias, stored_key_or_id, operation_ok, detail_json, created_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                "REDIS",
                redis_res["account_index"],
                redis_res["account_alias"],
                redis_key,
                1 if redis_res["ok"] else 0,
                json.dumps(redis_res, ensure_ascii=False),
                finished_utc,
            ),
        )

        conn.execute(
            """
            INSERT INTO z98_cloud_shard_records (
                run_id, service_type, account_index, account_alias, stored_key_or_id, operation_ok, detail_json, created_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                "VECTOR",
                vector_res["account_index"],
                vector_res["account_alias"],
                vector_id,
                1 if vector_res["ok"] else 0,
                json.dumps(vector_res, ensure_ascii=False),
                finished_utc,
            ),
        )

        conn.execute(
            """
            INSERT INTO z98_telegram_archive (
                run_id, channel_alias, chat_id, message_id, message_link, file_id, file_unique_id,
                local_file_name, file_size_bytes, sha256_hash, md5_hash, transport_mode, created_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                tg_res.get("channel_alias", "storage_01"),
                tg_res.get("chat_id", ""),
                tg_res.get("message_id"),
                tg_res.get("message_link"),
                tg_res.get("file_id"),
                tg_res.get("file_unique_id"),
                tg_res.get("local_file_name", raw_img_path.name),
                tg_res.get("file_size"),
                tg_res.get("sha256_hash"),
                tg_res.get("md5_hash"),
                tg_res.get("transport", "bot_api"),
                finished_utc,
            ),
        )

        conn.execute(
            """
            UPDATE z98_runs
            SET finished_at_utc = ?, total_elapsed_sec = ?, status = ?
            WHERE run_id = ?
            """,
            (finished_utc, total_elapsed, "SUCCESS", run_id),
        )

    summary_obj: Dict[str, Any] = {
        "last_run_id": run_id,
        "timestamp_local": now_ts(),
        "total_elapsed_sec": total_elapsed,
        "reddit": {
            "subreddit": post_info["subreddit"],
            "post_id": post_info["post_id"],
            "title": post_info["title"],
            "permalink": post_info["permalink"],
        },
        "ocr_vlm": {
            "word_count": ocr_res["word_count"],
            "object_count": ocr_res["object_count"],
            "visible_text": ocr_res["visible_text"],
            "ocr_report": ocr_res["ocr_report"],
            "elapsed_sec": t_ocr,
        },
        "llm_review": {
            "mood_code": llm_res["mood_code"],
            "temperature": llm_res["temperature"],
            "bm_review": llm_res["text"],
            "elapsed_sec": t_llm,
        },
        "sharding": {
            "redis": {
                "ok": redis_res["ok"],
                "account_index": redis_res["account_index"],
                "account_alias": redis_res["account_alias"],
                "key_name": redis_key,
            },
            "vector": {
                "ok": vector_res["ok"],
                "account_index": vector_res["account_index"],
                "account_alias": vector_res["account_alias"],
                "record_id": vector_id,
            },
        },
        "telegram_archive": {
            "ok": tg_res["ok"],
            "channel_alias": tg_res.get("channel_alias"),
            "chat_id": tg_res.get("chat_id"),
            "message_id": tg_res.get("message_id"),
            "message_link": tg_res.get("message_link"),
            "file_id": tg_res.get("file_id"),
            "file_unique_id": tg_res.get("file_unique_id"),
            "sha256_hash": tg_res.get("sha256_hash"),
            "md5_hash": tg_res.get("md5_hash"),
            "file_size": tg_res.get("file_size"),
        },
        "artifacts": {
            "sqlite_db": str(DB_FILE),
            "summary_json": str(JSON_SUMMARY_FILE),
        },
    }
    JSON_SUMMARY_FILE.write_text(json.dumps(summary_obj, indent=2, ensure_ascii=False), encoding="utf-8")
    t_save = round(time.perf_counter() - t0, 2)
    log_step("[6/6 DB & JSON]", f"Rekod disimpan ke SQLite & JSON", elapsed=t_save)

    # Jadual ringkasan akhir di terminal
    tbl = Table(title=f"Ringkasan Ujian E2E ({run_id}) | Jumlah Masa: {total_elapsed:.2f}s", border_style="cyan")
    tbl.add_column("Komponen", style="cyan")
    tbl.add_column("Status", style="green")
    tbl.add_column("Butiran & Rekod", style="white")

    tbl.add_row(
        "A05 VLM OCR (384px)",
        "LULUS" if ocr_res["ok"] else "GAGAL",
        f"{ocr_res['word_count']} perkataan | {ocr_res['object_count']} objek | {t_ocr:.2f}s",
    )
    tbl.add_row(
        "A04 LLM BM Review",
        "LULUS" if llm_res["ok"] else "GAGAL",
        f"Mood: {llm_res['mood_code']} (temp={llm_res['temperature']}) | {t_llm:.2f}s",
    )
    tbl.add_row(
        "A01 Upstash Redis",
        "LULUS" if redis_res["ok"] else "GAGAL",
        f"Akaun #{redis_res['account_index']} ({redis_res['account_alias']}) | Kunci: {redis_key}",
    )
    tbl.add_row(
        "A02 Upstash Vector",
        "LULUS" if vector_res["ok"] else "GAGAL",
        f"Akaun #{vector_res['account_index']} ({vector_res['account_alias']}) | ID: {vector_id}",
    )
    tbl.add_row(
        "A03 Telegram Channel",
        "LULUS" if tg_res["ok"] else "GAGAL",
        f"Msg ID: {tg_res.get('message_id')} | SHA256: {str(tg_res.get('sha256_hash') or '')[:16]}...",
    )
    console.print(tbl)


def run_dry_check() -> None:
    """Semakan pantas tanpa panggilan rangkaian atau muatan model GGUF."""
    DATA_SUBDIR.mkdir(parents=True, exist_ok=True)
    init_sqlite_db(DB_FILE)
    r = get_redis_manager()
    v = get_vector_manager()
    tg = get_telegram_storage()
    llm_s = get_llm_engine().get_settings_summary()
    vlm_s = get_vlm_ocr_engine().get_settings_summary()
    log_step(
        "[DRY-RUN Z98]",
        f"Redis={r.total_accounts} | Vector={v.total_accounts} | TG={tg.bot_username} | "
        f"LLM={llm_s['source_mode']} | VLM={vlm_s['source_mode']} | Prompts={SYS_PROMPT_FILE.exists() and USR_PROMPT_FILE.exists()}",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Z98: Ujian Integrasi Penuh 5 Modul Teras (A01-A05)")
    parser.add_argument("--dry-run", action="store_true", help="Jalankan semakan dry-run tanpa rangkaian/GGUF.")
    parser.add_argument("--subreddit", type=str, default=None, help="Nama subreddit khusus (cth: itookapicture).")
    parser.add_argument("--mood", type=str, default="M4_ULASAN_SEIMBANG", help="Kod mood LLM A04.")
    args = parser.parse_args()

    if args.dry_run:
        run_dry_check()
    else:
        run_e2e_test(preferred_sub=args.subreddit, mood_code=args.mood)
