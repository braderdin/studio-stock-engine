#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE (LIVE-ENGINE-PIXEL)
# MODUL : E01_pixel_source_harvester.py (Stateless — Tiada Tulis .db)
# FUNGSI:
#   1. Menuai inspirasi fotografi alam, makro cendawan/serangga, burung/haiwan,
#      landasan kereta api & suasana malam daripada multi-subreddit serta arkib
#      terbuka berdasarkan `prompts/E01_pixel_harvest_rules.txt`.
#   2. Menguatkuasakan sekatan pendua 180 hari (TTL 15,552,000s) pada Upstash
#      Redis (`core.A01`) dengan awalan kunci `sse:e05:src:`.
#   3. Mengekstrak nota visual penuh melalui VLM (`core.A05`) tanpa pemotongan
#      teks untuk sumber yang mempunyai imej rujukan.
# ==============================================================================

from __future__ import annotations

import argparse
import hashlib
import html
import importlib
import json
import os
import random
import re
import sys
import tempfile
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from rich.console import Console
from rich.table import Table

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

PROMPT_RULES_PATH = PROJECT_ROOT / "live-engine-pixel" / "prompts" / "E01_pixel_harvest_rules.txt"
TEMP_DIR = PROJECT_ROOT / "temp"
DEFAULT_OUTPUT_JSON = TEMP_DIR / "e01_harvested_sources.json"

USER_AGENT = "Mozilla/5.0 (compatible; BraderdinPixelFieldScout/1.0; +https://github.com/braderdin)"
console = Console()


# [PENANDA FUNGSI: E01_01_UTILITI_LOG_DAN_KONFIGURASI]
def now_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def log_e01(msg: str, elapsed: Optional[float] = None) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    dur = f" [bold yellow]({elapsed:.2f}s)[/bold yellow]" if elapsed is not None else ""
    console.print(f"[dim][{ts}][/dim] [bold cyan][E01-PIXEL-SCOUT][/bold cyan] {msg}{dur}", highlight=False)


def load_e01_rules(rules_path: Path = PROMPT_RULES_PATH) -> Dict[str, Any]:
    cfg: Dict[str, Any] = {
        "subreddits": [
            "EarthPorn",
            "MacroPorn",
            "mycology",
            "birding",
            "NatureIsFuckingLit",
            "BotanicalPorn",
            "Waterfalls",
            "WeatherPorn",
            "FoggyPics",
            "trains",
            "TheNightFeeling",
        ],
        "open_feeds": ["wikimedia_nature_macro", "wikimedia_wildlife_trains"],
        "min_excerpt_chars": 900,
        "max_excerpt_chars": 1400,
        "redis_dedup_ttl_days": 180,
        "vlm_ocr_truncate": False,
        "vlm_photo_inspection_en": (
            "Inspect this reference photograph thoroughly as a camera director. Ignore any watermarks or text overlays. "
            "Provide a complete English breakdown covering natural textures, lens perspective, lighting, and depth."
        ),
    }
    if not rules_path.exists():
        return cfg

    for raw_line in rules_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        k = key.strip().upper()
        v = val.strip()
        if k == "SUBREDDITS":
            cfg["subreddits"] = [s.strip() for s in v.split(",") if s.strip()]
        elif k == "OPEN_FEEDS":
            cfg["open_feeds"] = [s.strip() for s in v.split(",") if s.strip()]
        elif k == "MIN_EXCERPT_CHARS":
            cfg["min_excerpt_chars"] = max(400, int(v))
        elif k == "MAX_EXCERPT_CHARS":
            cfg["max_excerpt_chars"] = min(1400, max(900, int(v)))
        elif k == "REDIS_DEDUP_TTL_DAYS":
            cfg["redis_dedup_ttl_days"] = max(1, int(v))
        elif k == "VLM_OCR_TRUNCATE":
            cfg["vlm_ocr_truncate"] = v.lower() in ("1", "true", "yes")
        elif k == "VLM_PHOTO_INSPECTION_EN":
            cfg["vlm_photo_inspection_en"] = v
    return cfg


def _clean_html_text(raw_text: str) -> str:
    unescaped = html.unescape(raw_text or "")
    no_tags = re.sub(r"<[^>]+>", " ", unescaped)
    return re.sub(r"\s+", " ", no_tags).strip()


def cap_reference_excerpt(text: str, max_chars: int = 1400) -> str:
    cleaned = _clean_html_text(text)
    if len(cleaned) <= max_chars:
        return cleaned
    cut = cleaned[:max_chars]
    last_space = cut.rfind(" ")
    if last_space > int(max_chars * 0.80):
        cut = cut[:last_space]
    return cut.strip()


# [PENANDA FUNGSI: E01_02_JAMBATAN_REDIS_DEDUP_180_HARI]
class PixelRedisDedupBridge:
    """Antaramuka penyahduplikasi 180 hari melalui `core.A01_redis_shard_manager`."""

    def __init__(self) -> None:
        a01_mod: Any = importlib.import_module("core.A01_redis_shard_manager")
        self.mgr: Any = a01_mod.get_redis_manager()

    def detect_active_account_label(self, key_hint: str) -> str:
        try:
            info = self.mgr.get_shard_account(key_hint or "default")
            if isinstance(info, dict) and info.get("shard_label"):
                return str(info["shard_label"])
        except Exception:
            pass
        return "upstash_redis_default"

    def is_source_seen(self, redis_key: str) -> bool:
        try:
            res = self.mgr.exists_key(key=redis_key)
            if isinstance(res, dict) and res.get("ok"):
                return bool(int(res.get("data") or 0) > 0)
        except Exception:
            pass
        return False

    def mark_source_used(self, redis_key: str, metadata: Dict[str, Any], ttl_days: int = 180) -> Tuple[bool, str]:
        ttl_sec = int(ttl_days * 86400)
        acct_used = self.detect_active_account_label(redis_key)
        try:
            res = self.mgr.set_value(key=redis_key, value=metadata, ttl_seconds=ttl_sec)
            if isinstance(res, dict) and res.get("ok"):
                lbl = str(res.get("shard_label") or res.get("account_alias") or acct_used)
                return True, lbl
        except Exception:
            pass
        return False, acct_used


# [PENANDA FUNGSI: E01_03_PENUAI_SUMBER_REDDIT_DAN_WIKIMEDIA]
def _http_get_json(url: str, timeout: int = 18) -> Optional[Dict[str, Any]]:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "application/json, text/plain, */*",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return json.loads(raw)
    except Exception:
        return None


def _fetch_subreddit_rss_fallback(subreddit: str, limit: int = 12) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    rss_url = f"https://www.reddit.com/r/{subreddit}/hot.rss?limit={limit}"
    req = urllib.request.Request(
        rss_url,
        headers={"User-Agent": USER_AGENT, "Accept": "application/atom+xml, application/xml, text/xml"},
    )
    try:
        with urllib.request.urlopen(req, timeout=18) as resp:
            xml_raw = resp.read().decode("utf-8", errors="replace")
        root = ET.fromstring(xml_raw)
        ns = {"atom": "http://www.w3.org/2005/Atom"}
        for entry in root.findall("atom:entry", ns)[:limit]:
            title_el = entry.find("atom:title", ns)
            link_el = entry.find("atom:link", ns)
            id_el = entry.find("atom:id", ns)
            content_el = entry.find("atom:content", ns)
            title = _clean_html_text(title_el.text if title_el is not None and title_el.text else "")
            link = str(link_el.attrib.get("href", "") if link_el is not None else "").strip()
            raw_id = str(id_el.text if id_el is not None and id_el.text else link).strip()
            content_html = content_el.text if content_el is not None and content_el.text else ""
            if not title or not link:
                continue
            img_match = re.search(r'<img[^>]+src=["\']([^"\']+)["\']', content_html, flags=re.IGNORECASE)
            if not img_match:
                img_match = re.search(
                    r'href=["\'](https://i\.redd\.it/[^"\']+|https://preview\.redd\.it/[^"\']+)["\']',
                    content_html,
                )
            image_url = html.unescape(img_match.group(1)) if img_match else ""
            body_txt = _clean_html_text(content_html)
            post_slug = hashlib.sha1(raw_id.encode("utf-8")).hexdigest()[:10]
            items.append(
                {
                    "platform": "reddit_rss",
                    "feed_name": f"r/{subreddit}",
                    "external_post_id": f"reddit_{post_slug}",
                    "source_url": link,
                    "title": title,
                    "raw_text": (
                        f"Photography Feed: r/{subreddit}. Subject: {title}. Field Notes: {body_txt or title}. "
                        f"Camera Context: authentic natural outdoor photography, organic textures, natural lighting."
                    ),
                    "image_url": image_url,
                }
            )
    except Exception:
        pass
    return items


def _fetch_subreddit_posts(subreddit: str, limit: int = 12) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    sort_mode = random.choice(["hot", "top"])
    time_filter = random.choice(["week", "month", "year"])
    url = f"https://www.reddit.com/r/{subreddit}/{sort_mode}.json?limit={limit}&t={time_filter}&raw_json=1"
    data = _http_get_json(url)
    if not data or "data" not in data:
        return _fetch_subreddit_rss_fallback(subreddit, limit=limit)

    for child in data.get("data", {}).get("children", []):
        post = child.get("data", {})
        if not post or post.get("over_18") or post.get("stickied"):
            continue
        post_id = str(post.get("id", "")).strip()
        title = str(post.get("title", "")).strip()
        selftext = str(post.get("selftext", "")).strip()
        permalink = f"https://www.reddit.com{post.get('permalink', '')}"
        if not post_id or not title:
            continue

        image_url = ""
        direct_url = str(post.get("url_overridden_by_dest") or post.get("url") or "")
        if any(direct_url.lower().endswith(ext) for ext in (".jpg", ".jpeg", ".png", ".webp")):
            image_url = direct_url
        else:
            previews = post.get("preview", {}).get("images", [])
            if previews:
                resolutions = previews[0].get("resolutions", [])
                if resolutions:
                    image_url = html.unescape(str(resolutions[-1].get("url", "")))
                else:
                    image_url = html.unescape(str(previews[0].get("source", {}).get("url", "")))

        combined_text = (
            f"Photography Feed: r/{subreddit}. Subject: {title}. "
            f"Field Context: {selftext if selftext else title}. "
            f"Camera Context: authentic natural smartphone field photography, realistic depth and light."
        )
        items.append(
            {
                "platform": "reddit",
                "feed_name": f"r/{subreddit}",
                "external_post_id": f"reddit_{post_id}",
                "source_url": permalink,
                "title": title,
                "raw_text": combined_text,
                "image_url": image_url,
            }
        )
    return items


def _fetch_wikimedia_nature_and_field_photos(feed_tag: str, limit: int = 12) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    if feed_tag == "wikimedia_nature_macro":
        queries = [
            "filetype:bitmap wild mushroom forest moss macro photograph",
            "filetype:bitmap butterfly insect leaf macro nature photography",
            "filetype:bitmap mountain stream waterfall rocks long exposure",
            "filetype:bitmap misty forest sunrise fog pine trees",
        ]
    else:
        queries = [
            "filetype:bitmap wild bird perched branch natural light",
            "filetype:bitmap railway track forest mist countryside",
            "filetype:bitmap wet street night reflections rain bokeh",
            "filetype:bitmap sunset hills river reflection landscape",
        ]
    search_q = random.choice(queries)
    offset_val = random.randint(0, 15)
    url = (
        "https://commons.wikimedia.org/w/api.php?action=query&generator=search"
        f"&gsrsearch={urllib.parse.quote(search_q)}&gsrnamespace=6&gsrlimit={limit}&gsroffset={offset_val}"
        "&prop=imageinfo&iiprop=url|extmetadata&iiurlwidth=640&format=json"
    )
    data = _http_get_json(url)
    pages = (data or {}).get("query", {}).get("pages", {})
    for page_id, pdata in pages.items():
        title = str(pdata.get("title", "")).replace("File:", "").strip()
        ii_list = pdata.get("imageinfo", [])
        if not title or not ii_list:
            continue
        ii = ii_list[0]
        ext = ii.get("extmetadata", {})
        img_desc = _clean_html_text(str(ext.get("ImageDescription", {}).get("value", "")))
        thumb_url = str(ii.get("thumburl") or ii.get("url") or "")
        desc_url = str(ii.get("descriptionurl") or f"https://commons.wikimedia.org/?curid={page_id}")

        combined_text = (
            f"Wikimedia Field Photography ({feed_tag}): {title}. "
            f"Observation Notes: {img_desc if img_desc else title}."
        )
        items.append(
            {
                "platform": "wikimedia_commons",
                "feed_name": feed_tag,
                "external_post_id": f"wm_{page_id}",
                "source_url": desc_url,
                "title": title,
                "raw_text": combined_text,
                "image_url": thumb_url,
            }
        )
    return items


# [PENANDA FUNGSI: E01_04_ANALISIS_VLM_IMEJ_RUJUKAN]
def _extract_vlm_text(res: Any) -> str:
    if isinstance(res, str):
        return res.strip()
    if isinstance(res, dict):
        for k in ("detailed_commentary", "ocr_report", "text", "description", "analysis", "caption", "result"):
            val = res.get(k)
            if isinstance(val, str) and val.strip():
                return val.strip()
    return ""


def inspect_reference_photo_vlm(image_url: str, source_title: str, instruction_en: str) -> str:
    """Memuat turun imej rujukan sementara & menjalankan analisis visual penuh via `core.A05`."""
    if not image_url:
        return ""
    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    tmp_fd, tmp_name = tempfile.mkstemp(prefix="e01_vlm_ref_", suffix=".jpg", dir=str(TEMP_DIR))
    os.close(tmp_fd)
    tmp_path = Path(tmp_name)

    try:
        req = urllib.request.Request(image_url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = resp.read()
        if len(data) < 2048:
            return ""
        tmp_path.write_bytes(data)

        a05_mod: Any = importlib.import_module("core.A05_vlm_ocr_engine")
        res = a05_mod.vlm_ocr_single_image(
            image_source=str(tmp_path),
            image_index=1,
            lang="EN",
            topic_hint=f"{instruction_en[:180]} | Subject: {source_title[:80]}",
            auto_unload=True,
        )
        return _extract_vlm_text(res)
    except Exception:
        return ""
    finally:
        tmp_path.unlink(missing_ok=True)


# [PENANDA FUNGSI: E01_05_ORKESTRASI_TUAIAN_SUMBER_UNIK]
def harvest_pixel_sources(
    target_sources: int = 5,
    use_vlm_ocr: bool = True,
    max_vlm_checks: int = 2,
    mark_redis: bool = True,
    output_json_path: Optional[Path] = DEFAULT_OUTPUT_JSON,
) -> Dict[str, Any]:
    """Menuai calon sumber fotografi unik (bebas pendua 180 hari di Redis) ke JSON sementara."""
    t0 = time.perf_counter()
    rules = load_e01_rules()
    redis_bridge = PixelRedisDedupBridge()

    log_e01(
        f"Memulakan tuaian inspirasi foto Pixel (sasaran={target_sources} | "
        f"had_aksara={rules['max_excerpt_chars']} | sekatan_redis={rules['redis_dedup_ttl_days']} hari)..."
    )

    pool: List[Dict[str, Any]] = []
    chosen_subs = random.sample(rules["subreddits"], k=min(4, len(rules["subreddits"])))
    for sub in chosen_subs:
        pool.extend(_fetch_subreddit_posts(sub, limit=10))

    for feed_tag in rules["open_feeds"]:
        pool.extend(_fetch_wikimedia_nature_and_field_photos(feed_tag, limit=10))

    if not pool:
        fallback_expeditions = [
            ("field_macro_fungi", "Wild bioluminescent mycena mushrooms growing on damp mossy log in tropical rainforest at dawn, macro perspective, soft diffused canopy light."),
            ("field_river_longexp", "Crystal clear mountain stream flowing over smooth granite boulders in misty highland valley, silky long exposure water motion, morning light."),
            ("field_wildlife_bird", "Kingfisher perched quietly on weathered wooden branch above calm river reflection during golden hour, telephoto compression, natural bokeh."),
            ("field_railway_mist", "Weathered steel railway tracks curving through dense pine forest shrouded in early morning fog, atmospheric depth, cool natural tones."),
            ("field_night_street", "Empty rain-slicked asphalt city avenue at night reflecting warm amber streetlights and blurred red tail light trails, Night Sight clarity."),
            ("field_macro_insect", "Swallowtail butterfly resting on wild fern frond with morning dewdrops glistening in soft sunlight, shallow depth of field."),
        ]
        for idx_fb, (tag_fb, desc_fb) in enumerate(fallback_expeditions, start=1):
            pool.append({
                "platform": "field_expedition_seed",
                "feed_name": tag_fb,
                "external_post_id": f"seed_{tag_fb}_{idx_fb}",
                "source_url": f"https://pixel-expedition.local/{tag_fb}/{idx_fb}",
                "title": desc_fb.split(",")[0],
                "raw_text": desc_fb,
                "image_url": "",
            })

    random.shuffle(pool)

    accepted: List[Dict[str, Any]] = []
    skipped_dup = 0
    vlm_used_count = 0

    for item in pool:
        if len(accepted) >= target_sources:
            break

        sample_blob = f"{item.get('title', '')} {item.get('raw_text', '')}".lower()
        if any(bad in sample_blob for bad in ("battery", "android 1", "android 2", "update", "bug", "case", "screen protector", "trade in", "unboxing", "tech support")):
            continue
        url_hash = hashlib.sha1(item["source_url"].encode("utf-8")).hexdigest()
        redis_key = f"sse:e05:src:{url_hash[:20]}"

        if redis_bridge.is_source_seen(redis_key):
            skipped_dup += 1
            continue

        excerpt_1400 = cap_reference_excerpt(item["raw_text"], max_chars=rules["max_excerpt_chars"])
        if len(excerpt_1400) < 35:
            continue

        vlm_notes_full = ""
        if use_vlm_ocr and item.get("image_url") and vlm_used_count < max_vlm_checks:
            log_e01(f"Menjalankan VLM visual inspection penuh untuk {item['external_post_id']}...")
            vlm_notes_full = inspect_reference_photo_vlm(
                image_url=item["image_url"],
                source_title=item["title"],
                instruction_en=rules["vlm_photo_inspection_en"],
            )
            if vlm_notes_full:
                vlm_used_count += 1

        acct_used = redis_bridge.detect_active_account_label(redis_key)
        redis_written = False
        if mark_redis:
            redis_written, acct_used = redis_bridge.mark_source_used(
                redis_key=redis_key,
                metadata={
                    "post_id": item["external_post_id"],
                    "platform": item["platform"],
                    "feed": item["feed_name"],
                    "used_at_utc": now_utc_iso(),
                },
                ttl_days=rules["redis_dedup_ttl_days"],
            )

        source_id = f"psrc_{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}_{len(accepted)+1:02d}_{url_hash[:6]}"
        accepted.append(
            {
                "source_id": source_id,
                "platform": item["platform"],
                "feed_name": item["feed_name"],
                "external_post_id": item["external_post_id"],
                "source_url": item["source_url"],
                "source_url_hash": url_hash,
                "raw_excerpt_1400": excerpt_1400,
                "excerpt_char_count": len(excerpt_1400),
                "vlm_visual_notes": vlm_notes_full,
                "vlm_notes_char_count": len(vlm_notes_full),
                "redis_dedup_key": redis_key,
                "redis_account_used": acct_used,
                "redis_marked": redis_written,
                "redis_ttl_days": rules["redis_dedup_ttl_days"],
                "harvested_at_utc": now_utc_iso(),
            }
        )

    elapsed = round(time.perf_counter() - t0, 2)
    result_bundle: Dict[str, Any] = {
        "ok": len(accepted) > 0,
        "module": "E01_pixel_source_harvester",
        "generated_at_utc": now_utc_iso(),
        "elapsed_sec": elapsed,
        "stats": {
            "pool_fetched": len(pool),
            "skipped_redis_180d_dup": skipped_dup,
            "accepted_count": len(accepted),
            "vlm_inspected_count": vlm_used_count,
            "max_excerpt_chars_rule": rules["max_excerpt_chars"],
            "redis_ttl_days_rule": rules["redis_dedup_ttl_days"],
        },
        "sources": accepted,
    }

    if output_json_path is not None:
        output_json_path.parent.mkdir(parents=True, exist_ok=True)
        output_json_path.write_text(json.dumps(result_bundle, indent=2, ensure_ascii=False), encoding="utf-8")

    log_e01(
        f"Selesai tuaian: {len(accepted)} sumber unik (pendua 180h ditapis={skipped_dup}, VLM={vlm_used_count})",
        elapsed=elapsed,
    )
    return result_bundle


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="E01: Pixel Photography Inspiration Harvester (180d Redis Dedup)")
    parser.add_argument("--sources", type=int, default=3, help="Bilangan sumber unik yang dituai.")
    parser.add_argument("--dry-run", action="store_true", help="Uji tuaian & semakan Redis tanpa menanda kunci baru.")
    parser.add_argument("--skip-vlm", action="store_true", help="Langkau analisis VLM imej rujukan.")
    parser.add_argument("--no-mark-redis", action="store_true", help="Jangan tulis kunci 180 hari ke Redis.")
    args = parser.parse_args()

    do_mark = False if (args.dry_run or args.no_mark_redis) else True
    do_vlm = False if (args.dry_run or args.skip_vlm) else True

    out = harvest_pixel_sources(
        target_sources=args.sources,
        use_vlm_ocr=do_vlm,
        max_vlm_checks=1,
        mark_redis=do_mark,
    )
    tbl = Table(title="Ringkasan Sumber Inspirasi Fotografi (E01)", border_style="cyan")
    tbl.add_column("Source ID", style="bold cyan")
    tbl.add_column("Platform / Feed", style="green")
    tbl.add_column("Aksara", style="yellow")
    tbl.add_column("Kunci Redis (180 Hari)", style="magenta")
    tbl.add_column("Akaun Redis", style="white")
    for s in out["sources"]:
        tbl.add_row(
            s["source_id"],
            s["feed_name"],
            f"{s['excerpt_char_count']}c | VLM:{s['vlm_notes_char_count']}c",
            s["redis_dedup_key"],
            s["redis_account_used"],
        )
    console.print(tbl)
