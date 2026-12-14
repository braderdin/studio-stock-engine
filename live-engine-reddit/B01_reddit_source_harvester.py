#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE (LIVE-ENGINE-REDDIT)
# MODUL : B01_reddit_source_harvester.py (Stateless — Tiada Tulis .db)
# FUNGSI:
#   1. Menuai idea & rujukan visual daripada multi-subreddit serta galeri seni
#      terbuka berdasarkan `prompts/B01_subreddit_harvest_rules.txt`.
#   2. Menguatkuasakan sekatan pendua 180 hari (TTL 15,552,000s) pada Upstash
#      Redis (`core.A01`) serta merekodkan nama kunci & akaun Redis yang aktif.
#   3. Mengehadkan petikan teks rujukan kepada 1,200 - 1,400 aksara.
#   4. Mengekstrak teks OCR & analisis visual penuh (100% tanpa pemotongan)
#      melalui VLM (`core.A05`) jika sumber mempunyai imej rujukan.
# ==============================================================================

from __future__ import annotations

import argparse
import hashlib
import html
import importlib
import inspect
import json
import xml.etree.ElementTree as ET
import os
import random
import re
import sys
import tempfile
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

PROMPT_RULES_PATH = PROJECT_ROOT / "live-engine-reddit" / "prompts" / "B01_subreddit_harvest_rules.txt"
TEMP_DIR = PROJECT_ROOT / "temp"
DEFAULT_OUTPUT_JSON = TEMP_DIR / "b01_harvested_sources.json"

USER_AGENT = "Mozilla/5.0 (compatible; BraderdinVisualArchiveHarvester/1.0; +https://github.com/braderdin)"
console = Console()


def now_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def log_b01(msg: str, elapsed: Optional[float] = None) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    dur = f" [bold yellow]({elapsed:.2f}s)[/bold yellow]" if elapsed is not None else ""
    console.print(f"[dim][{ts}][/dim] [bold cyan][B01-HARVEST][/bold cyan] {msg}{dur}", highlight=False)


def load_b01_rules(rules_path: Path = PROMPT_RULES_PATH) -> Dict[str, Any]:
    """Membaca konfigurasi penuaian daripada 1 fail `.txt` rasmi B01."""
    cfg: Dict[str, Any] = {
        "subreddits": [
            "oilpainting",
            "ImaginaryLandscapes",
            "painting",
            "Watercolor",
            "EarthPorn",
            "Waterfalls",
            "MostBeautiful",
            "SkyPorn",
        ],
        "open_feeds": ["artic_oil_landscapes", "wikimedia_oil_landscapes"],
        "min_excerpt_chars": 1200,
        "max_excerpt_chars": 1400,
        "redis_dedup_ttl_days": 180,
        "vlm_ocr_truncate": False,
        "vlm_ocr_instruction_en": (
            "Inspect this reference image thoroughly. Extract all visible text or inscriptions verbatim "
            "and describe the artistic medium, brushwork, lighting, and landscape composition in complete detail."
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
            cfg["min_excerpt_chars"] = max(800, int(v))
        elif k == "MAX_EXCERPT_CHARS":
            cfg["max_excerpt_chars"] = min(1400, max(1200, int(v)))
        elif k == "REDIS_DEDUP_TTL_DAYS":
            cfg["redis_dedup_ttl_days"] = max(1, int(v))
        elif k == "VLM_OCR_TRUNCATE":
            cfg["vlm_ocr_truncate"] = v.lower() in ("1", "true", "yes")
        elif k == "VLM_OCR_INSTRUCTION_EN":
            cfg["vlm_ocr_instruction_en"] = v
    return cfg


def _clean_html_text(raw_text: str) -> str:
    unescaped = html.unescape(raw_text or "")
    no_tags = re.sub(r"<[^>]+>", " ", unescaped)
    normalized = re.sub(r"\s+", " ", no_tags).strip()
    return normalized


def cap_reference_excerpt(text: str, max_chars: int = 1400) -> str:
    """Memangkas teks rujukan sumber kepada had maksimum 1,200 - 1,400 aksara."""
    cleaned = _clean_html_text(text)
    if len(cleaned) <= max_chars:
        return cleaned
    cut = cleaned[:max_chars]
    last_space = cut.rfind(" ")
    if last_space > int(max_chars * 0.80):
        cut = cut[:last_space]
    return cut.strip()


class RedisDedupBridge:
    """Antaramuka selamat ke `core.A01_redis_shard_manager` untuk kunci 180 hari + pengesanan akaun."""

    def __init__(self) -> None:
        a01_mod = importlib.import_module("core.A01_redis_shard_manager")
        self.mgr: Any = self._resolve_manager(a01_mod)

    @staticmethod
    def _resolve_manager(mod: Any) -> Any:
        for attr in dir(mod):
            if attr.startswith("get_") and callable(getattr(mod, attr)):
                return getattr(mod, attr)()
        for attr in dir(mod):
            val = getattr(mod, attr)
            if not attr.startswith("_") and not isinstance(val, type) and hasattr(val, "__dict__"):
                return val
        for attr in dir(mod):
            val = getattr(mod, attr)
            if isinstance(val, type) and val.__module__ == mod.__name__:
                return val()
        return mod

    def detect_active_account_label(self, key_hint: str = "") -> str:
        """Mengenal pasti nama/alias akaun Upstash Redis yang sedang digunakan."""
        get_acct = getattr(self.mgr, "get_shard_account", None)
        if callable(get_acct):
            try:
                info = get_acct(key_hint or "default")
                if isinstance(info, dict) and info.get("shard_label"):
                    return str(info["shard_label"])
            except Exception:
                pass
        for attr in ("active_account", "current_account", "account_name", "shard_name"):
            val = getattr(self.mgr, attr, None)
            if isinstance(val, str) and val.strip():
                return val.strip()

        for fn_name in ("get_account_for_key", "resolve_shard", "get_shard_info", "get_status"):
            fn = getattr(self.mgr, fn_name, None)
            if callable(fn):
                try:
                    info = fn(key_hint) if fn_name in ("get_account_for_key", "resolve_shard") else fn()
                    if isinstance(info, str) and info.strip():
                        return info.strip()
                    if isinstance(info, dict):
                        for k in ("account", "account_name", "name", "id", "shard", "url"):
                            if info.get(k):
                                raw_v = str(info[k])
                                return urllib.parse.urlparse(raw_v).netloc or raw_v
                    if isinstance(info, list) and info:
                        first = info[0]
                        if isinstance(first, dict):
                            for k in ("account", "account_name", "name", "id", "shard", "url"):
                                if first.get(k):
                                    raw_v = str(first[k])
                                    return urllib.parse.urlparse(raw_v).netloc or raw_v
                except Exception:
                    pass

        for list_attr in ("accounts", "shards", "clients", "_accounts", "_shards"):
            seq = getattr(self.mgr, list_attr, None)
            if isinstance(seq, list) and seq:
                idx = (
                    int(hashlib.sha1(key_hint.encode("utf-8")).hexdigest(), 16) % len(seq)
                    if key_hint
                    else 0
                )
                item = seq[idx]
                if isinstance(item, dict):
                    for k in ("name", "account", "id", "label", "url"):
                        if item.get(k):
                            raw_v = str(item[k])
                            return f"shard_{idx}:{urllib.parse.urlparse(raw_v).netloc or raw_v}"
                return f"redis_shard_{idx}"

        raw_env = os.getenv("REDIS_MULTI_ACCOUNTS_JSON", "").strip()
        if raw_env:
            try:
                parsed = json.loads(raw_env)
                if isinstance(parsed, list) and parsed:
                    idx = (
                        int(hashlib.sha1(key_hint.encode("utf-8")).hexdigest(), 16) % len(parsed)
                        if key_hint
                        else 0
                    )
                    entry = parsed[idx]
                    if isinstance(entry, dict):
                        lbl = entry.get("name") or entry.get("id") or entry.get("label")
                        if lbl:
                            return str(lbl)
                        url_str = str(entry.get("url") or entry.get("UPSTASH_REDIS_REST_URL") or "")
                        host = urllib.parse.urlparse(url_str).netloc
                        if host:
                            return f"shard_{idx}:{host}"
                    return f"redis_shard_{idx}"
            except Exception:
                pass
        return "upstash_redis_default"

    def _call_mgr_dynamic(self, fn: Any, kwargs_pool: Dict[str, Any], positional_args: Tuple[Any, ...]) -> Tuple[bool, Any]:
        try:
            sig = inspect.signature(fn)
            params = sig.parameters
            if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
                return True, fn(**kwargs_pool)
            filtered = {k: v for k, v in kwargs_pool.items() if k in params}
            if filtered:
                return True, fn(**filtered)
        except Exception:
            pass
        try:
            return True, fn(*positional_args)
        except Exception:
            return False, None

    def is_source_seen(self, redis_key: str) -> bool:
        exists_fn = getattr(self.mgr, "exists_key", None)
        if callable(exists_fn):
            try:
                res = exists_fn(key=redis_key)
                if isinstance(res, dict) and res.get("ok"):
                    return bool(int(res.get("data") or 0) > 0)
            except Exception:
                pass
        # Hanya semak kaedah bacaan nilai/kewujudan kunci sebenar (elak get_shard / get_account)
        exact_names = ("exists", "key_exists", "has_key", "is_duplicate", "check_dedup", "get_json", "get", "read_json")
        for fn_name in exact_names:
            fn = getattr(self.mgr, fn_name, None)
            if not callable(fn):
                continue
            ok, res = self._call_mgr_dynamic(
                fn,
                {"key": redis_key, "redis_key": redis_key, "dedup_key": redis_key},
                (redis_key,),
            )
            if not ok or res is None:
                continue
            if isinstance(res, bool):
                return res
            if isinstance(res, (int, float)):
                return res > 0
            if isinstance(res, dict) and ("post_id" in res or "used_at_utc" in res or "value" in res):
                return True
            if isinstance(res, str) and res.strip() and not res.startswith("shard_") and "upstash.io" not in res:
                return True
        return False

    def mark_source_used(self, redis_key: str, metadata: Dict[str, Any], ttl_days: int = 180) -> Tuple[bool, str]:
        ttl_sec = int(ttl_days * 86400)
        payload_str = json.dumps(metadata, ensure_ascii=False)
        acct_used = self.detect_active_account_label(redis_key)

        set_val_fn = getattr(self.mgr, "set_value", None)
        if callable(set_val_fn):
            try:
                res = set_val_fn(key=redis_key, value=metadata, ttl_seconds=ttl_sec)
                if isinstance(res, dict) and res.get("ok"):
                    lbl = str(res.get("shard_label") or res.get("account_alias") or acct_used)
                    return True, lbl
            except Exception:
                pass

        candidate_names = ["set_with_ttl", "setex", "set_json", "set_key", "set", "mark_seen", "record_dedup"]
        for attr in dir(self.mgr):
            if not attr.startswith("_") and any(k in attr.lower() for k in ("set", "put", "save", "write", "mark", "dedup")):
                if attr not in candidate_names:
                    candidate_names.append(attr)

        for fn_name in candidate_names:
            fn = getattr(self.mgr, fn_name, None)
            if not callable(fn):
                continue
            kw_pool = {
                "key": redis_key,
                "redis_key": redis_key,
                "value": payload_str,
                "data": metadata,
                "payload": payload_str,
                "ttl": ttl_sec,
                "ttl_sec": ttl_sec,
                "ttl_seconds": ttl_sec,
                "ex": ttl_sec,
            }
            pos_variants = [
                (redis_key, payload_str, ttl_sec),
                (redis_key, ttl_sec, payload_str),
                (redis_key, payload_str),
            ]
            for pos in pos_variants:
                ok, res = self._call_mgr_dynamic(fn, kw_pool, pos)
                if ok and res is not False:
                    return True, acct_used
        return False, acct_used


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
                img_match = re.search(r'href=["\'](https://i\.redd\.it/[^"\']+|https://preview\.redd\.it/[^"\']+)["\']', content_html)
            image_url = html.unescape(img_match.group(1)) if img_match else ""
            body_txt = _clean_html_text(content_html)
            post_slug = hashlib.sha1(raw_id.encode("utf-8")).hexdigest()[:10]
            items.append(
                {
                    "platform": "reddit_rss",
                    "subreddit_or_feed": f"r/{subreddit}",
                    "external_post_id": f"reddit_{post_slug}",
                    "source_url": link,
                    "title": title,
                    "raw_text": (
                        f"Subreddit: r/{subreddit}. Title: {title}. Notes: {body_txt or title}. "
                        f"Visual Theme: scenic oil painting, atmospheric nature landscape, fine brushwork."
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

        # Ekstrak URL imej pratonton jika ada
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
            f"Subreddit: r/{subreddit}. Title: {title}. "
            f"Notes & Context: {selftext if selftext else title}. "
            f"Visual Theme: scenic oil painting, atmospheric nature landscape, fine brushwork."
        )
        items.append(
            {
                "platform": "reddit",
                "subreddit_or_feed": f"r/{subreddit}",
                "external_post_id": f"reddit_{post_id}",
                "source_url": permalink,
                "title": title,
                "raw_text": combined_text,
                "image_url": image_url,
            }
        )
    return items


def _fetch_artic_landscapes(limit: int = 12) -> List[Dict[str, Any]]:
    """Sumber terbuka kurator seni Art Institute of Chicago (lukisan cat minyak & pemandangan)."""
    items: List[Dict[str, Any]] = []
    query_term = random.choice(
        [
            "oil painting mountain waterfall",
            "landscape oil on canvas lake",
            "impressionist river forest autumn painting",
            "dramatic sky valley oil painting",
        ]
    )
    page_num = random.randint(1, 30)
    encoded_q = urllib.parse.quote(query_term)
    url = (
        f"https://api.artic.edu/api/v1/artworks/search?q={encoded_q}&page={page_num}&limit={limit}"
        "&fields=id,title,artist_display,medium_display,description,short_description,place_of_origin,image_id"
    )
    data = _http_get_json(url)
    if not data or "data" not in data:
        return items

    iiif_base = data.get("config", {}).get("iiif_url", "https://www.artic.edu/iiif/2")
    for art in data.get("data", []):
        art_id = str(art.get("id", "")).strip()
        title = str(art.get("title", "")).strip()
        if not art_id or not title:
            continue
        if any(w in title.lower() for w in ("portrait", "self-portrait", "bust of", "head of", "nude", "figure study")):
            continue
        medium = str(art.get("medium_display") or "Oil on canvas").strip()
        desc = _clean_html_text(str(art.get("description") or art.get("short_description") or ""))
        origin = str(art.get("place_of_origin") or "").strip()
        image_id = str(art.get("image_id") or "").strip()
        image_url = f"{iiif_base}/{image_id}/full/640,/0/default.jpg" if image_id else ""

        combined_text = (
            f"Art Institute Curated Work: {title}. Medium: {medium}. Origin: {origin}. "
            f"Curatorial Description: {desc if desc else title}."
        )
        items.append(
            {
                "platform": "artic_open_access",
                "subreddit_or_feed": "artic_oil_landscapes",
                "external_post_id": f"artic_{art_id}",
                "source_url": f"https://www.artic.edu/artworks/{art_id}",
                "title": title,
                "raw_text": combined_text,
                "image_url": image_url,
            }
        )
    return items


def _fetch_wikimedia_landscapes(limit: int = 12) -> List[Dict[str, Any]]:
    """Sumber terbuka Wikimedia Commons kategori lukisan pemandangan cat minyak."""
    items: List[Dict[str, Any]] = []
    cat = random.choice(
        [
            "Category:Oil_paintings_of_landscapes",
            "Category:Oil_paintings_of_waterfalls",
            "Category:Oil_paintings_of_mountains",
            "Category:Oil_paintings_of_lakes",
        ]
    )
    search_q = random.choice([
        "filetype:bitmap oil painting waterfall landscape",
        "filetype:bitmap oil painting mountain lake forest",
        "filetype:bitmap oil painting river valley sunset",
        "filetype:bitmap watercolor landscape hills stream",
    ])
    offset_val = random.randint(0, 180)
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
            f"Wikimedia Scenic Archive ({cat}): {title}. "
            f"Artwork Details: {img_desc if img_desc else title}."
        )
        items.append(
            {
                "platform": "wikimedia_commons",
                "subreddit_or_feed": cat,
                "external_post_id": f"wm_{page_id}",
                "source_url": desc_url,
                "title": title,
                "raw_text": combined_text,
                "image_url": thumb_url,
            }
        )
    return items


def _extract_vlm_dict_text(res: Any) -> str:
    if isinstance(res, str):
        return res.strip()
    if isinstance(res, dict):
        for k in ("text", "response", "output", "content", "description", "ocr_text", "analysis", "caption", "result"):
            val = res.get(k)
            if isinstance(val, str) and val.strip():
                return val.strip()
        ignore_keys = {"ok", "status", "error", "model", "device", "backend", "elapsed_sec", "image_path"}
        str_vals = [
            v.strip()
            for k, v in res.items()
            if k not in ignore_keys and isinstance(v, str) and len(v.strip()) > 15
        ]
        if str_vals:
            return max(str_vals, key=len)
    return ""


def extract_full_vlm_ocr(image_url: str, instruction_en: str) -> str:
    """Memuat turun imej rujukan sementara & mengekstrak teks OCR/visual 100% PENUH (tanpa potong)."""
    if not image_url:
        return ""
    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    tmp_fd, tmp_name = tempfile.mkstemp(prefix="b01_vlm_ref_", suffix=".jpg", dir=str(TEMP_DIR))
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
        direct_vlm = getattr(a05_mod, "vlm_ocr_single_image", None)
        if callable(direct_vlm):
            res = direct_vlm(
                image_source=str(tmp_path),
                image_index=1,
                lang="EN",
                topic_hint=f"Fine art landscape and scenic composition: {source_title}",
                auto_unload=True,
            )
            return _extract_vlm_dict_text(res)
        targets: List[Any] = [a05_mod]
        for attr in dir(a05_mod):
            val = getattr(a05_mod, attr)
            if attr.startswith("get_") and callable(val):
                try:
                    targets.insert(0, val())
                except Exception:
                    pass
            elif isinstance(val, type) and getattr(val, "__module__", "") == a05_mod.__name__:
                try:
                    targets.append(val())
                except Exception:
                    pass

        vlm_obj: Any = targets[0]
        vlm_fn: Optional[Any] = None
        preferred_names = ("analyze_image", "describe_image", "ocr_image", "infer_image", "extract_text", "inspect_image", "run_vlm", "caption_image")
        for tgt in targets:
            for m in preferred_names:
                fn = getattr(tgt, m, None)
                if callable(fn):
                    vlm_obj, vlm_fn = tgt, fn
                    break
            if vlm_fn is not None:
                break
        if vlm_fn is None:
            for tgt in targets:
                for attr in dir(tgt):
                    if attr.startswith("_") or attr.startswith("get_") or attr == "unload":
                        continue
                    fn = getattr(tgt, attr, None)
                    if callable(fn) and any(k in attr.lower() for k in ("vlm", "ocr", "analy", "describ", "inspect", "caption", "extract", "infer")):
                        vlm_obj, vlm_fn = tgt, fn
                        break
                if vlm_fn is not None:
                    break

        if not callable(vlm_fn):
            return ""
        try:
            kw_all = {
                "image_path": str(tmp_path),
                "img_path": str(tmp_path),
                "path": str(tmp_path),
                "image": str(tmp_path),
                "prompt": instruction_en,
                "question": instruction_en,
                "instruction": instruction_en,
                "auto_unload": True,
            }
            try:
                sig = inspect.signature(vlm_fn)
                params = sig.parameters
                if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
                    res = vlm_fn(**kw_all)
                else:
                    filtered = {k: v for k, v in kw_all.items() if k in params}
                    res = vlm_fn(**filtered) if filtered else vlm_fn(str(tmp_path), instruction_en)
            except Exception:
                res = vlm_fn(str(tmp_path), instruction_en)
            # PENTING: Teks OCR/VLM TIDAK DIPOTONG langsung (100% penuh)
            return _extract_vlm_dict_text(res)
        finally:
            unload_fn = getattr(vlm_obj, "unload", None)
            if callable(unload_fn):
                unload_fn()
    except Exception:
        return ""
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def harvest_unique_sources(
    target_sources: int = 6,
    use_vlm_ocr: bool = True,
    max_vlm_checks: int = 2,
    mark_redis: bool = True,
    output_json_path: Optional[Path] = DEFAULT_OUTPUT_JSON,
) -> Dict[str, Any]:
    """Menuai calon sumber unik (bebas pendua 180 hari di Redis) dan menyimpan ke JSON sementara."""
    t0 = time.perf_counter()
    rules = load_b01_rules()
    redis_bridge = RedisDedupBridge()

    log_b01(
        f"Memulakan tuaian sumber (sasaran={target_sources} | had_aksara={rules['max_excerpt_chars']} | "
        f"sekatan_redis={rules['redis_dedup_ttl_days']} hari)..."
    )

    pool: List[Dict[str, Any]] = []
    chosen_subs = random.sample(rules["subreddits"], k=min(4, len(rules["subreddits"])))
    for sub in chosen_subs:
        pool.extend(_fetch_subreddit_posts(sub, limit=10))

    if "artic_oil_landscapes" in rules["open_feeds"]:
        pool.extend(_fetch_artic_landscapes(limit=10))
    if "wikimedia_oil_landscapes" in rules["open_feeds"]:
        pool.extend(_fetch_wikimedia_landscapes(limit=10))

    random.shuffle(pool)

    accepted: List[Dict[str, Any]] = []
    skipped_dup = 0
    vlm_used_count = 0

    for item in pool:
        if len(accepted) >= target_sources:
            break

        url_hash = hashlib.sha1(item["source_url"].encode("utf-8")).hexdigest()
        redis_key = f"sse:b05:src:{url_hash[:20]}"

        if redis_bridge.is_source_seen(redis_key):
            skipped_dup += 1
            continue

        excerpt_1400 = cap_reference_excerpt(item["raw_text"], max_chars=rules["max_excerpt_chars"])
        if len(excerpt_1400) < 40:
            continue

        vlm_ocr_full = ""
        if use_vlm_ocr and item.get("image_url") and vlm_used_count < max_vlm_checks:
            log_b01(f"Menjalankan VLM OCR penuh (tanpa potong) untuk {item['external_post_id']}...")
            vlm_ocr_full = extract_full_vlm_ocr(item["image_url"], rules["vlm_ocr_instruction_en"])
            if vlm_ocr_full:
                vlm_used_count += 1

        acct_used = redis_bridge.detect_active_account_label(redis_key)
        redis_written = False
        if mark_redis:
            redis_written, acct_used = redis_bridge.mark_source_used(
                redis_key=redis_key,
                metadata={
                    "post_id": item["external_post_id"],
                    "platform": item["platform"],
                    "feed": item["subreddit_or_feed"],
                    "used_at_utc": now_utc_iso(),
                },
                ttl_days=rules["redis_dedup_ttl_days"],
            )

        source_id = f"src_{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}_{len(accepted)+1:02d}_{url_hash[:6]}"
        accepted.append(
            {
                "source_id": source_id,
                "platform": item["platform"],
                "subreddit_or_feed": item["subreddit_or_feed"],
                "external_post_id": item["external_post_id"],
                "source_url": item["source_url"],
                "source_url_hash": url_hash,
                "raw_excerpt_1400": excerpt_1400,
                "excerpt_char_count": len(excerpt_1400),
                "vlm_full_ocr_notes": vlm_ocr_full,
                "vlm_ocr_char_count": len(vlm_ocr_full),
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
        "module": "B01_reddit_source_harvester",
        "generated_at_utc": now_utc_iso(),
        "elapsed_sec": elapsed,
        "stats": {
            "pool_fetched": len(pool),
            "skipped_redis_180d_dup": skipped_dup,
            "accepted_count": len(accepted),
            "vlm_ocr_extracted_count": vlm_used_count,
            "max_excerpt_chars_rule": rules["max_excerpt_chars"],
            "redis_ttl_days_rule": rules["redis_dedup_ttl_days"],
        },
        "sources": accepted,
    }

    if output_json_path is not None:
        output_json_path.parent.mkdir(parents=True, exist_ok=True)
        output_json_path.write_text(json.dumps(result_bundle, indent=2, ensure_ascii=False), encoding="utf-8")

    log_b01(
        f"Selesai tuaian: {len(accepted)} sumber unik (pendua 180h ditapis={skipped_dup}, VLM OCR={vlm_used_count})",
        elapsed=elapsed,
    )
    return result_bundle


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="B01: Multi-Subreddit & Open Art Harvester (180d Redis Dedup)")
    parser.add_argument("--sources", type=int, default=3, help="Bilangan sumber unik yang dituai.")
    parser.add_argument("--skip-vlm", action="store_true", help="Langkau ekstraksi VLM OCR imej rujukan.")
    parser.add_argument("--no-mark-redis", action="store_true", help="Jangan tulis kunci 180 hari ke Redis.")
    args = parser.parse_args()

    out = harvest_unique_sources(
        target_sources=args.sources,
        use_vlm_ocr=not args.skip_vlm,
        max_vlm_checks=1,
        mark_redis=not args.no_mark_redis,
    )
    tbl = Table(title="Ringkasan Sumber Dituai (B01)", border_style="cyan")
    tbl.add_column("Source ID", style="bold cyan")
    tbl.add_column("Platform / Feed", style="green")
    tbl.add_column("Aksara", style="yellow")
    tbl.add_column("Kunci Redis (180 Hari)", style="magenta")
    tbl.add_column("Akaun Redis", style="white")
    for s in out["sources"]:
        tbl.add_row(
            s["source_id"],
            s["subreddit_or_feed"],
            f"{s['excerpt_char_count']}c | OCR:{s['vlm_ocr_char_count']}c",
            s["redis_dedup_key"],
            s["redis_account_used"],
        )
    console.print(tbl)
