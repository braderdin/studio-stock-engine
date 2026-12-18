#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE (LIVE CREATIVE PIXEL ART)
# MODUL : G09_pixelart_creative_engine.py
# FUNGSI:
#   Enjin pengeluaran khas Pixel Art:
#     - 1 LoRA terkunci      : pixelart
#     - 1 Upscaler terkunci  : anime (RealESRGAN_x4plus_anime_6B.pth)
#     - VLM padat ~500 aksara (tentukan T2I tanpa teks vs I2I ada teks)
#     - Prom LLM terperinci + tajuk kreatif anti-ulangan
#     - Redis dedup TTL 10 hari (sse:g09_pixelart:src:<hash>)
#     - Vector tetingkap 5 hari (namespace: g09_pixelart_styles)
#     - SQLite berasingan    : data/G_creative/G09_pixelart_archive.db
#     - Awalan fail Telegram : g09_px_<timestamp>_<id>.jpg
# ==============================================================================

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from rich.console import Console

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENGINE_DIR = Path(__file__).resolve().parent
for _p in (str(PROJECT_ROOT), str(ENGINE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core_mini_engine.F01_hf_mini_space_guard import unload_mini_space_ram
from core_mini_engine.F02_hf_qwen35_llm_engine import get_mini_llm_engine
from core_mini_engine.F03_hf_qwen35_vlm_auditor import get_mini_vlm_auditor
from G01_ss_www_session_harvester import harvest_reference_images, mark_shutterstock_source_status
from G04_flux_lora_upscale_renderer import render_and_upscale_item
from G05_metadata_profile_packager import package_and_upload_item
from G08_pexels_fallback_harvester import harvest_pexels_fallback_images, mark_pexels_source_status

PROMPTS_DIR = ENGINE_DIR / "prompts"
SEED_KEYWORDS_PATH = PROMPTS_DIR / "G09_pixelart_seed_keywords.txt"
LLM_T2I_PROMPT_PATH = PROMPTS_DIR / "G09_pixelart_llm_t2i_system.txt"
LLM_I2I_PROMPT_PATH = PROMPTS_DIR / "G09_pixelart_llm_i2i_system.txt"

DB_PATH = PROJECT_ROOT / "data" / "G_creative" / "G09_pixelart_archive.db"
OUT_DIR = PROJECT_ROOT / "temp" / "g09_renders"
REPORT_JSON = PROJECT_ROOT / "temp" / "g09_pixelart_last_run.json"

LOCKED_LORA = "pixelart"
LOCKED_UPSCALER = "anime"
VLM_MAX_CHARS = 500
REDIS_TTL_DAYS = 10
REDIS_TTL_SECONDS = REDIS_TTL_DAYS * 86400
REDIS_KEY_PREFIX = "sse:g09_pixelart:"
VECTOR_NAMESPACE = "g09_pixelart_styles"
VECTOR_WINDOW_DAYS = 5
VECTOR_WINDOW_SECONDS = VECTOR_WINDOW_DAYS * 86400
FILE_PREFIX = "g09_px"

console = Console()


# [PENANDA FUNGSI: G09_01_UTILITI_LOG_DAN_TEKS]
def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def log_g09(msg: str) -> None:
    console.print(f"[dim]{_utc_now()}[/dim] [bold magenta]G09-PIXELART[/bold magenta] {msg}")


def _extract_json_object(raw_text: str) -> Dict[str, Any]:
    txt = (raw_text or "").strip()
    if not txt:
        return {}
    if txt.startswith("```"):
        txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt, flags=re.IGNORECASE | re.DOTALL).strip()
    try:
        obj = json.loads(txt)
        return obj if isinstance(obj, dict) else {}
    except Exception:
        pass
    m = re.search(r"\{[\s\S]*\}", txt)
    if m:
        try:
            obj = json.loads(m.group(0))
            return obj if isinstance(obj, dict) else {}
        except Exception:
            return {}
    return {}


def load_pixelart_keywords() -> List[str]:
    if not SEED_KEYWORDS_PATH.exists():
        return []
    return [
        line.strip()
        for line in SEED_KEYWORDS_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]


def _make_source_hash(src: Dict[str, Any]) -> str:
    local_p = Path(str(src.get("local_image_path") or src.get("local_path") or src.get("image_path") or ""))
    if local_p.exists() and local_p.is_file():
        return hashlib.sha1(local_p.read_bytes()).hexdigest()[:16]
    key = str(
        src.get("source_id")
        or src.get("ss_id")
        or src.get("pexels_id")
        or src.get("item_url")
        or src.get("preview_url")
        or src.get("image_url")
        or local_p.name
        or ""
    )
    return hashlib.sha1(key.encode("utf-8", errors="ignore")).hexdigest()[:16]


# [PENANDA FUNGSI: G09_02_SQLITE_ARCHIVE_DAN_TAJUK_TERAKHIR]
def init_g09_db() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS g09_runs (
            run_id TEXT PRIMARY KEY,
            started_utc TEXT,
            finished_utc TEXT,
            requested_limit INTEGER,
            completed_count INTEGER,
            steps INTEGER,
            i2i_steps INTEGER
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS g09_sources (
            source_id TEXT PRIMARY KEY,
            run_id TEXT,
            source_origin TEXT,
            keyword TEXT,
            source_url TEXT,
            source_hash TEXT,
            vlm_full_notes TEXT,
            kept_greeting_text TEXT,
            stripped_signmark TEXT,
            render_mode TEXT,
            created_utc TEXT
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS g09_assets (
            asset_id TEXT PRIMARY KEY,
            run_id TEXT,
            source_id TEXT,
            source_origin TEXT,
            source_hash TEXT,
            theme_keyword TEXT,
            render_mode TEXT,
            title_en TEXT,
            palette_signature TEXT,
            output_filename TEXT,
            final_dims TEXT,
            output_mb REAL,
            telegram_ok INTEGER,
            created_ts REAL,
            created_utc TEXT
        )
        """
    )
    # Tambah lajur lengkap pada g09_assets jika DB lama sudah wujud
    existing_cols = {row[1] for row in conn.execute("PRAGMA table_info(g09_assets)").fetchall()}
    extra_cols = [
        ("description_en", "TEXT DEFAULT ''"),
        ("keywords_csv", "TEXT DEFAULT ''"),
        ("final_prompt_en", "TEXT DEFAULT ''"),
        ("lora_used", "TEXT DEFAULT ''"),
        ("upscaler_used", "TEXT DEFAULT ''"),
        ("aspect_ratio", "TEXT DEFAULT ''"),
        ("megapixels", "REAL DEFAULT 0.0"),
        ("jpeg_quality", "INTEGER DEFAULT 100"),
        ("metadata_profile_id", "TEXT DEFAULT ''"),
        ("sha256_hash", "TEXT DEFAULT ''"),
    ]
    for col_name, col_def in extra_cols:
        if col_name not in existing_cols:
            conn.execute(f"ALTER TABLE g09_assets ADD COLUMN {col_name} {col_def}")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS g09_cloud_pointers (
            pointer_id TEXT PRIMARY KEY,
            asset_id TEXT,
            telegram_channel_id TEXT,
            telegram_message_id TEXT,
            telegram_file_id TEXT,
            telegram_file_name TEXT,
            telegram_bot_alias TEXT,
            redis_meta_key TEXT,
            vector_namespace TEXT,
            vector_doc_id TEXT,
            asset_status TEXT,
            ss_review_status TEXT,
            ss_reject_reason TEXT,
            created_utc TEXT
        )
        """
    )
    conn.commit()
    return conn


def get_recent_titles(conn: sqlite3.Connection, limit: int = 15) -> List[str]:
    rows = conn.execute(
        "SELECT title_en FROM g09_assets WHERE title_en IS NOT NULL AND title_en != '' "
        "ORDER BY created_ts DESC LIMIT ?",
        (int(limit),),
    ).fetchall()
    return [str(r[0]).strip() for r in rows if r and r[0]]


# [PENANDA FUNGSI: G09_03_REDIS_10H_DAN_VECTOR_5H]
def _get_redis_client() -> Optional[Any]:
    raw = os.getenv("REDIS_MULTI_ACCOUNTS_JSON", "").strip()
    if not raw:
        return None
    try:
        from upstash_redis import Redis

        accounts = json.loads(raw)
        if isinstance(accounts, list) and accounts:
            acc = accounts[0]
            url = str(acc.get("url") or acc.get("UPSTASH_REDIS_REST_URL") or "").strip()
            token = str(acc.get("token") or acc.get("UPSTASH_REDIS_REST_TOKEN") or "").strip()
            if url and token:
                return Redis(url=url, token=token)
    except Exception:
        return None
    return None


def redis_is_seen_10d(client: Any, src_hash: str) -> bool:
    if client is None or not src_hash:
        return False
    try:
        val = client.get(f"{REDIS_KEY_PREFIX}src:{src_hash}")
        return val is not None
    except Exception:
        return False


def redis_mark_seen_10d(client: Any, src_hash: str, status: str) -> None:
    if client is None or not src_hash:
        return
    try:
        client.set(f"{REDIS_KEY_PREFIX}src:{src_hash}", status, ex=REDIS_TTL_SECONDS)
    except Exception:
        pass


def _get_vector_index() -> Optional[Any]:
    raw = os.getenv("VECTOR_MULTI_ACCOUNTS_JSON", "").strip()
    if not raw:
        return None
    try:
        from upstash_vector import Index

        accounts = json.loads(raw)
        if isinstance(accounts, list) and accounts:
            acc = accounts[0]
            url = str(acc.get("url") or acc.get("UPSTASH_VECTOR_REST_URL") or "").strip()
            token = str(acc.get("token") or acc.get("UPSTASH_VECTOR_REST_TOKEN") or "").strip()
            if url and token:
                return Index(url=url, token=token)
    except Exception:
        return None
    return None


def vector_query_recent_5d(index: Any, query_text: str, top_k: int = 5) -> List[Dict[str, Any]]:
    if index is None or not query_text.strip():
        return []
    cutoff = time.time() - VECTOR_WINDOW_SECONDS
    recent: List[Dict[str, Any]] = []
    try:
        hits = index.query(
            data=query_text[:400],
            top_k=max(3, top_k),
            include_metadata=True,
            namespace=VECTOR_NAMESPACE,
        )
        for h in hits or []:
            meta = getattr(h, "metadata", None) or {}
            ts = float(meta.get("created_ts") or 0.0)
            if ts >= cutoff:
                recent.append({
                    "title_en": str(meta.get("title_en") or ""),
                    "palette_signature": str(meta.get("palette_signature") or ""),
                    "theme_keyword": str(meta.get("theme_keyword") or ""),
                })
            else:
                vid = getattr(h, "id", None)
                if vid:
                    try:
                        index.delete(ids=[str(vid)], namespace=VECTOR_NAMESPACE)
                    except Exception:
                        pass
    except Exception:
        return []
    return recent


def vector_upsert_5d(index: Any, asset_id: str, title_en: str, palette: str, theme: str) -> None:
    if index is None or not title_en:
        return
    try:
        index.upsert(
            vectors=[
                (
                    asset_id,
                    f"{title_en} | {palette} | {theme}",
                    {
                        "title_en": title_en,
                        "palette_signature": palette,
                        "theme_keyword": theme,
                        "created_ts": time.time(),
                    },
                )
            ],
            namespace=VECTOR_NAMESPACE,
        )
    except Exception:
        pass


# [PENANDA FUNGSI: G09_04_VLM_500_AKSARA_DAN_LLM_KREATIF]
def run_g09_vlm_500(image_path: Path) -> Dict[str, Any]:
    vlm = get_mini_vlm_auditor()
    prompt = (
        "Describe this reference image concisely in strictly under 500 characters as JSON only: "
        '{"scene_summary":"short description","detected_greeting_text":"exact short greeting or NONE",'
        '"detected_signmarks":"watermarks/logos or NONE","suggested_aspect_ratio":"16:9 or 3:2 or 1:1"}'
    )
    res = vlm.analyze_single_image(
        image_source=str(image_path),
        image_max_dim=512,
        custom_prompt=prompt,
        custom_system_prompt="You are a concise image captioner. Reply with plain valid JSON only.",
        temperature=0.2,
        max_tokens=3000,
    )
    raw = str(
        res.get("text")
        or res.get("raw_text")
        or res.get("analysis")
        or res.get("content")
        or res.get("output")
        or ""
    ).strip()
    data = _extract_json_object(raw)
    summary = str(data.get("scene_summary") or raw)[:VLM_MAX_CHARS].strip()
    greeting = str(data.get("detected_greeting_text") or "NONE").strip()
    signmark = str(data.get("detected_signmarks") or "NONE").strip()
    ratio = str(data.get("suggested_aspect_ratio") or "16:9").strip()
    if ratio not in ("16:9", "3:2", "4:3", "1:1", "2:3", "9:16"):
        ratio = "16:9"
    is_i2i = bool(greeting and greeting.upper() not in ("NONE", "NULL", "N/A", ""))
    return {
        "ok": bool(res.get("ok")) and bool(summary),
        "error": str(res.get("error") or ("VLM output kosong" if not summary else "")),
        "res_keys": list(res.keys()) if isinstance(res, dict) else [],
        "scene_summary": summary,
        "scene_chars": len(summary),
        "detected_greeting_text": greeting if is_i2i else "NONE",
        "detected_signmarks": signmark,
        "suggested_aspect_ratio": ratio,
        "render_mode": "I2I" if is_i2i else "T2I",
        "elapsed_sec": float(res.get("elapsed_sec") or 0.0),
    }


def run_g09_llm_restyle(
    *,
    src: Dict[str, Any],
    vlm_data: Dict[str, Any],
    recent_titles: List[str],
    recent_vectors: List[Dict[str, Any]],
) -> Dict[str, Any]:
    llm = get_mini_llm_engine()
    is_i2i = vlm_data["render_mode"] == "I2I"
    sys_path = LLM_I2I_PROMPT_PATH if is_i2i else LLM_T2I_PROMPT_PATH
    sys_prompt = sys_path.read_text(encoding="utf-8")

    payload = {
        "theme_keyword": src.get("theme_keyword") or "pixel art scene",
        "render_mode": vlm_data["render_mode"],
        "vlm_scene_note_max_500_chars": vlm_data["scene_summary"],
        "detected_greeting_text_TO_KEEP": vlm_data["detected_greeting_text"],
        "detected_signmarks_TO_STRIP": vlm_data["detected_signmarks"],
        "suggested_aspect_ratio": vlm_data["suggested_aspect_ratio"],
        "avoid_recent_titles": recent_titles[:15],
        "recent_5d_vector_styles": recent_vectors[:5],
    }

    res = llm.generate_stateless(
        user_prompt=f"Create a fresh, vivid pixel art prompt and a UNIQUE creative stock title.\n\n{json.dumps(payload, ensure_ascii=False, indent=2)}",
        system_prompt=sys_prompt,
        temperature=0.55,
        max_tokens=5000,
        json_mode=True,
        enable_thinking=False,
        task_tag="G09_PIXELART_LLM",
    )
    data = _extract_json_object(str(res.get("text") or ""))
    final_prompt = str(data.get("final_prompt_en") or "").strip()
    if not final_prompt:
        return {"ok": False, "error": "LLM G09 tidak memulangkan final_prompt_en."}

    ratio = str(data.get("suggested_aspect_ratio") or vlm_data["suggested_aspect_ratio"]).strip()
    if ratio not in ("16:9", "3:2", "4:3", "1:1", "2:3", "9:16"):
        ratio = "16:9"

    title_en = str(data.get("title_en") or "").strip() or f"{src.get('theme_keyword', 'Pixel Scene').title()} Horizon"
    raw_kws = data.get("keywords_en")
    kws = raw_kws if isinstance(raw_kws, list) else []
    clean_kws = [str(k).strip().lower() for k in kws if str(k).strip()][:45]
    if "pixel art" not in clean_kws:
        clean_kws.insert(0, "pixel art")

    try:
        strength = max(0.62, min(0.74, float(data.get("i2i_strength") or 0.68))) if is_i2i else 0.0
    except Exception:
        strength = 0.68 if is_i2i else 0.0

    return {
        "ok": True,
        "source_id": src.get("source_id") or "",
        "theme_keyword": src.get("theme_keyword") or "",
        "render_mode": vlm_data["render_mode"],
        "init_image_path": str(src.get("local_image_path") or "") if is_i2i else "",
        "i2i_strength": round(strength, 2),
        "kept_greeting_text": str(data.get("kept_greeting_text") or vlm_data["detected_greeting_text"]) if is_i2i else "NONE",
        "suggested_aspect_ratio": ratio,
        "final_prompt_en": final_prompt,
        "negative_prompt_en": str(data.get("negative_prompt_en") or "watermark, signature, white borders, blurry, realistic human face"),
        "recommended_loras": [{"name": LOCKED_LORA, "weight": 0.85}],
        "recommended_upscaler": LOCKED_UPSCALER,
        "title_en": title_en,
        "description_en": str(data.get("description_en") or title_en),
        "keywords_en": clean_kws,
        "palette_signature": str(data.get("palette_signature") or ""),
        "elapsed_sec": float(res.get("elapsed_sec") or 0.0),
    }


# [PENANDA FUNGSI: G09_05_ORKESTRASI_UTAMA]
def run_pixelart_pipeline(*, limit: int = 5, steps: int = 4, i2i_steps: int = 6, dry_run: bool = False) -> Dict[str, Any]:
    if int(limit) <= 0:
        log_g09("SKIP G09: limit=0 diterima — melangkau enjin Pixel Art.")
        return {"ok": True, "skipped": True, "module": "G09_pixelart_creative_engine", "requested_limit": int(limit)}
    keywords = load_pixelart_keywords()
    run_id = f"{FILE_PREFIX}_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    conn = init_g09_db()

    if dry_run:
        recent_t = get_recent_titles(conn, limit=5)
        total_assets = conn.execute("SELECT COUNT(*) FROM g09_assets").fetchone()[0]
        conn.close()
        return {
            "ok": True,
            "module": "G09_pixelart_creative_engine",
            "mode": "DRY_RUN",
            "run_id": run_id,
            "file_prefix": FILE_PREFIX,
            "requested_limit": int(limit),
            "steps": int(steps),
            "i2i_steps": int(i2i_steps),
            "locked_lora": LOCKED_LORA,
            "locked_upscaler": LOCKED_UPSCALER,
            "vlm_max_chars": VLM_MAX_CHARS,
            "redis_ttl_days": REDIS_TTL_DAYS,
            "vector_namespace": VECTOR_NAMESPACE,
            "vector_window_days": VECTOR_WINDOW_DAYS,
            "seed_keywords_count": len(keywords),
            "prompts_exist": {
                "keywords": SEED_KEYWORDS_PATH.exists(),
                "llm_t2i": LLM_T2I_PROMPT_PATH.exists(),
                "llm_i2i": LLM_I2I_PROMPT_PATH.exists(),
            },
            "db_path": str(DB_PATH),
            "existing_assets_count": int(total_assets),
            "recent_titles_sample": recent_t,
        }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    started_utc = _utc_now()
    conn.execute(
        "INSERT OR REPLACE INTO g09_runs VALUES (?, ?, ?, ?, ?, ?, ?)",
        (run_id, started_utc, "", int(limit), 0, int(steps), int(i2i_steps)),
    )
    conn.commit()

    redis_client = _get_redis_client()
    vector_index = _get_vector_index()
    completed: List[Dict[str, Any]] = []

    log_g09(f"Mula {run_id} | limit={limit} | steps={steps} | i2i_steps={i2i_steps} | lora={LOCKED_LORA} | upscaler={LOCKED_UPSCALER}")

    # 1. Tuai sumber rujukan sekaligus dalam 1 sesi G01 (pelbagai kata kunci) -> fallback G08
    import random

    kw_pool = list(dict.fromkeys(keywords)) if keywords else ["pixel art retro scene"]
    random.shuffle(kw_pool)
    chosen_kw = kw_pool[0]
    sources: List[Dict[str, Any]] = []

    try:
        g01 = harvest_reference_images(keywords=kw_pool, limit=max(limit, 3), headless=True)
        sources = list(g01.get("items") or g01.get("sources") or [])
        if sources:
            log_g09(f"G01 1-sesi berjaya menuai {len(sources)} calon pelbagai kata kunci.")
        else:
            log_g09("G01 1-sesi pulang 0 calon.")
    except Exception as exc:
        log_g09(f"Amaran G01 1-sesi gagal ({exc}).")

    if not sources:
        log_g09("Beralih ke Pexels fallback (G08).")
        try:
            g08 = harvest_pexels_fallback_images(keyword=chosen_kw, limit=max(limit, 3), per_page=80)
            sources = list(g08.get("items") or g08.get("sources") or [])
        except Exception as exc:
            log_g09(f"Amaran G08 fallback gagal: {exc}")

    for idx, src in enumerate(sources, start=1):
        if len(completed) >= limit:
            break
        src_path = Path(str(src.get("local_image_path") or src.get("local_path") or src.get("image_path") or ""))
        if not src_path.exists():
            continue
        src_hash = _make_source_hash(src)
        if redis_is_seen_10d(redis_client, src_hash):
            log_g09(f"Langkau [{idx}] {src_hash} — sudah digunakan dalam 10 hari (Redis).")
            continue

        asset_id = f"{FILE_PREFIX}_{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}_{src_hash[:6]}"
        log_g09(f"--- Aset {len(completed) + 1}/{limit} ({asset_id}) ---")

        # 2. VLM 500 aksara
        vlm_data = run_g09_vlm_500(src_path)
        if not vlm_data.get("ok"):
            log_g09(f"  [VLM GAGAL] {vlm_data.get('error')} | keys={vlm_data.get('res_keys')}")
            redis_mark_seen_10d(redis_client, src_hash, "rejected")
            continue
        log_g09(f"  VLM ({vlm_data['elapsed_sec']}s | {vlm_data['scene_chars']} aksara | mode={vlm_data['render_mode']})")

        # 3. Konteks anti-ulangan (SQLite + Vector 5 hari)
        recent_titles = get_recent_titles(conn, limit=15)
        recent_vectors = vector_query_recent_5d(vector_index, str(src.get("theme_keyword") or vlm_data["scene_summary"]))

        # 4. LLM kreatif
        g03_item = run_g09_llm_restyle(
            src=src,
            vlm_data=vlm_data,
            recent_titles=recent_titles,
            recent_vectors=recent_vectors,
        )
        if not g03_item.get("ok"):
            log_g09(f"  [LLM GAGAL] {g03_item.get('error')}")
            redis_mark_seen_10d(redis_client, src_hash, "rejected")
            continue
        g03_item["asset_id"] = asset_id
        log_g09(f"  LLM ({g03_item['elapsed_sec']}s | tajuk='{g03_item['title_en']}')")

        # 5. FLUX (pixelart LoRA) + Upscale 4x (anime)
        g04_res = render_and_upscale_item(g03_item, steps=steps, i2i_steps=i2i_steps)
        if not g04_res.get("ok"):
            redis_mark_seen_10d(redis_client, src_hash, "rejected")
            if src.get("source_origin") == "shutterstock":
                mark_shutterstock_source_status(src, status="rejected", stage_note="G09_G04_FAILED")
            elif src.get("source_origin") == "pexels":
                mark_pexels_source_status(src, status="rejected", stage_note="G09_G04_FAILED")
            continue

        # 6. Bungkus JPEG Q100 + EXIF/IPTC/XMP + Telegram (nama fail g09_px_*)
        g04_payload = dict(g04_res)
        g04_payload["asset_id"] = asset_id
        for _k in ("title_en", "description_en", "keywords_en", "theme_keyword", "suggested_aspect_ratio"):
            if _k in g03_item and not g04_payload.get(_k):
                g04_payload[_k] = g03_item[_k]
        pkg_res = package_and_upload_item(g04_item=g04_payload)
        tg = pkg_res.get("telegram") or {}
        tg_msg_id = str(tg.get("message_id") or "")
        tg_file_id = str(tg.get("file_id") or "")
        tg_channel_id = str(tg.get("channel_id") or "")
        tg_bot_alias = str(tg.get("bot_alias") or "@studio_stock_engine_bot")
        out_name = str(tg.get("file_name") or pkg_res.get("jpeg_filename") or pkg_res.get("output_filename") or f"{asset_id}.jpg")
        tg_ok = bool(pkg_res.get("telegram_ok") or tg_msg_id or tg_file_id)
        final_dims = str(pkg_res.get("pixel_dimensions") or pkg_res.get("final_dimensions") or g04_res.get("final_dimensions") or "")
        out_mb = float(pkg_res.get("file_size_mb") or pkg_res.get("output_mb") or 0.0)
        kw_csv = str(pkg_res.get("keywords_csv") or ", ".join(g03_item.get("keywords_en") or []))

        # Kunci Redis 10 hari & simpan Vector 5 hari
        redis_mark_seen_10d(redis_client, src_hash, "used")
        if src.get("source_origin") == "shutterstock":
            mark_shutterstock_source_status(src, status="used", stage_note="G09_COMPLETED")
        elif src.get("source_origin") == "pexels":
            mark_pexels_source_status(src, status="used", stage_note="G09_COMPLETED")
        vector_upsert_5d(
            vector_index,
            asset_id=asset_id,
            title_en=g03_item["title_en"],
            palette=g03_item["palette_signature"],
            theme=g03_item["theme_keyword"],
        )

        # Simpan jadual g09_sources (padanan G07)
        conn.execute(
            """
            INSERT OR REPLACE INTO g09_sources (
                source_id, run_id, source_origin, keyword, source_url, source_hash,
                vlm_full_notes, kept_greeting_text, stripped_signmark, render_mode, created_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(src.get("source_id") or ""),
                run_id,
                str(src.get("source_origin") or ""),
                str(src.get("keyword") or g03_item.get("theme_keyword") or ""),
                str(src.get("source_url") or src.get("item_url") or ""),
                src_hash,
                str(vlm_data.get("scene_summary") or ""),
                str(vlm_data.get("detected_greeting_text") or "NONE"),
                str(vlm_data.get("detected_signmarks") or "NONE"),
                str(g03_item.get("render_mode") or ""),
                _utc_now(),
            ),
        )

        # Simpan jadual g09_assets penuh (padanan G07)
        conn.execute(
            """
            INSERT OR REPLACE INTO g09_assets (
                asset_id, run_id, source_id, source_origin, source_hash,
                theme_keyword, render_mode, title_en, palette_signature,
                output_filename, final_dims, output_mb, telegram_ok,
                created_ts, created_utc,
                description_en, keywords_csv, final_prompt_en, lora_used,
                upscaler_used, aspect_ratio, megapixels, jpeg_quality,
                metadata_profile_id, sha256_hash
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                asset_id,
                run_id,
                str(src.get("source_id") or ""),
                str(src.get("source_origin") or ""),
                src_hash,
                g03_item["theme_keyword"],
                g03_item["render_mode"],
                g03_item["title_en"],
                g03_item["palette_signature"],
                out_name,
                final_dims,
                out_mb,
                1 if tg_ok else 0,
                time.time(),
                _utc_now(),
                str(pkg_res.get("description_en") or g03_item.get("description_en") or ""),
                kw_csv,
                str(pkg_res.get("final_prompt_en") or g03_item.get("final_prompt_en") or ""),
                str(pkg_res.get("lora_used") or LOCKED_LORA),
                str(pkg_res.get("upscaler_used") or LOCKED_UPSCALER),
                str(pkg_res.get("aspect_ratio") or g03_item.get("suggested_aspect_ratio") or ""),
                float(pkg_res.get("megapixels") or 0.0),
                int(pkg_res.get("jpeg_quality") or 100),
                str(pkg_res.get("metadata_profile_id") or ""),
                str(pkg_res.get("sha256_hash") or ""),
            ),
        )

        # Simpan jadual g09_cloud_pointers (message_id & file_id Telegram untuk tarik semula)
        ptr_id = f"g9ptr_{asset_id}_{hashlib.sha1(f'{asset_id}:{time.time_ns()}'.encode('utf-8')).hexdigest()[:6]}"
        conn.execute(
            """
            INSERT OR REPLACE INTO g09_cloud_pointers (
                pointer_id, asset_id, telegram_channel_id, telegram_message_id,
                telegram_file_id, telegram_file_name, telegram_bot_alias,
                redis_meta_key, vector_namespace, vector_doc_id,
                asset_status, ss_review_status, ss_reject_reason, created_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ptr_id,
                asset_id,
                tg_channel_id,
                tg_msg_id,
                tg_file_id,
                out_name,
                tg_bot_alias,
                f"{REDIS_KEY_PREFIX}src:{src_hash}",
                VECTOR_NAMESPACE,
                asset_id,
                "VERIFIED_ARCHIVED" if tg_ok else "ARCHIVED_NO_TG",
                "PENDING_SUBMIT",
                "",
                _utc_now(),
            ),
        )
        conn.commit()
        completed.append({
            "asset_id": asset_id,
            "title_en": g03_item["title_en"],
            "render_mode": g03_item["render_mode"],
            "output_filename": out_name,
            "telegram_ok": tg_ok,
            "telegram_message_id": tg_msg_id,
        })

    finished_utc = _utc_now()
    conn.execute(
        "UPDATE g09_runs SET finished_utc = ?, completed_count = ? WHERE run_id = ?",
        (finished_utc, len(completed), run_id),
    )
    conn.commit()
    conn.close()

    unload_mini_space_ram()
    summary = {
        "ok": True,
        "run_id": run_id,
        "started_utc": started_utc,
        "finished_utc": finished_utc,
        "requested_limit": int(limit),
        "completed_count": len(completed),
        "completed": completed,
    }
    REPORT_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    log_g09(f"Selesai {run_id}: {len(completed)}/{limit} aset siap -> {REPORT_JSON}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="G09: Live Creative Pixel Art Engine")
    parser.add_argument("--limit", type=int, default=5, help="Bilangan gambar per run (lalai: 5).")
    parser.add_argument("--steps", type=int, default=4, help="Langkah difusi T2I (lalai: 4).")
    parser.add_argument("--i2i-steps", type=int, default=6, help="Langkah difusi I2I (lalai: 6).")
    parser.add_argument("--dry-run", action="store_true", help="Uji konfigurasi tanpa memanggil HF Space.")
    args = parser.parse_args()

    out = run_pixelart_pipeline(
        limit=args.limit,
        steps=args.steps,
        i2i_steps=args.i2i_steps,
        dry_run=args.dry_run,
    )
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
