#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE (LIVE-ENGINE-REDDIT)
# MODUL : B04_curator_telegram_publisher.py (Stateless — Tiada Tulis .db)
# FUNGSI:
#   1. Menjalankan pemeriksaan visual VLM (`core.A05`) 100% Bahasa Inggeris
#      tanpa pemotongan teks ke atas imej akhir B03.
#   2. Membina Tajuk, Deskripsi, dan Hashtag 100% Bahasa Inggeris bertaraf
#      galeri antarabangsa, menapis 100% istilah berkaitan AI, dan menyisipkan
#      kredit wajib `Visual Archive by Braderdin Studio`.
#   3. Memuat naik aset resolusi penuh satu demi satu ke saluran Telegram
#      (`core.A03`) dengan jeda selamat 3.5 saat selepas setiap penghantaran.
#   4. Merekod indeks metadata ringan pada Upstash Redis (`core.A01`, beserta
#      nama kunci & akaun aktif) serta mengemas kini Vector 5 hari (`core.A02`).
# ==============================================================================

from __future__ import annotations

import argparse
import hashlib
import importlib
import inspect
import json
import os
import re
import sys
import tempfile
import time
import urllib.parse
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image
from rich.console import Console
from rich.table import Table

try:
    import piexif as _piexif_imported  # type: ignore
    piexif_mod: Any = _piexif_imported
except Exception:
    piexif_mod = None

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

CURATOR_RULES_PATH = PROJECT_ROOT / "live-engine-reddit" / "prompts" / "B04_english_curator_rules.txt"
TEMP_DIR = PROJECT_ROOT / "temp"
DEFAULT_B03_JSON = TEMP_DIR / "b03_rendered_asset.json"
DEFAULT_B04_JSON = TEMP_DIR / "b04_published_record.json"

console = Console()



def _extract_pure_visual_commentary(raw_text: str, art_style: str = "", title_en: str = "") -> str:
    """Menyaring keluar laporan teknikal OCR (Detected X objects / visible text) dan memulangkan ulasan visual murni."""
    txt = re.sub(r"\s+", " ", (raw_text or "").strip())
    if not txt:
        return ""

    # Jika mengandungi penanda laporan A05, ekstrak bahagian selepas 'detailed visual commentary showing'
    m_com = re.search(r"with detailed visual commentary showing\s+(.+)$", txt, flags=re.IGNORECASE)
    if m_com:
        txt = m_com.group(1).strip()
    else:
        txt = re.sub(
            r"Detected\s+\d+\s+objects?\s*\([^)]*\)\s*against\s+[^,]+,\s*displaying\s+visible\s+text\s*'[^']*',?\s*",
            "",
            txt,
            flags=re.IGNORECASE,
        ).strip()

    # Buang sebarang sisa frasa teknikal atau perkataan 'digital painting' / 'digital art'
    txt = re.sub(r"\b(a|an)\s+(vibrant\s+)?digital\s+(painting|illustration|art|artwork)\b", "a fine art painting", txt, flags=re.IGNORECASE)
    txt = re.sub(r"\bdigital\s+(painting|illustration|art|artwork)\b", "fine art painting", txt, flags=re.IGNORECASE)
    txt = re.sub(r"\s*Archival Edition\s*\([^)]*\)\.?", "", txt, flags=re.IGNORECASE).strip()

    if txt:
        txt = txt[0].upper() + txt[1:]
        if not txt.endswith("."):
            txt += "."

    style_clean = re.sub(r"\s+", " ", (art_style or "").strip()).rstrip(".")
    if style_clean and style_clean.lower() not in txt.lower():
        body_lower = txt[0].lower() + txt[1:] if len(txt) > 1 else txt.lower()
        return f"{style_clean} depicting {body_lower}"
    return txt


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def log_b04(msg: str, elapsed: Optional[float] = None) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    dur = f" [bold yellow]({elapsed:.2f}s)[/bold yellow]" if elapsed is not None else ""
    console.print(f"[dim][{ts}][/dim] [bold blue][B04-ARCHIVE][/bold blue] {msg}{dur}", highlight=False)


def load_b04_rules(rules_path: Path = CURATOR_RULES_PATH) -> Dict[str, Any]:
    cfg: Dict[str, Any] = {
        "credit_line": "Visual Archive by Braderdin Studio",
        "telegram_upload_delay_sec": 3.5,
        "vlm_truncate": False,
        "vector_namespace": "b05_creative_pulse",
        "vector_retention_days": 5,
        "forbidden_ai_terms": [
            "ai",
            "a.i.",
            "artificial intelligence",
            "ai generated",
            "ai-generated",
            "machine learning",
            "neural",
            "flux",
            "stable diffusion",
            "midjourney",
            "dall-e",
            "lora",
            "gguf",
            "prompt",
            "text-to-image",
            "t2i",
        ],
        "vlm_curator_prompt_en": (
            "Examine this completed fine art or scenic landscape image in full detail. Provide a comprehensive, "
            "unabridged English visual description covering medium, brushwork, scenery, lighting, and color palette."
        ),
    }
    if not rules_path.exists():
        return cfg

    for raw_line in rules_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k_raw, v_raw = line.split("=", 1)
        k = k_raw.strip().upper()
        v = v_raw.strip()
        if k == "CREDIT_LINE":
            cfg["credit_line"] = v
        elif k == "TELEGRAM_UPLOAD_DELAY_SEC":
            cfg["telegram_upload_delay_sec"] = max(3.0, float(v))
        elif k == "VLM_TRUNCATE":
            cfg["vlm_truncate"] = v.lower() in ("1", "true", "yes")
        elif k == "VECTOR_NAMESPACE":
            cfg["vector_namespace"] = v
        elif k == "VECTOR_RETENTION_DAYS":
            cfg["vector_retention_days"] = max(3, min(10, int(v)))
        elif k == "FORBIDDEN_AI_TERMS":
            cfg["forbidden_ai_terms"] = [t.strip().lower() for t in v.split(",") if t.strip()]
        elif k == "VLM_CURATOR_PROMPT_EN":
            cfg["vlm_curator_prompt_en"] = v
    return cfg


def sanitize_zero_ai_text(text: str, forbidden_terms: List[str]) -> str:
    """Membuang sebarang sebutan atau istilah berkaitan AI supaya 100% bersih."""
    cleaned = re.sub(r"\s+", " ", text or "").strip()
    for term in sorted(forbidden_terms, key=len, reverse=True):
        pattern = re.compile(rf"(?<![A-Za-z0-9]){re.escape(term)}(?![A-Za-z0-9])", flags=re.IGNORECASE)
        cleaned = pattern.sub("", cleaned)
    cleaned = re.sub(r"\s+([,.;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" ,;-")
    return cleaned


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


def run_unabridged_vlm_inspection(image_path: Path, instruction_en: str) -> str:
    """Menjalankan VLM (`core.A05`) atas salinan ringan 512px & memulangkan teks English 100% penuh."""
    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    probe_fd, probe_name = tempfile.mkstemp(prefix="b04_vlm_512_", suffix=".jpg", dir=str(TEMP_DIR))
    import os as _os
    _os.close(probe_fd)
    probe_path = Path(probe_name)

    try:
        with Image.open(image_path) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            scale = min(1.0, 512.0 / float(max(w, h)))
            if scale < 1.0:
                rgb = rgb.resize((max(64, int(round(w * scale))), max(64, int(round(h * scale)))), Image.Resampling.LANCZOS)
            rgb.save(probe_path, format="JPEG", quality=85)

        a05_mod: Any = importlib.import_module("core.A05_vlm_ocr_engine")
        direct_vlm = getattr(a05_mod, "vlm_ocr_single_image", None)
        if callable(direct_vlm):
            res = direct_vlm(
                image_source=str(probe_path),
                image_index=1,
                lang="EN",
                topic_hint=instruction_en[:240],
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
                "image_path": str(probe_path),
                "img_path": str(probe_path),
                "path": str(probe_path),
                "image": str(probe_path),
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
                    res = vlm_fn(**filtered) if filtered else vlm_fn(str(probe_path), instruction_en)
            except Exception:
                res = vlm_fn(str(probe_path), instruction_en)
            # DILARANG memotong teks VLM — pulangkan 100% penuh
            return _extract_vlm_dict_text(res)
        finally:
            unload_fn = getattr(vlm_obj, "unload", None)
            if callable(unload_fn):
                unload_fn()
    finally:
        if probe_path.exists():
            probe_path.unlink(missing_ok=True)


def build_clean_english_curation(
    asset_info: Dict[str, Any],
    vlm_full_notes: str,
    rules: Dict[str, Any],
) -> Dict[str, str]:
    """Membina Title, Description, dan Hashtags 100% Bahasa Inggeris tanpa sebutan AI."""
    forbidden: List[str] = rules["forbidden_ai_terms"]
    credit_line: str = rules["credit_line"]

    raw_title = str(asset_info.get("concept_title_en") or "Luminous Scenic Landscape Study").strip()
    title_en = sanitize_zero_ai_text(raw_title, forbidden) or "Luminous Scenic Landscape Study"

    medium = sanitize_zero_ai_text(str(asset_info.get("art_medium_style") or "Fine Art Landscape Painting"), forbidden)
    ratio = str(asset_info.get("aspect_ratio") or "3:2")
    dims = str(asset_info.get("pixel_dimensions") or "")
    mp = asset_info.get("megapixels", 6.0)

    visual_narrative = sanitize_zero_ai_text(vlm_full_notes, forbidden)
    if len(visual_narrative) < 60:
        visual_narrative = sanitize_zero_ai_text(
            f"An expressive {medium.lower()} capturing tranquil wilderness scenery, layered atmospheric light, "
            f"natural reflections, and rich surface texture across every brushstroke.",
            forbidden,
        )

    # Susun deskripsi profesional Bahasa Inggeris + Kredit wajib
    description_body = (
        f"{title_en} — {medium}. {visual_narrative} "
        f"Archival Edition ({ratio} | {dims} px | {mp} MP | 300 DPI)."
    )
    description_body = sanitize_zero_ai_text(description_body, forbidden)
    description_en = f"{description_body}\n\n{credit_line}"

    # Jana 12-15 hashtag Bahasa Inggeris berkualiti tinggi & bebas AI
    base_tags = [
        "#FineArt",
        "#LandscapePainting",
        "#OilPainting",
        "#ScenicArt",
        "#NatureArt",
        "#Impasto",
        "#ArtCollector",
        "#WallArtPrint",
        "#VisualArchive",
        "#BraderdinStudio",
        "#AtmosphericArt",
        "#GalleryEdition",
    ]
    keyword_pool = re.findall(r"\b[A-Za-z]{4,14}\b", f"{title_en} {medium} {visual_narrative[:300]}")
    stop_words = {
        "with", "from", "that", "this", "into", "over", "under", "through", "across",
        "featuring", "depicting", "rendered", "having", "which", "their", "there", "where",
        "archival", "edition", "visual", "archive", "braderdin", "studio", "painting",
    }
    dynamic_tags: List[str] = []
    for kw in keyword_pool:
        kl = kw.lower()
        if kl in stop_words or kl in forbidden:
            continue
        tag = f"#{kw.capitalize()}"
        if tag not in base_tags and tag not in dynamic_tags:
            dynamic_tags.append(tag)
        if len(dynamic_tags) >= 5:
            break

    all_tags = base_tags + dynamic_tags
    hashtags_en = " ".join(all_tags[:16])

    return {
        "title_en": title_en,
        "description_en": description_en,
        "hashtags_en": hashtags_en,
    }


def embed_clean_archival_exif(img_path: Path, curation: Dict[str, str], credit_line: str) -> None:
    """Membenamkan metadata EXIF bersih tanpa sebarang jejak AI pada fail PNG/JPEG."""
    if piexif_mod is None:
        return
    try:
        zeroth_ifd = {
            piexif_mod.ImageIFD.Artist: "Braderdin Studio".encode("utf-8"),
            piexif_mod.ImageIFD.Copyright: credit_line.encode("utf-8"),
            piexif_mod.ImageIFD.ImageDescription: curation["title_en"].encode("utf-8"),
            piexif_mod.ImageIFD.Software: "Braderdin Studio Archival Pipeline".encode("utf-8"),
        }
        exif_bytes = piexif_mod.dump({"0th": zeroth_ifd})
        with Image.open(img_path) as im:
            im.save(img_path, format="PNG", dpi=(300, 300), exif=exif_bytes, compress_level=3)
    except Exception:
        pass


class TelegramArchiveBridge:
    """Penghantar dokumen resolusi penuh ke saluran Telegram via `core.A03`."""

    def __init__(self) -> None:
        a03_mod: Any = importlib.import_module("core.A03_telegram_channel_storage")
        self.mgr: Any = self._resolve_manager(a03_mod)

    @staticmethod
    def _resolve_manager(mod: Any) -> Any:
        for attr in dir(mod):
            val = getattr(mod, attr)
            if attr.startswith("get_") and callable(val):
                try:
                    return val()
                except Exception:
                    pass
        for attr in dir(mod):
            val = getattr(mod, attr)
            if isinstance(val, type) and getattr(val, "__module__", "") == mod.__name__:
                try:
                    return val()
                except Exception:
                    pass
        for attr in dir(mod):
            val = getattr(mod, attr)
            if not attr.startswith("_") and not isinstance(val, type) and hasattr(val, "__dict__"):
                return val
        return mod

    def upload_single_master_document(
        self,
        file_path: Path,
        caption_text: str,
        asset_id: str,
        metadata: Dict[str, Any],
    ) -> Dict[str, Any]:
        method_order = (
            "upload_document",
            "send_document",
            "upload_file",
            "archive_asset",
            "publish_asset",
            "send_file",
            "upload_media",
            "send_media",
        )
        chosen_fn: Optional[Any] = None
        for m_name in method_order:
            fn = getattr(self.mgr, m_name, None)
            if callable(fn):
                chosen_fn = fn
                break
        if chosen_fn is None:
            for attr in dir(self.mgr):
                if attr.startswith("_") or attr.startswith("get_"):
                    continue
                fn = getattr(self.mgr, attr, None)
                if callable(fn) and any(k in attr.lower() for k in ("upload", "send", "archive", "publish")):
                    chosen_fn = fn
                    break
        if chosen_fn is None:
            raise AttributeError("Tiada kaedah muat naik fail ditemui dalam core.A03_telegram_channel_storage")

        candidate_kwargs: Dict[str, Any] = {
            "file_path": str(file_path),
            "path": str(file_path),
            "image_path": str(file_path),
            "document_path": str(file_path),
            "caption": caption_text[:1020],
            "description": caption_text[:1020],
            "text": caption_text[:1020],
            "asset_id": asset_id,
            "metadata": metadata,
            "as_document": True,
            "force_document": True,
        }
        try:
            sig = inspect.signature(chosen_fn)
            params = sig.parameters
            accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            if accepts_var_kw:
                raw_res = chosen_fn(**candidate_kwargs)
            else:
                filtered = {k: v for k, v in candidate_kwargs.items() if k in params}
                raw_res = chosen_fn(**filtered)
        except ValueError:
            raw_res = chosen_fn(str(file_path), caption_text[:1020])

        if isinstance(raw_res, dict):
            ok_flag = bool(raw_res.get("ok", True))
            return {
                "ok": ok_flag,
                "channel_id": str(raw_res.get("channel_id") or raw_res.get("chat_id") or "telegram_archive"),
                "message_id": str(raw_res.get("message_id") or raw_res.get("msg_id") or raw_res.get("id") or ""),
                "file_id": str(raw_res.get("file_id") or raw_res.get("document_id") or ""),
                "raw_response": raw_res,
            }
        return {
            "ok": True,
            "channel_id": "telegram_archive",
            "message_id": str(raw_res or ""),
            "file_id": "",
            "raw_response": {"result": str(raw_res)},
        }


def _detect_upstash_shard_label(mgr: Any, env_var_name: str, key_hint: str, fallback_label: str) -> str:
    get_acct = getattr(mgr, "get_shard_account", None)
    if callable(get_acct):
        try:
            info = get_acct(key_hint or "default")
            if isinstance(info, dict) and info.get("shard_label"):
                return str(info["shard_label"])
        except Exception:
            pass
    for attr in ("active_account", "current_account", "account_name", "shard_name"):
        val = getattr(mgr, attr, None)
        if isinstance(val, str) and val.strip():
            return val.strip()

    for fn_name in ("get_account_for_key", "resolve_shard", "get_shard_info", "get_status"):
        fn = getattr(mgr, fn_name, None)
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
                if isinstance(info, list) and info and isinstance(info[0], dict):
                    for k in ("account", "account_name", "name", "id", "shard", "url"):
                        if info[0].get(k):
                            raw_v = str(info[0][k])
                            return urllib.parse.urlparse(raw_v).netloc or raw_v
            except Exception:
                pass

    for list_attr in ("accounts", "shards", "clients", "_accounts", "_shards"):
        seq = getattr(mgr, list_attr, None)
        if isinstance(seq, list) and seq:
            idx = int(hashlib.sha1(key_hint.encode("utf-8")).hexdigest(), 16) % len(seq) if key_hint else 0
            item = seq[idx]
            if isinstance(item, dict):
                for k in ("name", "account", "id", "label", "url"):
                    if item.get(k):
                        raw_v = str(item[k])
                        return f"shard_{idx}:{urllib.parse.urlparse(raw_v).netloc or raw_v}"
            return f"shard_{idx}"

    raw_env = os.getenv(env_var_name, "").strip()
    if raw_env:
        try:
            parsed = json.loads(raw_env)
            if isinstance(parsed, list) and parsed:
                idx = int(hashlib.sha1(key_hint.encode("utf-8")).hexdigest(), 16) % len(parsed) if key_hint else 0
                entry = parsed[idx]
                if isinstance(entry, dict):
                    lbl = entry.get("name") or entry.get("id") or entry.get("label")
                    if lbl:
                        return str(lbl)
                    url_str = str(entry.get("url") or entry.get("UPSTASH_REDIS_REST_URL") or entry.get("UPSTASH_VECTOR_REST_URL") or "")
                    host = urllib.parse.urlparse(url_str).netloc
                    if host:
                        return f"shard_{idx}:{host}"
                return f"shard_{idx}"
        except Exception:
            pass
    return fallback_label


class RedisMetadataIndexBridge:
    """Menyimpan metadata aset ringan & padat di Upstash Redis + mengesan akaun aktif."""

    def __init__(self) -> None:
        a01_mod: Any = importlib.import_module("core.A01_redis_shard_manager")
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
        return mod

    def detect_account_label(self, key_hint: str) -> str:
        return _detect_upstash_shard_label(self.mgr, "REDIS_MULTI_ACCOUNTS_JSON", key_hint, "upstash_redis_default")

    def save_compact_asset_index(self, redis_key: str, compact_payload: Dict[str, Any]) -> Tuple[bool, str]:
        acct = self.detect_account_label(redis_key)
        encoded = json.dumps(compact_payload, ensure_ascii=False, separators=(",", ":"))
        set_val_fn = getattr(self.mgr, "set_value", None)
        if callable(set_val_fn):
            try:
                res = set_val_fn(key=redis_key, value=compact_payload, ttl_seconds=15552000)
                if isinstance(res, dict) and res.get("ok"):
                    lbl = str(res.get("shard_label") or res.get("account_alias") or acct)
                    return True, lbl
            except Exception:
                pass
        candidate_names = ["set_json", "set_key", "set", "set_with_ttl", "setex", "put_json", "save_json"]
        for attr in dir(self.mgr):
            if not attr.startswith("_") and any(k in attr.lower() for k in ("set", "put", "save", "write")):
                if attr not in candidate_names:
                    candidate_names.append(attr)

        kw_pool = {
            "key": redis_key,
            "redis_key": redis_key,
            "value": encoded,
            "data": compact_payload,
            "payload": encoded,
            "ttl": 15552000,
            "ttl_sec": 15552000,
            "ex": 15552000,
        }
        for fn_name in candidate_names:
            fn = getattr(self.mgr, fn_name, None)
            if not callable(fn):
                continue
            try:
                sig = inspect.signature(fn)
                params = sig.parameters
                if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
                    res = fn(**kw_pool)
                else:
                    filtered = {k: v for k, v in kw_pool.items() if k in params}
                    res = fn(**filtered) if filtered else fn(redis_key, encoded)
                if res is not False:
                    return True, acct
            except Exception:
                try:
                    res = fn(redis_key, encoded)
                    if res is not False:
                        return True, acct
                except Exception:
                    continue
        return False, acct


def curate_and_publish_asset(
    asset_info: Dict[str, Any],
    skip_telegram: bool = False,
    output_json_path: Optional[Path] = DEFAULT_B04_JSON,
) -> Dict[str, Any]:
    """Menjalankan kurasi VLM English penuh -> Muat naik tunggal Telegram (jeda 3.5s) -> Rekod Redis/Vector."""
    t0 = time.perf_counter()
    rules = load_b04_rules()

    asset_id = str(asset_info.get("asset_id") or f"ast_{int(time.time())}")
    master_path = Path(str(asset_info.get("master_image_path") or ""))
    if not master_path.exists():
        raise FileNotFoundError(f"Fail master B03 tidak ditemui untuk B04: {master_path}")

    # 1. VLM Inspection 100% English (Teks penuh tanpa pemotongan)
    log_b04(f"Menjalankan VLM visual inspection penuh (100% English) untuk [{asset_id}]...")
    t_vlm = time.perf_counter()
    vlm_full_notes = run_unabridged_vlm_inspection(master_path, rules["vlm_curator_prompt_en"])
    vlm_sec = round(time.perf_counter() - t_vlm, 2)

    # 2. Kurasi Tajuk, Deskripsi, Hashtag & Penapis Sifar-AI
    curation = build_clean_english_curation(asset_info, vlm_full_notes, rules)
    embed_clean_archival_exif(master_path, curation, rules["credit_line"])

    telegram_caption = (
        f"{curation['title_en']}\n\n"
        f"{curation['description_en']}\n\n"
        f"ID: {asset_id} | SHA256: {str(asset_info.get('sha256_hash', ''))[:16]} | "
        f"Ratio: {asset_info.get('aspect_ratio', '')} ({asset_info.get('pixel_dimensions', '')})\n"
        f"{curation['hashtags_en']}"
    )

    # 3. Aliran "Siap 1 Gambar -> Terus Muat Naik" ke Telegram + Jeda wajib 3.5 saat
    tg_info: Dict[str, Any] = {
        "ok": True,
        "channel_id": "skipped_local_dry",
        "message_id": "",
        "file_id": "",
    }
    upload_sec = 0.0
    if not skip_telegram:
        log_b04(f"Memuat naik dokumen resolusi penuh [{asset_id}] ke saluran Telegram...")
        t_up = time.perf_counter()
        tg_bridge = TelegramArchiveBridge()
        tg_info = tg_bridge.upload_single_master_document(
            file_path=master_path,
            caption_text=telegram_caption,
            asset_id=asset_id,
            metadata={
                "asset_id": asset_id,
                "title_en": curation["title_en"],
                "sha256_hash": asset_info.get("sha256_hash", ""),
                "phash_hex": asset_info.get("phash_hex", ""),
                "aspect_ratio": asset_info.get("aspect_ratio", ""),
            },
        )
        upload_sec = round(time.perf_counter() - t_up, 2)
        delay_sec = float(rules["telegram_upload_delay_sec"])
        log_b04(
            f"Muat naik Telegram selesai (msg_id={tg_info.get('message_id') or 'OK'}) — "
            f"jeda keselamatan {delay_sec}s..."
        )
        time.sleep(delay_sec)

    # 4. Simpan Indeks Metadata Ringan & Padat di Upstash Redis
    redis_meta_key = f"sse:b05:asset:{asset_id}"
    compact_redis_meta = {
        "id": asset_id,
        "title": curation["title_en"][:80],
        "ratio": asset_info.get("aspect_ratio", ""),
        "dims": asset_info.get("pixel_dimensions", ""),
        "mp": asset_info.get("megapixels", 0),
        "mb": asset_info.get("file_size_mb", 0),
        "sha": str(asset_info.get("sha256_hash", ""))[:16],
        "phash": asset_info.get("phash_hex", ""),
        "tg_ch": tg_info.get("channel_id", ""),
        "tg_msg": tg_info.get("message_id", ""),
        "tags": curation["hashtags_en"].split()[:6],
        "ts": now_utc().strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    redis_idx = RedisMetadataIndexBridge()
    redis_saved, redis_account_used = redis_idx.save_compact_asset_index(redis_meta_key, compact_redis_meta)

    # 5. Kemas kini Upstash Vector (5-day rolling creative pulse)
    vec_ns = str(rules["vector_namespace"])
    vec_days = int(rules["vector_retention_days"])
    vec_doc_id = f"b05_asset_{asset_id}"
    vec_expires = (now_utc() + timedelta(days=vec_days)).isoformat()
    vec_account_used = "upstash_vector_default"
    try:
        a02_mod: Any = importlib.import_module("core.A02_vector_shard_manager")
        vec_mgr: Any = a02_mod.get_vector_manager() if hasattr(a02_mod, "get_vector_manager") else a02_mod
        vec_account_used = _detect_upstash_shard_label(vec_mgr, "VECTOR_MULTI_ACCOUNTS_JSON", vec_doc_id, "upstash_vector_default")
        upsert_rec_fn = getattr(vec_mgr, "upsert_record", None)
        if callable(upsert_rec_fn):
            res_v = upsert_rec_fn(
                record_id=vec_doc_id,
                data_text=f"{curation['title_en']} | {curation['hashtags_en']}",
                metadata={
                    "asset_id": asset_id,
                    "title_en": curation["title_en"],
                    "art_medium_style": asset_info.get("art_medium_style", ""),
                    "aspect_ratio": asset_info.get("aspect_ratio", ""),
                    "theme_summary": f"{curation['title_en']} | {curation['hashtags_en']}",
                    "namespace": vec_ns,
                    "expires_at_utc": vec_expires,
                },
                namespace=vec_ns,
            )
            if isinstance(res_v, dict) and res_v.get("shard_label"):
                vec_account_used = str(res_v["shard_label"])
        upsert_fn = getattr(vec_mgr, "upsert_text", None) or getattr(vec_mgr, "upsert", None)
        if callable(upsert_fn):
            try:
                upsert_fn(
                    doc_id=vec_doc_id,
                    text=f"{curation['title_en']} | {curation['hashtags_en']}",
                    metadata={
                        "asset_id": asset_id,
                        "title_en": curation["title_en"],
                        "aspect_ratio": asset_info.get("aspect_ratio", ""),
                        "expires_at_utc": vec_expires,
                    },
                    namespace=vec_ns,
                )
            except TypeError:
                upsert_fn(
                    vec_doc_id,
                    f"{curation['title_en']} | {curation['hashtags_en']}",
                    {"asset_id": asset_id, "expires_at_utc": vec_expires},
                )
    except Exception:
        pass

    total_sec = round(time.perf_counter() - t0, 2)
    published_record: Dict[str, Any] = {
        "ok": bool(tg_info.get("ok", True)),
        "module": "B04_curator_telegram_publisher",
        "asset_id": asset_id,
        "prompt_id": str(asset_info.get("prompt_id") or ""),
        "source_id": str(asset_info.get("source_id") or ""),
        "title_en": curation["title_en"],
        "description_en": curation["description_en"],
        "hashtags_en": curation["hashtags_en"],
        "vlm_full_notes_en": vlm_full_notes,
        "vlm_notes_char_count": len(vlm_full_notes),
        "art_medium_style": str(asset_info.get("art_medium_style") or ""),
        "lora_used": str(asset_info.get("lora_used") or "NONE"),
        "aspect_ratio": str(asset_info.get("aspect_ratio") or ""),
        "pixel_dimensions": str(asset_info.get("pixel_dimensions") or ""),
        "megapixels": asset_info.get("megapixels", 0),
        "file_size_mb": asset_info.get("file_size_mb", 0),
        "sha256_hash": str(asset_info.get("sha256_hash") or ""),
        "phash_hex": str(asset_info.get("phash_hex") or ""),
        "final_prompt_en": str(asset_info.get("final_prompt_en") or ""),
        "master_image_path": str(master_path),
        "gemini_preview_path": str(asset_info.get("gemini_preview_path") or ""),
        "dpi": int(asset_info.get("dpi") or 300),
        "color_mode": "RGB",
        "file_format": "PNG",
        "credit_line": str(rules["credit_line"]),
        "asset_status": "VERIFIED_ARCHIVED",
        "downstream_ready": 1,
        "telegram": {
            "channel_id": str(tg_info.get("channel_id") or ""),
            "message_id": str(tg_info.get("message_id") or ""),
            "file_id": str(tg_info.get("file_id") or ""),
            "file_name": master_path.name,
            "bot_alias": "@studio_stock_engine_bot",
            "upload_sec": upload_sec,
        },
        "redis": {
            "redis_meta_key": redis_meta_key,
            "redis_account_used": redis_account_used,
            "saved": redis_saved,
        },
        "vector": {
            "vector_namespace": vec_ns,
            "vector_doc_id": vec_doc_id,
            "vector_account_used": vec_account_used,
            "vector_expires_at_utc": vec_expires,
        },
        "timings": {
            "vlm_sec": vlm_sec,
            "upload_sec": upload_sec,
            "total_sec": total_sec,
        },
        "archived_at_utc": now_utc().isoformat(),
    }

    if output_json_path is not None:
        output_json_path.parent.mkdir(parents=True, exist_ok=True)
        output_json_path.write_text(json.dumps(published_record, indent=2, ensure_ascii=False), encoding="utf-8")

    log_b04(
        f"Kurasi & arkib selesai [{asset_id}] | VLM={len(vlm_full_notes)}c | "
        f"Redis={redis_meta_key} ({redis_account_used})",
        elapsed=total_sec,
    )
    return published_record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="B04: Clean English Curator & Single-Stream Telegram Publisher")
    parser.add_argument("--skip-telegram", action="store_true", help="Uji kurasi VLM & Redis tanpa muat naik Telegram.")
    args = parser.parse_args()

    if not DEFAULT_B03_JSON.exists():
        raise FileNotFoundError(f"Fail aset B03 tidak ditemui: {DEFAULT_B03_JSON}")
    b03_data: Dict[str, Any] = json.loads(DEFAULT_B03_JSON.read_text(encoding="utf-8"))

    rec = curate_and_publish_asset(asset_info=b03_data, skip_telegram=args.skip_telegram)
    tbl = Table(title="Rekod Kurasi Bersih & Telegram Archive (B04)", border_style="blue")
    tbl.add_column("Asset ID", style="bold cyan")
    tbl.add_column("Tajuk (100% EN)", style="green")
    tbl.add_column("Telegram Msg / Channel", style="yellow")
    tbl.add_column("Kunci Redis & Akaun", style="magenta")
    tbl.add_row(
        rec["asset_id"],
        rec["title_en"],
        f"{rec['telegram']['channel_id']} | msg={rec['telegram']['message_id'] or 'OK'}",
        f"{rec['redis']['redis_meta_key']}\n({rec['redis']['redis_account_used']})",
    )
    console.print(tbl)
    console.print(f"\n[bold]Deskripsi Penuh (EN):[/bold]\n{rec['description_en']}\n")
    console.print(f"[bold]Hashtags (EN):[/bold] {rec['hashtags_en']}\n")
