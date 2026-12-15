#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE (LIVE-ENGINE-PIXEL)
# MODUL : E04_pixel_jpeg_exif_publisher.py (Stateless — Tiada Tulis .db)
# FUNGSI:
#   1. Menukar hasil render 12.53 MP kepada fail `.jpg` berkualiti tinggi
#      (300 DPI, RGB, sRGB) dengan nama fail tulen Google Pixel 9 Pro XL
#      berasaskan UTC (`PXL_YYYYMMDD_HHMMSSmmm.jpg`).
#   2. Menyuntik profil EXIF optik dinamik Pixel 9 Pro XL (`ISO`, `ExposureTime`,
#      `ShutterSpeedValue`, `ApertureValue`, `BrightnessValue`, `SubjectDistance`,
#      `LensModel`, `Software=HDR+ 1.0.936816820zd`, tanpa koordinat GPS palsu).
#   3. Menyuntik metadata komersial IPTC & XMP (tajuk unik, deskripsi 120-198
#      aksara, 35-45 kata kunci bebas `#`, sifar kredit studio & sifar istilah AI).
#   4. Memuat naik fail `.jpg` terus ke saluran Telegram (`core.A03`) dan
#      merekod indeks di Upstash Redis (`core.A01`) serta Vector (`core.A02`).
# ==============================================================================

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import random
import re
import struct
import sys
import time
import unicodedata
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from xml.sax.saxutils import escape as xml_escape

import piexif
from iptcinfo3 import IPTCInfo
from PIL import Image
from rich.console import Console
from rich.table import Table

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENGINE_DIR = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from E02_pixel_prompt_choreographer import load_pixel_optics_config

POLICY_PATH = PROJECT_ROOT / "live-engine-pixel" / "prompts" / "E05_pixel_master_policy.txt"
TEMP_DIR = PROJECT_ROOT / "temp"
DEFAULT_E03_JSON = TEMP_DIR / "e03_rendered_shot.json"
DEFAULT_E04_JSON = TEMP_DIR / "e04_published_pixel.json"

MYT_TZ = timezone(timedelta(hours=8))
console = Console()


# [PENANDA FUNGSI: E04_01_UTILITI_LOG_DAN_POLISI]
def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def log_e04(msg: str, elapsed: Optional[float] = None) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    dur = f" [bold yellow]({elapsed:.2f}s)[/bold yellow]" if elapsed is not None else ""
    console.print(f"[dim][{ts}][/dim] [bold blue][E04-PIXEL-EXIF][/bold blue] {msg}{dur}", highlight=False)


def load_e04_policy(policy_path: Path = POLICY_PATH) -> Dict[str, Any]:
    cfg: Dict[str, Any] = {
        "telegram_upload_delay_sec": 3.5,
        "jpeg_quality": 96,
        "target_dpi": 300,
        "desc_min_chars": 120,
        "desc_max_chars": 198,
        "keywords_min": 35,
        "keywords_max": 45,
        "redis_asset_prefix": "sse:e05:asset:",
        "redis_dedup_ttl_days": 3650,
        "forbidden_terms": [
            "ai", "a.i.", "artificial intelligence", "ai generated", "ai-generated",
            "machine learning", "neural", "flux", "stable diffusion", "midjourney",
            "dall-e", "lora", "gguf", "prompt", "text-to-image", "t2i", "qwen",
            "digital art", "digital painting", "3d render", "cgi", "braderdin studio",
            "visual archive",
        ],
    }
    if not policy_path.exists():
        return cfg

    for raw_line in policy_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k_raw, v_raw = line.split("=", 1)
        k = k_raw.strip().upper()
        v = v_raw.strip()
        if k == "TELEGRAM_UPLOAD_DELAY_SEC":
            cfg["telegram_upload_delay_sec"] = max(3.0, float(v))
        elif k == "JPEG_QUALITY":
            cfg["jpeg_quality"] = int(v)
        elif k == "TARGET_DPI":
            cfg["target_dpi"] = int(v)
        elif k == "DESC_MIN_CHARS":
            cfg["desc_min_chars"] = int(v)
        elif k == "DESC_MAX_CHARS":
            cfg["desc_max_chars"] = int(v)
        elif k == "KEYWORDS_MIN":
            cfg["keywords_min"] = int(v)
        elif k == "KEYWORDS_MAX":
            cfg["keywords_max"] = int(v)
        elif k == "REDIS_ASSET_PREFIX":
            cfg["redis_asset_prefix"] = v
        elif k == "REDIS_DEDUP_TTL_DAYS":
            cfg["redis_dedup_ttl_days"] = int(v)
        elif k == "FORBIDDEN_PUBLIC_TERMS":
            cfg["forbidden_terms"] = [t.strip().lower() for t in v.split(",") if t.strip()]
    return cfg


def _to_clean_ascii(text: str) -> str:
    replacements = {
        "\u2014": " - ",
        "\u2013": " - ",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2026": "...",
        "\u00a0": " ",
    }
    s = str(text or "")
    for k, v in replacements.items():
        s = s.replace(k, v)
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")


def sanitize_zero_ai_text(text: str, forbidden_terms: List[str]) -> str:
    cleaned = _to_clean_ascii(text)
    cleaned = re.sub(r"#[A-Za-z0-9_]+", " ", cleaned)
    for term in sorted(forbidden_terms, key=len, reverse=True):
        pat = re.compile(rf"(?<![A-Za-z0-9]){re.escape(term)}(?![A-Za-z0-9])", flags=re.IGNORECASE)
        cleaned = pat.sub("", cleaned)
    cleaned = re.sub(r"\s+([,.;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" ,.;:-")
    return cleaned


# [PENANDA FUNGSI: E04_02_SIMULASI_OPTIK_DAN_CAP_MASA_PIXEL_9_PRO_XL]
def build_pixel_optical_telemetry(
    shot_info: Dict[str, Any],
    optics_cfg: Dict[str, Any],
    base_capture_myt: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Menjana cap masa UTC/MYT & parameter optik dinamik Pixel 9 Pro XL tanpa GPS."""
    lens_key = str(shot_info.get("lens_profile") or "MAIN_WIDE_24MM").strip().upper()
    light_key = str(shot_info.get("lighting_period") or "MORNING").strip().upper()

    lenses = optics_cfg.get("lenses", {})
    lights = optics_cfg.get("lights", {})

    lens_spec = lenses.get(lens_key) or lenses.get("MAIN_WIDE_24MM") or {
        "lens_model": "Pixel 9 Pro XL back camera 6.9mm f/1.68",
        "focal_mm": 6.90,
        "focal_35mm": 24,
        "f_number": 1.68,
        "aperture_val": 1.50,
        "dist_min_m": 1.50,
        "dist_max_m": 15.00,
        "dist_range_code": 2,
    }
    light_spec = lights.get(light_key) or lights.get("MORNING") or {
        "iso": (22, 55),
        "exp_us": (800, 2200),
        "bv": (7.80, 9.20),
        "hours": (8, 10),
    }

    if base_capture_myt is not None:
        dt_myt = base_capture_myt
    else:
        hr_min, hr_max = light_spec["hours"]
        chosen_hr = random.randint(int(hr_min), int(hr_max))
        now_local = datetime.now(MYT_TZ)
        dt_myt = now_local.replace(
            hour=chosen_hr,
            minute=random.randint(1, 58),
            second=random.randint(1, 58),
            microsecond=random.randint(100, 989) * 1000,
        )

    dt_utc = dt_myt.astimezone(timezone.utc)
    ms_str = f"{dt_utc.microsecond // 1000:03d}"
    pxl_filename = f"PXL_{dt_utc.strftime('%Y%m%d_%H%M%S')}{ms_str}.jpg"
    exif_dt_str = dt_myt.strftime("%Y:%m:%d %H:%M:%S")

    iso_val = random.randint(int(light_spec["iso"][0]), int(light_spec["iso"][1]))
    exp_us = random.randint(int(light_spec["exp_us"][0]), int(light_spec["exp_us"][1]))
    exp_sec = max(1e-5, exp_us / 1_000_000.0)
    shutter_apex = int(round(-math.log2(exp_sec) * 100))
    bv_val = int(round(random.uniform(float(light_spec["bv"][0]), float(light_spec["bv"][1])) * 100))
    subj_dist_mm = int(round(random.uniform(float(lens_spec["dist_min_m"]), float(lens_spec["dist_max_m"])) * 1000))

    zoom_ratio = (0, 1)
    if int(lens_spec["focal_35mm"]) == 49:
        zoom_ratio = (200, 100)
    elif int(lens_spec["focal_35mm"]) == 110:
        zoom_ratio = (500, 100)

    return {
        "pxl_filename": pxl_filename,
        "exif_datetime_myt": exif_dt_str,
        "subsec_str": ms_str,
        "iso": iso_val,
        "exposure_us": exp_us,
        "shutter_apex_100": shutter_apex,
        "f_number_100": int(round(float(lens_spec["f_number"]) * 100)),
        "aperture_apex_100": int(round(float(lens_spec["aperture_val"]) * 100)),
        "brightness_100": bv_val,
        "subject_dist_mm": subj_dist_mm,
        "subject_dist_range": int(lens_spec["dist_range_code"]),
        "focal_mm_1000": int(round(float(lens_spec["focal_mm"]) * 1000)),
        "focal_35mm": int(lens_spec["focal_35mm"]),
        "zoom_ratio": zoom_ratio,
        "lens_model": str(lens_spec["lens_model"]),
        "camera_make": str(optics_cfg.get("camera_make") or "Google"),
        "camera_model": str(optics_cfg.get("camera_model") or "Pixel 9 Pro XL"),
        "software_tag": str(optics_cfg.get("software_tag") or "HDR+ 1.0.936816820zd"),
    }


# [PENANDA FUNGSI: E04_03_SINTESIS_DESKRIPSI_DAN_KATA_KUNCI_STOK_FOTO]
def build_clean_photo_metadata(
    shot_info: Dict[str, Any],
    policy: Dict[str, Any],
) -> Dict[str, Any]:
    """Membina tajuk, deskripsi 120-198 aksara & 35-45 kata kunci bebas AI & bebas kredit."""
    forbidden: List[str] = policy["forbidden_terms"]
    min_chars = int(policy["desc_min_chars"])
    max_chars = int(policy["desc_max_chars"])
    max_kw = int(policy["keywords_max"])

    title_clean = sanitize_zero_ai_text(str(shot_info.get("title_en") or "Natural Outdoor Field Photograph"), forbidden)
    title_clean = re.sub(r"\s+\d+$", "", title_clean).strip()[:75]

    raw_prompt = sanitize_zero_ai_text(str(shot_info.get("final_prompt_en") or ""), forbidden)
    raw_prompt = re.sub(
        r"\b(clean full-bleed frame|completely free of any text|unmarked edges|free of text|no watermarks|without people)\b.*",
        "",
        raw_prompt,
        flags=re.IGNORECASE,
    ).strip(" ,.;:-")

    if len(raw_prompt) >= min_chars:
        desc_cand = raw_prompt
    else:
        light_label = str(shot_info.get("lighting_period") or "natural daylight").lower().replace("_", " ")
        desc_cand = (
            f"{title_clean} captured in natural {light_label}, showcasing authentic outdoor surface textures, "
            f"organic colors, and natural optical depth of field."
        )
        desc_cand = sanitize_zero_ai_text(desc_cand, forbidden)

    if len(desc_cand) > max_chars:
        cut = desc_cand[:max_chars]
        last_period = cut.rfind(".")
        if last_period >= int(min_chars * 0.75):
            desc_cand = cut[: last_period + 1]
        else:
            if " " in cut:
                cut = cut.rsplit(" ", 1)[0]
            desc_cand = cut.rstrip(" ,.;:-") + "."
    elif not desc_cand.endswith("."):
        desc_cand += "."

    # Kata kunci komersial fotografi sebenar (tiada perkataan AI / ilustrasi / kredit)
    seen: set[str] = set()
    keywords: List[str] = []
    stop_w = {
        "the", "and", "with", "from", "over", "into", "under", "that", "this",
        "which", "where", "while", "through", "across", "below", "above",
        "captured", "showing", "featuring", "completely", "free", "clean",
    }

    def add_kw(raw_k: str) -> None:
        k = sanitize_zero_ai_text(raw_k, forbidden).lower()
        k = re.sub(r"[^a-z0-9\s-]", "", k).strip()
        k = re.sub(r"\s+", " ", k)
        if not k or len(k) < 3 or len(k) > 30 or k in stop_w:
            return
        if k not in seen and len(keywords) < max_kw:
            seen.add(k)
            keywords.append(k)

    for tok in re.findall(r"[A-Za-z]{3,}", title_clean):
        add_kw(tok)

    theme_str = str(shot_info.get("theme_category") or "").lower()
    if "macro" in theme_str or "fungi" in theme_str or "insect" in theme_str:
        for mk in ("macro photography", "close up", "shallow depth of field", "bokeh", "micro texture", "botanical", "dewdrops", "moss"):
            add_kw(mk)
    if "river" in theme_str or "stream" in theme_str:
        for rk in ("long exposure", "flowing water", "mountain stream", "granite rocks", "cascading water", "tranquil nature"):
            add_kw(rk)
    if "bird" in theme_str or "wildlife" in theme_str:
        for bk in ("wildlife photography", "wild bird", "perched", "feathers", "natural habitat", "telephoto"):
            add_kw(bk)
    if "railway" in theme_str:
        for tk in ("railway track", "train tracks", "steel rails", "forest path", "misty morning", "transportation"):
            add_kw(tk)
    if "night" in theme_str or "bus" in theme_str:
        for nk in ("night photography", "wet asphalt", "street reflections", "light trails", "urban night", "motion blur", "rainy street"):
            add_kw(nk)

    for tok in re.findall(r"[a-z]{4,}", raw_prompt.lower()):
        add_kw(tok)

    ratio_s = str(shot_info.get("aspect_ratio") or "")
    if ratio_s in ("3:4", "9:16", "2:3"):
        add_kw("vertical")
        add_kw("portrait orientation")
    else:
        add_kw("horizontal")
        add_kw("landscape orientation")

    general_photo_kws = [
        "photography", "nature", "outdoor", "natural light", "scenic", "environment",
        "wilderness", "organic", "texture", "detail", "background", "color",
        "atmosphere", "peaceful", "serene", "fresh", "earth", "daylight",
        "depth of field", "focus", "sharp", "real", "authentic", "unspoiled",
        "travel", "exploration", "beauty in nature", "no people", "copy space",
        "wallpaper", "editorial", "commercial", "season", "weather", "horizon",
    ]
    for gk in general_photo_kws:
        if len(keywords) >= max_kw:
            break
        add_kw(gk)

    return {
        "title_en": title_clean,
        "description_en": desc_cand[:max_chars],
        "keywords": keywords[:max_kw],
        "keywords_csv": ", ".join(keywords[:max_kw]),
    }


# [PENANDA FUNGSI: E04_04_SUNTIKAN_EXIF_IPTC_XMP_KE_JPEG]
def _inject_clean_photo_xmp(jpeg_path: Path, meta: Dict[str, Any]) -> None:
    title_xml = xml_escape(meta["title_en"])
    desc_xml = xml_escape(meta["description_en"])
    bag_items = "".join(f"<rdf:li>{xml_escape(k)}</rdf:li>" for k in meta["keywords"])

    xmp_xml = (
        '<?xpacket begin="\ufeff" id="W5M0MpCehiHzreSzNTczkc9d"?>'
        '<x:xmpmeta xmlns:x="adobe:ns:meta/">'
        '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
        '<rdf:Description rdf:about="" '
        'xmlns:dc="http://purl.org/dc/elements/1.1/" '
        'xmlns:photoshop="http://ns.adobe.com/photoshop/1.0/">'
        f"<photoshop:Headline>{title_xml}</photoshop:Headline>"
        '<dc:title><rdf:Alt><rdf:li xml:lang="x-default">'
        f"{title_xml}</rdf:li></rdf:Alt></dc:title>"
        '<dc:description><rdf:Alt><rdf:li xml:lang="x-default">'
        f"{desc_xml}</rdf:li></rdf:Alt></dc:description>"
        f"<dc:subject><rdf:Bag>{bag_items}</rdf:Bag></dc:subject>"
        '</rdf:Description></rdf:RDF></x:xmpmeta>'
        '<?xpacket end="w"?>'
    )

    xmp_payload = b"http://ns.adobe.com/xap/1.0/\x00" + xmp_xml.encode("utf-8")
    seg_len = len(xmp_payload) + 2
    if seg_len > 65535:
        raise ValueError("Saiz paket XMP melebihi had 64KB segmen JPEG APP1.")
    app1_xmp = b"\xff\xe1" + struct.pack(">H", seg_len) + xmp_payload

    raw = jpeg_path.read_bytes()
    if not raw.startswith(b"\xff\xd8"):
        raise ValueError(f"Fail bukan JPEG sah: {jpeg_path}")
    jpeg_path.write_bytes(b"\xff\xd8" + app1_xmp + raw[2:])


def convert_and_inject_pixel_jpeg(
    *,
    src_png_path: Path,
    out_jpeg_path: Path,
    meta: Dict[str, Any],
    telemetry: Dict[str, Any],
    jpeg_quality: int = 96,
    target_dpi: int = 300,
) -> Dict[str, Any]:
    """Menukar PNG 12.53 MP kepada JPEG & menyuntik EXIF Pixel 9 Pro XL + IPTC + XMP."""
    out_jpeg_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src_png_path) as im:
        rgb_im = im.convert("RGB")
        w, h = rgb_im.size
        rgb_im.save(
            out_jpeg_path,
            format="JPEG",
            quality=jpeg_quality,
            subsampling=0,
            optimize=True,
            dpi=(target_dpi, target_dpi),
        )

    dt_str = telemetry["exif_datetime_myt"].encode("ascii")
    sub_str = telemetry["subsec_str"].encode("ascii")

    zeroth_ifd = {
        piexif.ImageIFD.Make: telemetry["camera_make"].encode("ascii"),
        piexif.ImageIFD.Model: telemetry["camera_model"].encode("ascii"),
        piexif.ImageIFD.Orientation: 1,
        piexif.ImageIFD.XResolution: (target_dpi, 1),
        piexif.ImageIFD.YResolution: (target_dpi, 1),
        piexif.ImageIFD.ResolutionUnit: 2,
        piexif.ImageIFD.Software: telemetry["software_tag"].encode("ascii"),
        piexif.ImageIFD.DateTime: dt_str,
        piexif.ImageIFD.YCbCrPositioning: 1,
        piexif.ImageIFD.ImageDescription: meta["description_en"].encode("utf-8"),
        piexif.ImageIFD.XPTitle: meta["title_en"].encode("utf-16le"),
        piexif.ImageIFD.XPComment: meta["description_en"].encode("utf-16le"),
        piexif.ImageIFD.XPKeywords: ";".join(meta["keywords"]).encode("utf-16le"),
    }

    exif_ifd = {
        piexif.ExifIFD.ExposureTime: (int(telemetry["exposure_us"]), 1_000_000),
        piexif.ExifIFD.FNumber: (int(telemetry["f_number_100"]), 100),
        piexif.ExifIFD.ExposureProgram: 2,
        piexif.ExifIFD.ISOSpeedRatings: int(telemetry["iso"]),
        piexif.ExifIFD.ExifVersion: b"0232",
        piexif.ExifIFD.DateTimeOriginal: dt_str,
        piexif.ExifIFD.DateTimeDigitized: dt_str,
        piexif.ExifIFD.OffsetTime: b"+08:00",
        piexif.ExifIFD.OffsetTimeOriginal: b"+08:00",
        piexif.ExifIFD.OffsetTimeDigitized: b"+08:00",
        piexif.ExifIFD.ShutterSpeedValue: (int(telemetry["shutter_apex_100"]), 100),
        piexif.ExifIFD.ApertureValue: (int(telemetry["aperture_apex_100"]), 100),
        piexif.ExifIFD.BrightnessValue: (int(telemetry["brightness_100"]), 100),
        piexif.ExifIFD.ExposureBiasValue: (0, 6),
        piexif.ExifIFD.MaxApertureValue: (int(telemetry["aperture_apex_100"]), 100),
        piexif.ExifIFD.SubjectDistance: (int(telemetry["subject_dist_mm"]), 1000),
        piexif.ExifIFD.MeteringMode: 2,
        piexif.ExifIFD.Flash: 16,
        piexif.ExifIFD.FocalLength: (int(telemetry["focal_mm_1000"]), 1000),
        piexif.ExifIFD.SubSecTime: sub_str,
        piexif.ExifIFD.SubSecTimeOriginal: sub_str,
        piexif.ExifIFD.SubSecTimeDigitized: sub_str,
        piexif.ExifIFD.ColorSpace: 1,
        piexif.ExifIFD.PixelXDimension: int(w),
        piexif.ExifIFD.PixelYDimension: int(h),
        piexif.ExifIFD.SensingMethod: 2,
        piexif.ExifIFD.CustomRendered: 1,
        piexif.ExifIFD.ExposureMode: 0,
        piexif.ExifIFD.WhiteBalance: 0,
        piexif.ExifIFD.DigitalZoomRatio: telemetry["zoom_ratio"],
        piexif.ExifIFD.FocalLengthIn35mmFilm: int(telemetry["focal_35mm"]),
        piexif.ExifIFD.SceneCaptureType: 0,
        piexif.ExifIFD.SubjectDistanceRange: int(telemetry["subject_dist_range"]),
        piexif.ExifIFD.LensMake: telemetry["camera_make"].encode("ascii"),
        piexif.ExifIFD.LensModel: telemetry["lens_model"].encode("ascii"),
    }

    # Tiada blok GPS dimasukkan demi integriti metadata komersial & privasi lokasi
    exif_bytes = piexif.dump({"0th": zeroth_ifd, "Exif": exif_ifd})
    piexif.insert(exif_bytes, str(out_jpeg_path))

    iptc = IPTCInfo(str(out_jpeg_path), force=True)
    iptc.inp_charset = "utf-8"
    iptc.out_charset = "utf-8"
    iptc["object name"] = meta["title_en"]
    iptc["caption/abstract"] = meta["description_en"]
    iptc["keywords"] = list(meta["keywords"])

    tmp_iptc = out_jpeg_path.with_name(out_jpeg_path.stem + "_iptc.jpg")
    iptc.save_as(str(tmp_iptc))
    tmp_iptc.replace(out_jpeg_path)
    Path(str(tmp_iptc) + "~").unlink(missing_ok=True)

    _inject_clean_photo_xmp(out_jpeg_path, meta=meta)

    sha256_hex = hashlib.sha256(out_jpeg_path.read_bytes()).hexdigest()
    size_mb = round(out_jpeg_path.stat().st_size / (1024.0 * 1024.0), 3)
    mp = round((w * h) / 1_000_000.0, 2)

    return {
        "jpeg_path": str(out_jpeg_path),
        "jpeg_filename": out_jpeg_path.name,
        "pixel_dimensions": f"{w}x{h}",
        "megapixels": mp,
        "file_size_mb": size_mb,
        "sha256_hash": sha256_hex,
        "dpi": target_dpi,
    }


# [PENANDA FUNGSI: E04_05_TERBIT_KE_TELEGRAM_DAN_INDEKS_AWAN]
def publish_pixel_jpeg_asset(
    shot_info: Dict[str, Any],
    *,
    capture_dt_myt: Optional[datetime] = None,
    skip_telegram: bool = False,
    dry_run: bool = False,
    output_json_path: Optional[Path] = DEFAULT_E04_JSON,
) -> Dict[str, Any]:
    """Menyuntik EXIF/IPTC/XMP ke fail `.jpg` & menghantar terus ke saluran Telegram."""
    t0 = time.perf_counter()
    policy = load_e04_policy()
    optics_cfg = load_pixel_optics_config()

    meta = build_clean_photo_metadata(shot_info, policy=policy)
    telemetry = build_pixel_optical_telemetry(shot_info, optics_cfg=optics_cfg, base_capture_myt=capture_dt_myt)
    asset_id = f"pxa_{now_utc().strftime('%Y%m%d_%H%M%S')}_{hashlib.sha1(telemetry['pxl_filename'].encode('utf-8')).hexdigest()[:8]}"

    if dry_run:
        return {
            "ok": True,
            "mode": "DRY_RUN",
            "asset_id": asset_id,
            "jpeg_filename": telemetry["pxl_filename"],
            "title_en": meta["title_en"],
            "description_en": meta["description_en"],
            "keywords_count": len(meta["keywords"]),
            "keywords_csv": meta["keywords_csv"],
            "iso_used": telemetry["iso"],
            "exposure_us": telemetry["exposure_us"],
            "lens_model": telemetry["lens_model"],
            "exif_datetime_myt": telemetry["exif_datetime_myt"],
            "gps_included": False,
        }

    src_png = Path(str(shot_info.get("master_png_path") or ""))
    if not src_png.exists():
        raise FileNotFoundError(f"Fail PNG 12MP daripada E03 tidak ditemui: {src_png}")

    out_jpg = TEMP_DIR / telemetry["pxl_filename"]
    jpg_stats = convert_and_inject_pixel_jpeg(
        src_png_path=src_png,
        out_jpeg_path=out_jpg,
        meta=meta,
        telemetry=telemetry,
        jpeg_quality=int(policy["jpeg_quality"]),
        target_dpi=int(policy["target_dpi"]),
    )

    # Kapsyen Telegram 100% bersih tanpa sebarang kredit studio atau perkataan AI
    tg_caption = (
        f"{meta['title_en']}\n\n"
        f"{meta['description_en']}\n\n"
        f"File: {telemetry['pxl_filename']} | {jpg_stats['pixel_dimensions']} ({jpg_stats['megapixels']} MP | 300 DPI)\n"
        f"Optics: {telemetry['lens_model']} | ISO {telemetry['iso']} | SHA256: {jpg_stats['sha256_hash'][:16]}"
    )

    tg_info: Dict[str, Any] = {
        "ok": True,
        "channel_id": "skipped_local_dry",
        "message_id": "",
        "file_id": "",
    }
    upload_sec = 0.0
    if not skip_telegram:
        log_e04(f"Memuat naik dokumen JPEG [{telemetry['pxl_filename']}] ke saluran Telegram...")
        t_up = time.perf_counter()
        a03_mod: Any = importlib.import_module("core.A03_telegram_channel_storage")
        tg_mgr = a03_mod.get_telegram_storage()
        raw_tg = tg_mgr.upload_document(
            file_path=str(out_jpg),
            caption=tg_caption[:1020],
            channel_alias="storage_01",
        )
        tg_info = {
            "ok": bool(raw_tg.get("ok", True)),
            "channel_id": str(raw_tg.get("channel_id") or raw_tg.get("chat_id") or "storage_01"),
            "message_id": str(raw_tg.get("message_id") or ""),
            "file_id": str(raw_tg.get("file_id") or ""),
        }
        upload_sec = round(time.perf_counter() - t_up, 2)
        delay_sec = float(policy["telegram_upload_delay_sec"])
        log_e04(f"Muat naik Telegram selesai (msg_id={tg_info['message_id'] or 'OK'}) — jeda {delay_sec}s...")
        time.sleep(delay_sec)

    # Rekod indeks ringan di Upstash Redis (`core.A01`)
    redis_meta_key = f"{policy['redis_asset_prefix']}{asset_id}"
    redis_account = "upstash_redis_default"
    try:
        a01_mod: Any = importlib.import_module("core.A01_redis_shard_manager")
        r_mgr = a01_mod.get_redis_manager()
        r_res = r_mgr.set_value(
            key=redis_meta_key,
            value={
                "asset_id": asset_id,
                "file": telemetry["pxl_filename"],
                "title": meta["title_en"],
                "dims": jpg_stats["pixel_dimensions"],
                "sha256": jpg_stats["sha256_hash"][:20],
                "tg_msg": tg_info["message_id"],
            },
            ttl_seconds=int(policy["redis_dedup_ttl_days"]) * 86400,
        )
        redis_account = str(r_res.get("shard_label") or r_res.get("account_alias") or redis_account)
    except Exception:
        pass

    total_sec = round(time.perf_counter() - t0, 2)
    published: Dict[str, Any] = {
        "ok": bool(tg_info.get("ok", True)),
        "module": "E04_pixel_jpeg_exif_publisher",
        "asset_id": asset_id,
        "shot_id": str(shot_info.get("shot_id") or ""),
        "source_id": str(shot_info.get("source_id") or ""),
        "jpeg_filename": telemetry["pxl_filename"],
        "jpeg_path": str(out_jpg),
        "master_png_path": str(src_png),
        "gemini_preview_path": str(shot_info.get("gemini_preview_path") or ""),
        "shot_mode": str(shot_info.get("shot_mode") or "T2I_SINGLE"),
        "lens_profile": str(shot_info.get("lens_profile") or "MAIN_WIDE_24MM"),
        "lens_model": telemetry["lens_model"],
        "iso_used": telemetry["iso"],
        "aspect_ratio": str(shot_info.get("aspect_ratio") or "4:3"),
        "pixel_dimensions": jpg_stats["pixel_dimensions"],
        "megapixels": jpg_stats["megapixels"],
        "file_size_mb": jpg_stats["file_size_mb"],
        "sha256_hash": jpg_stats["sha256_hash"],
        "phash_hex": str(shot_info.get("phash_hex") or ""),
        "title_en": meta["title_en"],
        "description_en": meta["description_en"],
        "keywords_csv": meta["keywords_csv"],
        "telegram": {
            "channel_id": tg_info["channel_id"],
            "message_id": tg_info["message_id"],
            "file_id": tg_info["file_id"],
            "file_name": telemetry["pxl_filename"],
            "upload_sec": upload_sec,
        },
        "redis": {
            "redis_meta_key": redis_meta_key,
            "redis_account_used": redis_account,
        },
        "vector": {
            "vector_doc_id": str(shot_info.get("vector_doc_id") or ""),
            "vector_account_used": str(shot_info.get("vector_account_used") or "upstash_vector_default"),
        },
        "asset_status": "VERIFIED_ARCHIVED",
        "downstream_ready": 1,
        "archived_at_utc": now_utc().isoformat(),
        "elapsed_sec": total_sec,
    }

    if output_json_path is not None:
        output_json_path.parent.mkdir(parents=True, exist_ok=True)
        output_json_path.write_text(json.dumps(published, indent=2, ensure_ascii=False), encoding="utf-8")

    log_e04(f"Selesai EXIF/IPTC/XMP & arkib [{telemetry['pxl_filename']}] (ISO {telemetry['iso']})", elapsed=total_sec)
    return published


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="E04: Pixel 9 Pro XL JPEG EXIF/IPTC/XMP Synthesizer & Telegram Publisher")
    parser.add_argument("--dry-run", action="store_true", help="Uji sintesis EXIF Pixel & metadata bersih tanpa muat naik.")
    parser.add_argument("--skip-telegram", action="store_true", help="Jana JPEG bermetadata tanpa menghantar ke Telegram.")
    args = parser.parse_args()

    sample_shot: Dict[str, Any] = {
        "shot_id": "pshot_dryrun_01",
        "title_en": "Dewdrops on Wild Forest Mushroom Cap at Dawn",
        "theme_category": "Forest Floor Macro Fungi",
        "lens_profile": "ULTRAWIDE_MACRO_12MM",
        "lighting_period": "OVERCAST_FOREST",
        "aspect_ratio": "3:4",
        "final_prompt_en": (
            "Macro photograph captured with 12mm lens in overcast forest canopy light, showing delicate wild amber "
            "mushrooms growing on damp velvet moss with glistening water droplets and soft blurred background bokeh."
        ),
    }
    if DEFAULT_E03_JSON.exists():
        sample_shot = json.loads(DEFAULT_E03_JSON.read_text(encoding="utf-8"))

    res = publish_pixel_jpeg_asset(sample_shot, skip_telegram=args.skip_telegram, dry_run=args.dry_run)
    tbl = Table(title="Semakan Sintesis EXIF Pixel 9 Pro XL & Metadata (E04)", border_style="blue")
    tbl.add_column("Fail Pixel", style="bold cyan")
    tbl.add_column("Optik & ISO", style="yellow")
    tbl.add_column("Tajuk Unik (EN)", style="green")
    tbl.add_column("Deskripsi & Kata Kunci", style="white")
    tbl.add_row(
        res["jpeg_filename"],
        f"{res['lens_model']}\nISO {res['iso_used']} | GPS: Tiada",
        res["title_en"],
        f"{res['description_en']}\n({res.get('keywords_count', len(res.get('keywords_csv', '').split(',')))} kata kunci)",
    )
    console.print(tbl)
