#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE (LIVE_ENGINE_CREATIVE)
# MODUL : G05_metadata_profile_packager.py
# FUNGSI:
#   1. Membaca profil metadata perisian komputer daripada
#      `prompts/G05_metadata_profiles.txt` (PS_WIN_2025, PS_MAC_2025,
#      AI_EXPORT_WIN, LR_CLASSIC_WIN, AFFINITY_V2, GIMP_210).
#   2. Menukar PNG hasil upscale (G04) kepada **JPEG Quality 100%**
#      (`subsampling=0`, `300 DPI`, RGB) dan memastikan integriti dimensi
#      serta sasaran saiz fail (`MIN_OUTPUT_MB=5.0` hingga `19.0+ MB`).
#   3. Menyuntik EXIF (`piexif`) + IPTC (`IPTCInfo`) + Adobe XMP APP1 dengan
#      identiti perisian komputer terpilih (tanpa perkataan AI/fake camera).
#   4. Memuat naik fail `.jpg` penuh tanpa mampatan ke saluran Telegram melalui
#      `core.A03_telegram_channel_storage` (`upload_document`) dan memulangkan
#      butiran lengkap Telegram untuk direkod ke `g_cloud_pointers` (G06).
# ==============================================================================

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import random
import re
import struct
import sys
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from xml.sax.saxutils import escape as xml_escape

import piexif
from iptcinfo3 import IPTCInfo
from PIL import Image
from rich.console import Console

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENGINE_DIR = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from G06_creative_db_vector_store import load_creative_policy

PROFILES_PATH = ENGINE_DIR / "prompts" / "G05_metadata_profiles.txt"
TEMP_PACKAGED_DIR = PROJECT_ROOT / "temp" / "g05_packaged"
DEFAULT_G04_JSON = PROJECT_ROOT / "temp" / "g04_rendered_assets.json"
DEFAULT_G05_JSON = PROJECT_ROOT / "temp" / "g05_packaged_assets.json"

console = Console()


# [PENANDA FUNGSI: G05_01_UTILITI_LOG_DAN_PROFIL_PERISIAN]
def log_g05(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    console.print(f"[dim]{ts}[/dim] [bold yellow]G05-PACKAGER[/bold yellow] {msg}")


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


def load_metadata_profiles(path: Path = PROFILES_PATH) -> List[Dict[str, str]]:
    """Membaca senarai profil perisian komputer daripada G05_metadata_profiles.txt."""
    profiles: List[Dict[str, str]] = []
    if path.exists():
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "|" not in line:
                continue
            parts = [p.strip() for p in line.split("|")]
            if len(parts) >= 5:
                profiles.append({
                    "profile_id": parts[0],
                    "software": parts[1],
                    "creator_tool": parts[2],
                    "artist": parts[3],
                    "color_space": parts[4],
                    "notes": parts[5] if len(parts) >= 6 else "",
                })
    if not profiles:
        profiles.append({
            "profile_id": "PS_WIN_2025",
            "software": "Adobe Photoshop 26.2 (Windows)",
            "creator_tool": "Adobe Photoshop 26.2 (Windows)",
            "artist": "Creative Design Studio",
            "color_space": "sRGB",
            "notes": "Fallback desktop editor profile",
        })
    return profiles


def select_metadata_profile(profile_id: Optional[str] = None) -> Dict[str, str]:
    profiles = load_metadata_profiles()
    if profile_id:
        pid = profile_id.strip().upper()
        for p in profiles:
            if p["profile_id"].upper() == pid:
                return p
    return random.choice(profiles)


def _slug_filename(asset_id: str, title_en: str) -> str:
    clean = re.sub(r"[^a-z0-9]+", "_", _to_clean_ascii(title_en).lower()).strip("_")
    short_title = clean[:32].rstrip("_") or "creative_design"
    return f"{asset_id}_{short_title}.jpg"


# [PENANDA FUNGSI: G05_02_SUNTIKAN_XMP_EXIF_IPTC_JPEG_100]
def _inject_desktop_xmp(
    jpeg_path: Path,
    *,
    title_en: str,
    description_en: str,
    keywords: List[str],
    profile: Dict[str, str],
) -> None:
    title_xml = xml_escape(title_en)
    desc_xml = xml_escape(description_en)
    artist_xml = xml_escape(profile["artist"])
    tool_xml = xml_escape(profile["creator_tool"])
    bag_items = "".join(f"<rdf:li>{xml_escape(k)}</rdf:li>" for k in keywords)
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    xmp_xml = (
        '<?xpacket begin="\ufeff" id="W5M0MpCehiHzreSzNTczkc9d"?>'
        '<x:xmpmeta xmlns:x="adobe:ns:meta/">'
        '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
        '<rdf:Description rdf:about="" '
        'xmlns:dc="http://purl.org/dc/elements/1.1/" '
        'xmlns:xmp="http://ns.adobe.com/xap/1.0/" '
        'xmlns:photoshop="http://ns.adobe.com/photoshop/1.0/">'
        f"<xmp:CreatorTool>{tool_xml}</xmp:CreatorTool>"
        f"<xmp:CreateDate>{now_iso}</xmp:CreateDate>"
        f"<xmp:ModifyDate>{now_iso}</xmp:ModifyDate>"
        f"<photoshop:Headline>{title_xml}</photoshop:Headline>"
        f"<photoshop:Credit>{artist_xml}</photoshop:Credit>"
        '<dc:title><rdf:Alt><rdf:li xml:lang="x-default">'
        f"{title_xml}</rdf:li></rdf:Alt></dc:title>"
        '<dc:description><rdf:Alt><rdf:li xml:lang="x-default">'
        f"{desc_xml}</rdf:li></rdf:Alt></dc:description>"
        f"<dc:creator><rdf:Seq><rdf:li>{artist_xml}</rdf:li></rdf:Seq></dc:creator>"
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


def convert_and_inject_desktop_jpeg(
    *,
    src_png_path: Path,
    out_jpeg_path: Path,
    title_en: str,
    description_en: str,
    keywords: List[str],
    profile: Dict[str, str],
    jpeg_quality: int = 100,
    target_dpi: int = 300,
    min_output_mb: float = 5.0,
) -> Dict[str, Any]:
    """
    Menukar PNG kepada JPEG Quality 100% (subsampling=0, 300 DPI) dan menyuntik
    EXIF + IPTC + XMP mengikut profil perisian komputer terpilih.
    """
    out_jpeg_path.parent.mkdir(parents=True, exist_ok=True)
    title_clean = _to_clean_ascii(title_en)[:75]
    desc_clean = _to_clean_ascii(description_en)[:198]
    kw_clean = [_to_clean_ascii(k).strip().lower() for k in keywords if _to_clean_ascii(k).strip()]

    with Image.open(src_png_path) as im:
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            bg = Image.new("RGB", im.size, (255, 255, 255))
            rgba = im.convert("RGBA")
            bg.paste(rgba, mask=rgba.split()[3])
            rgb_im = bg
        else:
            rgb_im = im.convert("RGB")

        w, h = rgb_im.size
        rgb_im.save(
            out_jpeg_path,
            format="JPEG",
            quality=int(jpeg_quality),
            subsampling=0,
            optimize=False,
            dpi=(target_dpi, target_dpi),
        )

        # Jika ilustrasi rata terlalu ringan (< min_output_mb), naikkan skala perlahan
        cur_mb = out_jpeg_path.stat().st_size / (1024.0 * 1024.0)
        if cur_mb < float(min_output_mb) and max(w, h) < 5200:
            scale = 1.25 if cur_mb >= (min_output_mb * 0.65) else 1.45
            nw, nh = int(round(w * scale)), int(round(h * scale))
            resized = rgb_im.resize((nw, nh), Image.Resampling.LANCZOS)
            resized.save(
                out_jpeg_path,
                format="JPEG",
                quality=int(jpeg_quality),
                subsampling=0,
                optimize=False,
                dpi=(target_dpi, target_dpi),
            )
            w, h = nw, nh

    dt_str = datetime.now(timezone.utc).strftime("%Y:%m:%d %H:%M:%S").encode("ascii")
    zeroth_ifd = {
        piexif.ImageIFD.Orientation: 1,
        piexif.ImageIFD.XResolution: (target_dpi, 1),
        piexif.ImageIFD.YResolution: (target_dpi, 1),
        piexif.ImageIFD.ResolutionUnit: 2,
        piexif.ImageIFD.Software: profile["software"].encode("ascii", errors="ignore"),
        piexif.ImageIFD.Artist: profile["artist"].encode("ascii", errors="ignore"),
        piexif.ImageIFD.DateTime: dt_str,
        piexif.ImageIFD.ImageDescription: desc_clean.encode("utf-8"),
        piexif.ImageIFD.XPTitle: title_clean.encode("utf-16le"),
        piexif.ImageIFD.XPComment: desc_clean.encode("utf-16le"),
        piexif.ImageIFD.XPKeywords: ";".join(kw_clean).encode("utf-16le"),
    }
    exif_ifd = {
        piexif.ExifIFD.ExifVersion: b"0232",
        piexif.ExifIFD.DateTimeOriginal: dt_str,
        piexif.ExifIFD.DateTimeDigitized: dt_str,
        piexif.ExifIFD.ColorSpace: 1,
        piexif.ExifIFD.PixelXDimension: int(w),
        piexif.ExifIFD.PixelYDimension: int(h),
    }
    piexif.insert(piexif.dump({"0th": zeroth_ifd, "Exif": exif_ifd}), str(out_jpeg_path))

    iptc = IPTCInfo(str(out_jpeg_path), force=True)
    iptc.inp_charset = "utf-8"
    iptc.out_charset = "utf-8"
    iptc["object name"] = title_clean
    iptc["caption/abstract"] = desc_clean
    iptc["keywords"] = list(kw_clean)
    iptc["by-line"] = profile["artist"]

    tmp_iptc = out_jpeg_path.with_name(out_jpeg_path.stem + "_iptc.jpg")
    iptc.save_as(str(tmp_iptc))
    tmp_iptc.replace(out_jpeg_path)
    Path(str(tmp_iptc) + "~").unlink(missing_ok=True)

    _inject_desktop_xmp(
        out_jpeg_path,
        title_en=title_clean,
        description_en=desc_clean,
        keywords=kw_clean,
        profile=profile,
    )

    sha256_hex = hashlib.sha256(out_jpeg_path.read_bytes()).hexdigest()
    size_mb = round(out_jpeg_path.stat().st_size / (1024.0 * 1024.0), 3)
    mp = round((w * h) / 1_000_000.0, 2)
    return {
        "jpeg_path": str(out_jpeg_path),
        "jpeg_filename": out_jpeg_path.name,
        "pixel_dimensions": f"{w}x{h}",
        "megapixels": mp,
        "file_size_mb": size_mb,
        "jpeg_quality": int(jpeg_quality),
        "dpi": int(target_dpi),
        "sha256_hash": sha256_hex,
    }


# [PENANDA FUNGSI: G05_03_BUNGKUS_DAN_MUAT_NAIK_TELEGRAM]
def package_and_upload_item(
    g04_item: Dict[str, Any],
    *,
    profile_id: Optional[str] = None,
    skip_telegram: bool = False,
    dry_run: bool = False,
) -> Dict[str, Any]:
    pol = load_creative_policy()
    jpeg_quality = int(pol.get("JPEG_QUALITY", "100"))
    target_dpi = int(pol.get("TARGET_DPI", "300"))
    min_mb = float(pol.get("MIN_OUTPUT_MB", "5.0"))
    channel_alias = pol.get("TELEGRAM_CHANNEL_ALIAS", "storage_01")
    upload_delay = float(pol.get("TELEGRAM_UPLOAD_DELAY_SEC", "3.5"))

    profile = select_metadata_profile(profile_id=profile_id)
    asset_id = str(g04_item.get("asset_id") or f"gast_dry_{int(time.time())}")
    title_en = str(g04_item.get("title_en") or "Creative Holiday Artwork").strip()
    desc_en = str(g04_item.get("description_en") or title_en).strip()
    keywords = g04_item.get("keywords") or [
        k.strip() for k in str(g04_item.get("keywords_csv") or "").split(",") if k.strip()
    ]
    jpg_name = _slug_filename(asset_id, title_en)
    out_jpg = TEMP_PACKAGED_DIR / jpg_name

    if dry_run:
        return {
            "ok": True,
            "mode": "DRY_RUN",
            "asset_id": asset_id,
            "jpeg_filename": jpg_name,
            "jpeg_quality": jpeg_quality,
            "target_dpi": target_dpi,
            "min_output_mb": min_mb,
            "metadata_profile_id": profile["profile_id"],
            "software_tag": profile["software"],
            "creator_tool": profile["creator_tool"],
            "telegram_channel_alias": channel_alias,
        }

    src_png = Path(str(g04_item.get("upscaled_png_path") or ""))
    if not src_png.exists() or not src_png.is_file():
        return {"ok": False, "asset_id": asset_id, "error": f"Fail PNG upscale G04 tidak ditemui: {src_png}"}

    t0 = time.perf_counter()
    jpg_stats = convert_and_inject_desktop_jpeg(
        src_png_path=src_png,
        out_jpeg_path=out_jpg,
        title_en=title_en,
        description_en=desc_en,
        keywords=keywords,
        profile=profile,
        jpeg_quality=jpeg_quality,
        target_dpi=target_dpi,
        min_output_mb=min_mb,
    )

    tg_info: Dict[str, Any] = {
        "ok": True,
        "channel_id": "skipped_local",
        "message_id": "",
        "file_id": "",
        "file_name": jpg_name,
        "bot_alias": "@studio_stock_engine_bot",
    }
    if not skip_telegram:
        log_g05(f"[{asset_id}] Memuat naik {jpg_name} ({jpg_stats['file_size_mb']} MB | {profile['profile_id']}) ke Telegram...")
        a03 = importlib.import_module("core.A03_telegram_channel_storage")
        tg = a03.get_telegram_storage()
        caption = (
            f"{title_en}\n"
            f"Profile: {profile['profile_id']} ({profile['software']})\n"
            f"File: {jpg_name} | {jpg_stats['pixel_dimensions']} ({jpg_stats['megapixels']} MP | Q{jpeg_quality} | {target_dpi} DPI)\n"
            f"Size: {jpg_stats['file_size_mb']} MB | SHA256: {jpg_stats['sha256_hash'][:16]}"
        )
        raw_tg = tg.upload_document(
            file_path=out_jpg,
            caption=caption[:1020],
            channel_alias=channel_alias,
        )
        tg_info = {
            "ok": bool(raw_tg.get("ok")),
            "channel_id": str(raw_tg.get("chat_id") or raw_tg.get("channel_id") or channel_alias),
            "message_id": str(raw_tg.get("message_id") or ""),
            "file_id": str(raw_tg.get("file_id") or ""),
            "file_name": str(raw_tg.get("tg_file_name") or jpg_name),
            "bot_alias": str(tg.bot_username or "@studio_stock_engine_bot"),
            "error": raw_tg.get("error"),
        }
        time.sleep(upload_delay)

    elapsed = round(time.perf_counter() - t0, 2)
    out = {
        **g04_item,
        "ok": bool(tg_info.get("ok", True)),
        "jpeg_path": jpg_stats["jpeg_path"],
        "jpeg_filename": jpg_stats["jpeg_filename"],
        "pixel_dimensions": jpg_stats["pixel_dimensions"],
        "megapixels": jpg_stats["megapixels"],
        "file_size_mb": jpg_stats["file_size_mb"],
        "jpeg_quality": jpg_stats["jpeg_quality"],
        "dpi": jpg_stats["dpi"],
        "sha256_hash": jpg_stats["sha256_hash"],
        "metadata_profile_id": profile["profile_id"],
        "metadata_software": profile["software"],
        "telegram": tg_info,
        "packaged_elapsed_sec": elapsed,
        "error": tg_info.get("error") if not tg_info.get("ok", True) else None,
    }
    log_g05(
        f"Selesai [{asset_id}] ({elapsed}s | {jpg_stats['file_size_mb']} MB | "
        f"{jpg_stats['pixel_dimensions']} | profil={profile['profile_id']})"
    )
    return out


# [PENANDA FUNGSI: G05_04_PEMPROSESAN_BATCH_DAN_DRY_RUN]
def package_batch_from_g04(
    *,
    g04_json_path: Path = DEFAULT_G04_JSON,
    output_json_path: Path = DEFAULT_G05_JSON,
    profile_id: Optional[str] = None,
    skip_telegram: bool = False,
) -> Dict[str, Any]:
    if not g04_json_path.exists():
        return {"ok": False, "error": f"Fail output G04 tidak ditemui: {g04_json_path}"}

    g04_data = json.loads(g04_json_path.read_text(encoding="utf-8"))
    items = g04_data.get("items") or []
    results: List[Dict[str, Any]] = []
    failed = 0

    for item in items:
        if not item.get("ok"):
            continue
        r = package_and_upload_item(item, profile_id=profile_id, skip_telegram=skip_telegram)
        results.append(r)
        if not r.get("ok"):
            failed += 1

    payload = {
        "ok": True,
        "module": "G05_metadata_profile_packager",
        "total_processed": len(results),
        "packaged_ok": len(results) - failed,
        "failed_count": failed,
        "items": results,
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    output_json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="G05: JPEG 100% + Desktop Metadata Profiles + Telegram Packager")
    parser.add_argument("--dry-run", action="store_true", help="Semak profil metadata & tetapan G05 tanpa muat naik Telegram.")
    parser.add_argument("--profile", type=str, default="", help="Pilih PROFILE_ID tertentu (pilihan).")
    parser.add_argument("--skip-telegram", action="store_true", help="Jana JPEG bermetadata tanpa muat naik ke Telegram.")
    parser.add_argument("--input-json", type=str, default=str(DEFAULT_G04_JSON), help="Laluan JSON output G04.")
    parser.add_argument("--output-json", type=str, default=str(DEFAULT_G05_JSON), help="Laluan JSON output G05.")
    args = parser.parse_args()

    if args.dry_run:
        profiles = load_metadata_profiles()
        pol = load_creative_policy()
        summary = {
            "ok": True,
            "module": "G05_metadata_profile_packager",
            "mode": "DRY_RUN",
            "profiles_file": str(PROFILES_PATH),
            "profiles_count": len(profiles),
            "profile_ids": [p["profile_id"] for p in profiles],
            "jpeg_quality": int(pol.get("JPEG_QUALITY", "100")),
            "target_dpi": int(pol.get("TARGET_DPI", "300")),
            "min_output_mb": float(pol.get("MIN_OUTPUT_MB", "5.0")),
            "telegram_channel_alias": pol.get("TELEGRAM_CHANNEL_ALIAS", "storage_01"),
            "temp_packaged_dir": str(TEMP_PACKAGED_DIR),
        }
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    else:
        res = package_batch_from_g04(
            g04_json_path=Path(args.input_json),
            output_json_path=Path(args.output_json),
            profile_id=args.profile or None,
            skip_telegram=args.skip_telegram,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
