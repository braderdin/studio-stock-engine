#!/usr/bin/env python3
"""
C02_jpeg_metadata_synthesizer.py
Menukar fail induk PNG kepada JPEG RGB 300 DPI berkualiti tinggi, menyusun
deskripsi komersial (<= 200 aksara) dan 35-40 kata kunci bebas '#', serta
menyuntik metadata EXIF + IPTC + XMP supaya borang Shutterstock terisi automatik.
"""

from __future__ import annotations

import json
import os
import re
import struct
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from xml.sax.saxutils import escape as xml_escape

import piexif
from dotenv import load_dotenv
from iptcinfo3 import IPTCInfo
from PIL import Image
from rich.console import Console

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv(PROJECT_ROOT / ".env.local")

PROMPT_PATH = Path(__file__).resolve().parent / "prompts" / "C02_shutterstock_metadata_prompt.txt"
console = Console()

BANNED_TERMS_RE = re.compile(
    r"\b("
    r"ai[-\s]?generated|midjourney|stable\s?diffusion|flux|dall[-\s]?e|"
    r"hyperrealistic|photorealistic|8k|4k|uhd|hdr|unreal\s?engine|octane\s?render|"
    r"braderdin|visual\s?archive|archival\s?edition|"
    r"c[eé]zanne|monet|van\s?gogh|degas|picasso|mondrian|renoir|pissarro|"
    r"snyders|crespi|wtewael|doig|zorach|johns|kelly|dove|o'keeffe|"
    r"art\s?institute|curated\s?work|curatorial\s?description"
    r")\b",
    flags=re.IGNORECASE,
)

MEDIUM_KEYWORD_MAP: Dict[str, List[str]] = {
    "impasto": [
        "impasto painting",
        "oil painting",
        "textured canvas",
        "palette knife",
        "thick brushstrokes",
        "fine art",
        "canvas texture",
        "painterly",
        "expressive brushwork",
        "traditional art",
    ],
    "watercolor": [
        "watercolor painting",
        "gouache art",
        "watercolor wash",
        "hand painted",
        "fine art",
        "soft pigment",
        "paper texture",
        "painterly",
        "artistic illustration",
        "traditional painting",
    ],
    "luminist": [
        "luminist landscape",
        "oil painting",
        "classical landscape",
        "atmospheric light",
        "fine art",
        "canvas art",
        "glowing horizon",
        "scenic painting",
        "painterly",
        "gallery art",
    ],
    "comic": [
        "comic illustration",
        "ink linework",
        "graphic novel style",
        "cel shaded",
        "stylized landscape",
        "digital illustration",
        "bold outlines",
        "vibrant colors",
        "scenic background",
        "editorial art",
    ],
    "pixel": [
        "pixel art",
        "retro game art",
        "16 bit landscape",
        "pixelated scenery",
        "digital illustration",
        "nostalgic art",
        "bit style",
        "game background",
        "colorful pixels",
        "stylized environment",
    ],
}

BASE_SCENIC_KEYWORDS: List[str] = [
    "landscape",
    "nature",
    "scenic",
    "wilderness",
    "tranquil",
    "serene",
    "atmosphere",
    "atmospheric",
    "natural beauty",
    "outdoor",
    "environment",
    "background",
    "wall art",
    "home decor",
    "horizon",
    "light",
    "reflection",
    "colorful",
    "vibrant",
    "depth",
    "perspective",
    "peaceful",
    "vista",
    "panoramic",
    "artwork",
    "illustration",
    "painting",
    "texture",
    "rich colors",
    "dramatic sky",
]


def _clean_text(text: str) -> str:
    txt = re.sub(r"#[A-Za-z0-9_]+", " ", str(text or ""))
    txt = re.sub(r"\(\d+:\d+\s*\|\s*\d+x\d+.*?\)", " ", txt)
    txt = BANNED_TERMS_RE.sub(" ", txt)
    txt = re.sub(r"\s+", " ", txt).strip(" ,.;:-")
    return txt


def _build_commercial_description(
    asset_row: Dict[str, Any],
    min_chars: int = 115,
    max_chars: int = 195,
) -> str:
    """Membina 1 ayat deskripsi Inggeris bersih (115-195 aksara) tanpa #, nama pelukis, atau AI."""
    title = _clean_text(str(asset_row.get("title_en") or "Scenic Landscape Painting"))
    title = re.sub(r"\s+\d+$", "", title).strip()
    medium = _clean_text(str(asset_row.get("art_medium_style") or "textured oil painting on canvas"))
    raw_prompt = _clean_text(str(asset_row.get("final_prompt_en") or asset_row.get("description_en") or ""))

    first_clause = raw_prompt.split(".")[0].strip() if raw_prompt else ""
    first_clause = re.sub(
        r"^(thick\s+impasto|impasto|classical\s+luminist|atmospheric\s+watercolor|palette\s+knife|scenic\s+comic|vibrant|a\s+wide\s+panoramic|a\s+vertical\s+composition\s+of)\s+[^,]+,\s*(depicting|portraying|featuring|capturing|focusing\s+on)\s+",
        "",
        first_clause,
        flags=re.IGNORECASE,
    ).strip()

    if first_clause:
        candidate = f"{medium} depicting {first_clause[0].lower() + first_clause[1:]}"
    else:
        candidate = f"{medium} depicting {title.lower()} with rich atmospheric light and natural depth"

    candidate = re.sub(r"\s+", " ", candidate).strip(" ,.;:-")
    if candidate:
        candidate = candidate[0].upper() + candidate[1:]

    suffix = " with rich surface texture and harmonious natural colors."
    if len(candidate) < min_chars and len(candidate) + len(suffix) <= max_chars:
        candidate = candidate.rstrip(".") + suffix

    if len(candidate) > max_chars:
        cut = candidate[: max_chars - 1]
        if " " in cut:
            cut = cut.rsplit(" ", 1)[0]
        candidate = cut.rstrip(" ,.;:-") + "."
    elif not candidate.endswith("."):
        candidate += "."

    return candidate[:max_chars]


def _build_commercial_keywords(
    asset_row: Dict[str, Any],
    min_kw: int = 34,
    max_kw: int = 40,
) -> List[str]:
    """Menjana 34-40 kata kunci komersial huruf kecil tanpa '#' dan tanpa pendua."""
    seen: set[str] = set()
    keywords: List[str] = []

    def add_kw(raw: str) -> None:
        cleaned = _clean_text(raw).lower()
        cleaned = re.sub(r"[^a-z0-9\s-]", "", cleaned).strip()
        cleaned = re.sub(r"\s+", " ", cleaned)
        if not cleaned or len(cleaned) < 3 or len(cleaned) > 32:
            return
        if cleaned in {"the", "and", "with", "from", "over", "into", "under", "vista"}:
            return
        if cleaned not in seen and len(keywords) < max_kw:
            seen.add(cleaned)
            keywords.append(cleaned)

    # 1. Ekstrak daripada tajuk dan prompt bersih
    title_clean = _clean_text(str(asset_row.get("title_en") or ""))
    for token in re.findall(r"[A-Za-z]{3,}", title_clean):
        add_kw(token)

    medium_str = str(asset_row.get("art_medium_style") or "").lower()
    lora_str = str(asset_row.get("lora_used") or "").lower()
    for key_hint, kw_list in MEDIUM_KEYWORD_MAP.items():
        if key_hint in medium_str or key_hint in lora_str:
            for kw in kw_list:
                add_kw(kw)

    # 2. Ekstrak daripada hashtags asal B05 (tanpa simbol #)
    raw_tags = str(asset_row.get("hashtags_en") or "")
    for tag in re.findall(r"#([A-Za-z0-9_]+)", raw_tags):
        spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", tag)
        add_kw(spaced)

    # 3. Ekstrak kata nama pemandangan utama daripada prompt
    prompt_clean = _clean_text(str(asset_row.get("final_prompt_en") or "")).lower()
    scene_vocab = [
        "mountain",
        "mountains",
        "alpine lake",
        "waterfall",
        "cascading water",
        "forest",
        "pine trees",
        "river",
        "stream",
        "stone bridge",
        "valley",
        "cliff",
        "coastal",
        "ocean waves",
        "twilight",
        "golden hour",
        "sunset",
        "sunrise",
        "mist",
        "fog",
        "clouds",
        "storm sky",
        "autumn foliage",
        "snow peaks",
        "meadow",
        "canyon",
        "mossy rocks",
        "water reflection",
        "bamboo",
        "desert dunes",
    ]
    for phrase in scene_vocab:
        if phrase in prompt_clean or phrase.split()[0] in prompt_clean:
            add_kw(phrase)

    # 4. Lengkapkan sehingga sekurang-kurangnya min_kw dengan kata kunci seni komersial
    for fallback_kw in BASE_SCENIC_KEYWORDS:
        if len(keywords) >= min_kw:
            break
        add_kw(fallback_kw)

    return keywords[:max_kw]


def _try_local_llm_enrichment(
    asset_row: Dict[str, Any],
    min_chars: int = 115,
    max_chars: int = 195,
) -> Optional[Dict[str, Any]]:
    """Pilihan pengayaan LLM tempatan jika model GGUF tersedia di cache."""
    cache_dir = Path(os.getenv("SSE_VAULT_CACHE_DIR", "/tmp/sse_vault_ephemeral"))
    gguf_candidates = list(cache_dir.glob("*4B*.gguf")) + list(PROJECT_ROOT.glob("**/*4B*.gguf"))
    if not gguf_candidates:
        return None

    try:
        from llama_cpp import Llama
    except Exception:
        return None

    sys_prompt = PROMPT_PATH.read_text(encoding="utf-8") if PROMPT_PATH.exists() else ""
    user_payload = {
        "title_en": _clean_text(str(asset_row.get("title_en") or "")),
        "art_medium_style": _clean_text(str(asset_row.get("art_medium_style") or "")),
        "summary_en": _clean_text(str(asset_row.get("final_prompt_en") or ""))[:450],
        "raw_tags": str(asset_row.get("hashtags_en") or ""),
    }

    llm = None
    try:
        llm = Llama(
            model_path=str(gguf_candidates[0]),
            n_ctx=2048,
            n_threads=max(2, os.cpu_count() or 2),
            verbose=False,
        )
        out = llm.create_chat_completion(
            messages=[
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
            ],
            max_tokens=512,
            temperature=0.35,
            stream=False,
        )
        if not isinstance(out, dict):
            return None
        choices = out.get("choices") or []
        if not choices or not isinstance(choices[0], dict):
            return None
        msg_obj = choices[0].get("message") or {}
        raw_reply = str(msg_obj.get("content") or "").strip()
        m = re.search(r"\{[\s\S]*\}", raw_reply)
        if not m:
            return None
        parsed = json.loads(m.group(0))
        desc = _clean_text(str(parsed.get("shutterstock_description_en") or ""))
        if not desc.endswith("."):
            desc += "."
        kws_raw = parsed.get("shutterstock_keywords") or []
        if min_chars <= len(desc) <= max_chars and isinstance(kws_raw, list) and len(kws_raw) >= 25:
            clean_kws: List[str] = []
            seen: set[str] = set()
            for item in kws_raw:
                k = re.sub(r"[^a-z0-9\s-]", "", _clean_text(str(item)).lower()).strip()
                if k and len(k) >= 3 and k not in seen:
                    seen.add(k)
                    clean_kws.append(k)
            if len(clean_kws) >= 28:
                return {
                    "description_en": desc,
                    "keywords": clean_kws[:42],
                    "categories": [
                        str(parsed.get("suggested_category_1") or "Arts"),
                        str(parsed.get("suggested_category_2") or "Nature"),
                    ],
                }
    except Exception:
        return None
    finally:
        if llm is not None:
            del llm
    return None


def synthesize_shutterstock_metadata(
    asset_row: Dict[str, Any],
    policy: Optional[Dict[str, str]] = None,
    use_llm: bool = False,
) -> Dict[str, Any]:
    """Menghasilkan pakej metadata komersial lengkap untuk satu aset."""
    cfg = policy or {}
    min_chars = int(cfg.get("DESC_MIN_CHARS", "110"))
    max_chars = int(cfg.get("DESC_MAX_CHARS", "198"))
    min_kw = int(cfg.get("KEYWORDS_MIN", "30"))
    max_kw = int(cfg.get("KEYWORDS_MAX", "42"))

    llm_data = _try_local_llm_enrichment(asset_row, min_chars=min_chars, max_chars=max_chars) if use_llm else None
    if llm_data:
        desc_en = llm_data["description_en"]
        keywords = llm_data["keywords"]
        categories = llm_data["categories"]
    else:
        desc_en = _build_commercial_description(asset_row, min_chars=min_chars, max_chars=max_chars)
        keywords = _build_commercial_keywords(asset_row, min_kw=min_kw, max_kw=max_kw)
        medium_low = str(asset_row.get("art_medium_style") or "").lower()
        cat1 = "Illustrations/Clip-Art" if ("comic" in medium_low or "pixel" in medium_low) else "Arts"
        categories = [cat1, "Nature"]

    title_short = _clean_text(str(asset_row.get("title_en") or "Scenic Artwork"))[:70]
    return {
        "title_en": title_short,
        "description_en": desc_en,
        "keywords": keywords,
        "keywords_csv": ", ".join(keywords),
        "categories": categories,
        "categories_csv": ",".join(categories),
    }


def _inject_xmp_packet(jpeg_path: Path, meta: Dict[str, Any], credit_line: str) -> None:
    """Menyuntik segmen Adobe XMP APP1 ke dalam fail JPEG supaya tajuk, deskripsi & kata kunci terbaca."""
    title_xml = xml_escape(meta["title_en"])
    desc_xml = xml_escape(meta["description_en"])
    credit_xml = xml_escape(credit_line)
    bag_items = "".join(f"<rdf:li>{xml_escape(k)}</rdf:li>" for k in meta["keywords"])

    xmp_xml = (
        '<?xpacket begin="\ufeff" id="W5M0MpCehiHzreSzNTczkc9d"?>'
        '<x:xmpmeta xmlns:x="adobe:ns:meta/">'
        '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
        '<rdf:Description rdf:about="" '
        'xmlns:dc="http://purl.org/dc/elements/1.1/" '
        'xmlns:photoshop="http://ns.adobe.com/photoshop/1.0/" '
        'xmlns:xmpRights="http://ns.adobe.com/xap/1.0/rights/">'
        f"<photoshop:Headline>{title_xml}</photoshop:Headline>"
        '<dc:title><rdf:Alt><rdf:li xml:lang="x-default">'
        f"{title_xml}</rdf:li></rdf:Alt></dc:title>"
        '<dc:description><rdf:Alt><rdf:li xml:lang="x-default">'
        f"{desc_xml}</rdf:li></rdf:Alt></dc:description>"
        f"<dc:subject><rdf:Bag>{bag_items}</rdf:Bag></dc:subject>"
        f"<dc:creator><rdf:Seq><rdf:li>{credit_xml}</rdf:li></rdf:Seq></dc:creator>"
        '<dc:rights><rdf:Alt><rdf:li xml:lang="x-default">'
        f"{credit_xml}</rdf:li></rdf:Alt></dc:rights>"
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


def convert_png_to_shutterstock_jpeg(
    png_path: Path,
    out_jpeg_path: Path,
    meta: Dict[str, Any],
    policy: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Menukar PNG kepada JPEG RGB 300 DPI serta menyuntik EXIF + IPTC + XMP lengkap."""
    cfg = policy or {}
    quality = int(cfg.get("JPEG_QUALITY", "96"))
    target_dpi = int(cfg.get("TARGET_DPI", "300"))
    credit_line = cfg.get("CREDIT_LINE_EN", "Visual Archive by Braderdin Studio")

    out_jpeg_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(png_path) as im:
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            bg = Image.new("RGB", im.size, (255, 255, 255))
            rgba = im.convert("RGBA")
            bg.paste(rgba, mask=rgba.split()[3])
            rgb_im = bg
        else:
            rgb_im = im.convert("RGB")

        width, height = rgb_im.size
        megapixels = round((width * height) / 1_000_000, 2)
        rgb_im.save(
            out_jpeg_path,
            format="JPEG",
            quality=quality,
            subsampling=0,
            optimize=True,
            dpi=(target_dpi, target_dpi),
        )

    zeroth_ifd = {
        piexif.ImageIFD.ImageDescription: meta["description_en"].encode("utf-8"),
        piexif.ImageIFD.Artist: b"Braderdin Studio",
        piexif.ImageIFD.Copyright: credit_line.encode("utf-8"),
        piexif.ImageIFD.XResolution: (target_dpi, 1),
        piexif.ImageIFD.YResolution: (target_dpi, 1),
        piexif.ImageIFD.ResolutionUnit: 2,
        piexif.ImageIFD.XPTitle: meta["title_en"].encode("utf-16le"),
        piexif.ImageIFD.XPComment: meta["description_en"].encode("utf-16le"),
        piexif.ImageIFD.XPKeywords: ";".join(meta["keywords"]).encode("utf-16le"),
    }
    exif_bytes = piexif.dump({"0th": zeroth_ifd})
    piexif.insert(exif_bytes, str(out_jpeg_path))

    iptc = IPTCInfo(str(out_jpeg_path), force=True)
    iptc.inp_charset = "utf-8"
    iptc.out_charset = "utf-8"
    iptc["object name"] = meta["title_en"]
    iptc["caption/abstract"] = meta["description_en"]
    iptc["keywords"] = list(meta["keywords"])
    iptc["by-line"] = "Braderdin Studio"
    iptc["copyright notice"] = credit_line

    tmp_iptc = out_jpeg_path.with_name(out_jpeg_path.stem + "_iptc.jpg")
    iptc.save_as(str(tmp_iptc))
    tmp_iptc.replace(out_jpeg_path)
    backup_tilde = Path(str(tmp_iptc) + "~")
    if backup_tilde.exists():
        backup_tilde.unlink(missing_ok=True)

    _inject_xmp_packet(out_jpeg_path, meta=meta, credit_line=credit_line)

    size_mb = round(out_jpeg_path.stat().st_size / (1024 * 1024), 3)
    return {
        "jpeg_path": str(out_jpeg_path),
        "jpeg_filename": out_jpeg_path.name,
        "pixel_dimensions": f"{width}x{height}",
        "megapixels": megapixels,
        "jpeg_size_mb": size_mb,
        "dpi": target_dpi,
    }


if __name__ == "__main__":
    test_png = PROJECT_ROOT / "temp" / "_selftest_c02.png"
    test_jpg = PROJECT_ROOT / "temp" / "_selftest_c02.jpg"
    try:
        Image.new("RGB", (2000, 2000), (42, 88, 124)).save(test_png, format="PNG")
        sample_row = {
            "title_en": "Luminous Alpine Vista 1",
            "art_medium_style": "Impasto Oil Painting on Heavy Linen Canvas",
            "final_prompt_en": (
                "Impasto Oil Painting on Heavy Linen Canvas, depicting a serene alpine lake "
                "reflecting snow-capped granite peaks at golden hour with palette-knife texture."
            ),
            "hashtags_en": "#FineArt #LandscapePainting #OilPainting #AlpineLake #GoldenHour #Impasto",
        }
        meta = synthesize_shutterstock_metadata(sample_row, use_llm=False)
        res = convert_png_to_shutterstock_jpeg(test_png, test_jpg, meta)

        verify_iptc = IPTCInfo(str(test_jpg), force=True)
        with Image.open(test_jpg) as chk_im:
            xmp_data = chk_im.getxmp()
            dpi_read = chk_im.info.get("dpi")

        raw_cap = verify_iptc["caption/abstract"]
        cap_str = raw_cap.decode("utf-8", errors="ignore") if isinstance(raw_cap, bytes) else str(raw_cap)
        kw_list = verify_iptc["keywords"] or []

        lines = [
            f"[bold green]C02 SELF-TEST OK:[/bold green] {res['pixel_dimensions']} ({res['megapixels']} MP | {res['jpeg_size_mb']} MB | DPI={dpi_read})",
            f"- Deskripsi ({len(cap_str)} aksara): {cap_str}",
            f"- IPTC Keywords ({len(kw_list)} tag): {kw_list[:6]} ...",
            f"- XMP Terbaca: {bool(xmp_data)}",
        ]
        console.print(chr(10).join(lines))
    finally:
        test_png.unlink(missing_ok=True)
        test_jpg.unlink(missing_ok=True)
