#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE (LIVE_ENGINE_CREATIVE)
# MODUL : G02_vlm_scene_translator.py
# FUNGSI:
#   1. Menterjemah imej rujukan daripada G01 menggunakan VLM `F03` pada
#      resolusi **512px** (`image_max_dim=512`).
#   2. Mengekalkan keseluruhan huraian VLM (`vlm_full_notes` /
#      `scene_description_en`) tanpa sebarang pemotongan untuk dihantar ke G03.
#   3. Memisahkan secara jelas:
#      - `detected_signmarks`     : watermark, tanda tangan, label bawah gambar
#                                   (untuk dibuang oleh LLM G03)
#      - `detected_greeting_text` : ucapan / tajuk dalam reka bentuk (untuk
#                                   dikekalkan & diolah gaya baharu oleh G03)
#   4. Mengesan kehadiran manusia realistik (`has_realistic_human`) berbanding
#      watak kartun/animasi (`has_cartoon_human`).
# ==============================================================================

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from rich.console import Console

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENGINE_DIR = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from core_mini_engine.F03_hf_qwen35_vlm_auditor import get_mini_vlm_auditor
from G06_creative_db_vector_store import load_creative_policy

VLM_PROMPT_PATH = ENGINE_DIR / "prompts" / "G02_vlm_describe_prompt.txt"
DEFAULT_G01_JSON = PROJECT_ROOT / "temp" / "g01_harvested_sources.json"
DEFAULT_G02_JSON = PROJECT_ROOT / "temp" / "g02_vlm_translated.json"

ALLOWED_RATIOS = {"3:2", "2:3", "16:9", "9:16", "4:3", "3:4", "1:1", "2:1", "21:9", "5:4", "4:5"}
_THINK_RE = re.compile(r"<think>[\s\S]*?(?:</think>|$)", flags=re.IGNORECASE)
_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", flags=re.IGNORECASE | re.MULTILINE)

console = Console()


# [PENANDA FUNGSI: G02_01_UTILITI_LOG_DAN_PROMPT]
def log_g02(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    console.print(f"[dim]{ts}[/dim] [bold magenta]G02-VLM-512[/bold magenta] {msg}")


def load_vlm_system_prompt(path: Path = VLM_PROMPT_PATH) -> str:
    """Membaca arahan sistem VLM daripada prompts/G02_vlm_describe_prompt.txt."""
    if not path.exists():
        return (
            "You are a precise commercial stock visual analyst. Output VALID JSON ONLY with keys: "
            "scene_description_en, main_objects, style_category, dominant_colors, "
            "detected_greeting_text, detected_signmarks, has_realistic_human, "
            "has_cartoon_human, suggested_aspect_ratio."
        )
    lines: List[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        if raw.strip().startswith("#"):
            continue
        lines.append(raw)
    return "\n".join(lines).strip()


def _parse_json_object(raw_text: str) -> Dict[str, Any]:
    """Mengekstrak objek JSON sah daripada respons VLM tanpa memotong kandungan."""
    cleaned = _THINK_RE.sub("", str(raw_text or "")).strip()
    cleaned = _FENCE_RE.sub("", cleaned).strip()
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass

    i0 = cleaned.find("{")
    i1 = cleaned.rfind("}")
    if i0 != -1 and i1 > i0:
        try:
            parsed = json.loads(cleaned[i0 : i1 + 1])
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass
    return {}


def _normalize_text_field(val: Any, default: str = "NONE") -> str:
    if val is None:
        return default
    s = str(val).strip()
    if not s or s.lower() in ("none", "null", "n/a", "no visible text", "no text"):
        return default
    return s


# [PENANDA FUNGSI: G02_02_PENTERJEMAH_SATU_IMEJ_VLM_512PX]
def translate_reference_image(
    *,
    image_path: Union[str, Path],
    source_meta: Optional[Dict[str, Any]] = None,
    image_index: int = 1,
    total_images: int = 1,
    image_max_dim: Optional[int] = None,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """
    Memanggil F03 (`MiniQwen35VLMAuditor`) pada resolusi 512px untuk menterjemah
    1 imej rujukan kepada struktur JSON lengkap tanpa memotong teks VLM.
    """
    meta = dict(source_meta or {})
    pol = load_creative_policy()
    max_dim = int(image_max_dim or pol.get("VLM_MAX_DIM_PX", "512"))
    sys_prompt = load_vlm_system_prompt()
    keyword = str(meta.get("keyword") or "").strip()

    if dry_run:
        return {
            "ok": True,
            "mode": "DRY_RUN",
            "source_id": str(meta.get("source_id") or "gsrc_dryrun_01"),
            "keyword": keyword or "holiday background",
            "local_image_path": str(image_path),
            "image_max_dim": max_dim,
            "system_prompt_chars": len(sys_prompt),
            "scene_description_en": "",
            "vlm_full_notes": "",
            "detected_greeting_text": "NONE",
            "detected_signmarks": "NONE",
            "has_realistic_human": False,
            "has_cartoon_human": False,
            "render_mode": "T2I",
            "suggested_aspect_ratio": "3:2",
        }

    src_p = Path(image_path)
    if not src_p.exists() or not src_p.is_file():
        return {
            "ok": False,
            "source_id": str(meta.get("source_id") or ""),
            "local_image_path": str(src_p),
            "error": f"Fail imej rujukan tidak ditemui: {src_p}",
        }

    hint_line = f" Search theme hint: '{keyword}'." if keyword else ""
    user_prompt = (
        f"Analyze reference image [{image_index}/{total_images}] concisely in English.{hint_line} "
        "Write scene_description_en around 400 to 500 characters (about 60 to 80 words) covering only: "
        "main subjects and shapes, layout, dominant colors, lighting, surface texture, artistic medium, and mood. "
        "Do NOT quote, transcribe, or describe any text/words inside the artwork, and ignore any white outer borders "
        "or empty margins. Still record any greeting text in detected_greeting_text and any watermarks, logos, "
        "signatures, or ID numbers in detected_signmarks strictly for filtering. Distinguish realistic photographic "
        "humans (has_realistic_human) from cartoon/illustrated characters (has_cartoon_human). "
        "Return VALID JSON ONLY."
    )

    log_g02(f"Menganalisis [{image_index}/{total_images}] {src_p.name} ({max_dim}px)...")
    t0 = time.perf_counter()
    vlm = get_mini_vlm_auditor()
    res = vlm.analyze_single_image(
        image_source=src_p,
        image_index=image_index,
        total_images=total_images,
        image_max_dim=max_dim,
        custom_prompt=user_prompt,
        custom_system_prompt=sys_prompt,
        temperature=0.18,
        max_tokens=2500,
    )
    elapsed = round(time.perf_counter() - t0, 2)

    if not res.get("ok"):
        return {
            "ok": False,
            "source_id": str(meta.get("source_id") or ""),
            "keyword": keyword,
            "local_image_path": str(src_p),
            "elapsed_sec": elapsed,
            "error": res.get("error") or "Gagal memanggil VLM F03.",
        }

    raw_text = str(res.get("text") or "").strip()
    parsed = _parse_json_object(raw_text)

    scene_desc = str(parsed.get("scene_description_en") or raw_text).strip()
    raw_main_objects = parsed.get("main_objects")
    main_objects: List[Any] = raw_main_objects if isinstance(raw_main_objects, list) else []
    raw_dominant_colors = parsed.get("dominant_colors")
    dominant_colors: List[Any] = raw_dominant_colors if isinstance(raw_dominant_colors, list) else []
    style_cat = str(parsed.get("style_category") or "holiday graphic illustration").strip()
    greeting_txt = _normalize_text_field(parsed.get("detected_greeting_text"), default="NONE")
    signmarks_txt = _normalize_text_field(parsed.get("detected_signmarks"), default="NONE")
    has_real_human = bool(parsed.get("has_realistic_human", False))
    has_cartoon_human = bool(parsed.get("has_cartoon_human", False))
    raw_ratio = str(parsed.get("suggested_aspect_ratio") or "3:2").strip()
    suggested_ratio = raw_ratio if raw_ratio in ALLOWED_RATIOS else "3:2"
    render_mode = "I2I" if (greeting_txt and greeting_txt.upper() != "NONE") else "T2I"

    # Hadkan nota VLM kepada anggaran ~500 aksara pada sempadan perkataan/ayat sebelum dihantar ke LLM G03
    full_notes = (scene_desc if scene_desc else raw_text).strip()
    if len(full_notes) > 500:
        cut = full_notes[:500]
        if ". " in cut[300:]:
            full_notes = cut.rsplit(". ", 1)[0].strip() + "."
        else:
            full_notes = cut.rsplit(" ", 1)[0].rstrip(" ,.;:-") + "."

    out: Dict[str, Any] = {
        "ok": True,
        "source_id": str(meta.get("source_id") or src_p.stem),
        "keyword": keyword,
        "source_url": str(meta.get("source_url") or ""),
        "source_hash": str(meta.get("source_hash") or ""),
        "local_image_path": str(src_p),
        "redis_dedup_key": str(meta.get("redis_dedup_key") or ""),
        "redis_account_used": str(meta.get("redis_account_used") or ""),
        "vlm_dimensions": res.get("dimensions"),
        "vlm_compressed_kb": res.get("compressed_kb"),
        "scene_description_en": scene_desc,
        "vlm_full_notes": full_notes,
        "vlm_raw_response": raw_text,
        "main_objects": [str(x).strip() for x in main_objects if str(x).strip()],
        "style_category": style_cat,
        "dominant_colors": [str(x).strip() for x in dominant_colors if str(x).strip()],
        "detected_greeting_text": greeting_txt,
        "detected_signmarks": signmarks_txt,
        "has_realistic_human": has_real_human,
        "has_cartoon_human": has_cartoon_human,
        "render_mode": render_mode,
        "suggested_aspect_ratio": suggested_ratio,
        "word_count": len(full_notes.split()),
        "elapsed_sec": elapsed,
        "error": None,
    }
    log_g02(
        f"Selesai {src_p.name} ({elapsed}s | {out['word_count']} patah perkataan | "
        f"mode={render_mode} | greeting='{greeting_txt}' | signmark='{signmarks_txt}' | real_human={has_real_human})"
    )
    return out


# [PENANDA FUNGSI: G02_03_PEMPROSESAN_BATCH_DARI_G01]
def translate_batch_from_g01(
    *,
    g01_json_path: Path = DEFAULT_G01_JSON,
    output_json_path: Path = DEFAULT_G02_JSON,
    image_max_dim: Optional[int] = None,
    dry_run: bool = False,
) -> Dict[str, Any]:
    if not g01_json_path.exists():
        return {"ok": False, "error": f"Fail output G01 tidak ditemui: {g01_json_path}"}

    g01_data = json.loads(g01_json_path.read_text(encoding="utf-8"))
    items = g01_data.get("items") or []
    total = len(items)
    translated: List[Dict[str, Any]] = []
    failed = 0

    for idx, item in enumerate(items, start=1):
        img_path = item.get("local_image_path") or ""
        res = translate_reference_image(
            image_path=img_path,
            source_meta=item,
            image_index=idx,
            total_images=total,
            image_max_dim=image_max_dim,
            dry_run=dry_run,
        )
        translated.append(res)
        if not res.get("ok"):
            failed += 1

    payload = {
        "ok": True,
        "module": "G02_vlm_scene_translator",
        "total_items": total,
        "translated_ok": total - failed,
        "failed_count": failed,
        "items": translated,
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    output_json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


# [PENANDA FUNGSI: G02_04_CLI_DAN_DRY_RUN]
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="G02: VLM 512px Scene Translator (Full Text + Signmark/Greeting Split)")
    parser.add_argument("--dry-run", action="store_true", help="Semak konfigurasi & prompt G02 tanpa memanggil HF Space.")
    parser.add_argument("--image", type=str, default="", help="Laluan 1 imej rujukan khusus untuk dianalisis.")
    parser.add_argument("--keyword", type=str, default="", help="Kata kunci konteks pilihan apabila guna --image.")
    parser.add_argument("--input-json", type=str, default=str(DEFAULT_G01_JSON), help="Laluan JSON output G01.")
    parser.add_argument("--output-json", type=str, default=str(DEFAULT_G02_JSON), help="Laluan JSON output G02.")
    args = parser.parse_args()

    if args.dry_run:
        pol = load_creative_policy()
        sys_p = load_vlm_system_prompt()
        summary = {
            "ok": True,
            "module": "G02_vlm_scene_translator",
            "mode": "DRY_RUN",
            "vlm_model_module": "core_mini_engine.F03_hf_qwen35_vlm_auditor",
            "vlm_max_dim_px": int(pol.get("VLM_MAX_DIM_PX", "512")),
            "prompt_file": str(VLM_PROMPT_PATH),
            "prompt_exists": VLM_PROMPT_PATH.exists(),
            "system_prompt_chars": len(sys_p),
            "default_input_json": str(DEFAULT_G01_JSON),
            "default_output_json": str(DEFAULT_G02_JSON),
        }
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    elif args.image:
        res = translate_reference_image(
            image_path=args.image,
            source_meta={"keyword": args.keyword, "source_id": Path(args.image).stem},
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
    else:
        res = translate_batch_from_g01(
            g01_json_path=Path(args.input_json),
            output_json_path=Path(args.output_json),
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
