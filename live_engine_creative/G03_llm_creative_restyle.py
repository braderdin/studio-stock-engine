#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE (LIVE_ENGINE_CREATIVE)
# MODUL : G03_llm_creative_restyle.py
# FUNGSI:
#   1. Menerima teks VLM penuh (`vlm_full_notes`) daripada G02 tanpa dipotong.
#   2. Mengambil petunjuk inspirasi gaya/palet daripada Vector Dense
#      (`text-embedding-3-small`) melalui G06 untuk memperkaya variasi —
#      BUKAN untuk menyekat prom yang dijana oleh LLM.
#   3. Memanggil LLM `F02` (`generate_json_strict`) untuk mengolah semula gaya
#      dan komposisi menjadi prom Bahasa Inggeris yang berbeza daripada sumber:
#      - Menapis keluar semua `detected_signmarks` (watermark, logo, tanda tangan)
#      - Mengekalkan `detected_greeting_text` jika ada (atau bebas teks jika NONE)
#      - Melarang manusia realistik (kartun/anime/ilustrasi dibenarkan)
#      - Memilih 0–2 LoRA, upscaler (`photo`/`ultrasharp`/`anime`) & nisbah aspek
# ==============================================================================

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from rich.console import Console

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENGINE_DIR = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from core_mini_engine.F02_hf_qwen35_llm_engine import get_mini_llm_engine
from G06_creative_db_vector_store import get_creative_cloud_store, load_creative_policy

LLM_PROMPT_PATH = ENGINE_DIR / "prompts" / "G03_llm_restyle_system.txt"
LLM_I2I_PROMPT_PATH = ENGINE_DIR / "prompts" / "G03_llm_restyle_i2i_system.txt"
DEFAULT_I2I_STRENGTH = 0.68
DEFAULT_G02_JSON = PROJECT_ROOT / "temp" / "g02_vlm_translated.json"
DEFAULT_G03_JSON = PROJECT_ROOT / "temp" / "g03_restyled_prompts.json"

ALLOWED_UPSCALERS = {"ultrasharp", "anime"}

BANNED_PROMPT_TERMS_RE = re.compile(
    r"\b("
    r"shutterstock|getty\s?images?|istock|alamy|dreamstime|123rf|adobe\s?stock|"
    r"watermark(?:ed)?|stock\s?photo|copyright|trademark|"
    r"ai[-\s]?generated|midjourney|stable\s?diffusion|flux(?:\.2)?|dall[-\s]?e|"
    r"hyperrealistic|photorealistic|unreal\s?engine|octane\s?render|8k|4k|uhd"
    r")\b",
    flags=re.IGNORECASE,
)

console = Console()


# [PENANDA FUNGSI: G03_01_UTILITI_LOG_DAN_PEMBERSIH]
def log_g03(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    console.print(f"[dim]{ts}[/dim] [bold green]G03-LLM-RESTYLE[/bold green] {msg}")


def load_llm_system_prompt(path: Path = LLM_PROMPT_PATH) -> str:
    """Membaca arahan sistem LLM daripada prompts/G03_llm_restyle_system.txt."""
    if not path.exists():
        return (
            "You are a senior commercial stock art director creating original English image prompts. "
            "Remove all watermarks/signmarks, strictly NO text inside the image, full-bleed edge-to-edge composition, avoid realistic humans, "
            "avoid AI buzzwords, and return VALID JSON ONLY."
        )
    lines: List[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        if raw.strip().startswith("#"):
            continue
        lines.append(raw)
    return "\n".join(lines).strip()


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


def sanitize_prompt_and_text(text: str, signmark_raw: str = "") -> str:
    """Membuang sebarang istilah agensi stok, watermark, istilah AI & teks signmark."""
    cleaned = _to_clean_ascii(text)
    cleaned = BANNED_PROMPT_TERMS_RE.sub(" ", cleaned)

    sig = str(signmark_raw or "").strip()
    if sig and sig.upper() != "NONE":
        for part in re.split(r"[,;/\n]+", sig):
            token = _to_clean_ascii(part).strip()
            if len(token) >= 3:
                cleaned = re.sub(re.escape(token), " ", cleaned, flags=re.IGNORECASE)

    cleaned = re.sub(r"\s+([,.;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" ,.;:-")
    return cleaned


def _normalize_keywords(raw_kws: Any, fallback_theme: str = "") -> List[str]:
    seen: set[str] = set()
    out: List[str] = []
    items = raw_kws if isinstance(raw_kws, list) else re.split(r"[,;\n]+", str(raw_kws or ""))

    for item in items:
        k = sanitize_prompt_and_text(str(item)).lower()
        k = re.sub(r"[^a-z0-9\s-]", "", k).strip()
        k = re.sub(r"\s+", " ", k)
        if not k or len(k) < 3 or len(k) > 32:
            continue
        if k not in seen:
            seen.add(k)
            out.append(k)
        if len(out) >= 45:
            break

    # Tambah kata kunci tema sokongan jika kurang daripada 35
    extras = [
        fallback_theme.lower(),
        "holiday", "festive", "seasonal", "background", "celebration",
        "decoration", "winter", "design", "graphic", "illustration",
        "greeting", "card", "banner", "template", "copy space",
        "ornament", "sparkle", "glow", "elegant", "modern",
        "minimalist", "creative", "pattern", "texture", "colorful",
        "bright", "cheerful", "warm", "party", "event",
        "invitation", "backdrop", "artwork", "decorative", "joy",
    ]
    for ex in extras:
        if len(out) >= 40:
            break
        k = re.sub(r"[^a-z0-9\s-]", "", ex.strip().lower()).strip()
        if k and len(k) >= 3 and k not in seen:
            seen.add(k)
            out.append(k)
    return out[:45]


# [PENANDA FUNGSI: G03_02_OLAHAN_PROM_DARI_VLM_KE_LLM]
def restyle_from_vlm_item(
    vlm_item: Dict[str, Any],
    *,
    use_vector_enrich: bool = True,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """
    Mengolah 1 rekod VLM G02 kepada pakej prom kreatif baharu melalui LLM F02.
    Teks VLM dihantar penuh tanpa pemotongan.
    """
    pol = load_creative_policy()
    allowed_ratios = [x.strip() for x in pol.get("ALLOWED_ASPECT_RATIOS", "3:2,2:3,16:9,9:16,4:3,3:4,1:1,2:1,21:9,5:4,4:5").split(",") if x.strip()]
    allowed_loras = [x.strip() for x in pol.get("ALLOWED_LORAS", "comic,koni_animestyle,scribbly-doodle,pixelart").split(",") if x.strip()]
    max_loras = max(0, min(2, int(pol.get("MAX_LORAS_PER_IMAGE", "2"))))

    source_id = str(vlm_item.get("source_id") or "")
    keyword = str(vlm_item.get("keyword") or "holiday background").strip()
    vlm_full = str(vlm_item.get("vlm_full_notes") or vlm_item.get("scene_description_en") or "").strip()
    greeting_in = str(vlm_item.get("detected_greeting_text") or "NONE").strip()
    signmark_in = str(vlm_item.get("detected_signmarks") or "NONE").strip()
    has_real_human = bool(vlm_item.get("has_realistic_human", False))
    suggested_ratio = str(vlm_item.get("suggested_aspect_ratio") or "3:2").strip()
    if suggested_ratio not in allowed_ratios:
        suggested_ratio = "3:2"

    raw_mode = str(vlm_item.get("render_mode") or "T2I").strip().upper()
    is_i2i = (raw_mode == "I2I") and bool(greeting_in and greeting_in.upper() != "NONE")
    render_mode = "I2I" if is_i2i else "T2I"
    init_image_path = str(vlm_item.get("local_image_path") or "").strip() if is_i2i else ""

    sys_prompt = load_llm_system_prompt(LLM_I2I_PROMPT_PATH if is_i2i else LLM_PROMPT_PATH)

    if dry_run:
        return {
            "ok": True,
            "mode": "DRY_RUN",
            "source_id": source_id or "gsrc_dryrun_01",
            "keyword": keyword,
            "system_prompt_chars": len(sys_prompt),
            "allowed_ratios": allowed_ratios,
            "allowed_loras": allowed_loras,
            "max_loras_per_image": max_loras,
            "vector_enrich_enabled": use_vector_enrich,
        }

    if not vlm_full:
        return {
            "ok": False,
            "source_id": source_id,
            "keyword": keyword,
            "error": "Teks VLM kosong; tidak boleh diolah oleh G03.",
        }

    # Pengayaan konteks Vector Dense (TIDAK menyekat prom baharu)
    vector_hints: List[Dict[str, Any]] = []
    if use_vector_enrich:
        cloud = get_creative_cloud_store()
        q_text = f"{keyword} {vlm_item.get('style_category', '')} {vlm_full[:400]}"
        vector_hints = cloud.enrich_style_context_from_vector(query_text=q_text)

    hint_summary = "NONE"
    if vector_hints:
        snippets: List[str] = []
        for h in vector_hints:
            md = h.get("metadata") or {}
            title_h = str(md.get("title_en") or md.get("theme") or "").strip()
            style_h = str(md.get("style_family") or md.get("lora_used") or "").strip()
            if title_h or style_h:
                snippets.append(f"{title_h} ({style_h})".strip())
        if snippets:
            hint_summary = "; ".join(snippets)

    human_note = (
        "CRITICAL: Reference contains realistic human(s). Replace with pure objects, scenery, "
        "decorations, or stylized cartoon/chibi characters ONLY."
        if has_real_human
        else "Keep zero realistic photographic humans. Cartoon/illustrated characters are optional if fitting."
    )

    user_payload = {
        "search_theme": keyword,
        "vlm_full_description_untruncated": vlm_full,
        "main_objects": vlm_item.get("main_objects") or [],
        "source_style_category": vlm_item.get("style_category") or "",
        "dominant_colors": vlm_item.get("dominant_colors") or [],
        "render_mode": render_mode,
        "text_in_image_policy": ("KEEP_ONE_SHORT_GREETING_I2I_RESTYLE" if is_i2i else "STRICT_NO_TEXT_FULL_BLEED_EDGE_TO_EDGE_ONLY"),
        "detected_greeting_text_TO_KEEP": (greeting_in if is_i2i else "NONE"),
        "detected_signmarks_TO_STRIP": signmark_in,
        "suggested_aspect_ratio": suggested_ratio,
        "human_policy_note": human_note,
        "vector_inspiration_hints_non_blocking": hint_summary,
        "allowed_loras": allowed_loras,
        "max_loras": max_loras,
        "allowed_aspect_ratios": allowed_ratios,
    }

    if is_i2i:
        user_prompt = (
            "This is an I2I RESTYLE task. Use the reference composition only for short greeting placement, "
            "but DRASTICALLY transform the artistic medium, color palette, lighting, background textures, "
            "and decorative elements so the final artwork looks unmistakably fresh and different. "
            "Keep ONLY ONE short greeting phrase (2 to 4 words) from detected_greeting_text_TO_KEEP in crisp, "
            "clean lettering. Strip every signmark/watermark listed in detected_signmarks_TO_STRIP. "
            "MANDATORY: Full-bleed edge-to-edge composition with NO white borders, NO letterboxing, "
            "NO pillarboxing, and NO blank half-canvas. Recommend i2i_strength between 0.62 and 0.75. "
            "Return VALID JSON ONLY matching the required schema.\n\n"
            f"{json.dumps(user_payload, ensure_ascii=False, indent=2)}"
        )
    else:
        user_prompt = (
            "Use vlm_full_description_untruncated freely as creative inspiration to craft a FRESH, "
            "original English commercial stock artwork prompt. "
            "MANDATORY: Choose a clearly DIFFERENT artistic style and medium from source_style_category "
            "(e.g. watercolor, gouache, papercut, risograph, pastel chalk, ink illustration, or 3D clay). "
            "Do NOT embed ANY text, letters, words, numbers, greetings, or typography inside the image. "
            "MANDATORY: Full-bleed edge-to-edge composition filling the entire canvas with NO white borders, "
            "NO outer margins, NO letterboxing, NO pillarboxing, and NO blank/empty white half-canvas. "
            "Strip every signmark/watermark listed in detected_signmarks_TO_STRIP. "
            "Add rich, related commercial stock keywords matching the theme and visual style. "
            "Return VALID JSON ONLY matching the required schema.\n\n"
            f"{json.dumps(user_payload, ensure_ascii=False, indent=2)}"
        )

    log_g03(f"Mengolah prom untuk [{source_id}] tema='{keyword}' (greeting='{greeting_in}' | vector_hints={len(vector_hints)})...")
    t0 = time.perf_counter()
    llm = get_mini_llm_engine()
    res = llm.generate_json_strict(
        user_prompt=user_prompt,
        system_prompt=sys_prompt,
        mood_code="M6_KREATIF_INSPIRASI",
        n_ctx=8192,
        max_tokens=5000,
        enable_thinking=True,
        max_json_retries=2,
        task_tag=f"G03_RESTYLE_{source_id}",
    )
    elapsed = round(time.perf_counter() - t0, 2)

    if not res.get("ok") or not isinstance(res.get("data"), dict):
        return {
            "ok": False,
            "source_id": source_id,
            "keyword": keyword,
            "elapsed_sec": elapsed,
            "error": res.get("error") or "Gagal menjana JSON sah daripada F02.",
        }

    data = res["data"]
    raw_loras = data.get("recommended_loras") or []
    clean_loras: List[str] = []
    if isinstance(raw_loras, list):
        for lr in raw_loras:
            name = str(lr).strip()
            if name in allowed_loras and name not in clean_loras:
                clean_loras.append(name)
            if len(clean_loras) >= max_loras:
                break

    # Sekat pixelart LoRA untuk latar grid/abstrak/korporat/minimalis tanpa konteks kartun/pixel
    if "pixelart" in clean_loras:
        _ctx_chk = f"{keyword} {data.get('title_en', '')} {data.get('final_prompt_en', '')}".lower()
        _is_clean_bg = bool(re.search(
            r"\b(grid|minimalist|corporate|presentation|dashboard|chart|geometric|abstract|gradient|backdrop|background|marble|linen|parchment|terrazzo)\b",
            _ctx_chk,
        ))
        _wants_pixel_or_char = bool(re.search(
            r"\b(pixel|8-?bit|arcade|sprite|kawaii|cute|chibi|cartoon|anime|comic|mascot|character)\b",
            _ctx_chk,
        ))
        if _is_clean_bg and not _wants_pixel_or_char:
            clean_loras = [lr for lr in clean_loras if lr != "pixelart"]

    raw_upscaler = str(data.get("recommended_upscaler") or "").strip().lower()
    if raw_upscaler not in ALLOWED_UPSCALERS:
        raw_upscaler = "anime"

    raw_ratio = str(data.get("aspect_ratio") or suggested_ratio).strip()
    ratio = raw_ratio if raw_ratio in allowed_ratios else suggested_ratio

    if is_i2i:
        raw_kept = sanitize_prompt_and_text(str(data.get("kept_greeting_text") or greeting_in), signmark_in)
        kept_words = raw_kept.split()
        kept_greeting = " ".join(kept_words[:4]) if kept_words else "NONE"
        try:
            i2i_strength = max(0.62, min(0.75, float(data.get("i2i_strength") or DEFAULT_I2I_STRENGTH)))
        except Exception:
            i2i_strength = DEFAULT_I2I_STRENGTH
    else:
        kept_greeting = "NONE"  # Imej bebas teks terbenam (utamakan copy space bersih)
        i2i_strength = 0.0
    title_clean = sanitize_prompt_and_text(str(data.get("title_en") or f"Festive {keyword.title()} Design"), signmark_in)[:75]
    desc_clean = sanitize_prompt_and_text(str(data.get("description_en") or f"Original festive {keyword} illustration with clean layout and rich colors."), signmark_in)
    if len(desc_clean) > 198:
        desc_clean = desc_clean[:197].rsplit(" ", 1)[0].rstrip(" ,.;:-") + "."
    elif not desc_clean.endswith("."):
        desc_clean += "."

    _strip_extra = signmark_in if (is_i2i or not greeting_in or greeting_in.upper() == "NONE") else f"{signmark_in}, {greeting_in}"
    final_prompt = sanitize_prompt_and_text(str(data.get("final_prompt_en") or ""), _strip_extra)
    if kept_greeting != "NONE" and kept_greeting.lower() not in final_prompt.lower():
        final_prompt = f"{final_prompt.rstrip('.')}. Features clean readable typography reading '{kept_greeting}'."

    neg_prompt = str(data.get("negative_prompt_en") or "").strip()
    if is_i2i:
        base_neg = (
            "misspelled text, garbled letters, duplicate text, tiny text, watermark, diagonal watermark, "
            "signature, logo, stock stamp, white borders, letterboxing, pillarboxing, blank half canvas, "
            "empty white side, split canvas, framed print, realistic human face, blurry, low quality"
        )
    else:
        base_neg = (
            "text, words, letters, typography, numbers, greeting text, watermark, signature, logo, "
            "stock stamp, white borders, letterboxing, pillarboxing, blank half canvas, empty white side, "
            "split canvas, framed print, realistic human face, blurry, distorted text, low quality"
        )
    if not neg_prompt:
        neg_prompt = base_neg
    elif "watermark" not in neg_prompt.lower():
        neg_prompt = f"{neg_prompt}, {base_neg}"

    keywords = _normalize_keywords(data.get("keywords"), fallback_theme=keyword)
    style_family = str(data.get("style_family") or ("LORA_STYLIZED" if clean_loras else "CLEAN_COMMERCIAL")).strip().upper()

    out: Dict[str, Any] = {
        "ok": True,
        "source_id": source_id,
        "keyword": keyword,
        "source_url": str(vlm_item.get("source_url") or ""),
        "source_hash": str(vlm_item.get("source_hash") or ""),
        "vlm_full_notes": vlm_full,
        "stripped_signmark": signmark_in,
        "render_mode": render_mode,
        "init_image_path": init_image_path,
        "i2i_strength": round(i2i_strength, 2),
        "kept_greeting_text": kept_greeting,
        "has_realistic_human_source": has_real_human,
        "title_en": title_clean,
        "description_en": desc_clean,
        "final_prompt_en": final_prompt,
        "negative_prompt_en": neg_prompt,
        "style_family": style_family,
        "recommended_loras": clean_loras,
        "recommended_upscaler": raw_upscaler,
        "aspect_ratio": ratio,
        "keywords": keywords,
        "keywords_csv": ", ".join(keywords),
        "vector_hints_count": len(vector_hints),
        "json_attempts": res.get("json_attempts", 1),
        "elapsed_sec": elapsed,
        "error": None,
    }
    log_g03(
        f"Selesai [{source_id}] ({elapsed}s | mode={render_mode} | ratio={ratio} | loras={clean_loras} | "
        f"upscaler={raw_upscaler} | kw={len(keywords)})"
    )
    return out


# [PENANDA FUNGSI: G03_03_PEMPROSESAN_BATCH_DARI_G02]
def restyle_batch_from_g02(
    *,
    g02_json_path: Path = DEFAULT_G02_JSON,
    output_json_path: Path = DEFAULT_G03_JSON,
    use_vector_enrich: bool = True,
) -> Dict[str, Any]:
    if not g02_json_path.exists():
        return {"ok": False, "error": f"Fail output G02 tidak ditemui: {g02_json_path}"}

    g02_data = json.loads(g02_json_path.read_text(encoding="utf-8"))
    items = g02_data.get("items") or []
    results: List[Dict[str, Any]] = []
    failed = 0

    for item in items:
        if not item.get("ok"):
            continue
        r = restyle_from_vlm_item(item, use_vector_enrich=use_vector_enrich)
        results.append(r)
        if not r.get("ok"):
            failed += 1

    payload = {
        "ok": True,
        "module": "G03_llm_creative_restyle",
        "total_processed": len(results),
        "restyled_ok": len(results) - failed,
        "failed_count": failed,
        "items": results,
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    output_json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


# [PENANDA FUNGSI: G03_04_CLI_DAN_DRY_RUN]
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="G03: LLM Creative Restyle & Prompt Sanitizer (F02 + Vector Enrich)")
    parser.add_argument("--dry-run", action="store_true", help="Semak konfigurasi & prompt G03 tanpa memanggil HF Space/Vector.")
    parser.add_argument("--no-vector", action="store_true", help="Nyahaktifkan pengayaan konteks Vector buat sementara.")
    parser.add_argument("--input-json", type=str, default=str(DEFAULT_G02_JSON), help="Laluan JSON output G02.")
    parser.add_argument("--output-json", type=str, default=str(DEFAULT_G03_JSON), help="Laluan JSON output G03.")
    args = parser.parse_args()

    if args.dry_run:
        pol = load_creative_policy()
        sys_p = load_llm_system_prompt()
        summary = {
            "ok": True,
            "module": "G03_llm_creative_restyle",
            "mode": "DRY_RUN",
            "llm_module": "core_mini_engine.F02_hf_qwen35_llm_engine",
            "prompt_file": str(LLM_PROMPT_PATH),
            "prompt_exists": LLM_PROMPT_PATH.exists(),
            "system_prompt_chars": len(sys_p),
            "allowed_loras": [x.strip() for x in pol.get("ALLOWED_LORAS", "").split(",") if x.strip()],
            "max_loras_per_image": int(pol.get("MAX_LORAS_PER_IMAGE", "2")),
            "allowed_aspect_ratios": [x.strip() for x in pol.get("ALLOWED_ASPECT_RATIOS", "").split(",") if x.strip()],
            "vector_namespace": pol.get("VECTOR_NAMESPACE", "g_creative_styles"),
            "vector_mode": "NON_BLOCKING_ENRICHMENT",
            "default_input_json": str(DEFAULT_G02_JSON),
            "default_output_json": str(DEFAULT_G03_JSON),
        }
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    else:
        res = restyle_batch_from_g02(
            g02_json_path=Path(args.input_json),
            output_json_path=Path(args.output_json),
            use_vector_enrich=not args.no_vector,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
