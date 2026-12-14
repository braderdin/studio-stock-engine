#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE (LIVE-ENGINE-REDDIT)
# MODUL : B02_english_prompt_synthesizer.py (Stateless — Tiada Tulis .db)
# FUNGSI:
#   1. Memacu LLM Qwen3.5-4B (`core.A04`) dalam 100% Bahasa Inggeris dengan
#      ruang berfikir 5,000 - 6,500 token (`max_tokens=6000`) untuk menghasilkan
#      calon prompt komersial berkualiti tinggi tanpa pemotongan teks.
#   2. Menggunakan Upstash Vector (`core.A02`) secara bergulir (had 5 hari &
#      auto-reset) untuk pengayaan kontras kreatif—BUKAN untuk menyekat atau
#      menapis idea LLM/VLM.
#   3. Menguatkuasakan kawalan anti-manusia realistik, keutamaan lukisan cat
#      minyak/pemandangan alam, dan pengagihan 7 nisbah aspek kelas 5.7-8.3 MP.
# ==============================================================================

from __future__ import annotations

import argparse
import hashlib
import importlib
import inspect
import json
import random
import re
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DIRECTOR_PROMPT_PATH = PROJECT_ROOT / "live-engine-reddit" / "prompts" / "B02_llm_creative_director.txt"
TEMP_DIR = PROJECT_ROOT / "temp"
DEFAULT_B01_JSON = TEMP_DIR / "b01_harvested_sources.json"
DEFAULT_B02_JSON = TEMP_DIR / "b02_prompt_candidates.json"

VECTOR_NAMESPACE = "b05_creative_pulse"
VECTOR_RETENTION_DAYS = 5  # Had 5 hari (dalam julat 3-10 hari) sebelum reset automatik

# 7 Nisbah Aspek Komersial (Dimensi asas gandaan 16 -> Upscale 4x kelas ~5.7 MP - 8.3 MP)
ASPECT_RATIO_PROFILES: Dict[str, Dict[str, Any]] = {
    "16:9": {
        "flux_width": 640,
        "flux_height": 368,
        "target_width": 3200,
        "target_height": 1800,
        "target_mp": 5.76,
        "commercial_use": "Widescreen Desktop & Banner",
    },
    "9:16": {
        "flux_width": 368,
        "flux_height": 640,
        "target_width": 1800,
        "target_height": 3200,
        "target_mp": 5.76,
        "commercial_use": "Vertical Mobile & Tall Poster",
    },
    "3:2": {
        "flux_width": 624,
        "flux_height": 416,
        "target_width": 3000,
        "target_height": 2000,
        "target_mp": 6.00,
        "commercial_use": "Classic DSLR Stock Landscape",
    },
    "2:3": {
        "flux_width": 416,
        "flux_height": 624,
        "target_width": 2000,
        "target_height": 3000,
        "target_mp": 6.00,
        "commercial_use": "Fine Art Vertical Print & Cover",
    },
    "4:3": {
        "flux_width": 576,
        "flux_height": 432,
        "target_width": 2880,
        "target_height": 2160,
        "target_mp": 6.22,
        "commercial_use": "Traditional Gallery Canvas",
    },
    "3:4": {
        "flux_width": 432,
        "flux_height": 576,
        "target_width": 2160,
        "target_height": 2880,
        "target_mp": 6.22,
        "commercial_use": "Editorial Portrait Canvas",
    },
    "1:1": {
        "flux_width": 512,
        "flux_height": 512,
        "target_width": 2560,
        "target_height": 2560,
        "target_mp": 6.55,
        "commercial_use": "Square Gallery Tile & Album Art",
    },
}

CREATIVE_MEDIUM_SEEDS: List[Tuple[str, str]] = [
    ("Impasto Oil Painting on Heavy Linen Canvas", "NONE"),
    ("Palette Knife Oil Painting with Expressive Brushstrokes", "NONE"),
    ("Classical Luminist Oil Landscape Painting", "NONE"),
    ("Atmospheric Watercolor and Gouache Scenic Painting", "NONE"),
    ("Post-Impressionist Thick Oil Colorist Landscape", "NONE"),
    ("Scenic Comic Book Illustration with Crisp Ink Linework", "COMIC"),
]

LIGHTING_WEATHER_SEEDS: List[str] = [
    "golden hour mist drifting through emerald valley",
    "dramatic silver-lined storm clouds breaking over sunlit peaks",
    "tranquil sapphire twilight with warm horizon afterglow",
    "crisp autumn morning sunlight illuminating amber foliage",
    "soft post-rain atmospheric haze with mirror lake reflections",
    "luminous alpenglow on snow-dusted mountain ridges",
]

SCENIC_SUBJECT_SEEDS: List[str] = [
    "multi-tiered cascading waterfall plunging into a crystal turquoise pool",
    "serene alpine lake reflecting towering granite mountains and pine forests",
    "ancient moss-covered stone arch bridge spanning a rushing mountain stream",
    "winding river carving through dramatic terraced canyon cliffs",
    "secluded coastal sea stacks battered by foaming turquoise waves at dawn",
    "mist-shrouded bamboo and cedar highland valley with distant waterfall",
]

FORBIDDEN_HUMAN_TERMS: Tuple[str, ...] = (
    "man",
    "men",
    "woman",
    "women",
    "person",
    "people",
    "human",
    "humans",
    "girl",
    "boy",
    "child",
    "children",
    "portrait",
    "face",
    "crowd",
    "pedestrian",
    "hiker",
    "traveler",
    "villager",
    "monk",
    "samurai",
    "warrior",
    "lady",
    "gentleman",
    "figure of a",
)

console = Console()


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def log_b02(msg: str, elapsed: Optional[float] = None) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    dur = f" [bold yellow]({elapsed:.2f}s)[/bold yellow]" if elapsed is not None else ""
    console.print(f"[dim][{ts}][/dim] [bold magenta][B02-DIRECTOR][/bold magenta] {msg}{dur}", highlight=False)


class VectorCreativePulseBridge:
    """Pengayaan kreativiti bergulir 5 hari via Upstash Vector (`core.A02`) — BUKAN penapis."""

    def __init__(self) -> None:
        a02_mod: Any = importlib.import_module("core.A02_vector_shard_manager")
        self.mgr: Any = self._resolve_manager(a02_mod)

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

    def fetch_recent_pulse_and_prune(self) -> Dict[str, Any]:
        """Mengambil tema 5 hari terkini sebagai panduan kontras & membersihkan rekod > 5 hari."""
        now_dt = now_utc()
        recent_summaries: List[str] = []
        expired_ids: List[str] = []

        probe_queries = [
            "impasto oil painting mountain waterfall lake twilight golden hour",
            "atmospheric landscape painting forest river sky reflection",
        ]
        for q_text in probe_queries:
            q_sg = getattr(self.mgr, "query_scatter_gather", None)
            if callable(q_sg):
                try:
                    sg_res = q_sg(data_text=q_text, top_k=6, include_metadata=True, namespace=VECTOR_NAMESPACE)
                    hits = sg_res.get("matches") or [] if isinstance(sg_res, dict) else []
                    for h in hits:
                        if not isinstance(h, dict):
                            continue
                        meta = h.get("metadata") or h
                        doc_id = str(h.get("id") or meta.get("id") or "")
                        exp_str = str(meta.get("expires_at_utc") or "")
                        if exp_str:
                            try:
                                exp_dt = datetime.fromisoformat(exp_str.replace("Z", "+00:00"))
                                if exp_dt < now_dt and doc_id:
                                    expired_ids.append(doc_id)
                                    continue
                            except Exception:
                                pass
                        theme_note = str(meta.get("theme_summary") or meta.get("title_en") or "").strip()
                        if theme_note and theme_note not in recent_summaries:
                            recent_summaries.append(theme_note)
                    continue
                except Exception:
                    pass
            for fn_name in ("query_text", "search", "query", "similarity_search"):
                fn = getattr(self.mgr, fn_name, None)
                if not callable(fn):
                    continue
                try:
                    try:
                        hits = fn(q_text, top_k=6, namespace=VECTOR_NAMESPACE)
                    except TypeError:
                        hits = fn(q_text, top_k=6)
                    if isinstance(hits, dict):
                        hits = hits.get("matches") or hits.get("results") or []
                    if isinstance(hits, list):
                        for h in hits:
                            if not isinstance(h, dict):
                                continue
                            meta = h.get("metadata") or h
                            doc_id = str(h.get("id") or meta.get("id") or "")
                            exp_str = str(meta.get("expires_at_utc") or "")
                            if exp_str:
                                try:
                                    exp_dt = datetime.fromisoformat(exp_str.replace("Z", "+00:00"))
                                    if exp_dt < now_dt and doc_id:
                                        expired_ids.append(doc_id)
                                        continue
                                except Exception:
                                    pass
                            theme_note = str(meta.get("theme_summary") or meta.get("title_en") or "").strip()
                            if theme_note and theme_note not in recent_summaries:
                                recent_summaries.append(theme_note)
                    break
                except Exception:
                    continue

        if expired_ids:
            del_rec_fn = getattr(self.mgr, "delete_record", None)
            if callable(del_rec_fn):
                for exp_id in set(expired_ids):
                    try:
                        del_rec_fn(record_id=exp_id, namespace=VECTOR_NAMESPACE)
                    except Exception:
                        pass
            for del_fn_name in ("delete", "delete_ids", "remove"):
                del_fn = getattr(self.mgr, del_fn_name, None)
                if callable(del_fn):
                    try:
                        try:
                            del_fn(list(set(expired_ids)), namespace=VECTOR_NAMESPACE)
                        except TypeError:
                            del_fn(list(set(expired_ids)))
                    except Exception:
                        pass
                    break

        return {
            "namespace": VECTOR_NAMESPACE,
            "retention_days": VECTOR_RETENTION_DAYS,
            "recent_themes": recent_summaries[:6],
            "pruned_expired_count": len(set(expired_ids)),
        }

    def record_creative_pulse(self, doc_id: str, theme_summary: str, metadata: Dict[str, Any]) -> Tuple[bool, str]:
        expires_at = (now_utc() + timedelta(days=VECTOR_RETENTION_DAYS)).isoformat()
        full_meta = {
            **metadata,
            "theme_summary": theme_summary,
            "namespace": VECTOR_NAMESPACE,
            "expires_at_utc": expires_at,
        }
        upsert_rec_fn = getattr(self.mgr, "upsert_record", None)
        if callable(upsert_rec_fn):
            try:
                res = upsert_rec_fn(
                    record_id=doc_id,
                    data_text=theme_summary,
                    metadata=full_meta,
                    namespace=VECTOR_NAMESPACE,
                )
                if isinstance(res, dict) and res.get("ok"):
                    return True, expires_at
            except Exception:
                pass
        candidate_names = ["upsert_text", "upsert", "add_text", "index_document", "upsert_vector", "store_text"]
        for attr in dir(self.mgr):
            if not attr.startswith("_") and any(k in attr.lower() for k in ("upsert", "add", "insert", "index", "store")):
                if attr not in candidate_names:
                    candidate_names.append(attr)

        kw_pool = {
            "doc_id": doc_id,
            "id": doc_id,
            "vector_id": doc_id,
            "text": theme_summary,
            "data": theme_summary,
            "content": theme_summary,
            "metadata": full_meta,
            "meta": full_meta,
            "namespace": VECTOR_NAMESPACE,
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
                    res = fn(**filtered) if filtered else fn(doc_id, theme_summary, full_meta)
                if res is not False:
                    return True, expires_at
            except Exception:
                try:
                    res = fn(doc_id, theme_summary, full_meta)
                    if res is not False:
                        return True, expires_at
                except Exception:
                    continue
        return False, expires_at


def _strip_thinking_blocks(raw_text: str) -> str:
    """Membuang tag `<think>...</think>` supaya hanya jawapan akhir JSON diproses."""
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL | re.IGNORECASE).strip()
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>", 1)[-1].strip()
    return cleaned


def _sanitize_no_realistic_humans(prompt_en: str, lora_key: str) -> str:
    """Memastikan tiada istilah manusia realistik terselit dalam prompt akhir."""
    text = re.sub(r"\s+", " ", prompt_en).strip()
    if lora_key == "NONE":
        for term in FORBIDDEN_HUMAN_TERMS:
            pattern = re.compile(rf"\b{re.escape(term)}\b", flags=re.IGNORECASE)
            text = pattern.sub("natural scenery", text)
    text = re.sub(r"\s{2,}", " ", text).strip(" ,.")
    return text


def _parse_llm_json_items(raw_output: str) -> List[Dict[str, Any]]:
    cleaned = _strip_thinking_blocks(raw_output)
    fenced = re.search(r"```(?:json)?\s*(\[.*?\])\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    candidate_str = fenced.group(1) if fenced else cleaned

    start_idx = candidate_str.find("[")
    end_idx = candidate_str.rfind("]")
    if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
        candidate_str = candidate_str[start_idx : end_idx + 1]

    try:
        parsed = json.loads(candidate_str)
        if isinstance(parsed, list):
            return [x for x in parsed if isinstance(x, dict)]
    except Exception:
        pass

    # Fallback: ekstrak objek JSON individu `{...}` jika tatasusunan luar terganggu
    objs: List[Dict[str, Any]] = []
    for match in re.finditer(r"\{[^{}]+\}", cleaned, flags=re.DOTALL):
        try:
            obj = json.loads(match.group(0))
            if isinstance(obj, dict) and obj.get("final_prompt_en"):
                objs.append(obj)
        except Exception:
            continue
    return objs


def _build_fallback_prompt_item(
    idx: int,
    source_item: Dict[str, Any],
    aspect_ratio: str,
) -> Dict[str, Any]:
    medium, lora_key = CREATIVE_MEDIUM_SEEDS[idx % len(CREATIVE_MEDIUM_SEEDS)]
    light_mood = LIGHTING_WEATHER_SEEDS[(idx + random.randint(0, 4)) % len(LIGHTING_WEATHER_SEEDS)]
    scenic_subj = SCENIC_SUBJECT_SEEDS[(idx + random.randint(0, 4)) % len(SCENIC_SUBJECT_SEEDS)]
    raw_clean = re.sub(r"(Art Institute Curated Work:|Medium:.*|Origin:.*|Curatorial Description:)", "", source_item.get("raw_excerpt_1400", ""))
    src_hint = re.sub(r"[^A-Za-z0-9\s,.-]", "", raw_clean[:120]).strip()

    prompt_en = (
        f"{medium}, depicting a {scenic_subj} under {light_mood}. "
        f"Inspired by {src_hint or 'untamed highland wilderness'}, rendered with rich layered "
        f"pigments, expressive palette-knife texture, luminous atmospheric depth, and natural reflections across "
        f"still water and mossy rock formations, completely devoid of human figures."
    )
    return {
        "concept_title_en": f"Luminous {scenic_subj.split()[1].title()} Vista {idx + 1}",
        "art_medium_style": medium,
        "style_lora_key": lora_key,
        "aspect_ratio": aspect_ratio,
        "final_prompt_en": _sanitize_no_realistic_humans(prompt_en, lora_key),
        "negative_prompt_en": "people, human, person, portrait, face, crowd, blurry, watermark, signature, text, low quality",
    }


def synthesize_english_prompts(
    batch_count: int = 10,
    b01_bundle: Optional[Dict[str, Any]] = None,
    b01_json_path: Path = DEFAULT_B01_JSON,
    output_json_path: Optional[Path] = DEFAULT_B02_JSON,
    thinking_max_tokens: int = 6000,
) -> Dict[str, Any]:
    """Menjana `batch_count` prompt T2I Bahasa Inggeris dengan ruang thinking 5,000-6,500 token."""
    t0 = time.perf_counter()
    thinking_max_tokens = max(5000, min(6500, int(thinking_max_tokens)))

    if b01_bundle is None:
        if not b01_json_path.exists():
            raise FileNotFoundError(f"Fail sumber B01 tidak ditemui: {b01_json_path}")
        bundle_data: Dict[str, Any] = json.loads(b01_json_path.read_text(encoding="utf-8"))
    else:
        bundle_data = b01_bundle

    sources: List[Dict[str, Any]] = bundle_data.get("sources", [])
    if not sources:
        raise ValueError("Senarai sumber daripada B01 kosong; tiada bahan rujukan untuk B02.")

    system_prompt_en = (
        DIRECTOR_PROMPT_PATH.read_text(encoding="utf-8").strip()
        if DIRECTOR_PROMPT_PATH.exists()
        else "You are an English visual art director. Output JSON array of scenic oil painting prompts without humans."
    )

    vec_bridge = VectorCreativePulseBridge()
    pulse_info = vec_bridge.fetch_recent_pulse_and_prune()
    recent_themes_str = (
        "; ".join(pulse_info["recent_themes"])
        if pulse_info["recent_themes"]
        else "None yet — explore bold impasto oil landscapes, waterfalls, and mountain lakes."
    )

    log_b02(
        f"Memacu LLM English Director (sasaran={batch_count} prompt | thinking_tokens={thinking_max_tokens} | "
        f"Vector 5h tema={len(pulse_info['recent_themes'])}, dipadam={pulse_info['pruned_expired_count']})..."
    )

    ratio_keys = list(ASPECT_RATIO_PROFILES.keys())
    random.shuffle(ratio_keys)

    a04_mod = importlib.import_module("core.A04_llm_stateless_engine")
    llm = a04_mod.get_llm_engine()

    synthesized_items: List[Dict[str, Any]] = []
    sub_batch_size = 5  # 5 prompt per panggilan untuk mengurangkan kitaran thinking LLM

    try:
        num_chunks = (batch_count + sub_batch_size - 1) // sub_batch_size
        for chunk_idx in range(num_chunks):
            needed = min(sub_batch_size, batch_count - len(synthesized_items))
            if needed <= 0:
                break

            assigned_ratios = [
                ratio_keys[(len(synthesized_items) + j) % len(ratio_keys)] for j in range(needed)
            ]
            assigned_media = [
                CREATIVE_MEDIUM_SEEDS[(len(synthesized_items) + j + chunk_idx) % len(CREATIVE_MEDIUM_SEEDS)]
                for j in range(needed)
            ]
            sampled_sources = [
                sources[(len(synthesized_items) + j) % len(sources)] for j in range(needed)
            ]

            source_dossier_lines: List[str] = []
            for j, src in enumerate(sampled_sources):
                ocr_part = (
                    f"\n   Full Visual/OCR Reference Notes (Unabridged): {src['vlm_full_ocr_notes']}"
                    if src.get("vlm_full_ocr_notes")
                    else ""
                )
                source_dossier_lines.append(
                    f"Item {j+1} [SourceID={src['source_id']} | Feed={src['subreddit_or_feed']}]:\n"
                    f"   Required Aspect Ratio: {assigned_ratios[j]}\n"
                    f"   Suggested Medium & Style LoRA: {assigned_media[j][0]} (style_lora_key={assigned_media[j][1]})\n"
                    f"   Reference Excerpt (<=1400 chars): {src['raw_excerpt_1400']}{ocr_part}"
                )

            user_prompt_en = (
                f"Generate exactly {needed} distinct, museum-grade English visual prompt objects in a valid JSON array.\n"
                f"5-Day Rolling Vector Pulse (use as positive contrast inspiration, NOT a restriction — explore fresh moods, "
                f"color harmonies, and compositions): {recent_themes_str}\n\n"
                f"Source Inspirations & Target Specifications:\n" + "\n\n".join(source_dossier_lines) + "\n\n"
                f"Remember: 100% English only, NO realistic human figures, 60-90 words per `final_prompt_en`, "
                f"and output ONLY the final JSON array after your thinking."
            )

            log_b02(f"Sub-kelompok {chunk_idx+1}/{num_chunks}: menjana {needed} prompt dengan ruang berfikir {thinking_max_tokens} token...")
            llm_res = llm.generate_stateless(
                system_prompt=system_prompt_en,
                user_prompt=user_prompt_en,
                mood_code="M6_KREATIF_INSPIRASI",
                max_tokens=thinking_max_tokens,
                auto_unload=False,
            )

            parsed_chunk: List[Dict[str, Any]] = []
            if llm_res.get("ok") and str(llm_res.get("text") or "").strip():
                parsed_chunk = _parse_llm_json_items(str(llm_res["text"]))

            for j in range(needed):
                src_ref = sampled_sources[j]
                target_ratio = assigned_ratios[j]
                raw_item = (
                    parsed_chunk[j]
                    if j < len(parsed_chunk)
                    else _build_fallback_prompt_item(len(synthesized_items), src_ref, target_ratio)
                )

                ratio_chosen = str(raw_item.get("aspect_ratio") or target_ratio).strip()
                if ratio_chosen not in ASPECT_RATIO_PROFILES:
                    ratio_chosen = target_ratio
                ratio_spec = ASPECT_RATIO_PROFILES[ratio_chosen]

                lora_chosen = str(raw_item.get("style_lora_key") or assigned_media[j][1]).strip().upper()
                if lora_chosen not in ("NONE", "COMIC", "PIXEL_ART"):
                    lora_chosen = "NONE"

                clean_prompt_en = _sanitize_no_realistic_humans(
                    str(raw_item.get("final_prompt_en") or ""),
                    lora_chosen,
                )
                if len(clean_prompt_en) < 80:
                    fb = _build_fallback_prompt_item(len(synthesized_items), src_ref, ratio_chosen)
                    clean_prompt_en = fb["final_prompt_en"]

                concept_title_en = str(raw_item.get("concept_title_en") or f"Scenic Study {len(synthesized_items)+1}").strip()
                art_medium = str(raw_item.get("art_medium_style") or assigned_media[j][0]).strip()
                neg_prompt_en = str(
                    raw_item.get("negative_prompt_en")
                    or "people, human, person, portrait, face, crowd, blurry, watermark, signature, text, low quality"
                ).strip()

                prompt_hash = hashlib.sha1(clean_prompt_en.encode("utf-8")).hexdigest()
                prompt_id = f"prm_{now_utc().strftime('%Y%m%d%H%M%S')}_{len(synthesized_items)+1:02d}_{prompt_hash[:6]}"
                vec_doc_id = f"b05_pulse_{prompt_hash[:16]}"
                vec_recorded, vec_expires = vec_bridge.record_creative_pulse(
                    doc_id=vec_doc_id,
                    theme_summary=f"{concept_title_en} | {art_medium} | Ratio {ratio_chosen}",
                    metadata={
                        "prompt_id": prompt_id,
                        "title_en": concept_title_en,
                        "art_medium_style": art_medium,
                        "aspect_ratio": ratio_chosen,
                    },
                )

                synthesized_items.append(
                    {
                        "prompt_id": prompt_id,
                        "source_id": src_ref["source_id"],
                        "subreddit_or_feed": src_ref["subreddit_or_feed"],
                        "concept_title_en": concept_title_en,
                        "art_medium_style": art_medium,
                        "style_lora_key": lora_chosen,
                        "aspect_ratio": ratio_chosen,
                        "flux_width": ratio_spec["flux_width"],
                        "flux_height": ratio_spec["flux_height"],
                        "target_width": ratio_spec["target_width"],
                        "target_height": ratio_spec["target_height"],
                        "target_megapixels": ratio_spec["target_mp"],
                        "final_prompt_en": clean_prompt_en,
                        "negative_prompt_en": neg_prompt_en,
                        "vector_namespace": VECTOR_NAMESPACE,
                        "vector_doc_id": vec_doc_id,
                        "vector_expires_at_utc": vec_expires,
                        "vector_indexed": vec_recorded,
                        "created_at_utc": now_utc().isoformat(),
                    }
                )
    finally:
        llm.unload()

    elapsed = round(time.perf_counter() - t0, 2)
    bundle: Dict[str, Any] = {
        "ok": len(synthesized_items) > 0,
        "module": "B02_english_prompt_synthesizer",
        "generated_at_utc": now_utc().isoformat(),
        "elapsed_sec": elapsed,
        "llm_thinking_max_tokens": thinking_max_tokens,
        "vector_pulse_policy": {
            "namespace": VECTOR_NAMESPACE,
            "retention_days": VECTOR_RETENTION_DAYS,
            "mode": "CREATIVE_CONTRAST_ENRICHMENT_ONLY",
            "pruned_expired_count": pulse_info["pruned_expired_count"],
        },
        "requested_count": batch_count,
        "synthesized_count": len(synthesized_items),
        "candidates": synthesized_items,
    }

    if output_json_path is not None:
        output_json_path.parent.mkdir(parents=True, exist_ok=True)
        output_json_path.write_text(json.dumps(bundle, indent=2, ensure_ascii=False), encoding="utf-8")

    log_b02(
        f"Selesai sintesis {len(synthesized_items)}/{batch_count} calon prompt English (LLM telah unload)",
        elapsed=elapsed,
    )
    return bundle


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="B02: English Visual Art Director & Prompt Synthesizer")
    parser.add_argument("--count", type=int, default=2, help="Bilangan calon prompt untuk dijana.")
    parser.add_argument("--thinking-tokens", type=int, default=6000, help="Had token berfikir LLM (5000-6500).")
    args = parser.parse_args()

    res = synthesize_english_prompts(batch_count=args.count, thinking_max_tokens=args.thinking_tokens)
    tbl = Table(title="Calon Prompt Bahasa Inggeris Dijana (B02)", border_style="magenta")
    tbl.add_column("Prompt ID", style="bold cyan")
    tbl.add_column("Ratio", style="yellow")
    tbl.add_column("Medium / LoRA", style="green")
    tbl.add_column("Tajuk & Prompt Ringkas (EN)", style="white")
    for c in res["candidates"]:
        tbl.add_row(
            c["prompt_id"],
            f"{c['aspect_ratio']} ({c['target_width']}x{c['target_height']})",
            f"{c['art_medium_style']} [{c['style_lora_key']}]",
            f"[bold]{c['concept_title_en']}[/bold]: {c['final_prompt_en'][:110]}...",
        )
    console.print(tbl)
