#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE (LIVE-ENGINE-PIXEL)
# MODUL : E02_pixel_prompt_choreographer.py (Stateless — Tiada Tulis .db)
# FUNGSI:
#   1. Memacu LLM Qwen3.5-4B (`core.A04`) dalam 100% Bahasa Inggeris untuk
#      bertindak sebagai jurugambar bebas Google Pixel 9 Pro XL.
#   2. Menggilirkannya secara dinamik antara:
#      - `T2I_SINGLE`: Pelbagai lokasi, subjek (cendawan mikro, serangga,
#        burung, sungai long exposure, gunung, kereta api, jalan malam) & gaya foto.
#      - `I2I_BURST_ANCHOR` + `I2I_BURST_FOLLOWUP`: Siri 2-3 gambar di lokasi
#        sama dengan peralihan sudut pandang, zum lensa, nisbah aspek, atau cahaya.
#   3. Menggunakan Upstash Vector (`core.A02`, namespace `e05_pixel_pulse`,
#      simpanan 5 hari) supaya tajuk dan tema sentiasa segar serta tidak berulang.
# ==============================================================================

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import random
import re
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from rich.console import Console
from rich.table import Table

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

PROMPTS_DIR = PROJECT_ROOT / "live-engine-pixel" / "prompts"
DIRECTOR_PROMPT_PATH = PROMPTS_DIR / "E02_pixel_photographer_director.txt"
OPTICS_CONFIG_PATH = PROMPTS_DIR / "E03_pixel_camera_optics.txt"

TEMP_DIR = PROJECT_ROOT / "temp"
DEFAULT_E01_JSON = TEMP_DIR / "e01_harvested_sources.json"
DEFAULT_E02_JSON = TEMP_DIR / "e02_shot_plan.json"

VECTOR_NAMESPACE = "e05_pixel_pulse"
VECTOR_RETENTION_DAYS = 5

BANNED_AI_AND_HUMAN_TERMS: Tuple[str, ...] = (
    "ai generated", "ai-generated", "midjourney", "stable diffusion", "flux",
    "qwen", "lora", "gguf", "prompt", "8k", "4k", "uhd", "hdr",
    "hyperrealistic", "photorealistic", "unreal engine", "octane render",
    "digital art", "digital painting", "painting", "illustration", "cartoon",
    "man", "men", "woman", "women", "person", "people", "human", "humans",
    "girl", "boy", "child", "children", "portrait", "face", "crowd", "pedestrian",
)

EXPEDITION_ARCHETYPES: List[Dict[str, str]] = [
    {
        "theme": "Forest Floor Macro Fungi",
        "lens": "ULTRAWIDE_MACRO_12MM",
        "light": "OVERCAST_FOREST",
        "subject": "cluster of delicate wild amber mushrooms growing on damp velvet moss and decaying cedar bark with tiny water droplets",
    },
    {
        "theme": "Silky Mountain Stream Long Exposure",
        "lens": "MAIN_WIDE_24MM",
        "light": "MORNING",
        "subject": "clear highland river rushing over smooth dark granite boulders with soft motion-blurred white water cascades and wet ferns",
    },
    {
        "theme": "Insect & Dewdrop Macro",
        "lens": "ULTRAWIDE_MACRO_12MM",
        "light": "DAWN",
        "subject": "iridescent dragonfly resting on a dew-covered wild grass blade with translucent wing veins sharp against soft blurred meadow bokeh",
    },
    {
        "theme": "Avian Wildlife Telephoto",
        "lens": "TELEPHOTO_110MM",
        "light": "GOLDEN_HOUR",
        "subject": "vibrant kingfisher perched alertly on a weathered driftwood branch above calm amber-lit river water",
    },
    {
        "theme": "Misty Forest Railway Track",
        "lens": "TELEPHOTO_49MM",
        "light": "DAWN",
        "subject": "weathered steel railway tracks curving gently through towering pine trees shrouded in cool morning mist",
    },
    {
        "theme": "Wet Night Asphalt & Traffic Bokeh",
        "lens": "MAIN_WIDE_24MM",
        "light": "NIGHT_SIGHT",
        "subject": "empty rain-slicked asphalt city avenue at night reflecting glowing amber streetlights and soft red tail light streaks",
    },
    {
        "theme": "Misty Mountain Ridge Sunrise",
        "lens": "MAIN_WIDE_24MM",
        "light": "GOLDEN_HOUR",
        "subject": "layered tropical mountain ridges emerging above drifting valley sea of clouds bathed in warm sunrise light",
    },
    {
        "theme": "Commuter Bus Motion Pan",
        "lens": "TELEPHOTO_49MM",
        "light": "BLUE_HOUR",
        "subject": "sleek city transit bus gliding along a wet twilight boulevard captured with smooth horizontal motion pan blur and glowing headlights",
    },
]

console = Console()


# [PENANDA FUNGSI: E02_01_UTILITI_LOG_DAN_KONFIGURASI_OPTIK]
def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def log_e02(msg: str, elapsed: Optional[float] = None) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    dur = f" [bold yellow]({elapsed:.2f}s)[/bold yellow]" if elapsed is not None else ""
    console.print(f"[dim][{ts}][/dim] [bold magenta][E02-CHOREOGRAPHER][/bold magenta] {msg}{dur}", highlight=False)


def load_pixel_optics_config(cfg_path: Path = OPTICS_CONFIG_PATH) -> Dict[str, Any]:
    cfg: Dict[str, Any] = {
        "camera_make": "Google",
        "camera_model": "Pixel 9 Pro XL",
        "software_tag": "HDR+ 1.0.936816820zd",
        "target_dpi": 300,
        "target_megapixels": 12.53,
        "default_backend": "HF_SPACE_API",
        "qwen_steps": 8,
        "qwen_cfg_scale": 1.0,
        "realism_lora_weight": 0.85,
        "i2i_strength": 0.58,
        "relight_lora_weight": 0.82,
        "gemini_preview_max_side": 960,
        "gemini_preview_quality": 82,
        "lenses": {
            "ULTRAWIDE_MACRO_12MM": {
                "lens_model": "Pixel 9 Pro XL back camera 2.02mm f/1.7",
                "focal_mm": 2.02,
                "focal_35mm": 12,
                "f_number": 1.70,
                "aperture_val": 1.53,
                "dist_min_m": 0.02,
                "dist_max_m": 0.18,
                "dist_range_code": 1,
                "upscaler": "ULTRASHARP",
            },
            "MAIN_WIDE_24MM": {
                "lens_model": "Pixel 9 Pro XL back camera 6.9mm f/1.68",
                "focal_mm": 6.90,
                "focal_35mm": 24,
                "f_number": 1.68,
                "aperture_val": 1.50,
                "dist_min_m": 1.50,
                "dist_max_m": 15.00,
                "dist_range_code": 2,
                "upscaler": "REALESRGAN_PHOTO",
            },
            "TELEPHOTO_49MM": {
                "lens_model": "Pixel 9 Pro XL back camera 6.9mm f/1.68",
                "focal_mm": 6.90,
                "focal_35mm": 49,
                "f_number": 1.68,
                "aperture_val": 1.50,
                "dist_min_m": 3.50,
                "dist_max_m": 45.00,
                "dist_range_code": 3,
                "upscaler": "REALESRGAN_PHOTO",
            },
            "TELEPHOTO_110MM": {
                "lens_model": "Pixel 9 Pro XL back camera 6.9mm f/1.68",
                "focal_mm": 6.90,
                "focal_35mm": 110,
                "f_number": 1.68,
                "aperture_val": 1.50,
                "dist_min_m": 8.00,
                "dist_max_m": 120.00,
                "dist_range_code": 3,
                "upscaler": "ULTRASHARP",
            },
        },
        "lights": {
            "DAWN": {"iso": (95, 220), "exp_us": (4000, 12500), "bv": (4.10, 5.80), "hours": (6, 7)},
            "MORNING": {"iso": (22, 55), "exp_us": (800, 2200), "bv": (7.80, 9.20), "hours": (8, 10)},
            "MIDDAY": {"iso": (20, 35), "exp_us": (350, 950), "bv": (9.30, 10.40), "hours": (11, 14)},
            "OVERCAST_FOREST": {"iso": (65, 180), "exp_us": (2500, 8500), "bv": (5.20, 7.10), "hours": (9, 16)},
            "GOLDEN_HOUR": {"iso": (35, 95), "exp_us": (1200, 3800), "bv": (6.40, 8.10), "hours": (17, 18)},
            "BLUE_HOUR": {"iso": (180, 480), "exp_us": (8000, 25000), "bv": (3.10, 4.60), "hours": (19, 19)},
            "NIGHT_SIGHT": {"iso": (450, 1250), "exp_us": (25000, 125000), "bv": (1.60, 3.20), "hours": (20, 23)},
        },
        "ratios": {
            "4:3": {"qwen_w": 768, "qwen_h": 576, "target_w": 4080, "target_h": 3072, "label": "Horizontal 4:3 Native Pixel"},
            "3:4": {"qwen_w": 576, "qwen_h": 768, "target_w": 3072, "target_h": 4080, "label": "Vertical 3:4 Native Pixel"},
            "16:9": {"qwen_w": 832, "qwen_h": 464, "target_w": 4720, "target_h": 2656, "label": "Widescreen 16:9 Cinema"},
            "9:16": {"qwen_w": 464, "qwen_h": 832, "target_w": 2656, "target_h": 4720, "label": "Vertical 9:16 Full Story"},
            "3:2": {"qwen_w": 768, "qwen_h": 512, "target_w": 4336, "target_h": 2890, "label": "Classic 3:2 Landscape"},
            "2:3": {"qwen_w": 512, "qwen_h": 768, "target_w": 2890, "target_h": 4336, "label": "Vertical 2:3 Editorial"},
        },
    }
    if not cfg_path.exists():
        return cfg

    for raw_line in cfg_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k_raw, v_raw = line.split("=", 1)
        k = k_raw.strip()
        v = v_raw.strip()
        if k.startswith("LENS|"):
            l_key = k.split("|", 1)[1].strip().upper()
            p = [x.strip() for x in v.split("|")]
            if len(p) >= 9:
                cfg["lenses"][l_key] = {
                    "lens_model": p[0],
                    "focal_mm": float(p[1]),
                    "focal_35mm": int(p[2]),
                    "f_number": float(p[3]),
                    "aperture_val": float(p[4]),
                    "dist_min_m": float(p[5]),
                    "dist_max_m": float(p[6]),
                    "dist_range_code": int(p[7]),
                    "upscaler": p[8].upper(),
                }
        elif k.startswith("LIGHT|"):
            lt_key = k.split("|", 1)[1].strip().upper()
            p = [x.strip() for x in v.split("|")]
            if len(p) >= 4:
                iso_a, iso_b = [int(x) for x in p[0].split("-")]
                exp_a, exp_b = [int(x) for x in p[1].split("-")]
                bv_a, bv_b = [float(x) for x in p[2].split("-")]
                hr_a, hr_b = [int(x) for x in p[3].split("-")]
                cfg["lights"][lt_key] = {
                    "iso": (iso_a, iso_b),
                    "exp_us": (exp_a, exp_b),
                    "bv": (bv_a, bv_b),
                    "hours": (hr_a, hr_b),
                }
        elif k.startswith("RATIO|"):
            r_key = k.split("|", 1)[1].strip()
            p = [x.strip() for x in v.split("|")]
            if len(p) >= 3 and "x" in p[0] and "x" in p[1]:
                qw, qh = [int(x) for x in p[0].lower().split("x", 1)]
                tw, th = [int(x) for x in p[1].lower().split("x", 1)]
                cfg["ratios"][r_key] = {
                    "qwen_w": qw,
                    "qwen_h": qh,
                    "target_w": tw,
                    "target_h": th,
                    "label": p[2],
                }
        elif k == "DEFAULT_BACKEND":
            cfg["default_backend"] = v.upper()
        elif k == "QWEN_STEPS":
            cfg["qwen_steps"] = int(v)
        elif k == "QWEN_CFG_SCALE":
            cfg["qwen_cfg_scale"] = float(v)
        elif k == "REALISM_LORA_WEIGHT":
            cfg["realism_lora_weight"] = float(v)
        elif k == "I2I_STRENGTH":
            cfg["i2i_strength"] = float(v)
        elif k == "RELIGHT_LORA_WEIGHT":
            cfg["relight_lora_weight"] = float(v)
        elif k == "TARGET_DPI":
            cfg["target_dpi"] = int(v)
        elif k == "TARGET_MEGAPIXELS":
            cfg["target_megapixels"] = float(v)
    return cfg


# [PENANDA FUNGSI: E02_02_JAMBATAN_VECTOR_5_HARI]
class PixelVectorPulseBridge:
    """Mengelakkan pengulangan tajuk/subjek foto dalam julat 5 hari via `core.A02`."""

    def __init__(self) -> None:
        a02_mod: Any = importlib.import_module("core.A02_vector_shard_manager")
        self.mgr: Any = a02_mod.get_vector_manager()

    def fetch_recent_and_prune(self) -> Dict[str, Any]:
        now_dt = now_utc()
        recent_titles: List[str] = []
        expired_ids: List[str] = []

        for q_text in (
            "wild mushroom forest moss macro river stream mountain sunrise",
            "bird wildlife railway track night street rain reflections",
        ):
            try:
                res = self.mgr.query_scatter_gather(
                    data_text=q_text,
                    top_k=6,
                    include_metadata=True,
                    namespace=VECTOR_NAMESPACE,
                )
                hits = res.get("matches") or [] if isinstance(res, dict) else []
                for h in hits:
                    meta = h.get("metadata") or {}
                    doc_id = str(h.get("id") or "")
                    exp_str = str(meta.get("expires_at_utc") or "")
                    if exp_str:
                        try:
                            exp_dt = datetime.fromisoformat(exp_str.replace("Z", "+00:00"))
                            if exp_dt < now_dt and doc_id:
                                expired_ids.append(doc_id)
                                continue
                        except Exception:
                            pass
                    t_note = str(meta.get("title_en") or meta.get("theme_summary") or "").strip()
                    if t_note and t_note not in recent_titles:
                        recent_titles.append(t_note)
            except Exception:
                continue

        for exp_id in set(expired_ids):
            try:
                self.mgr.delete_record(record_id=exp_id, namespace=VECTOR_NAMESPACE)
            except Exception:
                pass

        return {
            "namespace": VECTOR_NAMESPACE,
            "retention_days": VECTOR_RETENTION_DAYS,
            "recent_titles": recent_titles[:8],
            "pruned_expired_count": len(set(expired_ids)),
        }

    def record_shot_theme(self, doc_id: str, summary: str, metadata: Dict[str, Any]) -> Tuple[bool, str, str]:
        expires_at = (now_utc() + timedelta(days=VECTOR_RETENTION_DAYS)).isoformat()
        payload = {
            **metadata,
            "theme_summary": summary,
            "namespace": VECTOR_NAMESPACE,
            "expires_at_utc": expires_at,
        }
        try:
            res = self.mgr.upsert_record(
                record_id=doc_id,
                data_text=summary,
                metadata=payload,
                namespace=VECTOR_NAMESPACE,
            )
            if isinstance(res, dict) and res.get("ok"):
                return True, expires_at, str(res.get("shard_label") or "upstash_vector_default")
        except Exception:
            pass
        return False, expires_at, "upstash_vector_default"


# [PENANDA FUNGSI: E02_03_PEMBERSIH_PROM_DAN_PERANCANG_GILIRAN]
def sanitize_photo_text(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", text or "").strip()
    for term in sorted(BANNED_AI_AND_HUMAN_TERMS, key=len, reverse=True):
        pat = re.compile(rf"\b{re.escape(term)}\b", flags=re.IGNORECASE)
        cleaned = pat.sub("", cleaned)
    cleaned = re.sub(r"\s+([,.;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" ,;-")
    return cleaned


def sanitize_unique_title(raw_title: str, used_titles: set[str], fallback_theme: str) -> str:
    clean = sanitize_photo_text(raw_title)
    clean = re.sub(r"\s+\d+$", "", clean).strip()
    if len(clean) < 8 or clean.lower() in used_titles:
        adjectives = ["Misty", "Sunlit", "Quiet", "Damp", "Golden", "Twilight", "Serene", "Crisp", "Dewy", "Amber"]
        textures = ["Canopy", "Reflections", "Trail", "Ridge", "Stream", "Foliage", "Horizon", "Tracks", "Blossom", "Boulder"]
        clean = f"{random.choice(adjectives)} {fallback_theme} {random.choice(textures)}"
        clean = re.sub(r"\s+", " ", clean).strip()
    used_titles.add(clean.lower())
    return clean[:78]


def _build_slot_blueprints(batch_count: int, optics_cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Membina pelan giliran T2I pelbagai lokasi + I2I siri 2-3 sudut/cahaya di lokasi sama."""
    ratio_keys = list(optics_cfg["ratios"].keys())
    random.shuffle(ratio_keys)
    archetypes = list(EXPEDITION_ARCHETYPES)
    random.shuffle(archetypes)

    blueprints: List[Dict[str, Any]] = []
    idx = 0
    burst_seq = 1
    arch_cursor = 0

    while idx < batch_count:
        rem = batch_count - idx
        arch = archetypes[arch_cursor % len(archetypes)]
        arch_cursor += 1

        # Jika baki >= 3, selitkan siri I2I_BURST (2 atau 3 gambar di lokasi sama) sekitar 35% kebarangkalian
        if rem >= 3 and idx > 0 and random.random() < 0.38:
            burst_len = min(rem, random.choice([2, 3]))
            grp_id = f"burst_{burst_seq:02d}"
            burst_seq += 1
            base_ratio = ratio_keys[idx % len(ratio_keys)]

            for step_i in range(burst_len):
                if step_i == 0:
                    s_mode = "I2I_BURST_ANCHOR"
                    r_use = base_ratio
                    l_use = arch["lens"]
                    lt_use = arch["light"]
                    shift_note = "Establish main wide or primary framing of this exact spot."
                else:
                    s_mode = "I2I_BURST_FOLLOWUP"
                    # Tukar ratio (cth melintang -> menegak) atau zum sudut pandang di lokasi sama
                    alt_ratios = [r for r in ratio_keys if r != base_ratio]
                    r_use = alt_ratios[(step_i - 1) % len(alt_ratios)] if alt_ratios else base_ratio
                    l_use = "TELEPHOTO_49MM" if arch["lens"] == "MAIN_WIDE_24MM" else arch["lens"]
                    lt_use = "GOLDEN_HOUR" if (step_i == 2 and arch["light"] == "MORNING") else arch["light"]
                    shift_note = (
                        f"Same physical location as anchor ({grp_id}), but move to a distinctly different camera angle "
                        f"and composition (close-up detail or side angle) with {l_use} lens and {r_use} aspect ratio, "
                        f"never repeating the exact same wide-to-tall crop."
                    )
                blueprints.append(
                    {
                        "slot_index": idx + 1,
                        "shot_mode": s_mode,
                        "burst_group_id": grp_id,
                        "archetype": arch,
                        "lens_profile": l_use,
                        "lighting_period": lt_use,
                        "aspect_ratio": r_use,
                        "choreography_note": shift_note,
                    }
                )
                idx += 1
        else:
            r_use = ratio_keys[idx % len(ratio_keys)]
            blueprints.append(
                {
                    "slot_index": idx + 1,
                    "shot_mode": "T2I_SINGLE",
                    "burst_group_id": f"single_{idx + 1:02d}",
                    "archetype": arch,
                    "lens_profile": arch["lens"],
                    "lighting_period": arch["light"],
                    "aspect_ratio": r_use,
                    "choreography_note": "Distinct standalone location, subject, and lighting mood.",
                }
            )
            idx += 1

    return blueprints


def _parse_json_array(raw_output: str) -> List[Dict[str, Any]]:
    cleaned = re.sub(r"<think>.*?</think>", "", raw_output, flags=re.DOTALL | re.IGNORECASE).strip()
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>", 1)[-1].strip()
    fenced = re.search(r"```(?:json)?\s*(\[[\s\S]*?\])\s*```", cleaned, flags=re.IGNORECASE)
    cand = fenced.group(1) if fenced else cleaned
    s_idx = cand.find("[")
    e_idx = cand.rfind("]")
    if s_idx != -1 and e_idx != -1 and e_idx > s_idx:
        cand = cand[s_idx : e_idx + 1]
    try:
        arr = json.loads(cand)
        if isinstance(arr, list):
            return [x for x in arr if isinstance(x, dict)]
    except Exception:
        pass
    return []


# [PENANDA FUNGSI: E02_04_SINTESIS_PELAN_PENGGAMBARAN_UTAMA]
def choreograph_pixel_shot_plan(
    batch_count: int = 5,
    e01_bundle: Optional[Dict[str, Any]] = None,
    e01_json_path: Path = DEFAULT_E01_JSON,
    output_json_path: Optional[Path] = DEFAULT_E02_JSON,
    thinking_max_tokens: int = 6000,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Menghasilkan pelan penggambaran Pixel 9 Pro XL yang unik & bervariasi ke JSON sementara."""
    t0 = time.perf_counter()
    optics_cfg = load_pixel_optics_config()
    thinking_max_tokens = max(5000, min(6500, int(thinking_max_tokens)))

    if e01_bundle is None and e01_json_path.exists():
        e01_bundle = json.loads(e01_json_path.read_text(encoding="utf-8"))
    sources: List[Dict[str, Any]] = (e01_bundle or {}).get("sources", [])

    vec_bridge = PixelVectorPulseBridge()
    pulse_info = vec_bridge.fetch_recent_and_prune()
    blueprints = _build_slot_blueprints(batch_count, optics_cfg)

    system_prompt = (
        DIRECTOR_PROMPT_PATH.read_text(encoding="utf-8").strip()
        if DIRECTOR_PROMPT_PATH.exists()
        else "Output a JSON array of realistic Pixel 9 Pro XL nature and field photography prompts without people or text."
    )

    log_e02(
        f"Menyusun pelan penggambaran Pixel (sasaran={batch_count} syot | "
        f"Vector 5h rekod={len(pulse_info['recent_titles'])}, dipadam={pulse_info['pruned_expired_count']})..."
    )

    llm_items: List[Dict[str, Any]] = []
    if not dry_run:
        a04_mod: Any = importlib.import_module("core.A04_llm_stateless_engine")
        llm = a04_mod.get_llm_engine()
        try:
            sub_size = 5
            for start_i in range(0, len(blueprints), sub_size):
                chunk_bp = blueprints[start_i : start_i + sub_size]
                dossier_lines: List[str] = []
                for bp in chunk_bp:
                    src_hint = ""
                    if sources:
                        s_obj = sources[(bp["slot_index"] - 1) % len(sources)]
                        src_hint = f" | Inspiration: {s_obj.get('raw_excerpt_1400', '')[:220]}"
                    dossier_lines.append(
                        f"Shot {bp['slot_index']}: shot_mode={bp['shot_mode']}, burst_group_id={bp['burst_group_id']}, "
                        f"lens_profile={bp['lens_profile']}, lighting_period={bp['lighting_period']}, "
                        f"aspect_ratio={bp['aspect_ratio']}, theme={bp['archetype']['theme']} "
                        f"({bp['archetype']['subject']}). Note: {bp['choreography_note']}{src_hint}"
                    )

                user_prompt = (
                    f"Generate exactly {len(chunk_bp)} unique Google Pixel 9 Pro XL photography shot objects in a JSON array.\n"
                    f"Avoid repeating these recent 5-day titles: {'; '.join(pulse_info['recent_titles']) or 'None'}.\n\n"
                    f"Shot Choreography Blueprints:\n" + "\n".join(dossier_lines) + "\n\n"
                    f"Output ONLY valid JSON array."
                )

                res = llm.generate_stateless(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    mood_code="M6_KREATIF_INSPIRASI",
                    max_tokens=thinking_max_tokens,
                    auto_unload=False,
                )
                if res.get("ok") and str(res.get("text") or "").strip():
                    parsed_arr = _parse_json_array(str(res["text"]))
                    for j, bp in enumerate(chunk_bp):
                        if j < len(parsed_arr):
                            llm_items.append(parsed_arr[j])
                        else:
                            llm_items.append({})
                else:
                    llm_items.extend([{} for _ in chunk_bp])
        finally:
            llm.unload()
    else:
        llm_items = [{} for _ in blueprints]

    used_titles: set[str] = {t.lower() for t in pulse_info["recent_titles"]}
    final_shots: List[Dict[str, Any]] = []

    for idx_s, bp in enumerate(blueprints):
        raw_obj = llm_items[idx_s] if idx_s < len(llm_items) else {}
        arch = bp["archetype"]
        lens_key = str(raw_obj.get("lens_profile") or bp["lens_profile"]).strip().upper()
        if lens_key not in optics_cfg["lenses"]:
            lens_key = bp["lens_profile"]

        light_key = str(raw_obj.get("lighting_period") or bp["lighting_period"]).strip().upper()
        if light_key not in optics_cfg["lights"]:
            light_key = bp["lighting_period"]

        ratio_key = str(raw_obj.get("aspect_ratio") or bp["aspect_ratio"]).strip()
        if ratio_key not in optics_cfg["ratios"]:
            ratio_key = bp["aspect_ratio"]

        lens_spec = optics_cfg["lenses"][lens_key]
        ratio_spec = optics_cfg["ratios"][ratio_key]

        title_en = sanitize_unique_title(
            str(raw_obj.get("title_en") or ""),
            used_titles=used_titles,
            fallback_theme=arch["theme"],
        )

        raw_prompt = sanitize_photo_text(str(raw_obj.get("final_prompt_en") or ""))
        if len(raw_prompt) < 60:
            raw_prompt = (
                f"Candid natural field photograph captured with {lens_spec['focal_35mm']}mm lens during "
                f"{light_key.lower().replace('_', ' ')}, showing {arch['subject']}, crisp organic textures, "
                f"natural optical depth of field, clean full-bleed frame completely free of any text, signs, "
                f"watermarks, or people."
            )

        neg_prompt = str(
            raw_obj.get("negative_prompt_en")
            or "human, person, people, face, portrait, crowd, pedestrian, text, sign, signboard, watermark, signature, logo, license plate, timestamp, border, frame, bottom scribble, cgi, 3d render, painting, illustration, blurry"
        ).strip()

        src_id = ""
        if sources:
            src_id = str(sources[idx_s % len(sources)].get("source_id") or "")

        p_hash = hashlib.sha1(f"{title_en}|{raw_prompt}".encode("utf-8")).hexdigest()
        shot_id = f"pshot_{now_utc().strftime('%Y%m%d%H%M%S')}_{idx_s + 1:02d}_{p_hash[:6]}"
        vec_doc_id = f"e05_pulse_{p_hash[:16]}"

        if not dry_run:
            vec_ok, vec_exp, vec_acct = vec_bridge.record_shot_theme(
                doc_id=vec_doc_id,
                summary=f"{title_en} | {arch['theme']} | {lens_key} | {light_key}",
                metadata={
                    "shot_id": shot_id,
                    "title_en": title_en,
                    "lens_profile": lens_key,
                    "lighting_period": light_key,
                    "aspect_ratio": ratio_key,
                },
            )
        else:
            vec_ok, vec_exp, vec_acct = False, "", "dry_run_preview"

        final_shots.append(
            {
                "shot_id": shot_id,
                "slot_index": bp["slot_index"],
                "source_id": src_id,
                "shot_mode": bp["shot_mode"],
                "burst_group_id": bp["burst_group_id"],
                "title_en": title_en,
                "theme_category": arch["theme"],
                "lens_profile": lens_key,
                "lens_model": lens_spec["lens_model"],
                "focal_35mm": lens_spec["focal_35mm"],
                "recommended_upscaler": lens_spec["upscaler"],
                "lighting_period": light_key,
                "aspect_ratio": ratio_key,
                "qwen_width": ratio_spec["qwen_w"],
                "qwen_height": ratio_spec["qwen_h"],
                "target_width": ratio_spec["target_w"],
                "target_height": ratio_spec["target_h"],
                "final_prompt_en": raw_prompt,
                "negative_prompt_en": neg_prompt,
                "vector_namespace": VECTOR_NAMESPACE,
                "vector_doc_id": vec_doc_id,
                "vector_account_used": vec_acct,
                "vector_expires_at_utc": vec_exp,
                "vector_indexed": vec_ok,
                "created_at_utc": now_utc().isoformat(),
            }
        )

    elapsed = round(time.perf_counter() - t0, 2)
    bundle: Dict[str, Any] = {
        "ok": len(final_shots) > 0,
        "module": "E02_pixel_prompt_choreographer",
        "mode": "DRY_RUN" if dry_run else "LIVE_LLM",
        "generated_at_utc": now_utc().isoformat(),
        "elapsed_sec": elapsed,
        "requested_count": batch_count,
        "planned_count": len(final_shots),
        "shots": final_shots,
    }

    if output_json_path is not None:
        output_json_path.parent.mkdir(parents=True, exist_ok=True)
        output_json_path.write_text(json.dumps(bundle, indent=2, ensure_ascii=False), encoding="utf-8")

    log_e02(f"Selesai menyusun {len(final_shots)}/{batch_count} pelan syot Pixel 9 Pro XL", elapsed=elapsed)
    return bundle


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="E02: Pixel 9 Pro XL Shot Choreographer & Prompt Synthesizer")
    parser.add_argument("--count", type=int, default=5, help="Bilangan syot untuk dirancang (1, 5, 10, 15, 20).")
    parser.add_argument("--thinking-tokens", type=int, default=6000, help="Had token berfikir LLM (5000-6500).")
    parser.add_argument("--dry-run", action="store_true", help="Uji pelan giliran & Vector tanpa muat LLM lokal.")
    args = parser.parse_args()

    res = choreograph_pixel_shot_plan(
        batch_count=args.count,
        thinking_max_tokens=args.thinking_tokens,
        dry_run=args.dry_run,
    )
    tbl = Table(title="Pelan Penggambaran Pixel 9 Pro XL (E02)", border_style="magenta")
    tbl.add_column("#", style="bold cyan", justify="right")
    tbl.add_column("Mod / Kumpulan", style="yellow")
    tbl.add_column("Lensa & Cahaya", style="green")
    tbl.add_column("Ratio / Sasaran", style="blue")
    tbl.add_column("Tajuk Unik (EN)", style="white")
    for s in res["shots"]:
        tbl.add_row(
            str(s["slot_index"]),
            f"{s['shot_mode']}\n[{s['burst_group_id']}]",
            f"{s['lens_profile']}\n({s['lighting_period']})",
            f"{s['aspect_ratio']}\n{s['target_width']}x{s['target_height']}",
            s["title_en"],
        )
    console.print(tbl)
