#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE - ENJIN TERAS LLM QWEN3.5-4B (F02)
# LOKASI: /home/braderdin/studio-stock-engine/core_mini_engine/F02_hf_qwen35_llm_engine.py
# MODEL : Qwen3.5-4B-UD-Q4_K_XL.gguf (2.91 GB) pada braderdin007/mini-engine
# API   : /llm_chat (Maksimum 15 panggilan serentak + Auto-Queue & Auto-Unload)
#
# NOTA PENTING RUJUKAN README RASMI QWEN3.5-4B-GGUF & OPTIMASI (2026-12-23):
# [1] SENI BINA: 4B dense hibrid, 32 lapisan (8 x [3 Gated DeltaNet + 1 Gated Attention]),
#     262,144 native ctx (extensible 1.01M YaRN). Sangat ringan RAM (~16.1 GiB pada Space).
# [2] REPEAT_PENALTY: README rasmi guna 1.0 (mati) untuk semua mod. Nilai tinggi lama
#     (1.12-1.16) merosakkan kata hubung BM ('yang', 'dan', 'di') -> diturunkan ke 1.0-1.02.
# [3] PRESENCE_PENALTY: README rasmi beri amaran nilai tinggi (cth 1.5) boleh mencetuskan
#     'language mixing' (BM bercampur EN) -> dilaras rendah (0.0-0.5) bagi BM bersih.
# [4] TIADA <think> DALAM HISTORY: Jika guna multi-turn, hantar `clean_text` sahaja
#     (buang blok <think>...</think> daripada sejarah assistant).
# [5] TIADA SOFT SWITCH: Qwen3.5 tidak menyokong /think atau /nothink dalam prompt;
#     kawal melalui parameter `enable_thinking=True/False`.
#
# CIRI UTAMA:
# 1. Pemprosesan Single-Turn Terasing (Stateless) dengan `DEFAULT_N_CTX=16384`.
# 2. Menyokong mod penaakulan & mod pantas bersama 6 preset BM (M1-M6) + 3 preset rasmi.
# 3. Helper `generate_json_strict()` + blok `usage` & `meta` seragam gaya F30/F31.
# ==============================================================================

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core_mini_engine.F01_hf_mini_space_guard import get_mini_space_guard

# [PENANDA FUNGSI: F02_01_TETAPAN_LALAI_DAN_PRESET_MOOD_QWEN35]
LLM_MODEL_FILENAME = "Qwen3.5-4B-UD-Q4_K_XL.gguf"
LLM_API_ENDPOINT = "/llm_chat"
DEFAULT_N_CTX: int = 16384
DEFAULT_MAX_TOKENS: int = 6500

MOOD_PRESETS: Dict[str, Dict[str, Any]] = {
    "M1_JSON_METADATA": {
        "label": "Mood 1 :: Ekstrak JSON, Tag & Metadata Ketat",
        "temperature": 0.18,
        "top_p": 0.75,
        "top_k": 20,
        "presence_penalty": 0.0,
        "repeat_penalty": 1.0,
    },
    "M2_ANALISIS_TEPAT": {
        "label": "Mood 2 :: Analisis Teknikal, Penapisan & Rumusan",
        "temperature": 0.24,
        "top_p": 0.78,
        "top_k": 20,
        "presence_penalty": 0.0,
        "repeat_penalty": 1.0,
    },
    "M3_FAKTA_KETAT": {
        "label": "Mood 3 :: Fakta & Pemerhatian Objektif",
        "temperature": 0.30,
        "top_p": 0.80,
        "top_k": 20,
        "presence_penalty": 0.1,
        "repeat_penalty": 1.0,
    },
    "M4_ULASAN_SEIMBANG": {
        "label": "Mood 4 :: Ulasan Seimbang & Kurator",
        "temperature": 0.38,
        "top_p": 0.84,
        "top_k": 20,
        "presence_penalty": 0.15,
        "repeat_penalty": 1.02,
    },
    "M5_SEMBANG_KOMUNITI": {
        "label": "Mood 5 :: Gaya Penceritaan Santai & Mesra",
        "temperature": 0.45,
        "top_p": 0.86,
        "top_k": 20,
        "presence_penalty": 0.2,
        "repeat_penalty": 1.02,
    },
    "M6_KREATIF_INSPIRASI": {
        "label": "Mood 6 :: Penjanaan Konsep & Prompt Visual Kreatif",
        "temperature": 0.52,
        "top_p": 0.88,
        "top_k": 20,
        "presence_penalty": 0.3,
        "repeat_penalty": 1.02,
    },
    "Q35_INSTRUCT_GENERAL": {
        "label": "Rasmi Qwen3.5 :: Non-Thinking Am (pp 0.5 elak campur bahasa)",
        "temperature": 0.70,
        "top_p": 0.80,
        "top_k": 20,
        "presence_penalty": 0.5,
        "repeat_penalty": 1.0,
    },
    "Q35_THINKING_CODING": {
        "label": "Rasmi Qwen3.5 :: Thinking Kod / Ketepatan Tinggi",
        "temperature": 0.60,
        "top_p": 0.95,
        "top_k": 20,
        "presence_penalty": 0.0,
        "repeat_penalty": 1.0,
    },
    "Q35_THINKING_GENERAL": {
        "label": "Rasmi Qwen3.5 :: Thinking Am (pp 0.5 elak campur bahasa)",
        "temperature": 1.00,
        "top_p": 0.95,
        "top_k": 20,
        "presence_penalty": 0.5,
        "repeat_penalty": 1.0,
    },
}

_THINK_BLOCK_RE = re.compile(r"<think>([\s\S]*?)(?:</think>|$)", flags=re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", flags=re.IGNORECASE | re.MULTILINE)


# [PENANDA FUNGSI: F02_02_PEMBERSIH_OUTPUT_DAN_PENGESAH_JSON]
def build_f30_usage_meta_q35(
    *,
    usage: Optional[Dict[str, Any]],
    metrics: Optional[Dict[str, Any]],
    elapsed_sec: float,
    model_name: str,
    endpoint: str,
    preset_code: str = "",
) -> Dict[str, Any]:
    """Membina blok `usage` & `meta` gaya F30/F31 yang seragam untuk F02 & F03."""
    u: Dict[str, Any] = usage if isinstance(usage, dict) else {}
    m: Dict[str, Any] = metrics if isinstance(metrics, dict) else {}
    raw_snap = m.get("pool_snapshot")
    snap: Dict[str, Any] = raw_snap if isinstance(raw_snap, dict) else {}
    raw_p_det = u.get("prompt_tokens_details")
    p_det: Dict[str, Any] = raw_p_det if isinstance(raw_p_det, dict) else {}

    in_tok = int(u.get("prompt_tokens") or u.get("input_tokens") or 0)
    out_tok = int(u.get("completion_tokens") or u.get("output_tokens") or 0)
    cached_tok = int(p_det.get("cached_tokens") or u.get("cached_tokens") or 0)
    total_tok = int(u.get("total_tokens") or (in_tok + out_tok))

    ram_gib = snap.get("ram_used_gb") or snap.get("ram_used_gib") or 0.0
    ram_pct = snap.get("ram_percent") or snap.get("ram_used_pct") or 0.0

    return {
        "usage": {
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "cached_tokens": cached_tok,
            "total_tokens": total_tok,
        },
        "meta": {
            "provider": "mini_engine_local",
            "model": model_name,
            "endpoint": endpoint,
            "preset_code": preset_code,
            "elapsed_s": round(float(elapsed_sec or 0.0), 3),
            "queue_wait_s": round(float(m.get("queue_wait_sec") or 0.0), 3),
            "infer_s": round(float(m.get("infer_sec") or 0.0), 3),
            "ram_used_gib": round(float(ram_gib), 2),
            "ram_percent": round(float(ram_pct), 1),
        },
        "elapsed_s": round(float(elapsed_sec or 0.0), 3),
        "endpoint": endpoint,
    }


def extract_thinking_and_clean_text(raw_text: str) -> Dict[str, str]:
    """Memisahkan blok `<think>...</think>` daripada jawapan akhir yang bersih."""
    txt = str(raw_text or "")
    thinks = [m.group(1).strip() for m in _THINK_BLOCK_RE.finditer(txt) if m.group(1).strip()]
    clean = _THINK_BLOCK_RE.sub("", txt).strip()
    return {
        "thinking_text": "\n\n".join(thinks),
        "clean_text": clean,
    }


def parse_clean_json_payload(raw_text: str) -> Any:
    """Membersihkan pagar markdown dan mengekstrak objek/senarai JSON sah."""
    parts = extract_thinking_and_clean_text(raw_text)
    cleaned = _CODE_FENCE_RE.sub("", parts["clean_text"]).strip()

    try:
        return json.loads(cleaned)
    except Exception:
        pass

    # Cuba ekstrak blok `{...}` atau `[...]` terluar
    first_obj = cleaned.find("{")
    last_obj = cleaned.rfind("}")
    first_arr = cleaned.find("[")
    last_arr = cleaned.rfind("]")

    candidates: List[str] = []
    if first_obj != -1 and last_obj > first_obj:
        candidates.append(cleaned[first_obj : last_obj + 1])
    if first_arr != -1 and last_arr > first_arr:
        candidates.append(cleaned[first_arr : last_arr + 1])

    for cand in candidates:
        try:
            return json.loads(cand)
        except Exception:
            continue

    raise ValueError(f"Output LLM bukan JSON sah: {cleaned[:280]}")


# [PENANDA FUNGSI: F02_03_KELAS_ENJIN_QWEN35_LLM_MINI]
class MiniQwen35LLMEngine:
    """Enjin LLM Qwen3.5-4B-UD-Q4_K_XL stateless melalui braderdin007/mini-engine."""

    def __init__(self) -> None:
        self.guard = get_mini_space_guard()
        self.space_id = self.guard.space_id

    def generate_stateless(
        self,
        *,
        user_prompt: str,
        system_prompt: str = "",
        mood_code: str = "M3_FAKTA_KETAT",
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        repeat_penalty: Optional[float] = None,
        n_ctx: int = DEFAULT_N_CTX,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        enable_thinking: bool = True,
        no_thinking: Optional[bool] = None,
        json_mode: bool = False,
        task_tag: str = "LLM_TASK",
    ) -> Dict[str, Any]:
        """
        Menghantar tugasan teks single-turn terasing ke `/llm_chat` pada `mini-engine`.
        `system_prompt` diterima terus daripada pemanggil tanpa diubah suai.
        """
        clean_user = str(user_prompt or "").strip()
        if not clean_user:
            raise ValueError("Parameter `user_prompt` tidak boleh kosong.")

        preset = MOOD_PRESETS.get(mood_code.strip().upper(), MOOD_PRESETS["M3_FAKTA_KETAT"])
        eff_temp = float(temperature) if temperature is not None else float(preset["temperature"])
        eff_top_p = float(top_p) if top_p is not None else float(preset["top_p"])
        eff_top_k = int(top_k) if top_k is not None else int(preset["top_k"])
        eff_rep = float(repeat_penalty) if repeat_penalty is not None else float(preset["repeat_penalty"])

        if no_thinking is not None:
            eff_thinking = not bool(no_thinking)
        else:
            eff_thinking = bool(enable_thinking)

        payload: Dict[str, Any] = {
            "prompt": clean_user,
            "system_prompt": str(system_prompt or "").strip(),
            "temperature": eff_temp,
            "top_p": eff_top_p,
            "top_k": eff_top_k,
            "presence_penalty": float(preset.get("presence_penalty", 0.0)),
            "repeat_penalty": eff_rep,
            "n_ctx": max(2048, min(32768, int(n_ctx))),
            "max_tokens": max(64, min(16384, int(max_tokens))),
            "enable_thinking": eff_thinking,
            "strip_think": False,
            "json_mode": bool(json_mode),
        }

        t0 = time.perf_counter()
        raw_res = self.guard.predict_json_endpoint(
            api_name=LLM_API_ENDPOINT,
            payload=payload,
            max_retries=2,
        )
        elapsed_sec = round(time.perf_counter() - t0, 2)

        if not raw_res.get("ok"):
            return {
                "ok": False,
                "task_tag": task_tag,
                "space_id": self.space_id,
                "model": LLM_MODEL_FILENAME,
                "enable_thinking": eff_thinking,
                "text": "",
                "thinking_text": "",
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "elapsed_sec": elapsed_sec,
                "space_metrics": {},
                "error": raw_res.get("error") or "Ralat panggilan /llm_chat.",
            }

        raw_txt = str(raw_res.get("text") or "")
        split_out = extract_thinking_and_clean_text(raw_txt)
        raw_usage = raw_res.get("usage")
        usage: Dict[str, Any] = raw_usage if isinstance(raw_usage, dict) else {}
        s_metrics = raw_res.get("metrics") if isinstance(raw_res.get("metrics"), dict) else {}

        return {
            "ok": True,
            "task_tag": task_tag,
            "space_id": self.space_id,
            "model": LLM_MODEL_FILENAME,
            "mood_code": mood_code,
            "enable_thinking": eff_thinking,
            "text": split_out["clean_text"],
            "thinking_text": split_out["thinking_text"],
            **build_f30_usage_meta_q35(
                usage=usage,
                metrics=s_metrics,
                elapsed_sec=elapsed_sec,
                model_name=LLM_MODEL_FILENAME,
                endpoint=LLM_API_ENDPOINT,
                preset_code=str(mood_code or "").strip().upper(),
            ),
            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
            "completion_tokens": int(usage.get("completion_tokens") or 0),
            "elapsed_sec": elapsed_sec,
            "space_metrics": s_metrics,
            "error": None,
        }

    def generate_json_strict(
        self,
        *,
        user_prompt: str,
        system_prompt: str = "",
        mood_code: str = "M1_JSON_METADATA",
        n_ctx: int = DEFAULT_N_CTX,
        max_tokens: int = 4096,
        enable_thinking: bool = False,
        max_json_retries: int = 2,
        task_tag: str = "LLM_JSON_TASK",
    ) -> Dict[str, Any]:
        """Menjana dan mengesahkan output JSON sah dengan cubaan semula automatik."""
        last_err = ""
        last_raw = ""
        for attempt in range(1, max(1, max_json_retries) + 1):
            prompt_try = user_prompt if attempt == 1 else (
                f"{user_prompt}\n\nCRITICAL: Return ONLY valid JSON without markdown fences or commentary."
            )
            res = self.generate_stateless(
                user_prompt=prompt_try,
                system_prompt=system_prompt,
                mood_code=mood_code,
                n_ctx=n_ctx,
                max_tokens=max_tokens,
                enable_thinking=enable_thinking,
                json_mode=True,
                task_tag=f"{task_tag}#try{attempt}",
            )
            if not res.get("ok"):
                last_err = str(res.get("error") or "Gagal memanggil LLM.")
                continue

            last_raw = str(res.get("text") or "")
            try:
                parsed_obj = parse_clean_json_payload(last_raw)
                return {
                    **res,
                    "data": parsed_obj,
                    "json_attempts": attempt,
                    "error": None,
                }
            except Exception as exc:
                last_err = str(exc)

        return {
            "ok": False,
            "task_tag": task_tag,
            "space_id": self.space_id,
            "model": LLM_MODEL_FILENAME,
            "data": None,
            "text": last_raw,
            "error": f"Gagal mengesahkan JSON selepas {max_json_retries} cubaan: {last_err}",
        }

    def get_settings_summary(self) -> Dict[str, Any]:
        """Memulangkan ringkasan konfigurasi modul F02."""
        return {
            "module": "F02_hf_qwen35_llm_engine",
            "space_id": self.space_id,
            "model_repo": self.guard.vault_repo,
            "model_file": LLM_MODEL_FILENAME,
            "api_endpoint": LLM_API_ENDPOINT,
            "max_concurrent_server_slots": 15,
            "default_n_ctx": DEFAULT_N_CTX,
            "default_max_tokens": DEFAULT_MAX_TOKENS,
            "stateless_single_turn_isolated": True,
            "hf_token_configured": bool(self.guard.hf_token),
            "mood_presets": [{"code": k, **v} for k, v in MOOD_PRESETS.items()],
        }


# [PENANDA FUNGSI: F02_04_SINGLETON_DAN_HELPER_IMPORT]
_DEFAULT_MINI_LLM: Optional[MiniQwen35LLMEngine] = None


def get_mini_llm_engine() -> MiniQwen35LLMEngine:
    """Memulangkan instance singleton MiniQwen35LLMEngine untuk import pantas."""
    global _DEFAULT_MINI_LLM
    if _DEFAULT_MINI_LLM is None:
        _DEFAULT_MINI_LLM = MiniQwen35LLMEngine()
    return _DEFAULT_MINI_LLM


def mini_llm_generate(
    user_prompt: str,
    system_prompt: str = "",
    mood_code: str = "M3_FAKTA_KETAT",
    max_tokens: int = DEFAULT_MAX_TOKENS,
    enable_thinking: bool = True,
    task_tag: str = "LLM_TASK",
) -> Dict[str, Any]:
    return get_mini_llm_engine().generate_stateless(
        user_prompt=user_prompt,
        system_prompt=system_prompt,
        mood_code=mood_code,
        max_tokens=max_tokens,
        enable_thinking=enable_thinking,
        task_tag=task_tag,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="F02: Enjin LLM Qwen3.5-4B (braderdin007/mini-engine)")
    parser.add_argument("--dry-run", action="store_true", help="Papar ringkasan konfigurasi modul F02.")
    args = parser.parse_args()
    print(json.dumps(get_mini_llm_engine().get_settings_summary(), indent=2, ensure_ascii=False))
