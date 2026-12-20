#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE - ENJIN TERAS QWEN2.5-CODER MULTI-MODEL (F24)
# LOKASI: /home/braderdin/studio-stock-engine/core_mini_engine/F24_hf_qwen_coder_engine.py
# MODEL : braderdin007/qwen2.5-coder-engine-gguf (7B Q4_K_M / 7B Q8_0 / 3B Q8_0 / 1.5B Q8_0)
# API   : /coder_chat (Maksimum 2 panggilan serentak + KV Cache Pintar ikut session_id)
#
# CIRI UTAMA:
# 1. Satu pintu pintar untuk memanggil 4 model coder berbeza tanpa tertukar
#    dengan Qwen3.5-4B (LLM/VLM utama).
# 2. Menyokong KV cache reuse melalui `session_id` dan `reset_kv` untuk aliran
#    kerja self-healing (tulis -> semak MCP -> baiki -> ulang).
# 3. Tetapan lalai luas (`n_ctx=32768`, `max_tokens=6500`) bersama 5 preset
#    tugas coding (`C1`–`C5`).
# 4. Menyediakan helper `generate_json_strict()` serta shortcut import pantas:
#    `coder_7b_fast()`, `coder_7b_pro()`, `coder_3b_helper()`, `coder_15b_micro()`.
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

# [PENANDA FUNGSI: F24_01_TETAPAN_LALAI_DAN_PRESET_CODER]
CODER_MODEL_REPO = "braderdin007/qwen2.5-coder-engine-gguf"
CODER_API_ENDPOINT = "/coder_chat"
CODER_HEALTH_ENDPOINT = "/coder_health"

DEFAULT_N_CTX: int = 32768
DEFAULT_MAX_TOKENS: int = 6500

CODER_MODELS: Dict[str, str] = {
    "7b_q4": "qwen2.5-coder-7b-instruct-q4_k_m.gguf",
    "7b_q8": "qwen2.5-coder-7b-instruct-q8_0.gguf",
    "3b_q8": "qwen2.5-coder-3b-instruct-q8_0.gguf",
    "1.5b_q8": "qwen2.5-coder-1.5b-instruct-q8_0.gguf",
}

CODER_PRESETS: Dict[str, Dict[str, Any]] = {
    "C1_BUGFIX_STRICT": {
        "label": "Preset C1 :: Baiki Ralat & Debug Ketat (7B Q4_K_M)",
        "model": "7b_q4",
        "temperature": 0.12,
        "top_p": 0.80,
        "top_k": 25,
        "repeat_penalty": 1.05,
    },
    "C2_WRITE_CODE": {
        "label": "Preset C2 :: Tulis Kod Python/HTML/CSS/JS Harian (7B Q4_K_M)",
        "model": "7b_q4",
        "temperature": 0.20,
        "top_p": 0.90,
        "top_k": 40,
        "repeat_penalty": 1.05,
    },
    "C3_REFACTOR_PRO": {
        "label": "Preset C3 :: Refactor & Kod Akhir Kualiti Tinggi (7B Q8_0)",
        "model": "7b_q8",
        "temperature": 0.15,
        "top_p": 0.85,
        "top_k": 35,
        "repeat_penalty": 1.05,
    },
    "C4_FAST_HELPER": {
        "label": "Preset C4 :: Ringkasan Log & Semakan Pantas (3B Q8_0)",
        "model": "3b_q8",
        "temperature": 0.20,
        "top_p": 0.88,
        "top_k": 35,
        "repeat_penalty": 1.06,
    },
    "C5_MICRO_ROUTER": {
        "label": "Preset C5 :: Klasifikasi, Routing & Draf Mikro (1.5B Q8_0)",
        "model": "1.5b_q8",
        "temperature": 0.15,
        "top_p": 0.85,
        "top_k": 30,
        "repeat_penalty": 1.06,
    },
}

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", flags=re.IGNORECASE | re.MULTILINE)


# [PENANDA FUNGSI: F24_02_PEMBERSIH_OUTPUT_DAN_PENGESAH_JSON]
def parse_clean_json_payload(raw_text: str) -> Any:
    """Membersihkan pagar markdown dan mengekstrak objek/senarai JSON sah."""
    cleaned = _CODE_FENCE_RE.sub("", str(raw_text or "")).strip()
    try:
        return json.loads(cleaned)
    except Exception:
        pass

    candidates: List[str] = []
    i_obj, j_obj = cleaned.find("{"), cleaned.rfind("}")
    if i_obj != -1 and j_obj > i_obj:
        candidates.append(cleaned[i_obj : j_obj + 1])

    i_arr, j_arr = cleaned.find("["), cleaned.rfind("]")
    if i_arr != -1 and j_arr > i_arr:
        candidates.append(cleaned[i_arr : j_arr + 1])

    for cand in candidates:
        try:
            return json.loads(cand)
        except Exception:
            continue

    raise ValueError(f"Output Coder bukan JSON sah: {cleaned[:280]}")


def _normalize_model_alias(model_alias: str) -> str:
    key = (model_alias or "").strip().lower()
    alias_map = {
        "7b_q4": "7b_q4",
        "coder_7b_fast": "7b_q4",
        "7b_q8": "7b_q8",
        "coder_7b_pro": "7b_q8",
        "3b_q8": "3b_q8",
        "coder_3b": "3b_q8",
        "1.5b_q8": "1.5b_q8",
        "coder_1.5b": "1.5b_q8",
    }
    if key in alias_map:
        return alias_map[key]
    for k, fname in CODER_MODELS.items():
        if key == fname.lower():
            return k
    raise ValueError(
        f"Alias model coder tidak sah: '{model_alias}'. Pilihan: {list(CODER_MODELS.keys())}"
    )


# [PENANDA FUNGSI: F24_03_KELAS_ENJIN_QWEN_CODER_MINI]
class MiniQwenCoderEngine:
    """Enjin Qwen2.5-Coder Multi-Model melalui endpoint /coder_chat pada mini-engine."""

    def __init__(self) -> None:
        self.guard = get_mini_space_guard()
        self.space_id = self.guard.space_id

    def generate_code(
        self,
        *,
        user_prompt: str = "",
        system_prompt: str = "",
        messages: Optional[List[Dict[str, Any]]] = None,
        preset_code: str = "C2_WRITE_CODE",
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        repeat_penalty: Optional[float] = None,
        n_ctx: int = DEFAULT_N_CTX,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        session_id: Optional[str] = None,
        reset_kv: bool = False,
        json_mode: bool = False,
        task_tag: str = "CODER_TASK",
    ) -> Dict[str, Any]:
        """Menghantar tugasan coding ke `/coder_chat` dengan sokongan KV cache ikut `session_id`."""
        clean_user = str(user_prompt or "").strip()
        if not clean_user and not (isinstance(messages, list) and messages):
            raise ValueError("Parameter `user_prompt` atau `messages` diperlukan.")

        preset = CODER_PRESETS.get(preset_code.strip().upper(), CODER_PRESETS["C2_WRITE_CODE"])
        eff_model = _normalize_model_alias(model if model is not None else str(preset["model"]))
        eff_temp = float(temperature) if temperature is not None else float(preset["temperature"])
        eff_top_p = float(top_p) if top_p is not None else float(preset["top_p"])
        eff_top_k = int(top_k) if top_k is not None else int(preset["top_k"])
        eff_rep = float(repeat_penalty) if repeat_penalty is not None else float(preset["repeat_penalty"])
        eff_n_ctx = max(2048, min(32768, int(n_ctx)))
        eff_max_tokens = max(64, min(eff_n_ctx - 512, int(max_tokens)))

        payload: Dict[str, Any] = {
            "model": eff_model,
            "prompt": clean_user,
            "system_prompt": str(system_prompt or "").strip(),
            "temperature": eff_temp,
            "top_p": eff_top_p,
            "top_k": eff_top_k,
            "repeat_penalty": eff_rep,
            "n_ctx": eff_n_ctx,
            "max_tokens": eff_max_tokens,
            "session_id": str(session_id or "").strip(),
            "reset_kv": bool(reset_kv),
            "json_mode": bool(json_mode),
        }
        if isinstance(messages, list) and messages:
            payload["messages"] = messages

        t0 = time.perf_counter()
        raw_res = self.guard.predict_json_endpoint(
            api_name=CODER_API_ENDPOINT,
            payload=payload,
            max_retries=2,
        )
        elapsed_sec = round(time.perf_counter() - t0, 2)

        if not raw_res.get("ok"):
            return {
                "ok": False,
                "task_tag": task_tag,
                "space_id": self.space_id,
                "model_alias": eff_model,
                "model": CODER_MODELS[eff_model],
                "session_id": str(session_id or "").strip(),
                "kv_was_reset": None,
                "text": "",
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "elapsed_sec": elapsed_sec,
                "space_metrics": {},
                "error": raw_res.get("error") or "Ralat panggilan /coder_chat.",
            }

        raw_usage = raw_res.get("usage")
        usage: Dict[str, Any] = raw_usage if isinstance(raw_usage, dict) else {}
        raw_metrics = raw_res.get("metrics")
        s_metrics: Dict[str, Any] = raw_metrics if isinstance(raw_metrics, dict) else {}

        return {
            "ok": True,
            "task_tag": task_tag,
            "space_id": self.space_id,
            "preset_code": preset_code,
            "model_alias": eff_model,
            "model": str(raw_res.get("model") or CODER_MODELS[eff_model]),
            "session_id": str(raw_res.get("session_id") or ""),
            "kv_was_reset": bool(raw_res.get("kv_was_reset", False)),
            "text": str(raw_res.get("text") or ""),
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
        preset_code: str = "C1_BUGFIX_STRICT",
        model: Optional[str] = None,
        n_ctx: int = DEFAULT_N_CTX,
        max_tokens: int = 4096,
        session_id: Optional[str] = None,
        reset_kv: bool = False,
        max_json_retries: int = 2,
        task_tag: str = "CODER_JSON_TASK",
    ) -> Dict[str, Any]:
        """Menjana dan mengesahkan output JSON sah (contoh: tool-call/patch spec)."""
        last_err = ""
        last_raw = ""
        for attempt in range(1, max(1, max_json_retries) + 1):
            prompt_try = user_prompt if attempt == 1 else (
                f"{user_prompt}\n\nCRITICAL: Return ONLY valid JSON without markdown fences or extra text."
            )
            res = self.generate_code(
                user_prompt=prompt_try,
                system_prompt=system_prompt,
                preset_code=preset_code,
                model=model,
                n_ctx=n_ctx,
                max_tokens=max_tokens,
                session_id=session_id,
                reset_kv=reset_kv if attempt == 1 else False,
                json_mode=True,
                task_tag=f"{task_tag}#try{attempt}",
            )
            if not res.get("ok"):
                last_err = str(res.get("error") or "Gagal memanggil model coder.")
                continue

            last_raw = str(res.get("text") or "")
            try:
                parsed = parse_clean_json_payload(last_raw)
                return {**res, "data": parsed, "json_attempts": attempt, "error": None}
            except Exception as exc:
                last_err = str(exc)

        return {
            "ok": False,
            "task_tag": task_tag,
            "space_id": self.space_id,
            "data": None,
            "text": last_raw,
            "error": f"Gagal mengesahkan JSON selepas {max_json_retries} cubaan: {last_err}",
        }

    def check_coder_cache_health(self) -> Dict[str, Any]:
        """Memanggil `/coder_health` untuk menyemak/menyegerak 6 fail coder & embedding."""
        return self.guard.predict_json_endpoint(api_name=CODER_HEALTH_ENDPOINT, payload=None, max_retries=2)

    def get_settings_summary(self) -> Dict[str, Any]:
        return {
            "module": "F24_hf_qwen_coder_engine",
            "space_id": self.space_id,
            "coder_model_repo": CODER_MODEL_REPO,
            "api_endpoint": CODER_API_ENDPOINT,
            "max_concurrent_server_slots": 2,
            "default_n_ctx": DEFAULT_N_CTX,
            "default_max_tokens": DEFAULT_MAX_TOKENS,
            "kv_cache_session_supported": True,
            "hf_token_configured": bool(self.guard.hf_token),
            "available_models": CODER_MODELS,
            "presets": [{"code": k, **v} for k, v in CODER_PRESETS.items()],
        }


# [PENANDA FUNGSI: F24_04_SINGLETON_DAN_HELPER_IMPORT]
_DEFAULT_MINI_CODER: Optional[MiniQwenCoderEngine] = None


def get_mini_coder_engine() -> MiniQwenCoderEngine:
    global _DEFAULT_MINI_CODER
    if _DEFAULT_MINI_CODER is None:
        _DEFAULT_MINI_CODER = MiniQwenCoderEngine()
    return _DEFAULT_MINI_CODER


def coder_7b_fast(
    user_prompt: str,
    system_prompt: str = "",
    session_id: Optional[str] = None,
    reset_kv: bool = False,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> Dict[str, Any]:
    return get_mini_coder_engine().generate_code(
        user_prompt=user_prompt,
        system_prompt=system_prompt,
        preset_code="C2_WRITE_CODE",
        model="7b_q4",
        session_id=session_id,
        reset_kv=reset_kv,
        max_tokens=max_tokens,
        task_tag="CODER_7B_FAST",
    )


def coder_7b_pro(
    user_prompt: str,
    system_prompt: str = "",
    session_id: Optional[str] = None,
    reset_kv: bool = False,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> Dict[str, Any]:
    return get_mini_coder_engine().generate_code(
        user_prompt=user_prompt,
        system_prompt=system_prompt,
        preset_code="C3_REFACTOR_PRO",
        model="7b_q8",
        session_id=session_id,
        reset_kv=reset_kv,
        max_tokens=max_tokens,
        task_tag="CODER_7B_PRO",
    )


def coder_3b_helper(
    user_prompt: str,
    system_prompt: str = "",
    session_id: Optional[str] = None,
    reset_kv: bool = False,
    max_tokens: int = 4096,
) -> Dict[str, Any]:
    return get_mini_coder_engine().generate_code(
        user_prompt=user_prompt,
        system_prompt=system_prompt,
        preset_code="C4_FAST_HELPER",
        model="3b_q8",
        n_ctx=16384,
        session_id=session_id,
        reset_kv=reset_kv,
        max_tokens=max_tokens,
        task_tag="CODER_3B_HELPER",
    )


def coder_15b_micro(
    user_prompt: str,
    system_prompt: str = "",
    session_id: Optional[str] = None,
    reset_kv: bool = False,
    max_tokens: int = 2048,
) -> Dict[str, Any]:
    return get_mini_coder_engine().generate_code(
        user_prompt=user_prompt,
        system_prompt=system_prompt,
        preset_code="C5_MICRO_ROUTER",
        model="1.5b_q8",
        n_ctx=8192,
        session_id=session_id,
        reset_kv=reset_kv,
        max_tokens=max_tokens,
        task_tag="CODER_15B_MICRO",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="F24: Enjin Qwen2.5-Coder Multi-Model (mini-engine)")
    parser.add_argument("--dry-run", action="store_true", help="Papar ringkasan konfigurasi modul F24.")
    args = parser.parse_args()
    print(json.dumps(get_mini_coder_engine().get_settings_summary(), indent=2, ensure_ascii=False))
