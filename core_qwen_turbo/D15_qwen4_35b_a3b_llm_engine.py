#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE - ENJIN TERAS LLM QWEN4-35B-A3B (D15)
# LOKASI: /home/braderdin/studio-stock-engine/core_qwen_turbo/D15_qwen4_35b_a3b_llm_engine.py
# MODEL : Qwen4-35B-A3B-UD-Q4_K_M + Engram Q8_0 (--ple mmap) + Standalone MTP Q8_0 (-md)
# SPACE : braderdin007/qwen-turbo-engine (16 vCPU, 96.86 GiB RAM, ZeroGPU disabled)
# API   : /llm_chat (10 slot selari, 262K total ctx / ~26K per slot, auto-unload 1 jam)
#
# NOTA PENTING RUJUKAN 3 README RASMI UNSLOTH & BENCHMARK LIVE (2026-12-23):
# [1] SENI BINA: 35B MoE (256 experts, 8 routed + 1 shared, 3B aktif/token) + 20.5B
#     Engram + 2B MTP. 40 lapisan hibrid: 10 x (3 Gated DeltaNet + 1 QSA), 1M native ctx.
# [2] ENGRAM Q8_0: Ganti fail 00002-of-00002 (IQ4_NL 11.52 GB, RMSE 0.0758) dengan
#     engram-Q8_0.gguf_file (21.76 GB, RMSE 0.0053 vs BF16, -ot per_layer_token_embd=CPU).
#     Tiada kehilangan parameter (~57B penuh kekal aktif & ketepatan memori jauh lebih tinggi).
# [3] MTP STANDALONE Q8_0: -md MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf (1.91 GiB) dengan
#     --spec-type draft-mtp --spec-draft-n-max 3 -> disahkan 21.73 tok/s decode (+18.7%)
#     dan 67.76 tok/s prefill (+24.6%) pada konfigurasi -c 262144 -np 10.
# [4] AMARAN PRESENCE_PENALTY: README rasmi mengesahkan nilai tinggi (cth: 1.5) boleh
#     mencetuskan 'language mixing' (BM bercampur EN) & sedikit penurunan kualiti.
#     Nilai di bawah dilaras rendah (0.0 - 0.5) supaya BM kekal bersih & semula jadi.
# [5] THINKING CONTROL: Sokong reasoning_effort = 'xhigh' | 'high' | 'low' | 'off'
#     serta preserve_thinking. Untuk tajuk/BM padat, temp 0.20-0.35 lebih kemas drp 0.10.
# ==============================================================================

from __future__ import annotations

import argparse
import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# [PENANDA FUNGSI: D15_01_TETAPAN_LALAI_DAN_PRESET_SAMPLING_QWEN4]
DEFAULT_SPACE_ID = os.getenv("QWEN_TURBO_SPACE_ID", "braderdin007/qwen-turbo-engine")
LLM_MODEL_FILENAME = "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
LLM_API_ENDPOINT = "/llm_chat"

DEFAULT_N_CTX: int = 262144
DEFAULT_MAX_TOKENS: int = 8192
MAX_CONCURRENT_SERVER_SLOTS: int = 10

SAMPLING_PRESETS: Dict[str, Dict[str, Any]] = {
    "Q4_THINKING_OFFICIAL": {
        "label": "Rasmi Qwen4 :: Thinking Mode (Agentic / Kod / Analisis Dalam)",
        "enable_thinking": True,
        "reasoning_effort": "high",
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 0.0,
        "repeat_penalty": 1.0,
    },
    "Q4_NON_THINKING_OFFICIAL": {
        "label": "Rasmi Qwen4 :: Non-Thinking Mode (Pantas / Sembang Am — pp 0.5 elak campur bahasa)",
        "enable_thinking": False,
        "reasoning_effort": "off",
        "temperature": 0.7,
        "top_p": 0.80,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 0.5,
        "repeat_penalty": 1.0,
    },
    "Q4_LOW_050_BALANCED": {
        "label": "Rendah 0.50 :: Seimbang Kreatif & Terkawal",
        "enable_thinking": False,
        "reasoning_effort": "off",
        "temperature": 0.50,
        "top_p": 0.85,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 0.3,
        "repeat_penalty": 1.0,
    },
    "Q4_LOW_035_BM_CLEAN": {
        "label": "Rendah 0.35 :: Terjemahan & Penulisan Bahasa Melayu Kemas",
        "enable_thinking": False,
        "reasoning_effort": "off",
        "temperature": 0.35,
        "top_p": 0.82,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 0.15,
        "repeat_penalty": 1.02,
    },
    "Q4_LOW_020_ANALISIS": {
        "label": "Rendah 0.20 :: Analisis Teknikal, Penapisan & Fakta Ketat",
        "enable_thinking": False,
        "reasoning_effort": "off",
        "temperature": 0.20,
        "top_p": 0.78,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 0.0,
        "repeat_penalty": 1.05,
    },
    "Q4_LOW_010_STRICT_JSON": {
        "label": "Rendah 0.10 :: Ekstrak JSON, Tag & Metadata Sangat Ketat",
        "enable_thinking": False,
        "reasoning_effort": "off",
        "temperature": 0.10,
        "top_p": 0.70,
        "top_k": 16,
        "min_p": 0.0,
        "presence_penalty": 0.0,
        "repeat_penalty": 1.05,
    },
}

DEFAULT_BM_SYSTEM_PROMPT = (
    "Anda ialah pembantu penulisan Bahasa Melayu (Malaysia) yang tepat, natural, "
    "dan profesional. Balas sepenuhnya dalam Bahasa Melayu Malaysia tanpa mencampur "
    "ayat Bahasa Inggeris yang tidak perlu."
)

_THINK_BLOCK_RE = re.compile(r"<think>([\s\S]*?)(?:</think>|$)", flags=re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", flags=re.IGNORECASE | re.MULTILINE)


# [PENANDA FUNGSI: D15_02_KLIEN_SPACE_QWEN_TURBO_DAN_ENV]
def _load_env_token() -> str:
    env_path = PROJECT_ROOT / ".env.local"
    if env_path.exists():
        try:
            for line in env_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
        except Exception:
            pass
    for key in ("SSE_HF_TOKEN", "HF_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        val = os.getenv(key, "").strip()
        if val:
            return val
    return ""


class QwenTurboSpaceClient:
    """Klien thread-safe berdiri sendiri untuk braderdin007/qwen-turbo-engine."""

    def __init__(self, space_id: str = DEFAULT_SPACE_ID) -> None:
        self.space_id = space_id
        self.hf_token = _load_env_token()
        self._lock = threading.Lock()
        self._client: Any = None

    def _get_client(self, force_new: bool = False) -> Any:
        from gradio_client import Client

        with self._lock:
            if force_new or self._client is None:
                kwargs: Dict[str, Any] = {}
                if self.hf_token:
                    kwargs["token"] = self.hf_token
                self._client = Client(self.space_id, **kwargs)
            return self._client

    def call_json_endpoint(
        self,
        *,
        api_name: str,
        payload: Optional[Dict[str, Any]] = None,
        max_retries: int = 2,
    ) -> Dict[str, Any]:
        last_err = ""
        for attempt in range(1, max(1, max_retries) + 1):
            try:
                client = self._get_client(force_new=(attempt > 1))
                if payload is not None:
                    res = client.predict(
                        json.dumps(payload, ensure_ascii=False),
                        api_name=api_name,
                    )
                else:
                    res = client.predict(api_name=api_name)
                if isinstance(res, dict):
                    return res
                if isinstance(res, str):
                    parsed = json.loads(res)
                    if isinstance(parsed, dict):
                        return parsed
                return {"ok": False, "error": f"Respons tidak dijangka dari {api_name}: {type(res).__name__}"}
            except Exception as exc:
                last_err = str(exc)
                if attempt < max_retries:
                    time.sleep(1.5 * attempt)
        return {"ok": False, "error": f"Gagal memanggil {api_name}: {last_err}"}


_SHARED_SPACE_CLIENT: Optional[QwenTurboSpaceClient] = None


def get_qwen_turbo_client() -> QwenTurboSpaceClient:
    global _SHARED_SPACE_CLIENT
    if _SHARED_SPACE_CLIENT is None:
        _SHARED_SPACE_CLIENT = QwenTurboSpaceClient()
    return _SHARED_SPACE_CLIENT


# [PENANDA FUNGSI: D15_03_PEMBERSIH_TEKS_JSON_DAN_METRIK_MTP]
def extract_thinking_and_clean_text(raw_text: str, server_reasoning: str = "") -> Dict[str, str]:
    """Memisahkan blok <think> dan reasoning_content pelayan daripada jawapan akhir."""
    txt = str(raw_text or "")
    thinks = [m.group(1).strip() for m in _THINK_BLOCK_RE.finditer(txt) if m.group(1).strip()]
    if server_reasoning and str(server_reasoning).strip():
        thinks.insert(0, str(server_reasoning).strip())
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

    first_obj, last_obj = cleaned.find("{"), cleaned.rfind("}")
    first_arr, last_arr = cleaned.find("["), cleaned.rfind("]")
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


def build_usage_and_meta(
    *,
    usage: Optional[Dict[str, Any]],
    speed: Optional[Dict[str, Any]],
    metrics: Optional[Dict[str, Any]],
    elapsed_sec: float,
    model_name: str,
    endpoint: str,
    preset_code: str,
) -> Dict[str, Any]:
    """Membina blok `usage` & `meta` gaya F30/F31 yang seragam untuk D15 & D16."""
    u: Dict[str, Any] = usage if isinstance(usage, dict) else {}
    sp: Dict[str, Any] = speed if isinstance(speed, dict) else {}
    m: Dict[str, Any] = metrics if isinstance(metrics, dict) else {}
    raw_snap = m.get("pool_snapshot")
    snap: Dict[str, Any] = raw_snap if isinstance(raw_snap, dict) else {}
    raw_p_det = u.get("prompt_tokens_details")
    p_det: Dict[str, Any] = raw_p_det if isinstance(raw_p_det, dict) else {}

    in_tok = int(u.get("prompt_tokens") or u.get("input_tokens") or sp.get("prompt_n") or 0)
    out_tok = int(u.get("completion_tokens") or u.get("output_tokens") or sp.get("predicted_n") or 0)
    cached_tok = int(p_det.get("cached_tokens") or u.get("cached_tokens") or 0)
    total_tok = int(u.get("total_tokens") or (in_tok + out_tok))

    ram_gib = snap.get("ram_used_gib") or snap.get("ram_used_gb") or 0.0
    ram_pct = snap.get("ram_percent") or snap.get("ram_used_pct") or 0.0

    return {
        "usage": {
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "cached_tokens": cached_tok,
            "total_tokens": total_tok,
        },
        "meta": {
            "provider": "qwen_turbo_local",
            "model": model_name,
            "endpoint": endpoint,
            "preset_code": preset_code,
            "elapsed_s": round(float(elapsed_sec or 0.0), 3),
            "queue_wait_s": round(float(m.get("queue_wait_sec") or 0.0), 3),
            "infer_s": round(float(m.get("infer_sec") or 0.0), 3),
            "prefill_tok_per_sec": sp.get("prompt_tok_per_sec", 0.0),
            "decode_tok_per_sec": sp.get("decode_tok_per_sec", 0.0),
            "mtp_accept_rate_pct": sp.get("mtp_accept_rate_pct", 0.0),
            "ram_used_gib": round(float(ram_gib), 2),
            "ram_percent": round(float(ram_pct), 1),
        },
        "elapsed_s": round(float(elapsed_sec or 0.0), 3),
        "endpoint": endpoint,
    }


def summarize_timings(timings: Dict[str, Any]) -> Dict[str, Any]:
    t = timings if isinstance(timings, dict) else {}
    draft_n = int(t.get("draft_n") or 0)
    draft_acc = int(t.get("draft_n_accepted") or 0)
    accept_pct = round((draft_acc / draft_n) * 100.0, 1) if draft_n > 0 else 0.0
    return {
        "cached_tokens": int(t.get("cache_n") or 0),
        "prompt_tokens_eval": int(t.get("prompt_n") or 0),
        "prompt_tok_per_sec": round(float(t.get("prompt_per_second") or 0.0), 2),
        "decode_tok_per_sec": round(float(t.get("predicted_per_second") or 0.0), 2),
        "predicted_tokens": int(t.get("predicted_n") or 0),
        "draft_n": draft_n,
        "draft_n_accepted": draft_acc,
        "mtp_accept_rate_pct": accept_pct,
    }


def resolve_sampling_config(
    *,
    preset_code: str = "Q4_NON_THINKING_OFFICIAL",
    temperature: Optional[float] = None,
    top_p: Optional[float] = None,
    top_k: Optional[int] = None,
    min_p: Optional[float] = None,
    presence_penalty: Optional[float] = None,
    repeat_penalty: Optional[float] = None,
    enable_thinking: Optional[bool] = None,
    no_thinking: Optional[bool] = None,
    reasoning_effort: Optional[str] = None,
) -> Dict[str, Any]:
    key = (preset_code or "Q4_NON_THINKING_OFFICIAL").strip().upper()
    preset = SAMPLING_PRESETS.get(key, SAMPLING_PRESETS["Q4_NON_THINKING_OFFICIAL"])

    if no_thinking is not None:
        eff_think = not bool(no_thinking)
    elif enable_thinking is not None:
        eff_think = bool(enable_thinking)
    else:
        eff_think = bool(preset["enable_thinking"])

    if reasoning_effort is not None and str(reasoning_effort).strip():
        eff_effort = str(reasoning_effort).strip().lower()
        if eff_effort == "off":
            eff_think = False
    else:
        eff_effort = str(preset["reasoning_effort"]) if eff_think else "off"

    return {
        "preset_code": key if key in SAMPLING_PRESETS else "Q4_NON_THINKING_OFFICIAL",
        "enable_thinking": eff_think,
        "reasoning_effort": eff_effort,
        "temperature": float(temperature) if temperature is not None else float(preset["temperature"]),
        "top_p": float(top_p) if top_p is not None else float(preset["top_p"]),
        "top_k": int(top_k) if top_k is not None else int(preset["top_k"]),
        "min_p": float(min_p) if min_p is not None else float(preset["min_p"]),
        "presence_penalty": float(presence_penalty) if presence_penalty is not None else float(preset["presence_penalty"]),
        "repeat_penalty": float(repeat_penalty) if repeat_penalty is not None else float(preset["repeat_penalty"]),
    }


# [PENANDA FUNGSI: D15_04_KELAS_ENJIN_QWEN4_LLM]
class Qwen4LLMEngine:
    """Enjin LLM Qwen4-35B-A3B-UD-Q4_K_M + Engram Q8_0 + MTP."""

    def __init__(self, space_id: str = DEFAULT_SPACE_ID) -> None:
        self.client = get_qwen_turbo_client() if space_id == DEFAULT_SPACE_ID else QwenTurboSpaceClient(space_id)
        self.space_id = self.client.space_id

    def _execute_chat(
        self,
        *,
        payload_core: Dict[str, Any],
        preset_code: str = "Q4_NON_THINKING_OFFICIAL",
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        min_p: Optional[float] = None,
        presence_penalty: Optional[float] = None,
        repeat_penalty: Optional[float] = None,
        n_ctx: int = DEFAULT_N_CTX,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        enable_thinking: Optional[bool] = None,
        no_thinking: Optional[bool] = None,
        reasoning_effort: Optional[str] = None,
        preserve_thinking: bool = True,
        json_mode: bool = False,
        strip_think: bool = False,
        task_tag: str = "QWEN4_LLM_TASK",
        max_retries: int = 2,
    ) -> Dict[str, Any]:
        cfg = resolve_sampling_config(
            preset_code=preset_code,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            presence_penalty=presence_penalty,
            repeat_penalty=repeat_penalty,
            enable_thinking=enable_thinking,
            no_thinking=no_thinking,
            reasoning_effort=reasoning_effort,
        )

        payload: Dict[str, Any] = {
            **payload_core,
            "temperature": cfg["temperature"],
            "top_p": cfg["top_p"],
            "top_k": cfg["top_k"],
            "min_p": cfg["min_p"],
            "presence_penalty": cfg["presence_penalty"],
            "repeat_penalty": cfg["repeat_penalty"],
            "n_ctx": int(n_ctx),
            "max_tokens": int(max_tokens),
            "enable_thinking": cfg["enable_thinking"],
            "reasoning_effort": cfg["reasoning_effort"],
            "preserve_thinking": bool(preserve_thinking),
            "json_mode": bool(json_mode),
            "strip_think": bool(strip_think),
        }

        t0 = time.perf_counter()
        raw_res = self.client.call_json_endpoint(
            api_name=LLM_API_ENDPOINT,
            payload=payload,
            max_retries=max_retries,
        )
        elapsed_sec = round(time.perf_counter() - t0, 2)

        if not raw_res.get("ok"):
            return {
                "ok": False,
                "task_tag": task_tag,
                "space_id": self.space_id,
                "model": LLM_MODEL_FILENAME,
                "preset_code": cfg["preset_code"],
                "reasoning_effort": cfg["reasoning_effort"],
                "text": "",
                "thinking_text": "",
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "elapsed_sec": elapsed_sec,
                "speed_summary": {},
                "space_metrics": {},
                "error": raw_res.get("error") or "Ralat panggilan /llm_chat.",
            }

        split_out = extract_thinking_and_clean_text(
            raw_res.get("text") or "",
            server_reasoning=raw_res.get("reasoning_content") or "",
        )
        raw_usage = raw_res.get("usage")
        usage: Dict[str, Any] = raw_usage if isinstance(raw_usage, dict) else {}
        raw_timings = raw_res.get("timings")
        timings: Dict[str, Any] = raw_timings if isinstance(raw_timings, dict) else {}
        raw_metrics = raw_res.get("metrics")
        s_metrics: Dict[str, Any] = raw_metrics if isinstance(raw_metrics, dict) else {}

        speed_info = summarize_timings(timings)
        f30_block = build_usage_and_meta(
            usage=usage,
            speed=speed_info,
            metrics=s_metrics,
            elapsed_sec=elapsed_sec,
            model_name=LLM_MODEL_FILENAME,
            endpoint=LLM_API_ENDPOINT,
            preset_code=cfg["preset_code"],
        )

        return {
            "ok": True,
            "task_tag": task_tag,
            "space_id": self.space_id,
            "model": LLM_MODEL_FILENAME,
            "preset_code": cfg["preset_code"],
            "temperature_used": cfg["temperature"],
            "enable_thinking": cfg["enable_thinking"],
            "reasoning_effort": raw_res.get("reasoning_effort", cfg["reasoning_effort"]),
            "text": split_out["clean_text"],
            "thinking_text": split_out["thinking_text"],
            "usage": f30_block["usage"],
            "meta": f30_block["meta"],
            "elapsed_s": f30_block["elapsed_s"],
            "endpoint": f30_block["endpoint"],
            "prompt_tokens": f30_block["usage"]["input_tokens"],
            "completion_tokens": f30_block["usage"]["output_tokens"],
            "elapsed_sec": elapsed_sec,
            "speed_summary": speed_info,
            "timings_raw": timings,
            "space_metrics": s_metrics,
            "error": None,
        }

    def generate_stateless(
        self,
        *,
        user_prompt: str,
        system_prompt: str = "",
        preset_code: str = "Q4_NON_THINKING_OFFICIAL",
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        min_p: Optional[float] = None,
        presence_penalty: Optional[float] = None,
        repeat_penalty: Optional[float] = None,
        n_ctx: int = DEFAULT_N_CTX,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        enable_thinking: Optional[bool] = None,
        no_thinking: Optional[bool] = None,
        reasoning_effort: Optional[str] = None,
        json_mode: bool = False,
        task_tag: str = "QWEN4_LLM_TASK",
    ) -> Dict[str, Any]:
        clean_user = str(user_prompt or "").strip()
        if not clean_user:
            raise ValueError("Parameter `user_prompt` tidak boleh kosong.")
        return self._execute_chat(
            payload_core={
                "prompt": clean_user,
                "system_prompt": str(system_prompt or "").strip(),
            },
            preset_code=preset_code,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            presence_penalty=presence_penalty,
            repeat_penalty=repeat_penalty,
            n_ctx=n_ctx,
            max_tokens=max_tokens,
            enable_thinking=enable_thinking,
            no_thinking=no_thinking,
            reasoning_effort=reasoning_effort,
            preserve_thinking=False,
            json_mode=json_mode,
            task_tag=task_tag,
        )

    def generate_messages(
        self,
        *,
        messages: List[Dict[str, Any]],
        preset_code: str = "Q4_THINKING_OFFICIAL",
        temperature: Optional[float] = None,
        n_ctx: int = DEFAULT_N_CTX,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        reasoning_effort: Optional[str] = None,
        preserve_thinking: bool = True,
        json_mode: bool = False,
        task_tag: str = "QWEN4_MULTI_TURN",
    ) -> Dict[str, Any]:
        if not isinstance(messages, list) or not messages:
            raise ValueError("Parameter `messages` mesti berupa senarai tidak kosong.")
        return self._execute_chat(
            payload_core={"messages": messages},
            preset_code=preset_code,
            temperature=temperature,
            n_ctx=n_ctx,
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
            preserve_thinking=preserve_thinking,
            json_mode=json_mode,
            task_tag=task_tag,
        )

    def generate_json_strict(
        self,
        *,
        user_prompt: str,
        system_prompt: str = "",
        preset_code: str = "Q4_LOW_010_STRICT_JSON",
        n_ctx: int = DEFAULT_N_CTX,
        max_tokens: int = 4096,
        enable_thinking: bool = False,
        max_json_retries: int = 2,
        task_tag: str = "QWEN4_JSON_TASK",
    ) -> Dict[str, Any]:
        last_err = ""
        last_raw = ""
        for attempt in range(1, max(1, max_json_retries) + 1):
            p_try = user_prompt if attempt == 1 else (
                f"{user_prompt}\n\nCRITICAL: Return ONLY valid JSON with no markdown fences or extra text."
            )
            res = self.generate_stateless(
                user_prompt=p_try,
                system_prompt=system_prompt,
                preset_code=preset_code,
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
                return {
                    **res,
                    "data": parse_clean_json_payload(last_raw),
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

    def translate_or_rewrite_bm(
        self,
        *,
        user_prompt: str,
        system_prompt: str = DEFAULT_BM_SYSTEM_PROMPT,
        preset_code: str = "Q4_LOW_035_BM_CLEAN",
        max_tokens: int = 4096,
        enable_thinking: bool = False,
        task_tag: str = "QWEN4_BM_TASK",
    ) -> Dict[str, Any]:
        return self.generate_stateless(
            user_prompt=user_prompt,
            system_prompt=system_prompt,
            preset_code=preset_code,
            max_tokens=max_tokens,
            enable_thinking=enable_thinking,
            task_tag=task_tag,
        )

    def get_health(self) -> Dict[str, Any]:
        return self.client.call_json_endpoint(api_name="/health", max_retries=1)

    def unload_idle(self) -> Dict[str, Any]:
        return self.client.call_json_endpoint(api_name="/unload", max_retries=1)

    def get_settings_summary(self) -> Dict[str, Any]:
        return {
            "module": "D15_qwen4_35b_a3b_llm_engine",
            "space_id": self.space_id,
            "model_file": LLM_MODEL_FILENAME,
            "api_endpoint": LLM_API_ENDPOINT,
            "max_concurrent_server_slots": MAX_CONCURRENT_SERVER_SLOTS,
            "default_n_ctx": DEFAULT_N_CTX,
            "default_max_tokens": DEFAULT_MAX_TOKENS,
            "hf_token_configured": bool(self.client.hf_token),
            "sampling_presets": [{"code": k, **v} for k, v in SAMPLING_PRESETS.items()],
        }


# [PENANDA FUNGSI: D15_05_SINGLETON_DAN_HELPER_IMPORT]
_DEFAULT_QWEN4_LLM: Optional[Qwen4LLMEngine] = None


def get_qwen4_llm_engine() -> Qwen4LLMEngine:
    global _DEFAULT_QWEN4_LLM
    if _DEFAULT_QWEN4_LLM is None:
        _DEFAULT_QWEN4_LLM = Qwen4LLMEngine()
    return _DEFAULT_QWEN4_LLM


def qwen4_llm_generate(
    user_prompt: str,
    system_prompt: str = "",
    preset_code: str = "Q4_NON_THINKING_OFFICIAL",
    max_tokens: int = DEFAULT_MAX_TOKENS,
    enable_thinking: Optional[bool] = None,
    task_tag: str = "QWEN4_LLM_TASK",
) -> Dict[str, Any]:
    return get_qwen4_llm_engine().generate_stateless(
        user_prompt=user_prompt,
        system_prompt=system_prompt,
        preset_code=preset_code,
        max_tokens=max_tokens,
        enable_thinking=enable_thinking,
        task_tag=task_tag,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="D15: Enjin LLM Qwen4-35B-A3B (qwen-turbo-engine)")
    parser.add_argument("--dry-run", action="store_true", help="Papar ringkasan konfigurasi modul D15.")
    parser.add_argument("--health", action="store_true", help="Semak status hidup Space qwen-turbo-engine.")
    args = parser.parse_args()
    eng = get_qwen4_llm_engine()
    if args.health:
        print(json.dumps(eng.get_health(), indent=2, ensure_ascii=False))
    else:
        print(json.dumps(eng.get_settings_summary(), indent=2, ensure_ascii=False))
