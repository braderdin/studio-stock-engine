#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE - MODUL PENGIMPORT UTAMA LLM HF SPACE (A13)
# LOKASI: /home/braderdin/studio-stock-engine/core/A13_hf_qwen35_llm_engine.py
# SPACE : braderdin007/mini-engine (16 vCPU + 98 GB RAM | 10x Concurrent CPU)
# MODEL : Qwen3.5-4B-UD-Q4_K_XL.gguf (Text-Only Stateless Inference Engine)
#
# RUJUKAN SPESIFIKASI & POLISI INFERENS STATELESS:
# - Context Window     : n_ctx = 16,384 tokens (boleh dilaras oleh fail pengimport)
# - Max Output Tokens  : max_tokens = 12,288 tokens (boleh dilaras oleh fail pengimport)
# - Mod Penaakulan     : Menyokong mod Thinking penuh (`enable_thinking=True`) &
#                        pilihan `no_thinking` (`enable_thinking=False` / `no_thinking=True`)
# - Polisi Sesi Ketat  : 1 Tugasan = 1 Panggilan terasing (tanpa sejarah chat)
# - Pengesahan Token   : Membaca `SSE_HF_TOKEN` dari `.env.local` (lokal WSL)
#                        atau GitHub Secrets (`os.environ`) di GitHub Actions
# - 6 Tetapan Penalaan :
#   1. M1_JSON_METADATA   -> temp=0.18 | top_p=0.75 | top_k=20 | repeat_penalty=1.12
#   2. M2_ANALISIS_TEPAT  -> temp=0.24 | top_p=0.78 | top_k=22 | repeat_penalty=1.14
#   3. M3_FAKTA_KETAT     -> temp=0.30 | top_p=0.80 | top_k=25 | repeat_penalty=1.15
#   4. M4_ULASAN_SEIMBANG -> temp=0.38 | top_p=0.84 | top_k=30 | repeat_penalty=1.16
#   5. M5_SEMBANG_KOMUNITI-> temp=0.45 | top_p=0.86 | top_k=35 | repeat_penalty=1.15
#   6. M6_KREATIF_INSPIRASI-> temp=0.52 | top_p=0.88 | top_k=40 | repeat_penalty=1.16
# ==============================================================================

import argparse
import importlib
import inspect
import json
import os
import random
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, cast

from dotenv import dotenv_values

PROJECT_ROOT = Path("/home/braderdin/studio-stock-engine")
DEFAULT_ENV_LOCAL = PROJECT_ROOT / ".env.local"
DEFAULT_PROMPTS_DIR = PROJECT_ROOT / "prompts"

# [PENANDA FUNGSI: A13_01_TETAPAN_TERAS_HF_LLM_16K_12K]
DEFAULT_MINI_ENGINE_SPACE_ID: str = "braderdin007/mini-engine"
DEFAULT_MINI_ENGINE_MODEL_REPO: str = "braderdin007/qwen3.5-4b-vlm-gguf"
DEFAULT_MINI_ENGINE_LLM_FILE: str = "Qwen3.5-4B-UD-Q4_K_XL.gguf"

A13_DEFAULT_N_CTX: int = int(os.getenv("SSE_HF_LLM_N_CTX", "16384"))
A13_DEFAULT_MAX_TOKENS: int = int(os.getenv("SSE_HF_LLM_MAX_TOKENS", "12288"))
A13_ENABLE_THINKING_DEFAULT: bool = True
A13_MAX_RETRIES: int = 2
A13_RETRY_BACKOFF_SEC: float = 2.0
A13_QUEUE_WAIT_TIMEOUT_SEC: float = float(os.getenv("SSE_HF_QUEUE_TIMEOUT_SEC", "900.0"))


def _now_ts() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _log_step(tag: str, message: str) -> None:
    print(f"[{_now_ts()}] [{tag}] {message}", flush=True)


def _read_local_env_fallback(env_path: Path = DEFAULT_ENV_LOCAL) -> Dict[str, str]:
    """Membaca .env.local secara ringan tanpa mengubah os.environ global."""
    if not env_path.exists():
        return {}
    raw = dotenv_values(env_path)
    return {str(k).strip(): str(v).strip() for k, v in raw.items() if k and v is not None}


def _get_env_or_local(key: str, env_cache: Dict[str, str], default: str = "") -> str:
    val = os.getenv(key, "").strip()
    if val:
        return val
    return env_cache.get(key, default).strip()


def resolve_hf_space_credentials(env_path: Path = DEFAULT_ENV_LOCAL) -> Tuple[str, str, str]:
    """
    Mengesan `space_id`, `hf_token`, dan sumber token (`GITHUB_SECRET` vs `ENV_LOCAL`).
    """
    env_cache = _read_local_env_fallback(env_path)
    space_id = _get_env_or_local("SSE_MINI_ENGINE_SPACE_ID", env_cache, DEFAULT_MINI_ENGINE_SPACE_ID)

    is_gh = os.getenv("GITHUB_ACTIONS", "").lower() == "true"
    for key_name in ("SSE_HF_TOKEN", "HF_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        env_val = os.getenv(key_name, "").strip()
        if env_val:
            src_label = f"GITHUB_SECRET:{key_name}" if is_gh else f"OS_ENV:{key_name}"
            return space_id, env_val, src_label

    for key_name in ("SSE_HF_TOKEN", "HF_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        local_val = env_cache.get(key_name, "").strip()
        if local_val:
            return space_id, local_val, f"ENV_LOCAL:{key_name}"

    return space_id, "", "MISSING_TOKEN"


# [PENANDA FUNGSI: A13_02_ENAM_MOOD_PENALAAN_STABIL]
A13_6_MOOD_PRESETS: List[Dict[str, Any]] = [
    {
        "code": "M1_JSON_METADATA",
        "label": "Mood 1 :: Ekstrak JSON, Tag & Metadata Ketat",
        "temperature": 0.18,
        "top_p": 0.75,
        "top_k": 20,
        "repeat_penalty": 1.12,
        "enable_thinking": True,
    },
    {
        "code": "M2_ANALISIS_TEPAT",
        "label": "Mood 2 :: Analisis Teknikal, Penapisan & Rumusan OCR",
        "temperature": 0.24,
        "top_p": 0.78,
        "top_k": 22,
        "repeat_penalty": 1.14,
        "enable_thinking": True,
    },
    {
        "code": "M3_FAKTA_KETAT",
        "label": "Mood 3 :: Fakta & Pemerhatian Objektif",
        "temperature": 0.30,
        "top_p": 0.80,
        "top_k": 25,
        "repeat_penalty": 1.15,
        "enable_thinking": True,
    },
    {
        "code": "M4_ULASAN_SEIMBANG",
        "label": "Mood 4 :: Ulasan Seimbang & Kurator",
        "temperature": 0.38,
        "top_p": 0.84,
        "top_k": 30,
        "repeat_penalty": 1.16,
        "enable_thinking": True,
    },
    {
        "code": "M5_SEMBANG_KOMUNITI",
        "label": "Mood 5 :: Gaya Penceritaan Santai & Mesra",
        "temperature": 0.45,
        "top_p": 0.86,
        "top_k": 35,
        "repeat_penalty": 1.15,
        "enable_thinking": True,
    },
    {
        "code": "M6_KREATIF_INSPIRASI",
        "label": "Mood 6 :: Penjanaan Konsep & Prompt Visual Kreatif",
        "temperature": 0.52,
        "top_p": 0.88,
        "top_k": 40,
        "repeat_penalty": 1.16,
        "enable_thinking": True,
    },
]

A13_MOOD_MAP: Dict[str, Dict[str, Any]] = {m["code"]: m for m in A13_6_MOOD_PRESETS}


# [PENANDA FUNGSI: A13_03_PEMBERSIH_THINKING_DAN_PROMPT_HELPER]
def strip_thinking_block(raw_text: str) -> str:
    """Membuang blok penaakulan `<think>...</think>` dan mengekalkan jawapan akhir sahaja."""
    txt = raw_text or ""
    if "</think>" in txt.lower():
        txt = re.split(r"</think>", txt, flags=re.IGNORECASE)[-1]
    txt = re.sub(r"<think>[\s\S]*?(?:</think>|$)", "", txt, flags=re.IGNORECASE)
    return txt.strip()


def extract_thinking_block(raw_text: str) -> str:
    """Mengekstrak kandungan dalaman `<think>...</think>` jika fail pengimport ingin menyimpannya."""
    txt = raw_text or ""
    m = re.search(r"<think>([\s\S]*?)(?:</think>|$)", txt, flags=re.IGNORECASE)
    if m:
        return m.group(1).strip()
    if "</think>" in txt.lower():
        return re.split(r"</think>", txt, flags=re.IGNORECASE)[0].strip()
    return ""


def load_prompt_template(filename: str, prompts_dir: Path = DEFAULT_PROMPTS_DIR) -> str:
    """Membaca fail templat prompt daripada direktori templat yang diminta."""
    target = prompts_dir / filename
    if not target.exists():
        raise FileNotFoundError(f"Fail prompt tidak ditemui: {target}")
    return target.read_text(encoding="utf-8").strip()


def clean_generated_line(text: str) -> str:
    """Membuang tanda petik pembuka/penutup berlebihan dan ruang kosong berganda."""
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    while len(cleaned) >= 2 and cleaned[0] in ('"', "'", "“") and cleaned[-1] in ('"', "'", "”"):
        cleaned = cleaned[1:-1].strip()
    return cleaned.lstrip('"').lstrip("'").strip()


def parse_json_response(text: str) -> Optional[Any]:
    """Mengekstrak dan menghurai blok JSON daripada output bersih LLM."""
    cleaned = strip_thinking_block(text)
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    obj_match = re.search(r"\{[\s\S]*\}", cleaned)
    if obj_match:
        try:
            return json.loads(obj_match.group(0))
        except json.JSONDecodeError:
            pass

    arr_match = re.search(r"\[[\s\S]*\]", cleaned)
    if arr_match:
        try:
            return json.loads(arr_match.group(0))
        except json.JSONDecodeError:
            pass
    return None


def _apply_thinking_directives(
    system_prompt: str,
    user_prompt: str,
    use_thinking: bool,
) -> Tuple[str, str]:
    """Menyelaras arahan mod Thinking penuh atau `/no_think` mengikut pilihan fail pengimport."""
    sys_clean = system_prompt.strip()
    usr_clean = user_prompt.strip()
    if use_thinking:
        sys_clean = re.sub(r"(?im)^\s*/no_think\s*", "", sys_clean).strip()
        usr_clean = re.sub(r"(?im)^\s*/no_think\s*", "", usr_clean).strip()
        return sys_clean, usr_clean

    if "/no_think" not in sys_clean.lower():
        sys_clean = f"/no_think\n{sys_clean}" if sys_clean else "/no_think"
    if "/no_think" not in usr_clean.lower():
        usr_clean = f"{usr_clean}\n/no_think" if usr_clean else "/no_think"
    return sys_clean, usr_clean


# [PENANDA FUNGSI: A13_04_KELAS_ENJIN_HF_LLM_STATELESS]
class StudioHFQwen35LLMEngine:
    """
    Enjin pengimport utama A13 untuk inferens teks Qwen3.5-4B-UD-Q4_K_XL
    di atas Hugging Face Space `braderdin007/mini-engine` (16 vCPU + 98 GB RAM).
    Polisi Ketat: 1 Tugasan = 1 Panggilan terasing tanpa sejarah chat.
    """

    def __init__(self, env_local_path: Path = DEFAULT_ENV_LOCAL) -> None:
        self.env_local_path = env_local_path
        space_id, hf_token, token_source = resolve_hf_space_credentials(env_local_path)
        self.space_id: str = space_id
        self.hf_token: str = hf_token
        self.token_source: str = token_source
        self._total_calls: int = 0

    def get_mood(self, mood_code: str = "", exclude_code: str = "") -> Dict[str, Any]:
        """Memilih tetapan mood mengikut kod tepat atau rawak terkawal."""
        key = (mood_code or "").strip().upper()
        if key in A13_MOOD_MAP:
            return dict(A13_MOOD_MAP[key])
        pool = [m for m in A13_6_MOOD_PRESETS if m["code"] != exclude_code] or A13_6_MOOD_PRESETS
        return dict(random.choice(pool))

    def get_settings_summary(self) -> Dict[str, Any]:
        """Memulangkan ringkasan konfigurasi aktif untuk rujukan enjin & dry-run."""
        return {
            "module": "A13_hf_qwen35_llm_engine",
            "space_id": self.space_id,
            "model_repo": DEFAULT_MINI_ENGINE_MODEL_REPO,
            "model_file": DEFAULT_MINI_ENGINE_LLM_FILE,
            "api_endpoint": "/llm_chat",
            "default_n_ctx": A13_DEFAULT_N_CTX,
            "default_max_tokens": A13_DEFAULT_MAX_TOKENS,
            "default_enable_thinking": A13_ENABLE_THINKING_DEFAULT,
            "stateless_single_turn_isolated": True,
            "hf_token_configured": bool(self.hf_token),
            "hf_token_source": self.token_source,
            "mood_presets": [
                {
                    "code": m["code"],
                    "label": m["label"],
                    "temperature": m["temperature"],
                    "top_p": m["top_p"],
                    "top_k": m["top_k"],
                    "repeat_penalty": m["repeat_penalty"],
                }
                for m in A13_6_MOOD_PRESETS
            ],
        }

    def create_space_client(self) -> Any:
        """Membina klien Gradio yang disahkan menggunakan `SSE_HF_TOKEN`."""
        if not self.hf_token:
            raise RuntimeError(
                "SSE_HF_TOKEN tidak ditemui dalam .env.local atau GitHub Secrets. "
                "Sila pastikan SSE_HF_TOKEN dikonfigurasikan sebelum memanggil braderdin007/mini-engine."
            )
        gc_mod: Any = importlib.import_module("gradio_client")
        Client: Any = getattr(gc_mod, "Client")
        sig = inspect.signature(Client.__init__).parameters
        kw: Dict[str, Any] = {}
        if "httpx_kwargs" in sig:
            kw["httpx_kwargs"] = {"timeout": A13_QUEUE_WAIT_TIMEOUT_SEC}
        if "token" in sig:
            return Client(self.space_id, token=self.hf_token, **kw)
        if "hf_token" in sig:
            return Client(self.space_id, hf_token=self.hf_token, **kw)
        return Client(self.space_id, **kw)

    def check_space_health(self) -> Dict[str, Any]:
        """Menyemak kesihatan nod HF Space `braderdin007/mini-engine`."""
        t0 = time.perf_counter()
        _log_step("A13-HEALTH", f"Menyemak status HF Space {self.space_id}...")
        try:
            client = self.create_space_client()
            raw = client.predict(api_name="/health")
            if isinstance(raw, str):
                try:
                    raw = json.loads(raw)
                except Exception:
                    pass
            elapsed = round(time.perf_counter() - t0, 2)
            _log_step("A13-HEALTH", f"Selesai semakan kesihatan ({elapsed:.2f}s)")
            return {
                "ok": True,
                "space_id": self.space_id,
                "elapsed_sec": elapsed,
                "telemetry": raw,
                "error": None,
            }
        except Exception as exc:
            elapsed = round(time.perf_counter() - t0, 2)
            _log_step("A13-HEALTH", f"Gagal semakan kesihatan ({elapsed:.2f}s): {exc}")
            return {
                "ok": False,
                "space_id": self.space_id,
                "elapsed_sec": elapsed,
                "telemetry": None,
                "error": str(exc),
            }

    def unload_remote_ram(self) -> Dict[str, Any]:
        """Menghantar arahan nyahmuat pekerja melahu dari RAM Space (cache disk kekal)."""
        t0 = time.perf_counter()
        _log_step("A13-UNLOAD", f"Menghantar arahan nyahmuat RAM melahu ke {self.space_id}...")
        try:
            client = self.create_space_client()
            raw = client.predict(api_name="/unload")
            if isinstance(raw, str):
                try:
                    raw = json.loads(raw)
                except Exception:
                    pass
            elapsed = round(time.perf_counter() - t0, 2)
            _log_step("A13-UNLOAD", f"Selesai nyahmuat RAM ({elapsed:.2f}s)")
            return {"ok": True, "space_id": self.space_id, "elapsed_sec": elapsed, "telemetry": raw, "error": None}
        except Exception as exc:
            elapsed = round(time.perf_counter() - t0, 2)
            return {"ok": False, "space_id": self.space_id, "elapsed_sec": elapsed, "telemetry": None, "error": str(exc)}

    def generate_stateless(
        self,
        *,
        user_prompt: str,
        system_prompt: str = "",
        mood: Optional[Dict[str, Any]] = None,
        mood_code: str = "M3_FAKTA_KETAT",
        n_ctx: int = A13_DEFAULT_N_CTX,
        max_tokens: int = A13_DEFAULT_MAX_TOKENS,
        enable_thinking: Optional[bool] = None,
        no_thinking: Optional[bool] = None,
        temperature_override: Optional[float] = None,
        top_p_override: Optional[float] = None,
        top_k_override: Optional[int] = None,
        repeat_penalty_override: Optional[float] = None,
        json_mode: bool = False,
        parse_json: bool = False,
        task_tag: str = "LLM_TASK",
    ) -> Dict[str, Any]:
        """
        Menjalankan 1 tugasan teks terasing (tanpa sejarah chat) di HF Space `braderdin007/mini-engine`.
        Fail pengimport boleh melaraskan `n_ctx` (lalai 16384), `max_tokens` (lalai 12288),
        serta memilih mod Thinking penuh (`enable_thinking=True`) atau `no_thinking=True`.
        """
        t_total = time.perf_counter()
        call_seq = self._total_calls + 1
        step_prefix = f"A13-LLM#{call_seq}:{task_tag}"

        # Langkah 1: Penyediaan parameter Mood, konteks 16K/12K, & mod Thinking/no_thinking
        t_s1 = time.perf_counter()
        _log_step(step_prefix, "Langkah 1/3 :: Menyelaras parameter Mood, n_ctx, max_tokens & mod Thinking...")

        active_mood = dict(mood) if mood is not None else self.get_mood(mood_code=mood_code)
        if no_thinking is not None:
            use_thinking = not bool(no_thinking)
        elif enable_thinking is not None:
            use_thinking = bool(enable_thinking)
        else:
            use_thinking = bool(active_mood.get("enable_thinking", A13_ENABLE_THINKING_DEFAULT))

        temp_val = (
            float(temperature_override)
            if temperature_override is not None
            else float(active_mood["temperature"])
        )
        top_p_val = float(top_p_override) if top_p_override is not None else float(active_mood["top_p"])
        top_k_val = int(top_k_override) if top_k_override is not None else int(active_mood["top_k"])
        rep_pen_val = (
            float(repeat_penalty_override)
            if repeat_penalty_override is not None
            else float(active_mood["repeat_penalty"])
        )
        eff_n_ctx = max(1024, int(n_ctx))
        eff_max_tokens = max(64, int(max_tokens))

        sys_final, usr_final = _apply_thinking_directives(system_prompt, user_prompt, use_thinking)
        payload_dict: Dict[str, Any] = {
            "mode": "LLM",
            "system_prompt": sys_final,
            "prompt": usr_final,
            "temperature": temp_val,
            "top_p": top_p_val,
            "top_k": top_k_val,
            "repeat_penalty": rep_pen_val,
            "n_ctx": eff_n_ctx,
            "max_tokens": eff_max_tokens,
            "enable_thinking": use_thinking,
            "strip_think": False,
            "json_mode": bool(json_mode),
        }
        payload_json = json.dumps(payload_dict, ensure_ascii=False)
        s1_sec = round(time.perf_counter() - t_s1, 3)
        _log_step(
            step_prefix,
            f"Langkah 1/3 siap ({s1_sec:.3f}s) | Mood={active_mood['code']} | "
            f"n_ctx={eff_n_ctx} | max_tokens={eff_max_tokens} | thinking={use_thinking}",
        )

        # Langkah 2: Panggilan terasing ke /llm_chat pada braderdin007/mini-engine
        t_s2 = time.perf_counter()
        _log_step(step_prefix, f"Langkah 2/3 :: Menghantar tugasan terasing ke {self.space_id} (/llm_chat)...")

        last_err: Optional[str] = None
        raw_result: Any = None
        for attempt in range(1, A13_MAX_RETRIES + 2):
            try:
                client = self.create_space_client()
                raw_result = client.predict(payload_json, api_name="/llm_chat")
                if isinstance(raw_result, str):
                    try:
                        raw_result = json.loads(raw_result)
                    except Exception:
                        pass
                if isinstance(raw_result, dict) and raw_result.get("ok") is True:
                    last_err = None
                    break
                err_msg = (
                    str(raw_result.get("error"))
                    if isinstance(raw_result, dict)
                    else f"Respons tidak sah daripada Space: {str(raw_result)[:300]}"
                )
                last_err = err_msg
            except Exception as exc:
                last_err = str(exc)

            if attempt <= A13_MAX_RETRIES:
                _log_step(step_prefix, f"Percubaan {attempt} gagal ({last_err}); mencuba semula dalam {A13_RETRY_BACKOFF_SEC}s...")
                time.sleep(A13_RETRY_BACKOFF_SEC * attempt)

        s2_sec = round(time.perf_counter() - t_s2, 2)
        if last_err is not None or not isinstance(raw_result, dict):
            total_fail_sec = round(time.perf_counter() - t_total, 2)
            _log_step(step_prefix, f"Langkah 2/3 GAGAL ({s2_sec:.2f}s | jumlah {total_fail_sec:.2f}s): {last_err}")
            return {
                "ok": False,
                "text": "",
                "thinking_text": "",
                "raw_text": "",
                "parsed_json": None,
                "mood_code": str(active_mood["code"]),
                "temperature": temp_val,
                "n_ctx": eff_n_ctx,
                "max_tokens": eff_max_tokens,
                "enable_thinking": use_thinking,
                "elapsed_sec": total_fail_sec,
                "space_id": self.space_id,
                "error": last_err or "Ralat tidak diketahui semasa inferens HF Space LLM.",
            }

        space_metrics = cast(Dict[str, Any], raw_result.get("metrics") or {})
        _log_step(
            step_prefix,
            f"Langkah 2/3 siap ({s2_sec:.2f}s) | Space slot={space_metrics.get('slot_id')} | "
            f"queue_wait={space_metrics.get('queue_wait_sec', 0.0)}s | infer={space_metrics.get('infer_sec', 0.0)}s",
        )

        # Langkah 3: Pembersihan blok <think> & penghuraian JSON jika diminta
        t_s3 = time.perf_counter()
        _log_step(step_prefix, "Langkah 3/3 :: Memproses output bersih, blok <think> & pengesahan JSON...")

        raw_text = str(raw_result.get("text") or "")
        thinking_text = extract_thinking_block(raw_text)
        clean_text = strip_thinking_block(raw_text)
        parsed_obj = parse_json_response(clean_text) if parse_json else None
        usage = cast(Dict[str, Any], raw_result.get("usage") or {})

        self._total_calls += 1
        s3_sec = round(time.perf_counter() - t_s3, 3)
        total_sec = round(time.perf_counter() - t_total, 2)

        _log_step(
            step_prefix,
            f"Langkah 3/3 siap ({s3_sec:.3f}s) | Selesai keseluruhan dalam {total_sec:.2f}s "
            f"(prompt_tokens={usage.get('prompt_tokens', 0)}, completion_tokens={usage.get('completion_tokens', 0)})",
        )

        return {
            "ok": True,
            "text": clean_text,
            "thinking_text": thinking_text,
            "raw_text": raw_text,
            "parsed_json": parsed_obj,
            "mood_code": str(active_mood["code"]),
            "mood_label": str(active_mood.get("label", active_mood["code"])),
            "temperature": temp_val,
            "top_p": top_p_val,
            "top_k": top_k_val,
            "repeat_penalty": rep_pen_val,
            "n_ctx": eff_n_ctx,
            "max_tokens": eff_max_tokens,
            "enable_thinking": use_thinking,
            "step_timings_sec": {
                "step1_prepare": s1_sec,
                "step2_hf_space_infer": s2_sec,
                "step3_postprocess": s3_sec,
                "total": total_sec,
            },
            "elapsed_sec": total_sec,
            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
            "completion_tokens": int(usage.get("completion_tokens") or 0),
            "space_id": self.space_id,
            "space_metrics": space_metrics,
            "call_number": self._total_calls,
            "error": None,
        }


# [PENANDA FUNGSI: A13_05_SINGLETON_DAN_HELPER_IMPORT]
a13_hf_llm_engine = StudioHFQwen35LLMEngine()


def get_hf_llm_engine() -> StudioHFQwen35LLMEngine:
    """Memulangkan instance singleton StudioHFQwen35LLMEngine untuk import utama."""
    return a13_hf_llm_engine


def get_llm_engine() -> StudioHFQwen35LLMEngine:
    """Alias serasi A04 untuk memudahkan pertukaran terus pada fail enjin pengimport."""
    return a13_hf_llm_engine


def hf_llm_generate_stateless(
    user_prompt: str,
    system_prompt: str = "",
    mood_code: str = "M3_FAKTA_KETAT",
    n_ctx: int = A13_DEFAULT_N_CTX,
    max_tokens: int = A13_DEFAULT_MAX_TOKENS,
    enable_thinking: Optional[bool] = None,
    no_thinking: Optional[bool] = None,
    temperature_override: Optional[float] = None,
    json_mode: bool = False,
    parse_json: bool = False,
    task_tag: str = "LLM_TASK",
) -> Dict[str, Any]:
    """Fungsi terus untuk dipanggil oleh mana-mana enjin pengimport."""
    return a13_hf_llm_engine.generate_stateless(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        mood_code=mood_code,
        n_ctx=n_ctx,
        max_tokens=max_tokens,
        enable_thinking=enable_thinking,
        no_thinking=no_thinking,
        temperature_override=temperature_override,
        json_mode=json_mode,
        parse_json=parse_json,
        task_tag=task_tag,
    )


def llm_generate_stateless(
    user_prompt: str,
    system_prompt: str = "",
    mood_code: str = "M3_FAKTA_KETAT",
    max_tokens: int = A13_DEFAULT_MAX_TOKENS,
    enable_thinking: Optional[bool] = None,
    temperature_override: Optional[float] = None,
    parse_json: bool = False,
    auto_unload: bool = False,
    n_ctx: int = A13_DEFAULT_N_CTX,
    no_thinking: Optional[bool] = None,
    task_tag: str = "LLM_TASK",
) -> Dict[str, Any]:
    """Alias serasi penuh dengan tandatangan fungsi A04_llm_stateless_engine."""
    res = a13_hf_llm_engine.generate_stateless(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        mood_code=mood_code,
        n_ctx=n_ctx,
        max_tokens=max_tokens,
        enable_thinking=enable_thinking,
        no_thinking=no_thinking,
        temperature_override=temperature_override,
        parse_json=parse_json,
        task_tag=task_tag,
    )
    if auto_unload:
        a13_hf_llm_engine.unload_remote_ram()
    return res


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="A13: Enjin Pengimport Utama LLM HF Space (Qwen3.5-4B 16K/12K)")
    parser.add_argument("--dry-run", action="store_true", help="Papar ringkasan tetapan & pengesahan token tanpa memanggil API.")
    parser.add_argument("--health", action="store_true", help="Semak status sambungan langsung ke braderdin007/mini-engine.")
    args = parser.parse_args()
    if args.health:
        print(json.dumps(a13_hf_llm_engine.check_space_health(), indent=2, ensure_ascii=False))
    else:
        print(json.dumps(a13_hf_llm_engine.get_settings_summary(), indent=2, ensure_ascii=False))
