#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE - MODUL TERAS LLM STATELESS 4B (A04)
# LOKASI: /home/braderdin/studio-stock-engine/core/A04_llm_stateless_engine.py
# MODEL : Qwen3.5-4B-Q4_K_M.gguf (Text-Only Stateless Inference Engine)
#
# RUJUKAN SPESIFIKASI & HAD INFERENS 4B STATELESS:
# - Context Window     : n_ctx = 8,192 tokens
# - Max Output Tokens  : 6,500 tokens (menyokong mod Thinking penuh)
# - Polisi Sesi        : 1 Tugasan = 1 Panggilan terasing (`llm.reset()` wajib
#                        sebelum setiap panggilan tanpa sejarah chat)
# - Sumber Model       : `/home/braderdin/X-HF-model-gguf/Qwen3.5-4B-Q4_K_M.gguf`
#                        (WSL lokal) atau Hugging Face / GitHub Actions Cache
# - 6 Tetapan Penalaan :
#   1. M1_JSON_METADATA   -> temp=0.18 | top_p=0.75 | top_k=20 | repeat_penalty=1.12
#   2. M2_ANALISIS_TEPAT  -> temp=0.24 | top_p=0.78 | top_k=22 | repeat_penalty=1.14
#   3. M3_FAKTA_KETAT     -> temp=0.30 | top_p=0.80 | top_k=25 | repeat_penalty=1.15
#   4. M4_ULASAN_SEIMBANG -> temp=0.38 | top_p=0.84 | top_k=30 | repeat_penalty=1.16
#   5. M5_SEMBANG_KOMUNITI-> temp=0.45 | top_p=0.86 | top_k=35 | repeat_penalty=1.15
#   6. M6_KREATIF_INSPIRASI-> temp=0.52 | top_p=0.88 | top_k=40 | repeat_penalty=1.16
# ==============================================================================

import argparse
import gc
import importlib
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, cast

from dotenv import dotenv_values

PROJECT_ROOT = Path("/home/braderdin/studio-stock-engine")
DEFAULT_ENV_LOCAL = PROJECT_ROOT / ".env.local"
DEFAULT_PROMPTS_DIR = PROJECT_ROOT / "prompts"

# [PENANDA FUNGSI: A04_01_TETAPAN_TERAS_4B_STATELESS]
A04_N_CTX: int = int(os.getenv("SSE_LLM_N_CTX", "8192"))
A04_MAX_TOKENS: int = int(os.getenv("SSE_LLM_MAX_TOKENS", "6500"))
A04_N_THREADS: int = int(os.getenv("SSE_LLM_N_THREADS", str(min(6, max(4, os.cpu_count() or 4)))))
A04_N_BATCH: int = int(os.getenv("SSE_LLM_N_BATCH", "512"))
A04_KV_CACHE_TYPE: int = int(os.getenv("SSE_LLM_KV_CACHE_TYPE", "8"))
A04_FLASH_ATTN: bool = os.getenv("SSE_LLM_FLASH_ATTN", "true").lower() in ("1", "true", "yes")
A04_ENABLE_THINKING: bool = True

DEFAULT_LOCAL_WSL_DIR = Path("/home/braderdin/X-HF-model-gguf")
DEFAULT_MODEL_FILENAME = "Qwen3.5-4B-Q4_K_M.gguf"
DEFAULT_HF_REPO_ID = "unsloth/Qwen3.5-4B-GGUF"


def _read_local_env_fallback() -> Dict[str, str]:
    """Membaca .env.local secara ringan tanpa mengubah os.environ global."""
    if not DEFAULT_ENV_LOCAL.exists():
        return {}
    raw = dotenv_values(DEFAULT_ENV_LOCAL)
    return {str(k).strip(): str(v).strip() for k, v in raw.items() if k and v is not None}


def _get_env_or_local(key: str, env_cache: Dict[str, str], default: str = "") -> str:
    val = os.getenv(key, "").strip()
    if val:
        return val
    return env_cache.get(key, default).strip()


def resolve_a04_gguf_model() -> Tuple[str, str, str]:
    """
    Mengesan laluan fail `Qwen3.5-4B-Q4_K_M.gguf` daripada:
    1. `LOCAL_LLM_MODEL` (laluan fail penuh terus)
    2. `LOCAL_GGUF_DIR` atau `/home/braderdin/X-HF-model-gguf`
    3. GitHub Actions / Hugging Face Hub Cache (`HF_HUB_CACHE`)
    """
    env_cache = _read_local_env_fallback()
    explicit_model = _get_env_or_local("LOCAL_LLM_MODEL", env_cache)
    if explicit_model:
        p_explicit = Path(explicit_model)
        if p_explicit.exists() and p_explicit.stat().st_size > 100 * 1024 * 1024:
            repo_id = _get_env_or_local("SSE_HF_LLM_REPO", env_cache, DEFAULT_HF_REPO_ID)
            return str(p_explicit), repo_id, "LOCAL_EXPLICIT"

    local_dir_str = _get_env_or_local("LOCAL_GGUF_DIR", env_cache)
    candidate_dirs: List[Path] = []
    if local_dir_str:
        candidate_dirs.append(Path(local_dir_str))
    candidate_dirs.append(DEFAULT_LOCAL_WSL_DIR)

    # Semak folder cache biasa yang digunakan dalam GitHub Actions
    gh_cache_candidates = [
        Path.home() / ".cache" / "studio-stock-engine" / "X-HF-model-gguf",
        Path.home() / ".cache" / "flux2-multimodal" / "X-HF-model-gguf",
    ]
    candidate_dirs.extend(gh_cache_candidates)

    for d in candidate_dirs:
        candidate_file = d / DEFAULT_MODEL_FILENAME
        if candidate_file.exists() and candidate_file.stat().st_size > 100 * 1024 * 1024:
            repo_id = _get_env_or_local("SSE_HF_LLM_REPO", env_cache, DEFAULT_HF_REPO_ID)
            mode = "GH_CACHE_DISK" if os.getenv("GITHUB_ACTIONS", "").lower() == "true" else "LOCAL_DISK"
            return str(candidate_file), repo_id, mode

    repo_id = _get_env_or_local("SSE_HF_LLM_REPO", env_cache, DEFAULT_HF_REPO_ID)
    return DEFAULT_MODEL_FILENAME, repo_id, "HF_HUB_CACHE"


# [PENANDA FUNGSI: A04_02_ENAM_MOOD_PENALAAN_STABIL]
A04_6_MOOD_PRESETS: List[Dict[str, Any]] = [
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

A04_MOOD_MAP: Dict[str, Dict[str, Any]] = {m["code"]: m for m in A04_6_MOOD_PRESETS}


# [PENANDA FUNGSI: A04_03_PEMBERSIH_THINKING_DAN_PROMPT_HELPER]
def strip_thinking_block(raw_text: str) -> str:
    """Membuang blok penaakulan `<think>...</think>` dan mengekalkan jawapan akhir sahaja."""
    txt = raw_text or ""
    if "</think>" in txt.lower():
        txt = re.split(r"</think>", txt, flags=re.IGNORECASE)[-1]
    txt = re.sub(r"<think>[\s\S]*?(?:</think>|$)", "", txt, flags=re.IGNORECASE)
    return txt.strip()


def extract_thinking_block(raw_text: str) -> str:
    """Mengekstrak kandungan dalaman `<think>...</think>` jika engine ingin menyimpannya untuk audit."""
    txt = raw_text or ""
    m = re.search(r"<think>([\s\S]*?)(?:</think>|$)", txt, flags=re.IGNORECASE)
    return m.group(1).strip() if m else ""


def load_prompt_template(filename: str, prompts_dir: Path = DEFAULT_PROMPTS_DIR) -> str:
    """Membaca fail templat prompt daripada folder `/home/braderdin/studio-stock-engine/prompts/`."""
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


def _unload_sibling_vlm_if_loaded() -> None:
    """Menyahmuat modul VLM (A05) jika sedang aktif di RAM untuk mengelakkan OOM."""
    vlm_mod = sys.modules.get("core.A05_vlm_ocr_engine") or sys.modules.get("A05_vlm_ocr_engine")
    if vlm_mod is not None:
        vlm_instance = getattr(vlm_mod, "a05_vlm_ocr", None)
        if vlm_instance is not None and hasattr(vlm_instance, "unload"):
            try:
                vlm_instance.unload()
            except Exception:
                pass


# [PENANDA FUNGSI: A04_04_KELAS_ENJIN_LLM_STATELESS]
class StudioStatelessLLMEngine:
    """
    Enjin A04 untuk inferens teks Qwen3.5-4B secara stateless mutlak (`llm.reset()`).
    1 Tugasan = 1 Panggilan terasing tanpa sejarah chat.
    """

    def __init__(self) -> None:
        self._llm: Any = None
        self._model_ref: str = ""
        self._source_mode: str = "UNLOADED"
        self._load_sec: float = 0.0
        self._total_calls: int = 0

    def get_mood(self, mood_code: str = "", exclude_code: str = "") -> Dict[str, Any]:
        """Memilih tetapan mood mengikut kod tepat atau rawak terkawal."""
        key = (mood_code or "").strip().upper()
        if key in A04_MOOD_MAP:
            return dict(A04_MOOD_MAP[key])
        pool = [m for m in A04_6_MOOD_PRESETS if m["code"] != exclude_code] or A04_6_MOOD_PRESETS
        return dict(random.choice(pool))

    def get_settings_summary(self) -> Dict[str, Any]:
        """Memulangkan ringkasan konfigurasi aktif untuk rujukan engine & dry-run."""
        model_ref, repo_id, mode = resolve_a04_gguf_model()
        return {
            "module": "A04_llm_stateless_engine",
            "n_ctx": A04_N_CTX,
            "max_tokens": A04_MAX_TOKENS,
            "n_threads": A04_N_THREADS,
            "n_batch": A04_N_BATCH,
            "kv_cache_type": A04_KV_CACHE_TYPE,
            "flash_attn": A04_FLASH_ATTN,
            "enable_thinking": A04_ENABLE_THINKING,
            "stateless_reset_per_call": True,
            "model_ref": model_ref,
            "hf_repo_id": repo_id,
            "source_mode": mode,
            "prompts_dir": str(DEFAULT_PROMPTS_DIR),
            "mood_presets": [
                {
                    "code": m["code"],
                    "label": m["label"],
                    "temperature": m["temperature"],
                    "top_p": m["top_p"],
                    "top_k": m["top_k"],
                    "repeat_penalty": m["repeat_penalty"],
                }
                for m in A04_6_MOOD_PRESETS
            ],
        }

    def ensure_loaded(self) -> Any:
        """Memuatkan model GGUF ke memori jika belum dimuatkan."""
        if self._llm is not None:
            return self._llm

        _unload_sibling_vlm_if_loaded()

        model_ref, repo_id, mode = resolve_a04_gguf_model()
        llama_mod: Any = importlib.import_module("llama_cpp")
        Llama: Any = getattr(llama_mod, "Llama")

        t0 = time.perf_counter()
        if mode in ("LOCAL_EXPLICIT", "LOCAL_DISK", "GH_CACHE_DISK"):
            try:
                self._llm = Llama(
                    model_path=model_ref,
                    n_ctx=A04_N_CTX,
                    n_threads=A04_N_THREADS,
                    n_threads_batch=A04_N_THREADS,
                    n_batch=A04_N_BATCH,
                    type_k=A04_KV_CACHE_TYPE,
                    type_v=A04_KV_CACHE_TYPE,
                    flash_attn=A04_FLASH_ATTN,
                    verbose=False,
                )
            except TypeError:
                self._llm = Llama(
                    model_path=model_ref,
                    n_ctx=A04_N_CTX,
                    n_threads=A04_N_THREADS,
                    n_batch=A04_N_BATCH,
                    verbose=False,
                )
        else:
            env_cache = _read_local_env_fallback()
            hf_token = _get_env_or_local("SSE_HF_TOKEN", env_cache) or _get_env_or_local("HF_TOKEN", env_cache) or None
            hf_hub: Any = importlib.import_module("huggingface_hub")
            hf_hub_download: Any = getattr(hf_hub, "hf_hub_download")
            downloaded_path = str(
                hf_hub_download(
                    repo_id=repo_id,
                    filename=model_ref,
                    token=hf_token,
                )
            )
            try:
                self._llm = Llama(
                    model_path=downloaded_path,
                    n_ctx=A04_N_CTX,
                    n_threads=A04_N_THREADS,
                    n_threads_batch=A04_N_THREADS,
                    n_batch=A04_N_BATCH,
                    type_k=A04_KV_CACHE_TYPE,
                    type_v=A04_KV_CACHE_TYPE,
                    flash_attn=A04_FLASH_ATTN,
                    verbose=False,
                )
            except TypeError:
                self._llm = Llama(
                    model_path=downloaded_path,
                    n_ctx=A04_N_CTX,
                    n_threads=A04_N_THREADS,
                    n_batch=A04_N_BATCH,
                    verbose=False,
                )
            model_ref = downloaded_path

        self._load_sec = round(time.perf_counter() - t0, 2)
        self._model_ref = model_ref
        self._source_mode = mode
        return self._llm

    def unload(self) -> None:
        """Membebaskan model GGUF daripada RAM."""
        if self._llm is not None:
            try:
                if hasattr(self._llm, "close"):
                    self._llm.close()
            except Exception:
                pass
            del self._llm
            self._llm = None
        self._source_mode = "UNLOADED"
        gc.collect()

    def generate_stateless(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        mood: Optional[Dict[str, Any]] = None,
        mood_code: str = "M3_FAKTA_KETAT",
        max_tokens: int = A04_MAX_TOKENS,
        enable_thinking: Optional[bool] = None,
        temperature_override: Optional[float] = None,
        presence_penalty: float = 0.02,
        frequency_penalty: float = 0.02,
        parse_json: bool = False,
        auto_unload: bool = False,
    ) -> Dict[str, Any]:
        """
        Menjalankan 1 tugasan teks terasing dengan `llm.reset()` sebelum setiap panggilan.
        """
        llm = self.ensure_loaded()
        active_mood = dict(mood) if mood is not None else self.get_mood(mood_code=mood_code)
        use_thinking = (
            bool(enable_thinking)
            if enable_thinking is not None
            else bool(active_mood.get("enable_thinking", A04_ENABLE_THINKING))
        )
        temp_val = (
            float(temperature_override)
            if temperature_override is not None
            else float(active_mood["temperature"])
        )

        # Wajib reset KV cache & state sebelum setiap panggilan
        if hasattr(llm, "reset"):
            llm.reset()

        call_kwargs: Dict[str, Any] = {
            "messages": [
                {"role": "system", "content": system_prompt.strip()},
                {"role": "user", "content": user_prompt.strip()},
            ],
            "temperature": temp_val,
            "top_p": float(active_mood["top_p"]),
            "top_k": int(active_mood["top_k"]),
            "repeat_penalty": float(active_mood["repeat_penalty"]),
            "presence_penalty": float(presence_penalty),
            "frequency_penalty": float(frequency_penalty),
            "max_tokens": int(max_tokens),
            "stream": False,
        }

        t0 = time.perf_counter()
        try:
            _chat_fn: Any = cast(Any, llm.create_chat_completion)
            try:
                raw_resp = _chat_fn(**call_kwargs, chat_template_kwargs={"enable_thinking": use_thinking})
            except TypeError:
                raw_resp = _chat_fn(**call_kwargs)

            elapsed = round(time.perf_counter() - t0, 2)
            self._total_calls += 1

            resp = cast(Dict[str, Any], raw_resp)
            choices = cast(List[Dict[str, Any]], resp.get("choices") or [])
            msg = cast(Dict[str, Any], choices[0].get("message") or {}) if choices else {}
            raw_text = str(msg.get("content") or "")
            thinking_text = extract_thinking_block(raw_text)
            clean_text = strip_thinking_block(raw_text)
            usage = cast(Dict[str, Any], resp.get("usage") or {})

            parsed_obj = parse_json_response(clean_text) if parse_json else None

            return {
                "ok": True,
                "text": clean_text,
                "thinking_text": thinking_text,
                "raw_text": raw_text,
                "parsed_json": parsed_obj,
                "mood_code": str(active_mood["code"]),
                "mood_label": str(active_mood.get("label", active_mood["code"])),
                "temperature": temp_val,
                "top_p": float(active_mood["top_p"]),
                "top_k": int(active_mood["top_k"]),
                "repeat_penalty": float(active_mood["repeat_penalty"]),
                "enable_thinking": use_thinking,
                "elapsed_sec": elapsed,
                "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                "completion_tokens": int(usage.get("completion_tokens") or 0),
                "source_mode": self._source_mode,
                "call_number": self._total_calls,
                "error": None,
            }
        except Exception as exc:
            return {
                "ok": False,
                "text": "",
                "thinking_text": "",
                "raw_text": "",
                "parsed_json": None,
                "mood_code": str(active_mood["code"]),
                "temperature": temp_val,
                "elapsed_sec": round(time.perf_counter() - t0, 2),
                "source_mode": self._source_mode,
                "error": str(exc),
            }
        finally:
            if auto_unload:
                self.unload()


# [PENANDA FUNGSI: A04_05_SINGLETON_DAN_HELPER_IMPORT]
a04_llm_engine = StudioStatelessLLMEngine()


def get_llm_engine() -> StudioStatelessLLMEngine:
    """Memulangkan instance singleton StudioStatelessLLMEngine untuk import pantas."""
    return a04_llm_engine


def llm_generate_stateless(
    system_prompt: str,
    user_prompt: str,
    mood_code: str = "M3_FAKTA_KETAT",
    max_tokens: int = A04_MAX_TOKENS,
    enable_thinking: Optional[bool] = None,
    temperature_override: Optional[float] = None,
    parse_json: bool = False,
    auto_unload: bool = False,
) -> Dict[str, Any]:
    """Fungsi terus untuk dipanggil oleh mana-mana engine lain."""
    return a04_llm_engine.generate_stateless(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        mood_code=mood_code,
        max_tokens=max_tokens,
        enable_thinking=enable_thinking,
        temperature_override=temperature_override,
        parse_json=parse_json,
        auto_unload=auto_unload,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="A04: Enjin LLM Stateless Qwen3.5-4B (6 Moods)")
    parser.add_argument("--dry-run", action="store_true", help="Papar ringkasan tetapan tanpa memuatkan model GGUF.")
    args = parser.parse_args()
    print(json.dumps(a04_llm_engine.get_settings_summary(), indent=2, ensure_ascii=False))
