# -*- coding: utf-8 -*-
# ==============================================================================
# PEMBERITAHUAN PENTING (RUJUKAN MASA DEPAN - F30)
# ------------------------------------------------------------------------------
# Modul   : F30_hf_cohere_north_mini_code_client.py
# Tujuan  : Klien Python modular berpusat untuk memanggil model Cohere API v2
#           (`north-mini-code-1.0`) melalui proxy HF Space (`braderdin007/mini-engine`).
#
# Sumber Kredensial (Automatik mengikut urutan):
#   1. Environment Variable / GitHub Actions Secret:
#        - COHERE_HF_BASE_URL
#        - COHERE_HF_TOKEN
#   2. Fail tempatan:
#        - /home/braderdin/studio-stock-engine/.env.local
#   (Tiada token atau URL mentah akan dicetak dalam log/mesej ralat.)
#
# Spesifikasi Asal Model (`north-mini-code-1.0`):
#   - Context Window   : 256K tokens (262,144) — boleh diset dalam config jika perlu.
#   - Max Output       : 64,000 tokens (had rasmi API Cohere, BUKAN 65,536).
#   - Keupayaan        : Reasoning (thinking), Tool Use / MCP, Structured Outputs.
#   - Beban HF Space   : 0% CPU & 0 GPU (proxy ringan sahaja).
#
# Kekangan Penting Cohere v2 (`north-mini-code-1.0`):
#   1. JANGAN hantar `tool_choice` (proxy HF menapisnya automatik).
#   2. `response_format` (JSON schema) TIDAK boleh digabung dengan `tools`/`documents`.
#   3. `thinking.token_budget` mesti <= `max_tokens` (modul ini auto-clamp).
#
# Memori Sesi (`session_id`) & Auto-Compaction (Redis, Endpoint `/cohere/chat`):
#   - Hantar `session_id` (dan 1 mesej baharu sahaja) untuk sambung sejarah sehingga
#     7 hari / 200 mesej terakhir merentas semua 41 kunci Cohere (tahan restart).
#   - Auto-Compaction ala Cline aktif automatik pada `/cohere/chat` apabila anggaran
#     konteks mencecah ~175,000 token (67% daripada 256K): mesej lama dirumuskan ke
#     Markdown 7 tajuk (`thinking=enabled`, `max_tokens=8000`, `budget=4096`, `temp=0.1`)
#     termasuk seksyen `Failed Attempts (DO NOT REPEAT)`, sambil mengekalkan 14 mesej
#     terkini sebiji-sebiji + fallback sliding window lokal jika mampatan gagal.
#   - Override pilihan per permintaan: `auto_compact` (bool), `compact_threshold_tokens`
#     (int, untuk ujian ambang kecil), `compact_keep_recent` (int).
#   - Nota: `/v1/chat/completions` TIDAK memakai compactor proksi kerana apps seperti
#     Cline/Chatbox sudah menguruskan mampatan sendiri.
#
# Cara Import Ringkas di Projek Lain:
#   from core_mini_engine.F30_hf_cohere_north_mini_code_client import (
#       CohereCallConfig,
#       get_cohere_client,
#   )
#   client = get_cohere_client()
#   teks = client.generate_text("Write a clean Python helper.", system_prompt="Be concise.")
#   data = client.generate_json("Return status ok.", schema={"type":"object","properties":{"status":{"type":"string"}},"required":["status"]})
#   help_md = client.fetch_help(fmt="md")
# ==============================================================================
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple


# [PENANDA FUNGSI: F30_CONSTANTS]
DEFAULT_ENV_LOCAL_PATH = Path("/home/braderdin/studio-stock-engine/.env.local")
DEFAULT_MODEL = "north-mini-code-1.0"
MAX_CONTEXT_TOKENS = 262144  # 256K
MAX_OUTPUT_TOKENS = 64000    # Had rasmi Cohere API v2 (64000)
DEFAULT_TIMEOUT_SEC = 300    # Max 5 minit per panggilan


# [PENANDA FUNGSI: F30_ENV_LOADER]
def _parse_env_file(env_path: Path) -> Dict[str, str]:
    values: Dict[str, str] = {}
    if not env_path.exists():
        return values
    for raw_line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k:
            values[k] = v
    return values


def _normalize_root_base_url(raw_url: str) -> str:
    url = (raw_url or "").strip().rstrip("/")
    if url.endswith("/v1"):
        url = url[:-3].rstrip("/")
    if url.endswith("/cohere/chat"):
        url = url[: -len("/cohere/chat")].rstrip("/")
    return url


def resolve_cohere_hf_credentials(
    env_file: Path = DEFAULT_ENV_LOCAL_PATH,
    base_url_override: Optional[str] = None,
    token_override: Optional[str] = None,
) -> Tuple[str, str, str]:
    """
    Baca COHERE_HF_BASE_URL & COHERE_HF_TOKEN dari:
      1) parameter override
      2) os.environ (GitHub Secrets / Docker / HF / shell)
      3) .env.local
    Pulangkan (root_base_url, token, source_label).
    """
    url = (base_url_override or os.getenv("COHERE_HF_BASE_URL", "")).strip()
    tok = (token_override or os.getenv("COHERE_HF_TOKEN", "")).strip()
    source = "override" if (base_url_override and token_override) else "env"

    if (not url or not tok) and env_file.exists():
        env_map = _parse_env_file(env_file)
        if not url:
            url = env_map.get("COHERE_HF_BASE_URL", "").strip()
            source = f"file:{env_file.name}"
        if not tok:
            tok = env_map.get("COHERE_HF_TOKEN", "").strip()
            source = f"file:{env_file.name}"

    root_url = _normalize_root_base_url(url)
    if not root_url:
        raise RuntimeError("COHERE_HF_BASE_URL tidak ditemui dalam env/GitHub Secrets atau .env.local.")
    if not tok:
        raise RuntimeError("COHERE_HF_TOKEN tidak ditemui dalam env/GitHub Secrets atau .env.local.")
    return root_url, tok, source


# [PENANDA FUNGSI: F30_CALL_CONFIG]
@dataclass
class CohereCallConfig:
    """
    Konfigurasi boleh laras per-projek / per-panggilan.
    Prompt sentiasa bebas dari fail yang mengimport modul ini.
    """
    model: str = DEFAULT_MODEL
    context_window: int = MAX_CONTEXT_TOKENS  # Rujukan bajet konteks projek (256K asal)
    max_tokens: int = MAX_OUTPUT_TOKENS       # Clamp selamat [1, 64000]
    temperature: Optional[float] = 0.2
    top_p: Optional[float] = None             # Cohere v2 param: p (0.01 - 0.99)
    top_k: Optional[int] = None               # Cohere v2 param: k (0 - 500)
    frequency_penalty: Optional[float] = None # Pilihan (0.0 - 1.0)
    presence_penalty: Optional[float] = None  # Pilihan (0.0 - 1.0)
    stop_sequences: Optional[List[str]] = None

    # Kawalan reasoning / thinking
    thinking_enabled: bool = True
    thinking_budget: int = 4096

    # Keselamatan, sesi & masa
    safety_mode: Optional[str] = None         # None / "CONTEXTUAL" / "STRICT"
    session_id: Optional[str] = None          # Pilihan: memori Redis TTL 7 hari di HF Space
    timeout_sec: int = DEFAULT_TIMEOUT_SEC    # Max 300s (5 minit)
    endpoint_mode: str = "cohere"             # "cohere" (/cohere/chat) atau "openai" (/v1/chat/completions)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# [PENANDA FUNGSI: F30_CLIENT_CLASS]
class CohereHFClient:
    def __init__(
        self,
        default_config: Optional[CohereCallConfig] = None,
        env_file: Path = DEFAULT_ENV_LOCAL_PATH,
        base_url: Optional[str] = None,
        token: Optional[str] = None,
    ) -> None:
        self.root_base_url, self._token, self.cred_source = resolve_cohere_hf_credentials(
            env_file=env_file,
            base_url_override=base_url,
            token_override=token,
        )
        self.default_config = default_config or CohereCallConfig()

    def _headers(self, accept: str = "application/json") -> Dict[str, str]:
        return {
            "Authorization": f"Bearer {self._token}",
            "Content-Type": "application/json",
            "Accept": accept,
        }

    def _merge_config(self, config: Optional[CohereCallConfig], overrides: Dict[str, Any]) -> CohereCallConfig:
        base = config or self.default_config
        data = base.to_dict()
        for k, v in overrides.items():
            if k in data and v is not None:
                data[k] = v
        return CohereCallConfig(**data)

    def _http_json(
        self,
        method: str,
        path: str,
        payload: Optional[Dict[str, Any]] = None,
        timeout_sec: int = DEFAULT_TIMEOUT_SEC,
    ) -> Dict[str, Any]:
        url = f"{self.root_base_url}{path}"
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(
            url,
            data=body,
            method=method.upper(),
            headers=self._headers(),
        )
        try:
            with urllib.request.urlopen(req, timeout=max(10, int(timeout_sec))) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            err_body = ""
            try:
                err_body = e.read().decode("utf-8", errors="ignore")[:300]
            except Exception:
                pass
            raise RuntimeError(f"Cohere HF Proxy HTTP {e.code} ({path}): {err_body}") from e

    # [PENANDA FUNGSI: F30_STATUS_AND_HELP]
    def get_status(self) -> Dict[str, Any]:
        """Semak jumlah kunci, Redis PING, cooldown aktif & config HF Space."""
        return self._http_json("GET", "/cohere/status", timeout_sec=30)

    def fetch_help(self, fmt: str = "json") -> Any:
        """Ambil rujukan rasmi /help daripada HF Space ('json' atau 'md')."""
        if fmt.lower() == "md":
            url = f"{self.root_base_url}/help?format=md"
            req = urllib.request.Request(url, method="GET", headers=self._headers(accept="text/markdown"))
            with urllib.request.urlopen(req, timeout=30) as resp:
                return resp.read().decode("utf-8")
        return self._http_json("GET", "/help", timeout_sec=30)

    def list_models(self) -> Dict[str, Any]:
        """Senarai model OpenAI-compatible daripada /v1/models."""
        return self._http_json("GET", "/v1/models", timeout_sec=30)

    # [PENANDA FUNGSI: F30_MAIN_CHAT_METHOD]
    def chat(
        self,
        prompt: Optional[str] = None,
        system_prompt: Optional[str] = None,
        messages: Optional[List[Dict[str, Any]]] = None,
        config: Optional[CohereCallConfig] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        strict_tools: Optional[bool] = None,
        response_format: Optional[Dict[str, Any]] = None,
        documents: Optional[List[Dict[str, Any]]] = None,
        stream: bool = False,
        on_text_delta: Optional[Callable[[str], None]] = None,
        **cfg_overrides: Any,
    ) -> Dict[str, Any]:
        """
        Panggilan utama fleksibel.
        Boleh hantar `messages=[...]` penuh ATAU `prompt="..."` + `system_prompt="..."`.
        Mana-mana medan CohereCallConfig boleh dioverride melalui kwargs.
        """
        cfg = self._merge_config(config, cfg_overrides)

        if response_format and (tools or documents):
            raise ValueError("Konflik Cohere v2: response_format tidak boleh digabung dengan tools atau documents.")

        if messages is not None:
            final_messages = list(messages)
        elif prompt is not None:
            final_messages = []
            if system_prompt:
                final_messages.append({"role": "system", "content": system_prompt})
            final_messages.append({"role": "user", "content": prompt})
        else:
            raise ValueError("Sila beri sama ada `prompt` atau `messages`.")

        max_tok = max(1, min(int(cfg.max_tokens), MAX_OUTPUT_TOKENS))

        # Auto-clamp thinking.token_budget <= max_tokens
        thinking_obj: Optional[Dict[str, Any]] = None
        if cfg.thinking_enabled:
            if max_tok >= 64:
                budget = max(1, min(int(cfg.thinking_budget), max_tok))
                thinking_obj = {"type": "enabled", "token_budget": budget}
        else:
            thinking_obj = {"type": "disabled"}

        payload: Dict[str, Any] = {
            "model": cfg.model,
            "messages": final_messages,
            "max_tokens": max_tok,
            "stream": bool(stream),
        }
        if cfg.temperature is not None:
            payload["temperature"] = float(cfg.temperature)
        if cfg.top_p is not None:
            payload["top_p"] = max(0.01, min(0.99, float(cfg.top_p)))
            payload["p"] = payload["top_p"]
        if cfg.top_k is not None:
            payload["top_k"] = max(0, min(500, int(cfg.top_k)))
            payload["k"] = payload["top_k"]
        if cfg.frequency_penalty is not None:
            payload["frequency_penalty"] = max(0.0, min(1.0, float(cfg.frequency_penalty)))
        if cfg.presence_penalty is not None:
            payload["presence_penalty"] = max(0.0, min(1.0, float(cfg.presence_penalty)))
        if cfg.stop_sequences:
            payload["stop_sequences"] = list(cfg.stop_sequences)
        if thinking_obj is not None:
            payload["thinking"] = thinking_obj
        if cfg.safety_mode in ("CONTEXTUAL", "STRICT"):
            payload["safety_mode"] = cfg.safety_mode
        if cfg.session_id:
            payload["session_id"] = cfg.session_id
        if tools:
            payload["tools"] = tools
            if strict_tools is not None:
                payload["strict_tools"] = bool(strict_tools)
        if response_format:
            payload["response_format"] = response_format
        if documents:
            payload["documents"] = documents

        t0 = time.monotonic()
        mode = cfg.endpoint_mode.strip().lower()

        if mode == "openai":
            path = "/v1/chat/completions"
            # Bersihkan medan khas Cohere natif jika mod OpenAI dipilih
            payload.pop("p", None)
            payload.pop("k", None)
            payload.pop("documents", None)
            payload.pop("safety_mode", None)
            if stream:
                return self._stream_openai(path, payload, cfg.timeout_sec, on_text_delta, t0)
            data = self._http_json("POST", path, payload=payload, timeout_sec=cfg.timeout_sec)
            choice = (data.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            return {
                "text": msg.get("content") or "",
                "thinking": msg.get("reasoning_content") or "",
                "tool_calls": msg.get("tool_calls") or [],
                "finish_reason": choice.get("finish_reason") or "",
                "usage": data.get("usage") or {},
                "meta": data.get("cohere_meta") or {},
                "elapsed_s": round(time.monotonic() - t0, 3),
                "endpoint": path,
            }

        # Default: endpoint natif /cohere/chat (sokong penuh thinking, p, k, strict_tools, documents, session_id)
        path = "/cohere/chat"
        payload.pop("frequency_penalty", None)
        payload.pop("presence_penalty", None)
        data = self._http_json("POST", path, payload=payload, timeout_sec=cfg.timeout_sec)
        if on_text_delta and data.get("text"):
            on_text_delta(data["text"])
        data["endpoint"] = path
        data["client_elapsed_s"] = round(time.monotonic() - t0, 3)
        return data

    def _stream_openai(
        self,
        path: str,
        payload: Dict[str, Any],
        timeout_sec: int,
        on_text_delta: Optional[Callable[[str], None]],
        t0: float,
    ) -> Dict[str, Any]:
        url = f"{self.root_base_url}{path}"
        req = urllib.request.Request(
            url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            method="POST",
            headers=self._headers(accept="text/event-stream"),
        )
        text_parts: List[str] = []
        tool_calls: List[Dict[str, Any]] = []
        finish_reason = ""
        with urllib.request.urlopen(req, timeout=max(10, int(timeout_sec))) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                chunk_str = line[5:].strip()
                if not chunk_str or chunk_str == "[DONE]":
                    continue
                try:
                    evt = json.loads(chunk_str)
                except json.JSONDecodeError:
                    continue
                choice = (evt.get("choices") or [{}])[0]
                delta = choice.get("delta") or {}
                if isinstance(delta.get("content"), str):
                    text_parts.append(delta["content"])
                    if on_text_delta:
                        on_text_delta(delta["content"])
                if delta.get("tool_calls"):
                    tool_calls.extend(delta["tool_calls"])
                if choice.get("finish_reason"):
                    finish_reason = str(choice["finish_reason"])
        return {
            "text": "".join(text_parts),
            "thinking": "",
            "tool_calls": tool_calls,
            "finish_reason": finish_reason,
            "elapsed_s": round(time.monotonic() - t0, 3),
            "endpoint": path,
        }

    # [PENANDA FUNGSI: F30_CONVENIENCE_HELPERS]
    def generate_text(
        self,
        prompt: str,
        system_prompt: str = "",
        config: Optional[CohereCallConfig] = None,
        **cfg_overrides: Any,
    ) -> str:
        """Helper paling ringkas: hantar prompt, terus dapat jawapan teks bersih."""
        res = self.chat(
            prompt=prompt,
            system_prompt=system_prompt or None,
            config=config,
            **cfg_overrides,
        )
        return str(res.get("text") or "").strip()

    def generate_json(
        self,
        prompt: str,
        schema: Optional[Dict[str, Any]] = None,
        system_prompt: str = "",
        config: Optional[CohereCallConfig] = None,
        **cfg_overrides: Any,
    ) -> Any:
        """Helper Structured Outputs JSON (automatik tanpa tools)."""
        rf: Dict[str, Any] = {"type": "json_object"}
        if schema:
            rf["schema"] = schema
        res = self.chat(
            prompt=prompt,
            system_prompt=system_prompt or None,
            config=config,
            response_format=rf,
            **cfg_overrides,
        )
        raw = str(res.get("text") or "").strip()
        if not raw:
            raise ValueError("Respons JSON kosong daripada model.")
        return json.loads(raw)


# [PENANDA FUNGSI: F30_SINGLETON_FACTORY]
_DEFAULT_CLIENT: Optional[CohereHFClient] = None


def get_cohere_client(
    default_config: Optional[CohereCallConfig] = None,
    force_new: bool = False,
) -> CohereHFClient:
    global _DEFAULT_CLIENT
    if force_new or _DEFAULT_CLIENT is None:
        _DEFAULT_CLIENT = CohereHFClient(default_config=default_config)
    elif default_config is not None:
        _DEFAULT_CLIENT.default_config = default_config
    return _DEFAULT_CLIENT


# [PENANDA FUNGSI: F30_CLI_SELFTEST]
if __name__ == "__main__":
    cli = get_cohere_client()
    st = cli.get_status()
    print(f"[F30] Sumber kredensial : {cli.cred_source}")
    print(f"[F30] Status HF Proxy   : {st.get('total_keys')} kunci | Redis OK: {st.get('redis_ping_ok')} | cooldown: {st.get('active_cooldown_indices')}")
    ans = cli.generate_text(
        prompt="Reply with exactly: F30_READY",
        system_prompt="Be concise.",
        max_tokens=1000,
        temperature=0.1,
    )
    print(f"[F30] Ujian teks        : {ans}")
