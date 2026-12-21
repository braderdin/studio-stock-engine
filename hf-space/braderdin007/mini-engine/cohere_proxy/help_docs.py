# -*- coding: utf-8 -*-
"""Dokumentasi penuh /help untuk Cohere v2 proxy & OpenAI-compatible base URL."""
from __future__ import annotations

from typing import Any, Dict

from .config import COHERE_CONFIG


# [PENANDA FUNGSI: BUILD_HELP_PAYLOAD]
def build_help_payload(base_url: str = "https://braderdin007-mini-engine.hf.space") -> Dict[str, Any]:
    return {
        "service": "Mini-Engine Cohere v2 OpenAI-Compatible Proxy",
        "auth": {
            "required": True,
            "header": "Authorization: Bearer <SSE_HF_TOKEN or HF_TOKEN>",
            "note": "Semua kunci Cohere & Redis kekal selamat dalam HF Secrets. Projek luar hanya guna 1 HF Token.",
        },
        "endpoints": {
            "GET /help": "Dokumentasi lengkap ini (tambah ?format=md untuk Markdown).",
            "GET /cohere/help": "Alias kepada /help.",
            "GET /cohere/status": "Status jumlah kunci, Redis PING, cooldown aktif & config semasa (tiada kunci mentah).",
            "GET /v1/models": "Senarai model OpenAI-compatible.",
            "POST /v1/chat/completions": "Endpoint OpenAI-compatible (chat, streaming SSE, tools/MCP, temperature/top_p/top_k/max_tokens).",
            "POST /cohere/chat": "Endpoint natif Cohere v2 (sokong thinking, strict_tools, response_format, documents, session_id TTL 7 hari).",
        },
        "active_config_defaults": COHERE_CONFIG.to_public_dict(),
        "model_notes": {
            "north-mini-code-1.0": {
                "context_window": "256K tokens (262144)",
                "max_output_tokens": "64K tokens (65536)",
                "capabilities": ["Reasoning (thinking)", "Tool Use / MCP", "Structured Outputs (tanpa tools)"],
                "important_constraints": [
                    "JANGAN hantar tool_choice untuk north-mini-code-1.0 (proxy tapis secara automatik).",
                    "response_format (JSON schema) TIDAK boleh digabung dengan tools atau documents.",
                    "Guna parameter p (0.01–0.99) untuk top_p dan k (0–500) untuk top_k dalam /cohere/chat; di /v1/chat/completions guna top_p & top_k biasa.",
                ],
            }
        },
        "examples": {
            "openai_sdk_python": (
                "from openai import OpenAI\n"
                f'client = OpenAI(base_url="{base_url}/v1", api_key="<HF_TOKEN>")\n'
                'resp = client.chat.completions.create(model="north-mini-code-1.0", messages=[{"role":"user","content":"Hello"}])'
            ),
            "cohere_native_reasoning_and_pk": {
                "url": f"{base_url}/cohere/chat",
                "body": {
                    "model": "north-mini-code-1.0",
                    "messages": [{"role": "user", "content": "Explain Python GIL concisely."}],
                    "temperature": 0.2,
                    "p": 0.95,
                    "k": 40,
                    "max_tokens": 4096,
                    "thinking": {"type": "enabled", "token_budget": 1024},
                    "session_id": "projek-abc-001",
                },
            },
            "cohere_native_tools_mcp": {
                "url": f"{base_url}/cohere/chat",
                "body": {
                    "model": "north-mini-code-1.0",
                    "messages": [{"role": "user", "content": "Check file lines for app.py"}],
                    "tools": [{
                        "type": "function",
                        "function": {
                            "name": "get_file_lines",
                            "description": "Count lines in a file",
                            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
                        },
                    }],
                    "strict_tools": True,
                },
            },
            "cohere_structured_output_no_tools": {
                "url": f"{base_url}/cohere/chat",
                "body": {
                    "model": "north-mini-code-1.0",
                    "messages": [{"role": "user", "content": "Return JSON with status ok."}],
                    "response_format": {
                        "type": "json_object",
                        "schema": {"type": "object", "properties": {"status": {"type": "string"}}, "required": ["status"]},
                    },
                },
            },
        },
        "how_to_tune_later": "Ubah cohere_proxy/config.py dalam VS Code (temperature, top_p/p, top_k/k, max_tokens, thinking, cooldown, timeout) atau set HF Space Variables tanpa ubah app.py.",
        "cohere_official_docs": {
            "v2_index": "https://docs.cohere.com/v2/llms.txt",
            "chat": "https://docs.cohere.com/reference/chat",
            "chat_stream": "https://docs.cohere.com/reference/chat-stream",
        },
    }


def build_help_markdown(base_url: str = "https://braderdin007-mini-engine.hf.space") -> str:
    cfg = COHERE_CONFIG.to_public_dict()
    return (
        "# Mini-Engine Cohere v2 Proxy — `/help`\n\n"
        f"- **OpenAI-Compatible Base URL:** `{base_url}/v1`\n"
        "- **Auth:** `Authorization: Bearer <SSE_HF_TOKEN / HF_TOKEN>`\n"
        f"- **Model Default:** `{cfg['default_model']}` (256K ctx / 64K max output)\n"
        f"- **Default Sampling:** `temp={cfg['default_temperature']}`, `top_p/p={cfg['default_top_p']}`, `top_k/k={cfg['default_top_k']}`, `max_tokens={cfg['default_max_tokens']}`\n"
        f"- **Round-Robin & Jeda:** `+1` Redis atomik | jeda `{cfg['min_delay_sec']}s` | cooldown `{cfg['cooldown_transient_sec']}s` (429/5xx) / `{cfg['cooldown_invalid_sec']}s` (401/403)\n"
        f"- **Timeout / Sesi:** `{cfg['request_timeout_sec']}s` max (ideal `<= {cfg['ideal_max_sec']}s`) | sesi Redis TTL `{cfg['session_ttl_sec']}s` (7 hari)\n\n"
        "## Endpoint\n"
        "- `GET /help` (`?format=md` untuk Markdown)\n"
        "- `GET /cohere/status` (Auth)\n"
        "- `GET /v1/models` (Auth)\n"
        "- `POST /v1/chat/completions` (Auth — OpenAI compatible, stream & non-stream)\n"
        "- `POST /cohere/chat` (Auth — Cohere v2 natif + `session_id` TTL 7 hari)\n\n"
        "## Nota Penting `north-mini-code-1.0`\n"
        "- Jangan guna `tool_choice` (ditapis automatik oleh proxy).\n"
        "- `response_format` tidak boleh digabung dengan `tools` atau `documents`.\n"
        "- Ubah semua tetapan masa depan di `cohere_proxy/config.py` sahaja.\n"
    )
