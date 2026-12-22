# ==============================================================================
# PEMBERITAHUAN:
#   Modul pembantu ringan (0 API call, 0 CPU tambahan) untuk mengekstrak dan
#   memformat statistik token/kunci/konteks/Redis daripada respons proksi Cohere.
#
# Cara Import di Fail Sebenar (F30/F31/F32/projek lain):
#   from core_mini_engine.cohere_usage_telemetry import (
#       extract_usage_metrics,
#       format_usage_line,
#       append_usage_footer,
#   )
# ==============================================================================

from __future__ import annotations

from typing import Any, Dict, Optional

MODEL_CONTEXT_LIMITS: Dict[str, int] = {
    "north-mini-code-1.0": 262144,
    "command-a-reasoning-08-2025": 262144,
    "command-a-plus-05-2026": 128000,
    "embed-v5.0-pro": 128000,
    "embed-v5.0-fast": 128000,
    "rerank-v5.0-pro": 32768,
    "rerank-v5.0-fast": 32768,
    "c4ai-aya-vision-32b": 16384,
    "parse-v5.1": 8192,
}


def get_context_limit(model_name: Optional[str]) -> int:
    m = (model_name or "").strip().lower()
    if m in MODEL_CONTEXT_LIMITS:
        return MODEL_CONTEXT_LIMITS[m]
    for prefix, limit in (
        ("north-mini-code", 262144),
        ("command-a-reasoning", 262144),
        ("command-a-plus", 128000),
        ("embed-v5", 128000),
        ("rerank-v5", 32768),
        ("aya-vision", 16384),
        ("parse-v5", 8192),
    ):
        if prefix in m:
            return limit
    return 262144


# [PENANDA FUNGSI: Ekstrak Metrik Penggunaan Token Cohere]
def extract_usage_metrics(
    response: Dict[str, Any],
    *,
    model_hint: Optional[str] = None,
    redis_ok: Optional[bool] = None,
) -> Dict[str, Any]:
    usage = response.get("usage") or {}
    tokens = usage.get("tokens") or {}
    in_tok = int(tokens.get("input_tokens") or 0)
    out_tok = int(tokens.get("output_tokens") or 0)
    cached_tok = int(usage.get("cached_tokens") or 0)

    model_name = str(response.get("model") or model_hint or "north-mini-code-1.0")
    ctx_limit = get_context_limit(model_name)

    compaction = response.get("compaction") or {}
    ctx_est = int(compaction.get("after_tokens_est") or in_tok or 0)
    compacted = bool(compaction.get("compacted", False))

    key_index = response.get("key_index", "?")
    elapsed_s = response.get("elapsed_s")

    return {
        "model": model_name,
        "in": in_tok,
        "out": out_tok,
        "total": in_tok + out_tok,
        "cached": cached_tok,
        "ctx_est": ctx_est,
        "ctx_limit": ctx_limit,
        "compacted": compacted,
        "key_index": key_index,
        "elapsed_s": float(elapsed_s) if elapsed_s is not None else None,
        "redis_ok": redis_ok,
    }


# [PENANDA FUNGSI: Format Satu Baris Telemetri]
def format_usage_line(
    response: Dict[str, Any],
    *,
    model_hint: Optional[str] = None,
    redis_ok: Optional[bool] = None,
) -> str:
    m = extract_usage_metrics(response, model_hint=model_hint, redis_ok=redis_ok)
    parts = [
        f"in={m['in']}",
        f"out={m['out']}",
        f"total={m['total']}",
        f"cached={m['cached']}",
        f"ctx={m['ctx_est']}/{m['ctx_limit']}",
        f"key=#{m['key_index']}",
    ]
    if m["elapsed_s"] is not None:
        parts.append(f"{m['elapsed_s']:.2f}s")
    if m["compacted"]:
        parts.append("compacted=YES")
    if m["redis_ok"] is True:
        parts.append("redis=OK")
    elif m["redis_ok"] is False:
        parts.append("redis=FAIL")
    return "[usage] " + " | ".join(parts)


# [PENANDA FUNGSI: Tambah Footer Usage ke Teks Output]
def append_usage_footer(
    text: str,
    response: Dict[str, Any],
    *,
    model_hint: Optional[str] = None,
    redis_ok: Optional[bool] = None,
) -> str:
    body = str(text or "").rstrip()
    footer = format_usage_line(response, model_hint=model_hint, redis_ok=redis_ok)
    return f"{body}\n\n{footer}" if body else footer


# [PENANDA FUNGSI: Ujian Kendiri Telemetri]
def _run_self_test() -> None:
    import json
    import os
    import urllib.request
    from pathlib import Path

    base_url = (os.getenv("COHERE_HF_BASE_URL") or "").strip()
    token = (os.getenv("COHERE_HF_TOKEN") or os.getenv("SSE_HF_TOKEN") or os.getenv("HF_TOKEN") or "").strip()
    if not token or not base_url:
        env_file = Path(__file__).resolve().parent.parent / ".env.local"
        for raw in env_file.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k, v = k.strip(), v.strip().strip('"').strip("'")
            if k == "COHERE_HF_BASE_URL" and not base_url:
                base_url = v
            if k in ("COHERE_HF_TOKEN", "SSE_HF_TOKEN", "HF_TOKEN") and not token:
                token = v

    base_url = (base_url or "https://braderdin007-mini-engine.hf.space").rstrip("/")
    if base_url.endswith("/v1"):
        base_url = base_url[:-3].rstrip("/")

    # Semak status Redis sekali sahaja
    s_req = urllib.request.Request(
        f"{base_url}/cohere/status",
        headers={"Authorization": f"Bearer {token}"},
    )
    with urllib.request.urlopen(s_req, timeout=30) as sr:
        status = json.loads(sr.read().decode("utf-8"))
    redis_ok = bool(status.get("redis_ping_ok", False))

    # Panggil /cohere/chat sekali & cetak dengan footer [usage]
    payload = {
        "model": "north-mini-code-1.0",
        "messages": [{"role": "user", "content": "Say hello in 5 words."}],
        "thinking": {"type": "disabled"},
        "max_tokens": 64,
    }
    req = urllib.request.Request(
        f"{base_url}/cohere/chat",
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    print(append_usage_footer(data.get("text", ""), data, redis_ok=redis_ok))


if __name__ == "__main__":
    _run_self_test()
