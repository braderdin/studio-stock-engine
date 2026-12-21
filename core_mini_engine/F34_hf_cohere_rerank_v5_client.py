# ==============================================================================
# PEMBERITAHUAN:
#   Modul klien Cohere Rerank API v2 (rerank-v5.0-pro & rerank-v5.0-fast)
#   melalui proksi sifar-CPU HF Space `braderdin007/mini-engine` (/cohere/rerank).
#   Pemprosesan backend menggunakan Bahasa Inggeris 100%; terjemahan BM frontend
#   diuruskan oleh Qwen 3.5 4B secara berasingan.
# ==============================================================================

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_HF_BASE_URL = "https://braderdin007-mini-engine.hf.space"
MODEL_RERANK_PRO = "rerank-v5.0-pro"
MODEL_RERANK_FAST = "rerank-v5.0-fast"


# [PENANDA FUNGSI: Muat Turun Kredensial Proksi HF]
def _load_env_file(env_path: Path) -> Dict[str, str]:
    values: Dict[str, str] = {}
    if not env_path.is_file():
        return values
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and v:
            values[k] = v
    return values


def resolve_credentials() -> Tuple[str, str, str]:
    base_url = (os.getenv("COHERE_HF_BASE_URL") or "").strip().rstrip("/")
    token = (os.getenv("COHERE_HF_TOKEN") or os.getenv("SSE_HF_TOKEN") or os.getenv("HF_TOKEN") or "").strip()
    source = "env"

    if not token or not base_url:
        env_file = Path(__file__).resolve().parent.parent / ".env.local"
        env_data = _load_env_file(env_file)
        if not base_url:
            base_url = (env_data.get("COHERE_HF_BASE_URL") or DEFAULT_HF_BASE_URL).strip().rstrip("/")
        if not token:
            token = (
                env_data.get("COHERE_HF_TOKEN")
                or env_data.get("SSE_HF_TOKEN")
                or env_data.get("HF_TOKEN")
                or ""
            ).strip()
            if token:
                source = "file:.env.local"

    if not base_url:
        base_url = DEFAULT_HF_BASE_URL
    if not token:
        raise RuntimeError("Token HF tidak dijumpai (COHERE_HF_TOKEN / SSE_HF_TOKEN / HF_TOKEN).")
    if base_url.endswith("/v1"):
        base_url = base_url[:-3].rstrip("/")
    return base_url, token, source


# [PENANDA FUNGSI: Bantu Format Dokumen YAML Berstruktur]
def format_yaml_document(data: Dict[str, Any]) -> str:
    """Format kamus metadata stok/produk kepada YAML ringkas untuk ketepatan rerank."""
    lines: List[str] = []
    for k, v in data.items():
        if isinstance(v, list):
            joined = ", ".join(str(x) for x in v)
            lines.append(f"{k}: [{joined}]")
        else:
            lines.append(f"{k}: {v}")
    return "\n".join(lines)


# [PENANDA FUNGSI: Komunikasi HTTP Proksi HF]
def _request_json(
    url: str,
    token: str,
    payload: Optional[Dict[str, Any]] = None,
    timeout_sec: int = 60,
) -> Dict[str, Any]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        method="POST" if data is not None else "GET",
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="ignore")[:400]
        raise RuntimeError(f"HF Proxy HTTP {e.code} ({url}): {err_body}") from e


def get_proxy_status(base_url: Optional[str] = None, token: Optional[str] = None) -> Dict[str, Any]:
    resolved_base, resolved_token, _ = resolve_credentials()
    return _request_json(f"{(base_url or resolved_base).rstrip('/')}/cohere/status", token or resolved_token, None, 30)


# [PENANDA FUNGSI: Panggilan Utama Rerank v5]
def rerank_documents(
    query: str,
    documents: List[str],
    *,
    model: str = MODEL_RERANK_FAST,
    top_n: Optional[int] = None,
    max_tokens_per_doc: Optional[int] = 4096,
    enable_relevant_spans: bool = False,
    spans_threshold: float = 0.2,
    max_spans: int = 2,
    priority: Optional[int] = None,
    base_url: Optional[str] = None,
    token: Optional[str] = None,
    timeout_sec: int = 60,
) -> Dict[str, Any]:
    clean_query = str(query or "").strip()
    if not clean_query:
        raise ValueError("Parameter `query` tidak boleh kosong.")
    if not documents:
        raise ValueError("Parameter `documents` tidak boleh kosong.")

    resolved_base, resolved_token, _ = resolve_credentials()
    payload: Dict[str, Any] = {
        "model": str(model),
        "query": clean_query,
        "documents": list(documents),
    }
    if top_n is not None:
        payload["top_n"] = int(top_n)
    if max_tokens_per_doc is not None:
        payload["max_tokens_per_doc"] = int(max_tokens_per_doc)
    if enable_relevant_spans:
        payload["relevant_spans"] = {
            "mode": "enabled",
            "threshold": float(spans_threshold),
            "max_spans": int(max_spans),
        }
    if priority is not None:
        payload["priority"] = int(priority)

    return _request_json(
        f"{(base_url or resolved_base).rstrip('/')}/cohere/rerank",
        token or resolved_token,
        payload,
        timeout_sec=timeout_sec,
    )


# [PENANDA FUNGSI: Ujian Kendiri F34]
def _run_self_test() -> None:
    base_url, token, source = resolve_credentials()
    print(f"[F34] Sumber kredensial : {source}")

    status = get_proxy_status(base_url=base_url, token=token)
    total_keys = status.get("total_keys", "?")
    redis_ok = status.get("redis_ok", status.get("redis_connected", status.get("redis_available", (status.get("redis") or {}).get("ok", "?") if isinstance(status.get("redis"), dict) else "?")))
    print(f"[F34] Status HF Proxy   : {total_keys} kunci | Redis OK: {redis_ok}")

    query = "Which stock photo guideline explains commercial lighting for studio portraits?"
    docs = [
        "Export final JPEG assets at sRGB color space with at least 4 megapixels and zero watermarks.",
        "Studio portraits intended for commercial stock licensing should use soft diffused key lighting and clean seamless backdrops.",
        "Audio waveforms and editorial news photographs require separate contributor submission queues.",
    ]

    for label, model_id in [("Pro ", MODEL_RERANK_PRO), ("Fast", MODEL_RERANK_FAST)]:
        res = rerank_documents(
            query=query,
            documents=docs,
            model=model_id,
            top_n=2,
            enable_relevant_spans=True,
            spans_threshold=0.2,
            max_spans=2,
            base_url=base_url,
            token=token,
        )
        results = res.get("results") or []
        top = results[0] if results else {}
        top_idx = top.get("index")
        score = float(top.get("relevance_score", 0.0))
        spans = len(top.get("relevant_spans") or [])
        key_idx = res.get("key_index", "?")
        print(f"[F34] {label} RERANK      : top_idx={top_idx} | score={score:.4f} | spans={spans} | key #{key_idx}")


if __name__ == "__main__":
    _run_self_test()
