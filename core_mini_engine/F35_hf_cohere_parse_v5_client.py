# ==============================================================================
# PEMBERITAHUAN:
#   Modul klien Cohere Parse API v2 (`parse-v5.1`) melalui proksi sifar-CPU
#   HF Space `braderdin007/mini-engine` (/cohere/parse).
#   Menukar gambar dokumen (jadual, borang, resit, halaman laporan) kepada
#   output berstruktur (`markdown` dengan jadual HTML atau `blocks` bersama
#   koordinat bounding box). PDF mentah perlu ditukar ke imej dahulu.
# ==============================================================================

from __future__ import annotations

import base64
import io
import json
import mimetypes
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

DEFAULT_HF_BASE_URL = "https://braderdin007-mini-engine.hf.space"
MODEL_PARSE_V5_1 = "parse-v5.1"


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
    if base_url.endswith("/v1"):
        base_url = base_url[:-3].rstrip("/")
    if not token:
        raise RuntimeError("Token HF tidak dijumpai (COHERE_HF_TOKEN / SSE_HF_TOKEN / HF_TOKEN).")
    return base_url, token, source


# [PENANDA FUNGSI: Tukar Fail Imej Lokal ke Data URI]
def encode_image_to_data_uri(image_source: Union[str, Path]) -> str:
    if isinstance(image_source, str):
        s = image_source.strip()
        if s.startswith(("http://", "https://", "data:image/")):
            return s
        path = Path(s)
    else:
        path = image_source

    if not path.is_file():
        raise FileNotFoundError(f"Fail imej tidak dijumpai: {path}")

    mime, _ = mimetypes.guess_type(str(path))
    mime = mime or "image/png"
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


# [PENANDA FUNGSI: Komunikasi HTTP Proksi HF]
def _request_json(
    url: str,
    token: str,
    payload: Optional[Dict[str, Any]] = None,
    timeout_sec: int = 90,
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


# [PENANDA FUNGSI: Panggilan Utama Parse v5.1]
def parse_document(
    image_source: Union[str, Path],
    *,
    output_format: str = "markdown",
    model: str = MODEL_PARSE_V5_1,
    base_url: Optional[str] = None,
    token: Optional[str] = None,
    timeout_sec: int = 90,
) -> Dict[str, Any]:
    fmt = str(output_format or "markdown").strip().lower()
    if fmt not in ("markdown", "blocks"):
        raise ValueError("Parameter `output_format` mesti 'markdown' atau 'blocks'.")

    resolved_base, resolved_token, _ = resolve_credentials()
    image_url = encode_image_to_data_uri(image_source)

    payload: Dict[str, Any] = {
        "model": str(model),
        "document": {
            "type": "image_url",
            "image_url": image_url,
        },
        "output_format": fmt,
    }
    return _request_json(
        f"{(base_url or resolved_base).rstrip('/')}/cohere/parse",
        token or resolved_token,
        payload,
        timeout_sec=timeout_sec,
    )


# [PENANDA FUNGSI: Ujian Kendiri F35]
def _build_synthetic_report_uri() -> str:
    try:
        from PIL import Image, ImageDraw

        img = Image.new("RGB", (760, 320), "white")
        draw = ImageDraw.Draw(img)
        draw.text((28, 24), "STUDIO STOCK REPORT - Q4 2026", fill="black")
        draw.line([(28, 52), (732, 52)], fill="black", width=2)
        draw.text((28, 68), "Summary of approved commercial assets.", fill="black")
        rows = [("Category", "Approved"), ("Studio Portraits", "124"), ("Editorial Photos", "58")]
        for i, (c1, c2) in enumerate(rows):
            y1 = 115 + i * 48
            y2 = y1 + 48
            draw.rectangle([28, y1, 420, y2], outline="black", width=2)
            draw.rectangle([420, y1, 680, y2], outline="black", width=2)
            draw.text((42, y1 + 16), c1, fill="black")
            draw.text((436, y1 + 16), c2, fill="black")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/png;base64,{b64}"
    except Exception:
        return "https://cohere.com/favicon-32x32.png"


def _run_self_test() -> None:
    base_url, token, source = resolve_credentials()
    print(f"[F35] Sumber kredensial : {source}")

    status = get_proxy_status(base_url=base_url, token=token)
    total_keys = status.get("total_keys", "?")
    redis_ok = status.get("redis_ping_ok", status.get("redis_ok", "?"))
    print(f"[F35] Status HF Proxy   : {total_keys} kunci | Redis OK: {redis_ok}")

    img_uri = _build_synthetic_report_uri()
    for mode in ("markdown", "blocks"):
        res = parse_document(img_uri, output_format=mode, base_url=base_url, token=token)
        pages = res.get("pages") or []
        p0 = pages[0] if pages else {}
        key_idx = res.get("key_index", "?")
        finish = res.get("finish_reason", "?")
        if mode == "markdown":
            content = ((p0.get("markdown") or {}).get("content") or "").replace("\n", " ")
            has_table = "<table" in content.lower()
            print(f"[F35] MARKDOWN          : table_html={has_table} | len={len(content)} | {finish} | key #{key_idx}")
        else:
            blocks = p0.get("blocks") or []
            types = sorted({str(b.get("type", "?")) for b in blocks})
            print(f"[F35] BLOCKS            : blocks={len(blocks)} | types={types} | {finish} | key #{key_idx}")


if __name__ == "__main__":
    _run_self_test()
