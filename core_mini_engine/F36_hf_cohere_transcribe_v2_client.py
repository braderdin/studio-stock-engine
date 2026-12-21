# ==============================================================================
# PEMBERITAHUAN:
#   Modul klien Cohere Transcribe 2 API v2 (`cohere-transcribe-2.0` &
#   `cohere-transcribe-2.0-nano`) melalui proksi sifar-CPU HF Space
#   `braderdin007/mini-engine` (/cohere/transcribe).
#   Menyokong 14 bahasa (TIDAK termasuk Bahasa Melayu / Indonesia) dengan
#   cap masa peringkat perkataan (`word-level timestamps`).
# ==============================================================================

from __future__ import annotations

import base64
import io
import json
import mimetypes
import os
import urllib.error
import urllib.request
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

DEFAULT_HF_BASE_URL = "https://braderdin007-mini-engine.hf.space"
MODEL_TRANSCRIBE_PRO = "cohere-transcribe-2.0"
MODEL_TRANSCRIBE_NANO = "cohere-transcribe-2.0-nano"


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


# [PENANDA FUNGSI: Baca Status Redis Proksi]
def extract_redis_ok(status: Dict[str, Any]) -> Any:
    for key in ("redis_ping_ok", "redis_ok", "redis_connected", "redis_available", "redis_healthy"):
        if key in status:
            return status[key]
    nested = status.get("redis")
    if isinstance(nested, dict):
        for key in ("ok", "connected", "healthy"):
            if key in nested:
                return nested[key]
    return "?"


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


# [PENANDA FUNGSI: Panggilan Utama Transcribe 2]
def transcribe_audio(
    audio_source: Union[str, Path, bytes],
    *,
    filename: str = "sample.wav",
    content_type: Optional[str] = None,
    model: str = MODEL_TRANSCRIBE_NANO,
    language: str = "auto",
    response_format: str = "verbose_json",
    word_timestamps: bool = True,
    transcript_mode: str = "clean",
    temperature: Optional[float] = None,
    base_url: Optional[str] = None,
    token: Optional[str] = None,
    timeout_sec: int = 90,
) -> Dict[str, Any]:
    if isinstance(audio_source, bytes):
        audio_bytes = audio_source
        resolved_name = filename
    else:
        path = Path(audio_source)
        if not path.is_file():
            raise FileNotFoundError(f"Fail audio tidak dijumpai: {path}")
        audio_bytes = path.read_bytes()
        resolved_name = path.name

    if len(audio_bytes) > 25 * 1024 * 1024:
        raise ValueError("Saiz fail audio melebihi had maksimum 25 MB.")

    mime = content_type or mimetypes.guess_type(resolved_name)[0] or "audio/wav"
    resolved_base, resolved_token, _ = resolve_credentials()

    payload: Dict[str, Any] = {
        "audio_base64": base64.b64encode(audio_bytes).decode("ascii"),
        "filename": resolved_name,
        "content_type": mime,
        "model": str(model),
        "language": str(language),
        "response_format": str(response_format),
        "transcript_mode": str(transcript_mode),
    }
    if response_format == "verbose_json" and word_timestamps:
        payload["timestamp_granularities"] = ["word"]
    if temperature is not None:
        payload["temperature"] = float(temperature)

    return _request_json(
        f"{(base_url or resolved_base).rstrip('/')}/cohere/transcribe",
        token or resolved_token,
        payload,
        timeout_sec=timeout_sec,
    )


# [PENANDA FUNGSI: Ujian Kendiri F36]
def _make_silent_wav() -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00" * 16000)
    return buf.getvalue()


def _run_self_test() -> None:
    base_url, token, source = resolve_credentials()
    print(f"[F36] Sumber kredensial : {source}")

    status = get_proxy_status(base_url=base_url, token=token)
    total_keys = status.get("total_keys", "?")
    redis_ok = extract_redis_ok(status)
    print(f"[F36] Status HF Proxy   : {total_keys} kunci | Redis OK: {redis_ok}")

    wav_bytes = _make_silent_wav()
    for label, model_id in [("Pro ", MODEL_TRANSCRIBE_PRO), ("Nano", MODEL_TRANSCRIBE_NANO)]:
        res = transcribe_audio(
            wav_bytes,
            filename="silent_1s.wav",
            model=model_id,
            language="auto",
            response_format="verbose_json",
            word_timestamps=True,
            transcript_mode="clean",
            base_url=base_url,
            token=token,
        )
        dur = res.get("duration", "?")
        words = len(res.get("words") or [])
        txt = (res.get("text") or "").strip()
        key_idx = res.get("key_index", "?")
        print(f"[F36] {label} TRANSCRIBE  : dur={dur}s | words={words} | text={txt!r} | key #{key_idx}")


if __name__ == "__main__":
    _run_self_test()
