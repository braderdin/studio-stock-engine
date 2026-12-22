# -*- coding: utf-8 -*-
"""
FastAPI Router for OpenAI-compatible Base URL (/v1/*), native /cohere/chat,
/cohere/status, and /help — protected by 1x HF Token auth.
"""
from __future__ import annotations

import hmac
import json
import os
import time
import uuid
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Request  # type: ignore[import-not-found]
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse  # type: ignore[import-not-found]

from .client import CohereV2Client
from .compactor import compact_session_messages
from .config import COHERE_CONFIG
from .help_docs import build_help_markdown, build_help_payload
from .router import CohereRedisRouter


# [PENANDA FUNGSI: HF_TOKEN_AUTH_GUARD]
def _get_allowed_tokens() -> List[str]:
    tokens: List[str] = []
    for k in ("SSE_HF_TOKEN", "HF_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        v = os.getenv(k, "").strip()
        if v and v not in tokens:
            tokens.append(v)
    return tokens


def _verify_hf_bearer(request: Request) -> None:
    allowed = _get_allowed_tokens()
    if not allowed:
        raise HTTPException(
            status_code=503,
            detail="Pengesahan server tidak dikonfigurasi (tiada SSE_HF_TOKEN / HF_TOKEN).",
        )
    auth = request.headers.get("authorization", "").strip()
    if not auth.lower().startswith("bearer "):
        raise HTTPException(
            status_code=401,
            detail="Pengesahan diperlukan: guna header Authorization: Bearer <HF_TOKEN>.",
        )
    provided = auth[7:].strip()
    if not provided or not any(hmac.compare_digest(provided, tok) for tok in allowed):
        raise HTTPException(status_code=401, detail="Token HF tidak sah.")


def _map_finish_reason_to_openai(cohere_reason: str, has_tools: bool) -> str:
    r = (cohere_reason or "").upper()
    if has_tools or r == "TOOL_CALL":
        return "tool_calls"
    if r == "MAX_TOKENS":
        return "length"
    return "stop"


def _to_openai_usage(usage: Dict[str, Any]) -> Dict[str, int]:
    toks = usage.get("tokens") or {}
    p_tok = int(toks.get("input_tokens") or 0)
    c_tok = int(toks.get("output_tokens") or 0)
    return {
        "prompt_tokens": p_tok,
        "completion_tokens": c_tok,
        "total_tokens": p_tok + c_tok,
    }


def _to_openai_response(res: Dict[str, Any]) -> Dict[str, Any]:
    created = int(time.time())
    tc_out: List[Dict[str, Any]] = []
    for tc in res.get("tool_calls") or []:
        tc_out.append({
            "id": tc.get("id") or f"call_{uuid.uuid4().hex[:12]}",
            "type": "function",
            "function": {
                "name": tc["function"]["name"],
                "arguments": tc["function"]["arguments"],
            },
        })

    msg: Dict[str, Any] = {"role": "assistant", "content": res.get("text") or (None if tc_out else "")}
    if tc_out:
        msg["tool_calls"] = tc_out
    if res.get("thinking"):
        msg["reasoning_content"] = res["thinking"]

    return {
        "id": res.get("id") or f"chatcmpl-{uuid.uuid4().hex[:16]}",
        "object": "chat.completion",
        "created": created,
        "model": res.get("model", COHERE_CONFIG.default_model),
        "choices": [{
            "index": 0,
            "message": msg,
            "finish_reason": _map_finish_reason_to_openai(res.get("finish_reason", ""), bool(tc_out)),
        }],
        "usage": _to_openai_usage(res.get("usage") or {}),
        "cohere_meta": {
            "key_index": res.get("key_index"),
            "elapsed_s": res.get("elapsed_s"),
            "within_ideal_3m": res.get("within_ideal_3m"),
            "cached_tokens": (res.get("usage") or {}).get("cached_tokens", 0),
        },
    }


# [PENANDA FUNGSI: BUILD_COHERE_PROXY_ROUTER]
def build_cohere_proxy_router() -> APIRouter:
    api = APIRouter()
    router_core = CohereRedisRouter()
    client = CohereV2Client(router=router_core)

    @api.get("/help")
    @api.get("/cohere/help")
    async def cohere_help(request: Request, format: Optional[str] = None):
        base = str(request.base_url).rstrip("/")
        if (format or "").lower() == "md":
            return PlainTextResponse(build_help_markdown(base), media_type="text/markdown")
        return JSONResponse(build_help_payload(base))

    @api.get("/cohere/status")
    async def cohere_status(request: Request):
        _verify_hf_bearer(request)
        return JSONResponse(router_core.status_summary())

    @api.get("/v1/models")
    async def list_models(request: Request):
        _verify_hf_bearer(request)
        now_ts = int(time.time())
        return JSONResponse({
            "object": "list",
            "data": [
                {"id": "north-mini-code-1.0", "object": "model", "created": now_ts, "owned_by": "cohere-proxy"},
                {"id": "Qwen3-Embedding-0.6B-Q8_0.gguf", "object": "model", "created": now_ts, "owned_by": "mini-engine-local"},
            ],
        })

    @api.post("/v1/chat/completions")
    async def openai_chat_completions(request: Request):
        _verify_hf_bearer(request)
        body = await request.json()
        messages = body.get("messages") or []
        if not isinstance(messages, list) or not messages:
            raise HTTPException(status_code=400, detail="Parameter `messages` diperlukan.")

        session_id = str(body.get("session_id") or request.headers.get("x-session-id") or "").strip()
        if session_id and len(messages) == 1:
            history = router_core.load_session_messages(session_id)
            if history:
                messages = history + messages

        stream = bool(body.get("stream", False))
        call_kwargs: Dict[str, Any] = {
            "model": body.get("model") or COHERE_CONFIG.default_model,
            "max_tokens": body.get("max_tokens"),
            "temperature": body.get("temperature"),
            "p": body.get("top_p", body.get("p")),
            "k": body.get("top_k", body.get("k")),
            "tools": body.get("tools"),
            "tool_choice": body.get("tool_choice"),
            "strict_tools": body.get("strict_tools"),
            "thinking": body.get("thinking"),
            "response_format": body.get("response_format"),
            "stop_sequences": body.get("stop"),
        }

        if not stream:
            try:
                res = client.chat(messages=messages, stream=False, **call_kwargs)
            except ValueError as ve:
                raise HTTPException(status_code=400, detail=str(ve))
            except Exception as exc:
                raise HTTPException(status_code=502, detail=str(exc))

            if session_id and res.get("text"):
                router_core.save_session_messages(
                    session_id,
                    (messages + [{"role": "assistant", "content": res["text"]}])[-200:],
                )
            return JSONResponse(_to_openai_response(res))

        # OpenAI SSE Streaming response
        def _sse_gen():
            cid = f"chatcmpl-{uuid.uuid4().hex[:16]}"
            created = int(time.time())
            model_name = call_kwargs["model"]
            chunks: List[str] = []

            try:
                res = client.chat(
                    messages=messages,
                    stream=True,
                    on_text_delta=lambda ch: chunks.append(ch),
                    **call_kwargs,
                )
            except Exception as exc:
                err_evt = {"error": {"message": str(exc), "type": "proxy_error"}}
                yield f"data: {json.dumps(err_evt)}\n\n"
                yield "data: [DONE]\n\n"
                return

            if res.get("text"):
                chunk_obj = {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": res["text"]}, "finish_reason": None}],
                }
                yield f"data: {json.dumps(chunk_obj, ensure_ascii=False)}\n\n"

            tc_out = res.get("tool_calls") or []
            if tc_out:
                tc_deltas = [
                    {
                        "index": i,
                        "id": tc.get("id") or f"call_{uuid.uuid4().hex[:12]}",
                        "type": "function",
                        "function": {"name": tc["function"]["name"], "arguments": tc["function"]["arguments"]},
                    }
                    for i, tc in enumerate(tc_out)
                ]
                tc_chunk = {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [{"index": 0, "delta": {"tool_calls": tc_deltas}, "finish_reason": None}],
                }
                yield f"data: {json.dumps(tc_chunk, ensure_ascii=False)}\n\n"

            end_obj = {
                "id": cid,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [{
                    "index": 0,
                    "delta": {},
                    "finish_reason": _map_finish_reason_to_openai(res.get("finish_reason", ""), bool(tc_out)),
                }],
            }
            yield f"data: {json.dumps(end_obj, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"

            if session_id and res.get("text"):
                router_core.save_session_messages(
                    session_id,
                    (messages + [{"role": "assistant", "content": res["text"]}])[-200:],
                )

        return StreamingResponse(_sse_gen(), media_type="text/event-stream")

    @api.post("/cohere/chat")
    async def native_cohere_chat(request: Request):
        _verify_hf_bearer(request)
        body = await request.json()
        messages = body.get("messages") or []
        if not isinstance(messages, list) or not messages:
            raise HTTPException(status_code=400, detail="Parameter `messages` diperlukan.")

        session_id = str(body.get("session_id") or "").strip()
        if session_id and len(messages) == 1:
            history = router_core.load_session_messages(session_id)
            if history:
                messages = history + messages

        compact_meta: Optional[Dict[str, Any]] = None
        if session_id or body.get("compact_threshold_tokens"):
            messages, compact_meta = compact_session_messages(
                client=client,
                model=body.get("model"),
                messages=messages,
                enabled=body.get("auto_compact"),
                threshold_override=body.get("compact_threshold_tokens"),
                keep_recent_override=body.get("compact_keep_recent"),
            )
            if session_id and compact_meta.get("compacted"):
                router_core.save_session_messages(session_id, messages[-200:])

        try:
            res = client.chat(
                messages=messages,
                model=body.get("model"),
                stream=bool(body.get("stream", False)),
                max_tokens=body.get("max_tokens"),
                temperature=body.get("temperature"),
                p=body.get("p", body.get("top_p")),
                k=body.get("k", body.get("top_k")),
                tools=body.get("tools"),
                tool_choice=body.get("tool_choice"),
                strict_tools=body.get("strict_tools"),
                thinking=body.get("thinking"),
                response_format=body.get("response_format"),
                documents=body.get("documents"),
                safety_mode=body.get("safety_mode"),
                stop_sequences=body.get("stop_sequences"),
            )
        except ValueError as ve:
            raise HTTPException(status_code=400, detail=str(ve))
        except Exception as exc:
            raise HTTPException(status_code=502, detail=str(exc))

        if session_id and res.get("text"):
            router_core.save_session_messages(
                session_id,
                (messages + [{"role": "assistant", "content": res["text"]}])[-200:],
            )
        if compact_meta is not None:
            res["compaction"] = compact_meta
        return JSONResponse(res)

    @api.post("/cohere/embed")
    async def native_cohere_embed(request: Request):
        _verify_hf_bearer(request)
        body = await request.json()
        try:
            res = client.embed(
                model=body.get("model") or "embed-v5.0-fast",
                input_type=body.get("input_type") or "search_document",
                texts=body.get("texts"),
                images=body.get("images"),
                inputs=body.get("inputs"),
                output_dimension=body.get("output_dimension"),
                embedding_types=body.get("embedding_types"),
                truncate=body.get("truncate"),
                max_tokens=body.get("max_tokens"),
                priority=body.get("priority"),
            )
        except ValueError as ve:
            raise HTTPException(status_code=400, detail=str(ve))
        except Exception as exc:
            raise HTTPException(status_code=502, detail=str(exc))
        return JSONResponse(res)

    @api.post("/cohere/rerank")
    async def native_cohere_rerank(request: Request):
        _verify_hf_bearer(request)
        body = await request.json()
        try:
            res = client.rerank(
                query=body.get("query") or "",
                documents=body.get("documents") or [],
                model=body.get("model") or "rerank-v5.0-fast",
                top_n=body.get("top_n"),
                max_tokens_per_doc=body.get("max_tokens_per_doc"),
                relevant_spans=body.get("relevant_spans"),
                priority=body.get("priority"),
            )
        except ValueError as ve:
            raise HTTPException(status_code=400, detail=str(ve))
        except Exception as exc:
            raise HTTPException(status_code=502, detail=str(exc))
        return JSONResponse(res)

    @api.post("/cohere/parse")
    async def native_cohere_parse(request: Request):
        _verify_hf_bearer(request)
        body = await request.json()
        doc = body.get("document")
        if not isinstance(doc, dict) and body.get("image_url"):
            doc = {"type": "image_url", "image_url": body.get("image_url")}
        try:
            res = client.parse(
                document=doc or {},
                model=body.get("model") or "parse-v5.1",
                output_format=body.get("output_format") or "markdown",
            )
        except ValueError as ve:
            raise HTTPException(status_code=400, detail=str(ve))
        except Exception as exc:
            raise HTTPException(status_code=502, detail=str(exc))
        return JSONResponse(res)

    @api.post("/cohere/transcribe")
    async def native_cohere_transcribe(request: Request):
        _verify_hf_bearer(request)
        body = await request.json()
        try:
            res = client.transcribe(
                audio_base64=body.get("audio_base64") or "",
                filename=body.get("filename") or "sample.wav",
                content_type=body.get("content_type") or "audio/wav",
                model=body.get("model") or "cohere-transcribe-2.0-nano",
                language=body.get("language") or "auto",
                response_format=body.get("response_format") or "verbose_json",
                timestamp_granularities=body.get("timestamp_granularities"),
                transcript_mode=body.get("transcript_mode"),
                temperature=body.get("temperature"),
            )
        except ValueError as ve:
            raise HTTPException(status_code=400, detail=str(ve))
        except Exception as exc:
            raise HTTPException(status_code=502, detail=str(exc))
        return JSONResponse(res)

    return api
