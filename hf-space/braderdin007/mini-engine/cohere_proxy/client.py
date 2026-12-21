# -*- coding: utf-8 -*-
"""
Cohere API v2 Client (north-mini-code-1.0) with config.py defaults,
p/k/temperature/max_tokens overrides, thinking, MCP tools, and SSE streaming.
"""
from __future__ import annotations

import base64
import json
from pathlib import Path
import time
import uuid
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Tuple

from .config import COHERE_CONFIG
from .router import CohereRedisRouter

COHERE_V2_CHAT_URL = "https://api.cohere.com/v2/chat"
TRANSIENT_FAILOVER_CODES = {429, 500, 503, 504}
INVALID_KEY_CODES = {401, 403}


# [PENANDA FUNGSI: NORMALIZE_MCP_TOOLS]
def normalize_tools_for_cohere(tools: Optional[List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    if not tools:
        return []
    out: List[Dict[str, Any]] = []
    for raw in tools:
        if not isinstance(raw, dict):
            continue
        if raw.get("type") == "function" and isinstance(raw.get("function"), dict):
            fn = raw["function"]
            params = fn.get("parameters") or fn.get("inputSchema") or {"type": "object", "properties": {}}
            name = str(fn.get("name", "")).strip()
            if name:
                out.append({
                    "type": "function",
                    "function": {"name": name, "description": str(fn.get("description", "")).strip(), "parameters": params},
                })
        elif "name" in raw:
            params = raw.get("parameters") or raw.get("inputSchema") or {"type": "object", "properties": {}}
            name = str(raw.get("name", "")).strip()
            if name:
                out.append({
                    "type": "function",
                    "function": {"name": name, "description": str(raw.get("description", "")).strip(), "parameters": params},
                })
    return out


# [PENANDA FUNGSI: NORMALIZE_OPENAI_MESSAGES_TO_COHERE]
def normalize_messages_to_cohere(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for m in messages:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role", "user")).strip().lower()
        if role == "tool":
            content = m.get("content", "")
            if isinstance(content, list):
                out.append({"role": "tool", "tool_call_id": str(m.get("tool_call_id", "")), "content": content})
            else:
                out.append({
                    "role": "tool",
                    "tool_call_id": str(m.get("tool_call_id", "")),
                    "content": [{"type": "document", "document": {"data": str(content)}}],
                })
        elif role == "assistant" and m.get("tool_calls"):
            entry: Dict[str, Any] = {"role": "assistant", "tool_calls": m["tool_calls"]}
            if m.get("tool_plan"):
                entry["tool_plan"] = str(m["tool_plan"])
            if m.get("content"):
                entry["content"] = m["content"]
            out.append(entry)
        else:
            out.append(dict(m))
    return out


def _parse_json_args(raw_args: Any) -> Tuple[Any, bool]:
    if isinstance(raw_args, dict):
        return raw_args, True
    if not isinstance(raw_args, str):
        return {}, False
    text = raw_args.strip()
    if not text:
        return {}, True
    try:
        return json.loads(text), True
    except json.JSONDecodeError:
        return {"_raw_invalid_json": text}, False


def _normalize_tool_calls(tool_calls: Optional[List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for tc in tool_calls or []:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") or {}
        raw_args = fn.get("arguments", "{}")
        parsed, valid = _parse_json_args(raw_args)
        out.append({
            "id": str(tc.get("id", "")),
            "type": tc.get("type", "function"),
            "function": {
                "name": str(fn.get("name", "")),
                "arguments": raw_args if isinstance(raw_args, str) else json.dumps(raw_args, ensure_ascii=False),
            },
            "parsed_arguments": parsed,
            "arguments_valid_json": valid,
        })
    return out


# [PENANDA FUNGSI: BUILD_COHERE_PAYLOAD]
def build_cohere_v2_payload(
    messages: List[Dict[str, Any]],
    model: Optional[str] = None,
    stream: bool = False,
    max_tokens: Optional[int] = None,
    temperature: Optional[float] = None,
    p: Optional[float] = None,
    k: Optional[int] = None,
    tools: Optional[List[Dict[str, Any]]] = None,
    tool_choice: Optional[str] = None,
    strict_tools: Optional[bool] = None,
    thinking: Optional[Dict[str, Any]] = None,
    response_format: Optional[Dict[str, Any]] = None,
    documents: Optional[List[Dict[str, Any]]] = None,
    safety_mode: Optional[str] = None,
    stop_sequences: Optional[List[str]] = None,
) -> Dict[str, Any]:
    target_model = (model or COHERE_CONFIG.default_model).strip()
    norm_tools = normalize_tools_for_cohere(tools)

    if response_format and (norm_tools or documents):
        raise ValueError("Konflik Cohere v2: response_format tidak boleh digabung dengan tools atau documents.")

    payload: Dict[str, Any] = {
        "model": target_model,
        "messages": normalize_messages_to_cohere(messages),
        "stream": bool(stream),
    }

    eff_max_tokens = max_tokens if max_tokens is not None else COHERE_CONFIG.default_max_tokens
    if eff_max_tokens is not None:
        payload["max_tokens"] = max(1, min(int(eff_max_tokens), COHERE_CONFIG.max_output_tokens))

    eff_temp = temperature if temperature is not None else COHERE_CONFIG.default_temperature
    if eff_temp is not None:
        payload["temperature"] = float(eff_temp)

    eff_p = p if p is not None else COHERE_CONFIG.default_top_p
    if eff_p is not None:
        payload["p"] = max(0.01, min(0.99, float(eff_p)))

    eff_k = k if k is not None else COHERE_CONFIG.default_top_k
    if eff_k is not None:
        payload["k"] = max(0, min(500, int(eff_k)))

    if norm_tools:
        payload["tools"] = norm_tools
        if tool_choice in ("REQUIRED", "NONE") and not target_model.lower().startswith("north-mini"):
            payload["tool_choice"] = tool_choice
        if strict_tools is not None:
            payload["strict_tools"] = bool(strict_tools)

    _model_lc = str(payload.get("model", "")).lower()
    _no_think_model = _model_lc.startswith(("c4ai-aya", "aya-", "command-a-vision"))
    _eff_think = None if _no_think_model else (
        dict(thinking)
        if thinking is not None
        else ({"type": "enabled", "token_budget": COHERE_CONFIG.default_thinking_budget} if COHERE_CONFIG.default_thinking_enabled else None)
    )
    if _eff_think and _eff_think.get("type") == "enabled":
        _max_tok = payload.get("max_tokens")
        if _max_tok is not None:
            if _max_tok < 64:
                _eff_think = None
            else:
                _budget = int(_eff_think.get("token_budget", COHERE_CONFIG.default_thinking_budget))
                _eff_think["token_budget"] = max(1, min(_budget, int(_max_tok)))
    if _eff_think:
        payload["thinking"] = _eff_think

    if response_format:
        payload["response_format"] = response_format
    if documents:
        payload["documents"] = documents

    eff_safety = (safety_mode or COHERE_CONFIG.default_safety_mode or "").upper()
    if eff_safety in ("CONTEXTUAL", "STRICT"):
        payload["safety_mode"] = eff_safety

    if stop_sequences:
        payload["stop_sequences"] = list(stop_sequences)

    return payload


# [PENANDA FUNGSI: PARSERS_STREAM_AND_NON_STREAM]
def _parse_non_stream(data: Dict[str, Any]) -> Dict[str, Any]:
    msg = data.get("message") or {}
    texts: List[str] = []
    thinks: List[str] = []
    content = msg.get("content")
    if isinstance(content, list):
        for b in content:
            if not isinstance(b, dict):
                continue
            if b.get("type") == "text" and isinstance(b.get("text"), str):
                texts.append(b["text"])
            elif b.get("type") == "thinking" and isinstance(b.get("thinking"), str):
                thinks.append(b["thinking"])
    elif isinstance(content, str):
        texts.append(content)
    return {
        "id": data.get("id", ""),
        "finish_reason": data.get("finish_reason", ""),
        "text": "".join(texts),
        "thinking": "".join(thinks),
        "tool_plan": str(msg.get("tool_plan") or ""),
        "tool_calls": _normalize_tool_calls(msg.get("tool_calls")),
        "usage": data.get("usage") or {},
    }


def _parse_sse(
    resp: Any,
    on_text_delta: Optional[Callable[[str], None]] = None,
    on_thinking_delta: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    msg_id = ""
    finish_reason = ""
    usage: Dict[str, Any] = {}
    texts: List[str] = []
    thinks: List[str] = []
    plans: List[str] = []
    tc_map: Dict[int, Dict[str, Any]] = {}
    tc_order: List[int] = []
    cur_event = ""
    data_lines: List[str] = []

    def _flush() -> None:
        nonlocal msg_id, finish_reason, usage, cur_event, data_lines
        if not data_lines:
            cur_event = ""
            return
        raw = "\n".join(data_lines).strip()
        data_lines = []
        evt_t = cur_event
        cur_event = ""
        if not raw or raw == "[DONE]":
            return
        try:
            evt = json.loads(raw)
        except json.JSONDecodeError:
            return
        et = evt.get("type") or evt_t
        if et == "message-start":
            msg_id = str(evt.get("id") or "")
        elif et == "content-delta":
            cd = ((evt.get("delta") or {}).get("message") or {}).get("content") or {}
            if isinstance(cd.get("text"), str):
                texts.append(cd["text"])
                if on_text_delta:
                    on_text_delta(cd["text"])
            if isinstance(cd.get("thinking"), str):
                thinks.append(cd["thinking"])
                if on_thinking_delta:
                    on_thinking_delta(cd["thinking"])
        elif et == "tool-plan-delta":
            tp = ((evt.get("delta") or {}).get("message") or {}).get("tool_plan")
            if isinstance(tp, str):
                plans.append(tp)
        elif et == "tool-call-start":
            idx = int(evt.get("index", len(tc_order)))
            tc = ((evt.get("delta") or {}).get("message") or {}).get("tool_calls") or {}
            fn = tc.get("function") or {}
            tc_map[idx] = {
                "id": str(tc.get("id", "")),
                "type": tc.get("type", "function"),
                "function": {"name": str(fn.get("name", "")), "arguments": str(fn.get("arguments", ""))},
            }
            if idx not in tc_order:
                tc_order.append(idx)
        elif et == "tool-call-delta":
            idx = int(evt.get("index", 0))
            tc = ((evt.get("delta") or {}).get("message") or {}).get("tool_calls") or {}
            arg_chunk = (tc.get("function") or {}).get("arguments")
            if idx in tc_map and isinstance(arg_chunk, str):
                tc_map[idx]["function"]["arguments"] += arg_chunk
        elif et == "message-end":
            d = evt.get("delta") or {}
            finish_reason = str(d.get("finish_reason") or finish_reason)
            if isinstance(d.get("usage"), dict):
                usage = d["usage"]

    for raw_line in resp:
        line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
        if line == "":
            _flush()
        elif line.startswith("event:"):
            cur_event = line[6:].strip()
        elif line.startswith("data:"):
            data_lines.append(line[5:].lstrip())
    _flush()

    return {
        "id": msg_id,
        "finish_reason": finish_reason,
        "text": "".join(texts),
        "thinking": "".join(thinks),
        "tool_plan": "".join(plans),
        "tool_calls": _normalize_tool_calls([tc_map[i] for i in tc_order if i in tc_map]),
        "usage": usage,
    }


# [PENANDA FUNGSI: COHERE_V2_CLIENT]
class CohereV2Client:
    def __init__(self, router: Optional[CohereRedisRouter] = None) -> None:
        self.router = router or CohereRedisRouter()

    def chat(
        self,
        messages: List[Dict[str, Any]],
        **kwargs: Any,
    ) -> Dict[str, Any]:
        stream = bool(kwargs.pop("stream", False))
        on_text_delta = kwargs.pop("on_text_delta", None)
        on_thinking_delta = kwargs.pop("on_thinking_delta", None)
        max_attempts = kwargs.pop("max_attempts", None)

        payload = build_cohere_v2_payload(messages=messages, stream=stream, **kwargs)
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")

        attempts_limit = min(int(max_attempts or self.router.total_keys), max(1, self.router.total_keys))
        tried: set[int] = set()
        attempt_logs: List[Dict[str, Any]] = []
        last_err: Optional[Exception] = None

        for attempt_no in range(1, attempts_limit + 1):
            lease = self.router.acquire_key(exclude_indices=tried, apply_delay=True)
            tried.add(lease.index)
            t0 = time.monotonic()
            req = urllib.request.Request(
                COHERE_V2_CHAT_URL,
                data=body,
                method="POST",
                headers={
                    "Authorization": f"Bearer {lease.api_key}",
                    "Content-Type": "application/json",
                    "Accept": "text/event-stream" if stream else "application/json",
                    "X-Client-Name": COHERE_CONFIG.client_name,
                },
            )
            try:
                with urllib.request.urlopen(req, timeout=COHERE_CONFIG.request_timeout_sec) as resp:
                    parsed = _parse_sse(resp, on_text_delta=on_text_delta, on_thinking_delta=on_thinking_delta) if stream else _parse_non_stream(json.loads(resp.read().decode("utf-8")))
                elapsed = round(time.monotonic() - t0, 3)
                parsed.update({
                    "model": payload["model"],
                    "stream": stream,
                    "key_index": lease.index,
                    "rr_counter": lease.rr_counter,
                    "wait_applied_s": lease.wait_applied_s,
                    "elapsed_s": elapsed,
                    "within_ideal_3m": elapsed <= COHERE_CONFIG.ideal_max_sec,
                    "attempts": attempt_no,
                    "attempt_logs": attempt_logs,
                })
                return parsed
            except urllib.error.HTTPError as e:
                elapsed = round(time.monotonic() - t0, 3)
                err_body = e.read().decode("utf-8", errors="ignore")[:240]
                code = int(e.code)
                if code in TRANSIENT_FAILOVER_CODES or code in INVALID_KEY_CODES:
                    ttl = self.router.mark_cooldown(lease.index, code, reason=err_body)
                    attempt_logs.append({"attempt": attempt_no, "key_index": lease.index, "status": code, "cooldown_ttl_s": ttl, "elapsed_s": elapsed})
                    last_err = RuntimeError(f"HTTP {code} on key #{lease.index:02d}")
                    continue
                raise RuntimeError(f"Cohere HTTP {code} (key #{lease.index:02d}): {err_body}") from e
            except Exception as e:
                elapsed = round(time.monotonic() - t0, 3)
                attempt_logs.append({"attempt": attempt_no, "key_index": lease.index, "status": "network_or_timeout", "error": str(e)[:160], "elapsed_s": elapsed})
                last_err = e
                continue

        raise RuntimeError(f"Semua {attempts_limit} cubaan kunci Cohere gagal. Ralat terakhir: {last_err}")


    def embed(
        self,
        model: str = "embed-v5.0-fast",
        input_type: str = "search_document",
        texts: Optional[List[str]] = None,
        images: Optional[List[str]] = None,
        inputs: Optional[List[Dict[str, Any]]] = None,
        output_dimension: Optional[int] = None,
        embedding_types: Optional[List[str]] = None,
        truncate: Optional[str] = None,
        max_tokens: Optional[int] = None,
        priority: Optional[int] = None,
        max_attempts: Optional[int] = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "model": str(model or "embed-v5.0-fast"),
            "input_type": str(input_type or "search_document"),
        }
        if texts is not None:
            payload["texts"] = list(texts)
        if images is not None:
            payload["images"] = list(images)
        if inputs is not None:
            payload["inputs"] = list(inputs)
        if not (texts or images or inputs):
            raise ValueError("Sekurang-kurangnya satu daripada `texts`, `images`, atau `inputs` diperlukan.")
        if output_dimension is not None:
            payload["output_dimension"] = int(output_dimension)
        if embedding_types is not None:
            payload["embedding_types"] = list(embedding_types)
        if truncate is not None:
            payload["truncate"] = str(truncate)
        if max_tokens is not None:
            payload["max_tokens"] = int(max_tokens)
        if priority is not None:
            payload["priority"] = int(priority)

        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        attempts_limit = int(max_attempts or max(1, min(getattr(self.router, "total_keys", 1), 8)))
        tried: set = set()
        attempt_logs: List[Dict[str, Any]] = []
        last_err: Optional[Exception] = None

        for attempt_no in range(1, attempts_limit + 1):
            lease = self.router.acquire_key(exclude_indices=tried, apply_delay=True)
            tried.add(lease.index)
            t0 = time.monotonic()
            req = urllib.request.Request(
                "https://api.cohere.com/v2/embed",
                data=body,
                method="POST",
                headers={
                    "Authorization": f"Bearer {lease.api_key}",
                    "Content-Type": "application/json",
                    "Accept": "application/json",
                    "X-Client-Name": COHERE_CONFIG.client_name,
                },
            )
            try:
                with urllib.request.urlopen(req, timeout=COHERE_CONFIG.request_timeout_sec) as resp:
                    parsed = json.loads(resp.read().decode("utf-8"))
                elapsed = round(time.monotonic() - t0, 3)
                parsed.update({
                    "model": payload["model"],
                    "key_index": lease.index,
                    "rr_counter": lease.rr_counter,
                    "wait_applied_s": lease.wait_applied_s,
                    "elapsed_s": elapsed,
                    "attempts": attempt_no,
                    "attempt_logs": attempt_logs,
                })
                return parsed
            except urllib.error.HTTPError as e:
                elapsed = round(time.monotonic() - t0, 3)
                err_body = e.read().decode("utf-8", errors="ignore")[:240]
                code = int(e.code)
                if code in TRANSIENT_FAILOVER_CODES or code in INVALID_KEY_CODES:
                    ttl = self.router.mark_cooldown(lease.index, code, reason=err_body)
                    attempt_logs.append({"attempt": attempt_no, "key_index": lease.index, "status": code, "cooldown_ttl_s": ttl, "elapsed_s": elapsed})
                    last_err = RuntimeError(f"HTTP {code} on key #{lease.index:02d}")
                    continue
                raise RuntimeError(f"Cohere Embed HTTP {code} (key #{lease.index:02d}): {err_body}") from e
            except Exception as e:
                elapsed = round(time.monotonic() - t0, 3)
                attempt_logs.append({"attempt": attempt_no, "key_index": lease.index, "status": "network_or_timeout", "error": str(e)[:160], "elapsed_s": elapsed})
                last_err = e
                continue

        raise RuntimeError(f"Semua {attempts_limit} cubaan kunci Cohere Embed gagal. Ralat terakhir: {last_err}")

    def rerank(
        self,
        *,
        query: str,
        documents: List[Any],
        model: str = "rerank-v5.0-fast",
        top_n: Optional[int] = None,
        max_tokens_per_doc: Optional[int] = None,
        relevant_spans: Optional[Dict[str, Any]] = None,
        priority: Optional[int] = None,
        max_attempts: Optional[int] = None,
    ) -> Dict[str, Any]:
        clean_query = str(query or "").strip()
        if not clean_query:
            raise ValueError("Parameter `query` diperlukan.")
        if not isinstance(documents, list) or not documents:
            raise ValueError("Parameter `documents` (senarai tidak kosong) diperlukan.")

        payload: Dict[str, Any] = {
            "model": str(model or "rerank-v5.0-fast"),
            "query": clean_query,
            "documents": list(documents),
        }
        if top_n is not None:
            payload["top_n"] = int(top_n)
        if max_tokens_per_doc is not None:
            payload["max_tokens_per_doc"] = int(max_tokens_per_doc)
        if relevant_spans is not None:
            payload["relevant_spans"] = dict(relevant_spans)
        if priority is not None:
            payload["priority"] = int(priority)

        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        attempts_limit = int(max_attempts or max(1, min(getattr(self.router, "total_keys", 1), 8)))
        tried: set = set()
        attempt_logs: List[Dict[str, Any]] = []
        last_err: Optional[Exception] = None

        for attempt_no in range(1, attempts_limit + 1):
            lease = self.router.acquire_key(exclude_indices=tried, apply_delay=True)
            tried.add(lease.index)
            t0 = time.monotonic()
            req = urllib.request.Request(
                "https://api.cohere.com/v2/rerank",
                data=body,
                method="POST",
                headers={
                    "Authorization": f"Bearer {lease.api_key}",
                    "Content-Type": "application/json",
                    "Accept": "application/json",
                    "X-Client-Name": COHERE_CONFIG.client_name,
                },
            )
            try:
                with urllib.request.urlopen(req, timeout=COHERE_CONFIG.request_timeout_sec) as resp:
                    parsed = json.loads(resp.read().decode("utf-8"))
                elapsed = round(time.monotonic() - t0, 3)
                parsed.update({
                    "model": payload["model"],
                    "key_index": lease.index,
                    "rr_counter": lease.rr_counter,
                    "wait_applied_s": lease.wait_applied_s,
                    "elapsed_s": elapsed,
                    "attempts": attempt_no,
                    "attempt_logs": attempt_logs,
                })
                return parsed
            except urllib.error.HTTPError as e:
                elapsed = round(time.monotonic() - t0, 3)
                err_body = e.read().decode("utf-8", errors="ignore")[:240]
                code = int(e.code)
                if code in TRANSIENT_FAILOVER_CODES or code in INVALID_KEY_CODES:
                    ttl = self.router.mark_cooldown(lease.index, code, reason=err_body)
                    attempt_logs.append({"attempt": attempt_no, "key_index": lease.index, "status": code, "cooldown_ttl_s": ttl, "elapsed_s": elapsed})
                    last_err = RuntimeError(f"HTTP {code} on key #{lease.index:02d}")
                    continue
                raise RuntimeError(f"Cohere Rerank HTTP {code} (key #{lease.index:02d}): {err_body}") from e
            except Exception as e:
                elapsed = round(time.monotonic() - t0, 3)
                attempt_logs.append({"attempt": attempt_no, "key_index": lease.index, "status": "network_or_timeout", "error": str(e)[:160], "elapsed_s": elapsed})
                last_err = e
                continue

        raise RuntimeError(f"Semua {attempts_limit} cubaan kunci Cohere Rerank gagal. Ralat terakhir: {last_err}")

    def parse(
        self,
        *,
        document: Dict[str, Any],
        model: str = "parse-v5.1",
        output_format: str = "markdown",
        max_attempts: Optional[int] = None,
    ) -> Dict[str, Any]:
        if not isinstance(document, dict) or not document.get("image_url"):
            raise ValueError("Parameter `document` dengan `type='image_url'` dan `image_url` diperlukan.")
        doc_payload = {
            "type": str(document.get("type") or "image_url"),
            "image_url": str(document["image_url"]).strip(),
        }
        fmt = str(output_format or "markdown").strip().lower()
        if fmt not in ("markdown", "blocks"):
            raise ValueError("Parameter `output_format` mesti 'markdown' atau 'blocks'.")

        payload: Dict[str, Any] = {
            "model": str(model or "parse-v5.1"),
            "document": doc_payload,
            "output_format": fmt,
        }

        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        attempts_limit = int(max_attempts or max(1, min(getattr(self.router, "total_keys", 1), 8)))
        tried: set = set()
        attempt_logs: List[Dict[str, Any]] = []
        last_err: Optional[Exception] = None

        for attempt_no in range(1, attempts_limit + 1):
            lease = self.router.acquire_key(exclude_indices=tried, apply_delay=True)
            tried.add(lease.index)
            t0 = time.monotonic()
            req = urllib.request.Request(
                "https://api.cohere.com/v2/parse",
                data=body,
                method="POST",
                headers={
                    "Authorization": f"Bearer {lease.api_key}",
                    "Content-Type": "application/json",
                    "Accept": "application/json",
                    "X-Client-Name": COHERE_CONFIG.client_name,
                },
            )
            try:
                with urllib.request.urlopen(req, timeout=COHERE_CONFIG.request_timeout_sec) as resp:
                    parsed = json.loads(resp.read().decode("utf-8"))
                elapsed = round(time.monotonic() - t0, 3)
                parsed.update({
                    "model": payload["model"],
                    "key_index": lease.index,
                    "rr_counter": lease.rr_counter,
                    "wait_applied_s": lease.wait_applied_s,
                    "elapsed_s": elapsed,
                    "attempts": attempt_no,
                    "attempt_logs": attempt_logs,
                })
                return parsed
            except urllib.error.HTTPError as e:
                elapsed = round(time.monotonic() - t0, 3)
                err_body = e.read().decode("utf-8", errors="ignore")[:240]
                code = int(e.code)
                if code in TRANSIENT_FAILOVER_CODES or code in INVALID_KEY_CODES:
                    ttl = self.router.mark_cooldown(lease.index, code, reason=err_body)
                    attempt_logs.append({"attempt": attempt_no, "key_index": lease.index, "status": code, "cooldown_ttl_s": ttl, "elapsed_s": elapsed})
                    last_err = RuntimeError(f"HTTP {code} on key #{lease.index:02d}")
                    continue
                raise RuntimeError(f"Cohere Parse HTTP {code} (key #{lease.index:02d}): {err_body}") from e
            except Exception as e:
                elapsed = round(time.monotonic() - t0, 3)
                attempt_logs.append({"attempt": attempt_no, "key_index": lease.index, "status": "network_or_timeout", "error": str(e)[:160], "elapsed_s": elapsed})
                last_err = e
                continue

        raise RuntimeError(f"Semua {attempts_limit} cubaan kunci Cohere Parse gagal. Ralat terakhir: {last_err}")

    def transcribe(
        self,
        *,
        audio_base64: str,
        filename: str = "sample.wav",
        content_type: str = "audio/wav",
        model: str = "cohere-transcribe-2.0-nano",
        language: str = "auto",
        response_format: str = "verbose_json",
        timestamp_granularities: Optional[List[str]] = None,
        transcript_mode: Optional[str] = "clean",
        temperature: Optional[float] = None,
        max_attempts: Optional[int] = None,
    ) -> Dict[str, Any]:
        clean_b64 = str(audio_base64 or "").strip()
        if not clean_b64:
            raise ValueError("Parameter `audio_base64` diperlukan.")
        try:
            audio_bytes = base64.b64decode(clean_b64)
        except Exception as exc:
            raise ValueError("`audio_base64` tidak sah.") from exc
        if not audio_bytes:
            raise ValueError("Fail audio kosong.")
        if len(audio_bytes) > 25 * 1024 * 1024:
            raise ValueError("Saiz fail audio melebihi had maksimum 25 MB.")

        model_id = str(model or "cohere-transcribe-2.0-nano").strip()
        fields: List[Tuple[str, str]] = [
            ("model", model_id),
            ("language", str(language or "auto").strip()),
        ]
        if response_format:
            fields.append(("response_format", str(response_format).strip()))
        if timestamp_granularities:
            for g in timestamp_granularities:
                if str(g).strip():
                    fields.append(("timestamp_granularities[]", str(g).strip()))
        if transcript_mode:
            fields.append(("transcript_mode", str(transcript_mode).strip()))
        if temperature is not None:
            fields.append(("temperature", str(float(temperature))))

        boundary = f"----CohereBoundary{uuid.uuid4().hex}"
        parts: List[bytes] = []
        for name, value in fields:
            parts.append(
                (
                    f"--{boundary}\r\n"
                    f'Content-Disposition: form-data; name="{name}"\r\n\r\n'
                    f"{value}\r\n"
                ).encode("utf-8")
            )
        safe_name = Path(str(filename or "sample.wav")).name or "sample.wav"
        safe_mime = str(content_type or "audio/wav").strip()
        parts.append(
            (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="file"; filename="{safe_name}"\r\n'
                f"Content-Type: {safe_mime}\r\n\r\n"
            ).encode("utf-8")
            + audio_bytes
            + b"\r\n"
        )
        parts.append(f"--{boundary}--\r\n".encode("utf-8"))
        body = b"".join(parts)
        multipart_ct = f"multipart/form-data; boundary={boundary}"

        attempts_limit = int(max_attempts or max(1, min(getattr(self.router, "total_keys", 1), 8)))
        tried: set = set()
        attempt_logs: List[Dict[str, Any]] = []
        last_err: Optional[Exception] = None

        for attempt_no in range(1, attempts_limit + 1):
            lease = self.router.acquire_key(exclude_indices=tried, apply_delay=True)
            tried.add(lease.index)
            t0 = time.monotonic()
            req = urllib.request.Request(
                "https://api.cohere.com/v2/audio/transcriptions",
                data=body,
                method="POST",
                headers={
                    "Authorization": f"Bearer {lease.api_key}",
                    "Content-Type": multipart_ct,
                    "Accept": "application/json",
                    "X-Client-Name": COHERE_CONFIG.client_name,
                },
            )
            try:
                with urllib.request.urlopen(req, timeout=COHERE_CONFIG.request_timeout_sec) as resp:
                    parsed = json.loads(resp.read().decode("utf-8"))
                elapsed = round(time.monotonic() - t0, 3)
                parsed.update({
                    "model": model_id,
                    "key_index": lease.index,
                    "rr_counter": lease.rr_counter,
                    "wait_applied_s": lease.wait_applied_s,
                    "elapsed_s": elapsed,
                    "attempts": attempt_no,
                    "attempt_logs": attempt_logs,
                })
                return parsed
            except urllib.error.HTTPError as e:
                elapsed = round(time.monotonic() - t0, 3)
                err_body = e.read().decode("utf-8", errors="ignore")[:240]
                code = int(e.code)
                if code in TRANSIENT_FAILOVER_CODES or code in INVALID_KEY_CODES:
                    ttl = self.router.mark_cooldown(lease.index, code, reason=err_body)
                    attempt_logs.append({"attempt": attempt_no, "key_index": lease.index, "status": code, "cooldown_ttl_s": ttl, "elapsed_s": elapsed})
                    last_err = RuntimeError(f"HTTP {code} on key #{lease.index:02d}")
                    continue
                raise RuntimeError(f"Cohere Transcribe HTTP {code} (key #{lease.index:02d}): {err_body}") from e
            except Exception as e:
                elapsed = round(time.monotonic() - t0, 3)
                attempt_logs.append({"attempt": attempt_no, "key_index": lease.index, "status": "network_or_timeout", "error": str(e)[:160], "elapsed_s": elapsed})
                last_err = e
                continue

        raise RuntimeError(f"Semua {attempts_limit} cubaan kunci Cohere Transcribe gagal. Ralat terakhir: {last_err}")



