#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE - LOCAL OPENAI-COMPATIBLE BRIDGE UNTUK CLINE/VSCODE
# LOKASI: /home/braderdin/studio-stock-engine/tools/local_qwen_coder/local_coder_openai_bridge.py
#
# FUNGSI TERAS:
# 1. Membuka endpoint OpenAI-compatible lokal (http://127.0.0.1:8787/v1) guna
#    `http.server` stdlib Python (tiada pakej tambahan diperlukan).
# 2. Menyambungkan permintaan Cline / VS Code Copilot Chat terus ke modul
#    `F24_hf_qwen_coder_engine.py` (dengan client-reuse F01 & SSE_HF_TOKEN dari
#    `.env.local`).
# 3. Menetapkan `n_ctx` tetap per model (7b_q4/7b_q8=16384, 3b_q8/1.5b_q8=8192)
#    supaya worker HF Space sentiasa diguna semula & tidak termuat 2x dalam RAM.
# 4. Menyokong `stream: false` dan `stream: true` (SSE chunk format OpenAI).
# 5. Jalankan server bridge di terminal WSL (biarkan terbuka semasa guna Cline):
# cd /home/braderdin/studio-stock-engine && source venv/bin/activate && python3 tools/local_qwen_coder/local_coder_openai_bridge.py
# Tetapan dalam Cline:
# 1. API Provider: OpenAI Compatible
# 2. Base URL: [http://127.0.0.1:8787/v1](http://127.0.0.1:8787/v1)
# 3. API Key: mini-engine-local
# 4. Model ID: 7b_q4
# ==============================================================================

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import uuid
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core_mini_engine.F24_hf_qwen_coder_engine import get_mini_coder_engine
from core_mini_engine.F27_hf_coder_tools_registry import VALID_TOOL_NAMES, execute_tool
from tools.local_qwen_coder.studio_coder_agent import StudioCoderAgent
from tools.local_qwen_coder.studio_preview_server import list_preview_files, resolve_preview_asset, save_preview_draft
from tools.local_qwen_coder.studio_vlm_helper import get_studio_vlm_helper
from core_mini_engine.F28_hf_coder_mcp_agent import get_mcp_agent, _truncate_obs
from core_mini_engine.F29_hf_coder_codebase_index import index_directory
WEB_UI_PATH = Path(__file__).resolve().parent / 'web_ui' / 'index.html'

# [PENANDA FUNGSI: BRIDGE_01_TETAPAN_MODEL_DAN_N_CTX]
SUPPORTED_MODELS: Dict[str, int] = {
    "7b_q4": 16384,
    "7b_q8": 16384,
    "3b_q8": 16384,
    "1.5b_q8": 8192,
}
DEFAULT_MODEL = "3b_q8"
DEFAULT_MAX_TOKENS = 2048
MAX_ALLOWED_TOKENS = 4096
BRIDGE_CREATED_TS = int(time.time())
_SESSION_EXECUTED_TOOLS: Dict[str, set] = {}


def _now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _extract_text_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text") or ""))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts)
    return str(content or "")


def _normalize_messages(messages: Any) -> Tuple[str, str, int]:
    """Tukar senarai `messages` OpenAI kepada (system_prompt, user_prompt, msg_count)."""
    if not isinstance(messages, list):
        return "", "", 0
    sys_parts: List[str] = []
    conv_parts: List[str] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "user").strip().lower()
        text = _extract_text_content(msg.get("content")).strip()
        if not text:
            continue
        if role == "system":
            sys_parts.append(text)
        elif role == "assistant":
            conv_parts.append(f"<prev_assistant>\n{text}\n</prev_assistant>")
        elif role == "tool":
            conv_parts.append(f"<tool_result>\n{text}\n</tool_result>")
        else:
            conv_parts.append(text)
    return "\n\n".join(sys_parts), "\n\n".join(conv_parts), len(messages)


def _trim_fake_turns(text: str) -> str:
    """Buang sambungan halusinasi seperti `\nUser:` atau `\nHuman:` oleh model."""
    out = str(text or "")
    for marker in ("\nUser:", "\nHuman:", "\n<prev_assistant>", "\nUSER:"):
        idx = out.find(marker)
        if idx != -1:
            out = out[:idx]
    return out.rstrip()


def _try_parse_openai_tool_call(text: str, valid_names: set, skip_sigs: set | None = None) -> Tuple[str, str]:
    """Kesan JSON tool-call tunggal ATAU blok ```json ... ``` pertama dalam Markdown."""
    candidates: List[str] = []
    stripped = text.strip()
    if (stripped.startswith("{") and stripped.endswith("}")) or (stripped.startswith("[") and stripped.endswith("]")):
        candidates.append(stripped)
    for m in re.finditer(r"```(?:json)?\s*([\[{][\s\S]*?[\]}])\s*```", text, flags=re.IGNORECASE):
        candidates.append(m.group(1).strip())
    for raw in candidates:
        try:
            obj = json.loads(raw)
        except Exception:
            continue
        items = obj if isinstance(obj, list) else ([obj] if isinstance(obj, dict) else [])
        for item in items:
            if not isinstance(item, dict):
                continue
            name = str(item.get("tool_name") or item.get("name") or "").strip()
            args = item.get("arguments")
            if name in valid_names and isinstance(args, dict):
                args_str = json.dumps(args, ensure_ascii=False, sort_keys=True)
                if skip_sigs and f"{name}:{args_str}" in skip_sigs:
                    continue
                return name, args_str
    return "", ""


def _resolve_model(raw_model: str) -> Tuple[str, int]:
    m = str(raw_model or DEFAULT_MODEL).strip().lower()
    if m in SUPPORTED_MODELS:
        return m, SUPPORTED_MODELS[m]
    if "q8" in m and "7b" in m:
        return "7b_q8", SUPPORTED_MODELS["7b_q8"]
    if "3b" in m:
        return "3b_q8", SUPPORTED_MODELS["3b_q8"]
    if "1.5b" in m:
        return "1.5b_q8", SUPPORTED_MODELS["1.5b_q8"]
    return DEFAULT_MODEL, SUPPORTED_MODELS[DEFAULT_MODEL]


# [PENANDA FUNGSI: BRIDGE_02_HANDLER_HTTP_OPENAI]
class OpenAIBridgeHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    coder_engine = get_mini_coder_engine()

    def log_message(self, format: str, *args: Any) -> None:
        return  # Senyapkan log lalai HTTP; guna log ringkas tersuai di bawah

    def _send_cors_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type, X-Session-Id")

    def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self._send_cors_headers()
        self.end_headers()
        self.wfile.write(body)

    def _send_sse_completion(
        self,
        *,
        completion_id: str,
        model_alias: str,
        created_ts: int,
        text: str,
        prompt_tokens: int,
        completion_tokens: int,
        tool_call: Tuple[str, str] = ("", ""),
    ) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self._send_cors_headers()
        self.end_headers()

        def write_event(obj: Dict[str, Any]) -> None:
            line = f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8")
            self.wfile.write(line)
            self.wfile.flush()

        # Chunk 1: role
        write_event({
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created_ts,
            "model": model_alias,
            "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
        })

        tc_name, tc_args = tool_call
        if tc_name:
            call_id = f"call_{uuid.uuid4().hex[:12]}"
            write_event({
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created_ts,
                "model": model_alias,
                "choices": [{
                    "index": 0,
                    "delta": {
                        "tool_calls": [{
                            "index": 0,
                            "id": call_id,
                            "type": "function",
                            "function": {"name": tc_name, "arguments": tc_args},
                        }]
                    },
                    "finish_reason": None,
                }],
            })
            finish_reason = "tool_calls"
        else:
            # Chunk kandungan (pecah setiap ~180 aksara supaya paparan streaming kemas)
            chunk_size = 180
            if text:
                for i in range(0, len(text), chunk_size):
                    write_event({
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created_ts,
                        "model": model_alias,
                        "choices": [{"index": 0, "delta": {"content": text[i : i + chunk_size]}, "finish_reason": None}],
                    })
            finish_reason = "stop"

        # Chunk tamat
        write_event({
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created_ts,
            "model": model_alias,
            "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        })
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self._send_cors_headers()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0].rstrip("/")
        if path in ("", "/index.html"):
            if WEB_UI_PATH.is_file():
                html = WEB_UI_PATH.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return
        if path in ("/web_ui/preview_canvas.css", "/web_ui/preview_canvas.js", "/web_ui/studio_vlm.js"):
            asset_p = Path(__file__).resolve().parent / path.lstrip("/")
            if asset_p.is_file():
                body = asset_p.read_bytes()
                ctype = "text/css; charset=utf-8" if path.endswith(".css") else "application/javascript; charset=utf-8"
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
        if path == "/api/preview_files":
            self._send_json(200, {"ok": True, "files": list_preview_files(ROOT_DIR)})
            return
        if path.startswith("/preview/"):
            rel_preview = path[len("/preview/"):]
            try:
                target_p, ctype = resolve_preview_asset(ROOT_DIR, rel_preview)
                body = target_p.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            except Exception as exc:
                self._send_json(404, {"ok": False, "error": str(exc)})
                return
        if path in ("/health", "/v1/health"):
            self._send_json(200, {
                "ok": True,
                "service": "local_coder_openai_bridge",
                "space_id": self.coder_engine.space_id,
                "hf_token_configured": bool(self.coder_engine.guard.hf_token),
                "models": list(SUPPORTED_MODELS.keys()),
                "fixed_n_ctx": SUPPORTED_MODELS,
            })
            return

        if path in ("/v1/models", "/models"):
            self._send_json(200, {
                "object": "list",
                "data": [
                    {
                        "id": alias,
                        "object": "model",
                        "created": BRIDGE_CREATED_TS,
                        "owned_by": "braderdin007-mini-engine",
                    }
                    for alias in SUPPORTED_MODELS
                ],
            })
            return

        self._send_json(404, {"error": {"message": f"Endpoint tidak dijumpai: {path}", "type": "not_found"}})

    def do_POST(self) -> None:
        path = self.path.split("?", 1)[0].rstrip("/")
        if path in ("/api/chat", "/api/plan", "/api/agent", "/api/agent_stream", "/api/index", "/api/preview_write", "/api/vlm"):
            try:
                length = int(self.headers.get("Content-Length") or "0")
                req_ui = json.loads((self.rfile.read(length) if length > 0 else b"{}").decode("utf-8"))
            except Exception as exc:
                self._send_json(400, {"ok": False, "error": f"JSON tidak sah: {exc}"})
                return
            if path == "/api/preview_write":
                try:
                    saved_rel = save_preview_draft(
                        ROOT_DIR,
                        code=str(req_ui.get("code") or ""),
                        lang=str(req_ui.get("lang") or "html"),
                        rel_path=str(req_ui.get("rel_path") or "qwen_coder_exp/qwen_sandbox_exp/canvas_draft.html"),
                    )
                    self._send_json(200, {"ok": True, "path": saved_rel})
                except Exception as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                return
            if path == "/api/vlm":
                img_b64 = str(req_ui.get("image_b64") or "").strip()
                if not img_b64:
                    self._send_json(400, {"ok": False, "error": "Tiada gambar dibekalkan."})
                    return
                v_prompt = str(req_ui.get("prompt") or "").strip()
                max_dim = max(128, min(512, int(req_ui.get("max_dim") or 512)))
                print(f"[{_now_str()}] WEB-VLM max_dim={max_dim} has_prompt={bool(v_prompt)}", flush=True)
                v_res = get_studio_vlm_helper().analyze_image(
                    image_source=img_b64,
                    user_prompt=v_prompt,
                    max_dim_px=max_dim,
                )
                self._send_json(200, v_res)
                return
            if path == "/api/index":
                sub = str(req_ui.get("folder") or "core_mini_engine").strip()
                target = (ROOT_DIR / sub).resolve()
                try:
                    target.relative_to(ROOT_DIR.resolve())
                except ValueError:
                    self._send_json(400, {"ok": False, "error": "Folder di luar repo root."})
                    return
                res_idx = index_directory(target, repo_root=ROOT_DIR)
                self._send_json(200, res_idx)
                return
            model_alias, n_ctx = _resolve_model(str(req_ui.get("model") or DEFAULT_MODEL))
            prompt_txt = str(req_ui.get("prompt") or "").strip()
            if not prompt_txt:
                self._send_json(400, {"ok": False, "error": "Prompt kosong."})
                return
            sid = str(req_ui.get("session_id") or f"webstudio_{model_alias}").strip()
            if path == "/api/plan":
                t0_p = time.perf_counter()
                print(f"[{_now_str()}] WEB-PLAN model={model_alias} sid={sid}", flush=True)
                res_p = self.coder_engine.generate_code(
                    user_prompt=prompt_txt,
                    system_prompt=(
                        "You are in PLAN mode. Do NOT output full code files yet. "
                        "Produce a concise, numbered step-by-step plan listing exact file paths, "
                        "key functions, edge cases, and pytest checks (max 150 words)."
                    ),
                    preset_code="C1_BUGFIX_STRICT",
                    model=model_alias,
                    n_ctx=n_ctx,
                    max_tokens=512,
                    session_id=sid,
                    reset_kv=bool(req_ui.get("reset_kv", True)),
                    task_tag="WEB_STUDIO_PLAN",
                )
                res_p["text"] = _trim_fake_turns(str(res_p.get("text") or ""))
                res_p["elapsed_sec"] = round(time.perf_counter() - t0_p, 2)
                self._send_json(200, res_p)
                return
            if path == "/api/agent_stream":
                max_steps = max(1, min(30, int(req_ui.get("max_steps") or 20)))
                print(f"[{_now_str()}] WEB-ACT-STREAM (StudioCoderAgent) model={model_alias} max_steps={max_steps} sid={sid}", flush=True)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self._send_cors_headers()
                self.end_headers()

                studio_agent = StudioCoderAgent(
                    model=model_alias,
                    repo_root=ROOT_DIR,
                    max_steps=max_steps,
                    coder_engine=self.coder_engine,
                    refresh_interval=10,
                )
                for evt in studio_agent.iter_task_steps(prompt_txt, session_id=sid, max_steps=max_steps):
                    self.wfile.write((f"data: {json.dumps(evt, ensure_ascii=False)}\n\n").encode("utf-8"))
                    self.wfile.flush()
                return
            if path == "/api/agent":
                max_steps = max(1, min(20, int(req_ui.get("max_steps") or 15)))
                print(f"[{_now_str()}] WEB-AGENT model={model_alias} max_steps={max_steps} sid={sid}", flush=True)
                agent = get_mcp_agent(model=model_alias, repo_root=ROOT_DIR, max_steps=max_steps)
                out_ag = agent.run_task(prompt_txt, session_id=sid, auto_log_dataset=False, verbose=True)
                self._send_json(200, out_ag)
                return
            reset_kv = bool(req_ui.get("reset_kv", False))
            preset = "C3_REFACTOR_PRO" if model_alias == "7b_q8" else ("C4_FAST_HELPER" if model_alias == "3b_q8" else ("C5_MICRO_ROUTER" if model_alias == "1.5b_q8" else "C2_WRITE_CODE"))
            t0_c = time.perf_counter()
            print(f"[{_now_str()}] WEB-CHAT model={model_alias} reset_kv={reset_kv} sid={sid}", flush=True)
            res_c = self.coder_engine.generate_code(
                user_prompt=prompt_txt,
                system_prompt="You are a concise, helpful coding assistant. Reply clearly in the user's language.",
                preset_code=preset,
                model=model_alias,
                n_ctx=n_ctx,
                max_tokens=2048,
                session_id=sid,
                reset_kv=reset_kv,
                task_tag="WEB_STUDIO_CHAT",
            )
            res_c["text"] = _trim_fake_turns(str(res_c.get("text") or ""))
            res_c["elapsed_sec"] = round(time.perf_counter() - t0_c, 2)
            self._send_json(200, res_c)
            return
        if path not in ("/v1/chat/completions", "/chat/completions"):
            self._send_json(404, {"error": {"message": f"Endpoint tidak dijumpai: {path}", "type": "not_found"}})
            return

        try:
            length = int(self.headers.get("Content-Length") or "0")
            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            req = json.loads(raw_body.decode("utf-8"))
        except Exception as exc:
            self._send_json(400, {"error": {"message": f"JSON tidak sah: {exc}", "type": "invalid_request_error"}})
            return

        model_alias, n_ctx = _resolve_model(str(req.get("model") or DEFAULT_MODEL))
        stream = bool(req.get("stream", False))
        raw_max_tok = req.get("max_tokens") or req.get("max_completion_tokens") or DEFAULT_MAX_TOKENS
        max_tokens = max(64, min(MAX_ALLOWED_TOKENS, int(raw_max_tok)))
        if isinstance(req.get('tools'), list) and req.get('tools'):
            max_tokens = min(max_tokens, 1024)
        system_prompt, user_prompt, msg_count = _normalize_messages(req.get("messages"))
        raw_tools = req.get("tools") if isinstance(req.get("tools"), list) else []
        valid_tool_names = set()
        if raw_tools:
            tool_lines: List[str] = []
            for t in raw_tools[:30]:
                fn = t.get("function") if isinstance(t, dict) else None
                if isinstance(fn, dict) and fn.get("name"):
                    t_name = str(fn["name"])
                    valid_tool_names.add(t_name)
                    tool_lines.append(f"- {t_name}: {str(fn.get('description') or '')[:120]}")
            if tool_lines:
                system_prompt += (
                    "\n\nCall ONLY ONE tool per turn (NO array, NO extra prose). Respond ONLY with JSON: "
                    '{"name": "<tool_name>", "arguments": {...}}. Never repeat a completed tool call. Available tools:\n'
                    + "\n".join(tool_lines)
                )
        if not user_prompt:
            self._send_json(400, {"error": {"message": "messages kosong.", "type": "invalid_request_error"}})
            return

        header_sid = (self.headers.get("X-Session-Id") or "").strip()
        session_id = header_sid or f"vscode_bridge_{model_alias}"
        reset_kv = msg_count <= 2

        preset_code = "C3_REFACTOR_PRO" if model_alias == "7b_q8" else "C2_WRITE_CODE"
        if model_alias == "3b_q8":
            preset_code = "C4_FAST_HELPER"
        elif model_alias == "1.5b_q8":
            preset_code = "C5_MICRO_ROUTER"

        t0 = time.perf_counter()
        print(
            f"[{_now_str()}] REQ model={model_alias} n_ctx={n_ctx} stream={stream} "
            f"msgs={msg_count} max_tok={max_tokens} reset_kv={reset_kv}",
            flush=True,
        )

        res = self.coder_engine.generate_code(
            user_prompt=user_prompt,
            system_prompt=system_prompt,
            preset_code=preset_code,
            model=model_alias,
            n_ctx=n_ctx,
            max_tokens=max_tokens,
            session_id=session_id,
            reset_kv=reset_kv,
            task_tag="VSCODE_OPENAI_BRIDGE",
        )
        elapsed = round(time.perf_counter() - t0, 2)

        if not res.get("ok"):
            err_txt = str(res.get("error") or "Gagal memanggil HF Space.")
            print(f"[{_now_str()}] ERR ({elapsed}s): {err_txt}", flush=True)
            self._send_json(502, {"error": {"message": err_txt, "type": "upstream_error"}})
            return

        text = _trim_fake_turns(str(res.get("text") or ""))
        if reset_kv:
            _SESSION_EXECUTED_TOOLS[session_id] = set()
        seen_sigs = _SESSION_EXECUTED_TOOLS.setdefault(session_id, set())
        tool_call = _try_parse_openai_tool_call(text, valid_tool_names, seen_sigs) if valid_tool_names else ("", "")
        if tool_call[0]:
            seen_sigs.add(f"{tool_call[0]}:{tool_call[1]}")
        p_tok = int(res.get("prompt_tokens") or 0)
        c_tok = int(res.get("completion_tokens") or 0)
        sm = res.get("space_metrics") or {}
        print(
            f"[{_now_str()}] OK  model={model_alias} tokens={p_tok}/{c_tok} "
            f"infer={sm.get('infer_sec')}s kv_reset={res.get('kv_was_reset')} total={elapsed}s",
            flush=True,
        )

        completion_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        created_ts = int(time.time())

        if stream:
            self._send_sse_completion(
                completion_id=completion_id,
                model_alias=model_alias,
                created_ts=created_ts,
                text=text,
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                tool_call=tool_call,
            )
            return

        self._send_json(200, {
            "id": completion_id,
            "object": "chat.completion",
            "created": created_ts,
            "model": model_alias,
            "choices": [
                {
                    "index": 0,
                    "message": (
                        {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [{
                                "id": f"call_{uuid.uuid4().hex[:12]}",
                                "type": "function",
                                "function": {"name": tool_call[0], "arguments": tool_call[1]},
                            }],
                        }
                        if tool_call[0]
                        else {"role": "assistant", "content": text}
                    ),
                    "finish_reason": "tool_calls" if tool_call[0] else "stop",
                }
            ],
            "usage": {
                "prompt_tokens": p_tok,
                "completion_tokens": c_tok,
                "total_tokens": p_tok + c_tok,
            },
        })


# [PENANDA FUNGSI: BRIDGE_03_TITIK_MULA_PELAYAN]
def main() -> None:
    parser = argparse.ArgumentParser(description="Local OpenAI-Compatible Bridge for Qwen2.5-Coder (HF Space)")
    parser.add_argument("--host", default="127.0.0.1", help="Host lokal (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8787, help="Port lokal (default: 8787).")
    parser.add_argument("--dry-run", action="store_true", help="Semak konfigurasi & token tanpa buka server.")
    parser.add_argument("--no-browser", action="store_true", help="Jangan buka browser secara automatik.")
    args = parser.parse_args()

    engine = get_mini_coder_engine()
    info = {
        "module": "local_coder_openai_bridge",
        "base_url": f"http://{args.host}:{args.port}/v1",
        "space_id": engine.space_id,
        "hf_token_configured": bool(engine.guard.hf_token),
        "hf_token_source": engine.guard.token_source,
        "default_model": DEFAULT_MODEL,
        "fixed_n_ctx": SUPPORTED_MODELS,
    }
    if args.dry_run:
        print(json.dumps(info, indent=2, ensure_ascii=False))
        return

    server = ThreadingHTTPServer((args.host, args.port), OpenAIBridgeHandler)
    print(f"[{_now_str()}] Local Qwen2.5-Coder OpenAI Bridge AKTIF di http://{args.host}:{args.port}/v1", flush=True)
    print(f"[{_now_str()}] HF Token: {info['hf_token_configured']} ({info['hf_token_source']}) | Default Model: {DEFAULT_MODEL}", flush=True)
    print(f"[{_now_str()}] Tekan Ctrl+C untuk berhenti.", flush=True)
    ui_url = f"http://{args.host}:{args.port}/"
    print(f"[{_now_str()}] Web Studio UI: {ui_url}", flush=True)
    if not args.no_browser:
        try:
            webbrowser.open(ui_url)
        except Exception:
            pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print(f"\n[{_now_str()}] Bridge dihentikan.", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
