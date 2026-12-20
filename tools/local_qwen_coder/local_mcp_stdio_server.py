#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE - LOCAL MCP STDIO SERVER UNTUK CLINE / COPILOT
# LOKASI: /home/braderdin/studio-stock-engine/tools/local_qwen_coder/local_mcp_stdio_server.py
#
# FUNGSI TERAS:
# 1. Pelayan MCP (Model Context Protocol) JSON-RPC 2.0 melalui `stdio`
#    menggunakan stdlib Python sahaja (tiada pakej tambahan diperlukan).
# 2. Mendedahkan alat sandboxed F27 (read_file, replace_lines, apply_patch,
#    check_python_syntax, run_pytest) & carian semantik F29 (qwen3_embed).
# ==============================================================================

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core_mini_engine.F27_hf_coder_tools_registry import execute_tool

SERVER_INFO = {
    "name": "studio-stock-engine-coder-mcp",
    "version": "1.0.0",
}

# [PENANDA FUNGSI: MCP_STDIO_01_DEFINISI_ALAT]
MCP_TOOLS: List[Dict[str, Any]] = [
    {
        "name": "read_file",
        "description": "Read a bounded slice (max 200 lines) of a file inside the repository.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "start_line": {"type": "integer", "default": 1},
                "end_line": {"type": "integer", "default": 120},
            },
            "required": ["path"],
        },
    },
    {
        "name": "replace_lines",
        "description": "Replace a line range (1-based inclusive) in a file inside the repository.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "start_line": {"type": "integer"},
                "end_line": {"type": "integer"},
                "new_text": {"type": "string"},
            },
            "required": ["path", "start_line", "end_line", "new_text"],
        },
    },
    {
        "name": "apply_patch",
        "description": "Replace a unique exact snippet inside a file.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "old_text": {"type": "string"},
                "new_text": {"type": "string"},
            },
            "required": ["path", "old_text", "new_text"],
        },
    },
    {
        "name": "check_python_syntax",
        "description": "Run ast.parse and py_compile on a Python file inside the repository.",
        "inputSchema": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    },
    {
        "name": "run_pytest",
        "description": "Run pytest on a specific test file inside the repository.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "test_path": {"type": "string"},
                "timeout_sec": {"type": "integer", "default": 30},
            },
            "required": ["test_path"],
        },
    },
    {
        "name": "search_code_index",
        "description": "Semantic code search using local SQLite qwen3_embed index (F29).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "top_k": {"type": "integer", "default": 3},
            },
            "required": ["query"],
        },
    },
]


# [PENANDA FUNGSI: MCP_STDIO_02_PEMPROSES_JSONRPC]
def _send(msg: Dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(msg, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def handle_request(req: Dict[str, Any]) -> Dict[str, Any] | None:
    method = str(req.get("method") or "")
    req_id = req.get("id")
    raw_params = req.get("params")
    params: Dict[str, Any] = raw_params if isinstance(raw_params, dict) else {}

    if method == "notifications/initialized":
        return None

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": SERVER_INFO,
            },
        }

    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}

    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": MCP_TOOLS}}

    if method == "tools/call":
        name = str(params.get("name") or "")
        raw_args = params.get("arguments")
        arguments: Dict[str, Any] = raw_args if isinstance(raw_args, dict) else {}
        res = execute_tool(name, arguments, repo_root=ROOT_DIR)
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "content": [{"type": "text", "text": json.dumps(res, indent=2, ensure_ascii=False)}],
                "isError": not bool(res.get("ok")),
            },
        }

    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Local MCP Stdio Server (F27 + F29)")
    parser.add_argument("--dry-run", action="store_true", help="Uji senarai alat MCP tanpa masuk gelung stdio.")
    args = parser.parse_args()

    if args.dry_run:
        print(json.dumps({
            "server": SERVER_INFO,
            "repo_root": str(ROOT_DIR),
            "tools_count": len(MCP_TOOLS),
            "tools": [t["name"] for t in MCP_TOOLS],
        }, indent=2, ensure_ascii=False))
        return

    for line in sys.stdin:
        raw = line.strip()
        if not raw:
            continue
        try:
            req = json.loads(raw)
        except Exception as exc:
            _send({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}})
            continue
        resp = handle_request(req)
        if resp is not None:
            _send(resp)


if __name__ == "__main__":
    main()
