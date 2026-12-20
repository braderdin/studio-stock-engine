#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE - DAFTAR ALAT SELAMAT MCP / CODER AGENT (F27)
# LOKASI: /home/braderdin/studio-stock-engine/core_mini_engine/F27_hf_coder_tools_registry.py
#
# FUNGSI TERAS:
# 1. Menyediakan alat lokal selamat (sandboxed ke repo root) untuk dipanggil
#    oleh ejen Qwen2.5-Coder (F28) melalui JSON tool-calling ketat.
# 2. Mengawal kos CPU prefill: read_file dihadkan maksimum 200 baris setiap kali
#    dan output pytest dipotong kemas supaya konteks kekal ringan.
# 3. Memastikan apply_patch hanya mengubah padanan unik (tepat 1 kemunculan) dan
#    menyokong semakan sintaks sebenar (ast + py_compile) serta ujian pytest.
# ==============================================================================

from __future__ import annotations

import argparse
import ast
import importlib
import json
import py_compile
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

DEFAULT_REPO_ROOT = Path(__file__).resolve().parent.parent
MAX_READ_LINES = 200
MAX_CMD_OUTPUT_CHARS = 2000

# [PENANDA FUNGSI: F27_01_STANDARD_N_CTX_DAN_SKEMA_ALAT]
STANDARD_MODEL_N_CTX: Dict[str, int] = {
    "7b_q4": 16384,
    "7b_q8": 16384,
    "3b_q8": 16384,
    "1.5b_q8": 8192,
    "qwen3_embed": 8192,
}

TOOL_SCHEMAS: List[Dict[str, Any]] = [
    {
        "tool_name": "read_file",
        "arguments": {"path": "str", "start_line": "int (1-based)", "end_line": "int (max +200 lines)"},
        "desc": "Read a small slice of a file inside the repository.",
    },
    {
        "tool_name": "apply_patch",
        "arguments": {"path": "str", "old_text": "str (exact unique snippet)", "new_text": "str"},
        "desc": "Replace an exact unique text block inside a file.",
    },
    {
        "tool_name": "write_new_file",
        "arguments": {"path": "str", "content": "str"},
        "desc": "Create a new file (or overwrite inside sandbox) and auto-create parent dirs.",
    },
    {
        "tool_name": "replace_lines",
        "arguments": {"path": "str", "start_line": "int (1-based)", "end_line": "int (inclusive)", "new_text": "str (full indented replacement)"},
        "desc": "Replace a line range by number from read_file (avoids whitespace mismatch).",
    },
    {
        "tool_name": "check_python_syntax",
        "arguments": {"path": "str"},
        "desc": "Run ast.parse and py_compile on a Python file.",
    },
    {
        "tool_name": "run_pytest",
        "arguments": {"test_path": "str", "timeout_sec": "int (optional, default 30)"},
        "desc": "Execute pytest on a specific test file inside the repo.",
    },
    {
        "tool_name": "search_code_index",
        "arguments": {"query": "str", "top_k": "int (optional, default 3)"},
        "desc": "Semantic search via local SQLite qwen3_embed index (F29).",
    },
    {
        "tool_name": "finish",
        "arguments": {"summary": "str"},
        "desc": "Complete the task and return a concise final summary.",
    },
]

VALID_TOOL_NAMES = {item["tool_name"] for item in TOOL_SCHEMAS}


# [PENANDA FUNGSI: F27_02_PENGAWAL_LALUAN_SELAMAT]
def _safe_resolve_path(target_path: str, repo_root: Optional[Path] = None) -> Path:
    root = (repo_root or DEFAULT_REPO_ROOT).resolve()
    raw = Path(str(target_path).strip())
    resolved = raw.resolve() if raw.is_absolute() else (root / raw).resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"Laluan ditolak (di luar repo root): {target_path}") from exc
    return resolved


# [PENANDA FUNGSI: F27_03_IMPLEMENTASI_ALAT_TERAS]
def tool_read_file(
    path: str,
    start_line: int = 1,
    end_line: int = 120,
    *,
    repo_root: Optional[Path] = None,
) -> Dict[str, Any]:
    fp = _safe_resolve_path(path, repo_root)
    if fp.is_dir():
        entries = sorted(p.name + ("/" if p.is_dir() else "") for p in fp.iterdir())
        rel_dir = str(fp.relative_to((repo_root or DEFAULT_REPO_ROOT).resolve()))
        if not entries:
            return {
                "ok": True,
                "path": rel_dir,
                "is_directory": True,
                "entries": [],
                "hint": "Directory is empty. Do NOT call read_file on this folder again. Use write_new_file(path, content) to create the requested files.",
            }
        return {
            "ok": True,
            "path": rel_dir,
            "is_directory": True,
            "entries": entries[:100],
            "hint": "This is a directory listing. Call read_file on an existing file, or write_new_file to create a new file.",
        }
    if not fp.is_file():
        return {
            "ok": False,
            "error": f"File not found: {path}. Do NOT repeat read_file for this missing file. If you need to create it, call write_new_file(path, content) now.",
        }

    all_lines = fp.read_text(encoding="utf-8", errors="replace").splitlines()
    total = len(all_lines)
    s_line = max(1, int(start_line or 1))
    e_line = max(s_line, int(end_line or (s_line + 119)))
    capped = False
    if (e_line - s_line + 1) > MAX_READ_LINES:
        e_line = s_line + MAX_READ_LINES - 1
        capped = True
    e_line = min(e_line, max(1, total))

    snippet_lines = [
        f"{idx}: {all_lines[idx - 1]}"
        for idx in range(s_line, min(e_line, total) + 1)
    ]
    return {
        "ok": True,
        "path": str(fp.relative_to((repo_root or DEFAULT_REPO_ROOT).resolve())),
        "start_line": s_line,
        "end_line": e_line,
        "total_lines": total,
        "capped_to_max_lines": capped,
        "content": "\n".join(snippet_lines),
    }


def tool_apply_patch(
    path: str,
    old_text: str,
    new_text: str,
    *,
    repo_root: Optional[Path] = None,
) -> Dict[str, Any]:
    fp = _safe_resolve_path(path, repo_root)
    if not fp.is_file():
        return {"ok": False, "error": f"File not found: {path}"}
    if not old_text:
        return {"ok": False, "error": "old_text tidak boleh kosong."}

    src = fp.read_text(encoding="utf-8")
    count = src.count(old_text)
    if count == 0:
        return {"ok": False, "error": "old_text not found in file (indentation mismatch). Use replace_lines(path, start_line, end_line, new_text) instead."}
    if count > 1:
        return {"ok": False, "error": f"old_text tidak unik (jumpa {count} kali). Beri konteks baris lebih spesifik."}

    updated = src.replace(old_text, new_text, 1)
    fp.write_text(updated, encoding="utf-8")
    return {
        "ok": True,
        "path": str(fp.relative_to((repo_root or DEFAULT_REPO_ROOT).resolve())),
        "chars_before": len(src),
        "chars_after": len(updated),
    }


def tool_write_new_file(
    path: str,
    content: str,
    *,
    repo_root: Optional[Path] = None,
) -> Dict[str, Any]:
    fp = _safe_resolve_path(path, repo_root)
    fp.parent.mkdir(parents=True, exist_ok=True)
    text = str(content or "")
    fp.write_text(text, encoding="utf-8")
    return {
        "ok": True,
        "path": str(fp.relative_to((repo_root or DEFAULT_REPO_ROOT).resolve())),
        "bytes_written": len(text.encode("utf-8")),
        "total_lines": len(text.splitlines()),
    }


def tool_replace_lines(
    path: str,
    start_line: int,
    end_line: int,
    new_text: str,
    *,
    repo_root: Optional[Path] = None,
) -> Dict[str, Any]:
    fp = _safe_resolve_path(path, repo_root)
    if not fp.is_file():
        return {"ok": False, "error": f"File not found: {path}"}
    lines = fp.read_text(encoding="utf-8").splitlines(keepends=True)
    total = len(lines)
    s_idx = max(1, int(start_line))
    e_idx = min(total, max(s_idx, int(end_line)))
    if s_idx > total:
        return {"ok": False, "error": f"start_line {s_idx} > total_lines {total}"}
    rep = str(new_text)
    if rep and not rep.endswith("\n"):
        rep += "\n"
    updated_lines = lines[: s_idx - 1] + ([rep] if rep else []) + lines[e_idx:]
    fp.write_text("".join(updated_lines), encoding="utf-8")
    return {
        "ok": True,
        "path": str(fp.relative_to((repo_root or DEFAULT_REPO_ROOT).resolve())),
        "replaced_lines": f"{s_idx}-{e_idx}",
        "total_lines_after": len("".join(updated_lines).splitlines()),
    }


def tool_check_python_syntax(
    path: str,
    *,
    repo_root: Optional[Path] = None,
) -> Dict[str, Any]:
    fp = _safe_resolve_path(path, repo_root)
    if not fp.is_file():
        return {"ok": False, "error": f"File not found: {path}"}
    src = fp.read_text(encoding="utf-8", errors="replace")
    try:
        ast.parse(src, filename=str(fp))
    except SyntaxError as exc:
        return {
            "ok": False,
            "ast_ok": False,
            "py_compile_ok": False,
            "error": f"SyntaxError line {exc.lineno}: {exc.msg}",
        }
    try:
        py_compile.compile(str(fp), doraise=True)
    except py_compile.PyCompileError as exc:
        return {
            "ok": False,
            "ast_ok": True,
            "py_compile_ok": False,
            "error": str(exc),
        }
    return {
        "ok": True,
        "path": str(fp.relative_to((repo_root or DEFAULT_REPO_ROOT).resolve())),
        "ast_ok": True,
        "py_compile_ok": True,
        "error": None,
    }


def tool_run_pytest(
    test_path: str,
    timeout_sec: int = 30,
    *,
    repo_root: Optional[Path] = None,
) -> Dict[str, Any]:
    root = (repo_root or DEFAULT_REPO_ROOT).resolve()
    fp = _safe_resolve_path(test_path, root)
    if not fp.exists():
        return {"ok": False, "error": f"Test path not found: {test_path}"}

    timeout = max(5, min(120, int(timeout_sec or 30)))
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", str(fp)],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        stdout = (proc.stdout or "")[-MAX_CMD_OUTPUT_CHARS:]
        stderr = (proc.stderr or "")[-MAX_CMD_OUTPUT_CHARS:]
        return {
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
            "stdout": stdout.strip(),
            "stderr": stderr.strip(),
        }
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"pytest tamat masa selepas {timeout}s."}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def tool_search_code_index(
    query: str,
    top_k: int = 3,
    *,
    repo_root: Optional[Path] = None,
) -> Dict[str, Any]:
    try:
        idx_mod = importlib.import_module("core_mini_engine.F29_hf_coder_codebase_index")
    except ModuleNotFoundError:
        return {
            "ok": False,
            "error": "Indeks kod F29 belum dibina (akan ditambah pada Sesi 3).",
            "matches": [],
        }
    fn: Any = getattr(idx_mod, "search_codebase", None)
    if not callable(fn):
        return {"ok": False, "error": "search_codebase tidak ditemui dalam F29.", "matches": []}
    res = fn(query=str(query), top_k=max(1, min(10, int(top_k or 3))), repo_root=repo_root or DEFAULT_REPO_ROOT)
    return res if isinstance(res, dict) else {"ok": False, "error": "Output search_codebase bukan dict.", "matches": []}


def tool_finish(summary: str) -> Dict[str, Any]:
    return {"ok": True, "finished": True, "summary": str(summary or "").strip()}


# [PENANDA FUNGSI: F27_04_DISPATCHER_DAN_TEKS_SKEMA]
def format_tool_schemas_for_prompt() -> str:
    """Format skema alat yang padat untuk disuntik ke dalam prompt sistem F28."""
    return json.dumps(TOOL_SCHEMAS, indent=2, ensure_ascii=False)


def execute_tool(
    tool_name: str,
    arguments: Optional[Dict[str, Any]] = None,
    *,
    repo_root: Optional[Path] = None,
) -> Dict[str, Any]:
    name = str(tool_name or "").strip()
    args = arguments if isinstance(arguments, dict) else {}
    if name not in VALID_TOOL_NAMES:
        return {"ok": False, "tool_name": name, "error": f"Alat tidak sah: {name}. Pilihan: {sorted(VALID_TOOL_NAMES)}"}

    handlers: Dict[str, Callable[..., Dict[str, Any]]] = {
        "read_file": lambda: tool_read_file(
            path=str(args.get("path") or ""),
            start_line=int(args.get("start_line") or 1),
            end_line=int(args.get("end_line") or 120),
            repo_root=repo_root,
        ),
        "apply_patch": lambda: tool_apply_patch(
            path=str(args.get("path") or ""),
            old_text=str(args.get("old_text") or ""),
            new_text=str(args.get("new_text") or ""),
            repo_root=repo_root,
        ),
        "write_new_file": lambda: tool_write_new_file(
            path=str(args.get("path") or ""),
            content=str(args.get("content") or ""),
            repo_root=repo_root,
        ),
        "replace_lines": lambda: tool_replace_lines(
            path=str(args.get("path") or ""),
            start_line=int(args.get("start_line") or 1),
            end_line=int(args.get("end_line") or 1),
            new_text=str(args.get("new_text") or ""),
            repo_root=repo_root,
        ),
        "check_python_syntax": lambda: tool_check_python_syntax(
            path=str(args.get("path") or ""),
            repo_root=repo_root,
        ),
        "run_pytest": lambda: tool_run_pytest(
            test_path=str(args.get("test_path") or ""),
            timeout_sec=int(args.get("timeout_sec") or 30),
            repo_root=repo_root,
        ),
        "search_code_index": lambda: tool_search_code_index(
            query=str(args.get("query") or ""),
            top_k=int(args.get("top_k") or 3),
            repo_root=repo_root,
        ),
        "finish": lambda: tool_finish(summary=str(args.get("summary") or "")),
    }
    try:
        res = handlers[name]()
        return {"ok": bool(res.get("ok")), "tool_name": name, "result": res, "error": res.get("error")}
    except Exception as exc:
        return {"ok": False, "tool_name": name, "result": None, "error": str(exc)}


def get_settings_summary() -> Dict[str, Any]:
    return {
        "module": "F27_hf_coder_tools_registry",
        "repo_root": str(DEFAULT_REPO_ROOT),
        "max_read_lines": MAX_READ_LINES,
        "max_cmd_output_chars": MAX_CMD_OUTPUT_CHARS,
        "standard_model_n_ctx": STANDARD_MODEL_N_CTX,
        "registered_tools": sorted(VALID_TOOL_NAMES),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="F27 HF Coder Tools Registry")
    parser.add_argument("--dry-run", action="store_true", help="Sahkan skema alat & keselamatan laluan.")
    args = parser.parse_args()

    if args.dry_run:
        self_syntax = execute_tool(
            "check_python_syntax",
            {"path": "core_mini_engine/F27_hf_coder_tools_registry.py"},
        )
        blocked_escape = execute_tool("read_file", {"path": "../../etc/passwd"})
        summary = get_settings_summary()
        summary["self_syntax_ok"] = self_syntax.get("ok")
        summary["path_escape_blocked"] = not bool(blocked_escape.get("ok"))
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return

    print(json.dumps(get_settings_summary(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
