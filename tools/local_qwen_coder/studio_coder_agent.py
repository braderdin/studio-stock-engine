# [PENANDA FUNGSI: STUDIO_CODER_AGENT]
"""Natural, uncaged LLM + optional tool loop for Local Web Studio.

Uses free-text generation (`generate_code`) instead of forced JSON-strict mode:
- Plain text reply -> shown directly to the user in 1 step (normal chat/questions).
- `<tool_call>{...}</tool_call>` -> executes the requested tool and feeds the
  real result back to the model.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Tuple

from core_mini_engine.F27_hf_coder_tools_registry import (
    DEFAULT_REPO_ROOT,
    STANDARD_MODEL_N_CTX,
    TOOL_SCHEMAS,
    execute_tool,
)
from tools.local_qwen_coder.studio_web_tools import (
    WEB_TOOL_NAMES,
    WEB_TOOL_SCHEMAS,
    execute_web_tool,
)

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL | re.IGNORECASE)


def build_studio_system_prompt() -> str:
    tool_lines: List[str] = []
    for sch in TOOL_SCHEMAS:
        name = sch.get("name")
        if name == "finish":
            continue
        desc = sch.get("description", "")
        args = sch.get("parameters") or sch.get("args") or {}
        tool_lines.append(f"- {name}: {desc} | args={json.dumps(args, ensure_ascii=False)}")
    for sch in WEB_TOOL_SCHEMAS:
        tool_lines.append(
            f"- {sch['name']}: {sch['description']} | args={json.dumps(sch['parameters'], ensure_ascii=False)}"
        )
    tools_block = "\n".join(tool_lines)

    return f"""You are a smart, friendly, honest AI assistant with optional tools.

Reply naturally in the user's language (Malay or English).
If you do NOT have a specific concrete task yet (for example the user just says hi, chats, or says they have a project without explaining what it is), just reply normally in plain text and ask what they want to build. Do NOT call any tool.

When the user DOES give a concrete task to create or build files:
- NEVER tell the user to create the files themselves.
- Actually write the complete working code immediately — either using `<tool_call>` with `write_new_file` OR by placing the exact file path in backticks immediately before each full fenced code block (they are auto-saved to disk).

When you genuinely need to use a tool to inspect/create/edit files, check code, or search the web, output a single block:
<tool_call>{{"name": "<tool_name>", "arguments": {{...}}}}</tool_call>

Available tools (use only when needed):
{tools_block}
"""


def _extract_tool_call(text: str) -> Tuple[Optional[str], Dict[str, Any]]:
    m = _TOOL_CALL_RE.search(text or "")
    if not m:
        return None, {}
    try:
        obj = json.loads(m.group(1))
    except Exception:
        return None, {}
    if not isinstance(obj, dict):
        return None, {}
    name = str(obj.get("name") or obj.get("tool_name") or "").strip()
    raw_args = obj.get("arguments")
    alt_args = obj.get("args")
    args: Dict[str, Any] = raw_args if isinstance(raw_args, dict) else (alt_args if isinstance(alt_args, dict) else {})
    return (name or None), args


_SAFE_WRITE_EXTS = {
    ".html", ".htm", ".css", ".js", ".mjs", ".ts", ".jsx", ".tsx",
    ".py", ".json", ".md", ".txt", ".svg", ".yaml", ".yml",
}
_PROTECTED_PREFIXES = (
    "core_mini_engine/",
    "hf-space/",
    "tools/local_qwen_coder/",
    ".git/",
    "venv/",
    ".venv/",
)
_PROTECTED_NAMES = {"requirements.txt", ".env", ".env.local", ".gitignore"}
_FENCED_BLOCK_RE = re.compile(r"```[a-zA-Z0-9_-]*\r?\n(.*?)```", re.DOTALL)
_PATH_HINT_RE = re.compile(
    r"`([A-Za-z0-9_./-]+\.[A-Za-z0-9]{1,8})`"
)


def _is_safe_auto_write_path(raw_path: str, repo_root: Path) -> Optional[str]:
    clean = str(raw_path or "").strip().replace("\\", "/").lstrip("./")
    if not clean or "/" not in clean or ".." in clean.split("/"):
        return None
    low = clean.lower()
    if any(low.startswith(pref) for pref in _PROTECTED_PREFIXES):
        return None
    if Path(clean).name.lower() in _PROTECTED_NAMES:
        return None
    if Path(clean).suffix.lower() not in _SAFE_WRITE_EXTS:
        return None
    root = repo_root.resolve()
    cand = (root / clean).resolve()
    try:
        rel = str(cand.relative_to(root)).replace("\\", "/")
    except ValueError:
        return None
    return rel


def _extract_fenced_file_writes(text: str, repo_root: Path) -> List[Tuple[str, str]]:
    """Pair explicit safe repo file paths mentioned just before fenced code blocks."""
    writes: List[Tuple[str, str]] = []
    seen = set()
    for m in _FENCED_BLOCK_RE.finditer(text or ""):
        code = m.group(1)
        if not code.strip():
            continue
        prefix_window = text[max(0, m.start() - 260):m.start()]
        matches = _PATH_HINT_RE.findall(prefix_window)
        if not matches:
            continue
        rel = _is_safe_auto_write_path(matches[-1], repo_root)
        if not rel or rel in seen:
            continue
        seen.add(rel)
        writes.append((rel, code))
    return writes


def _format_obs(obs: Dict[str, Any], limit: int = 6000) -> str:
    txt = json.dumps(obs, ensure_ascii=False)
    return txt if len(txt) <= limit else txt[:limit] + "... [truncated]"


class StudioCoderAgent:
    """Uncaged conversational + optional tool-calling agent for Web Studio."""

    def __init__(
        self,
        model: str = "7b_q4",
        repo_root: Optional[Path] = None,
        max_steps: int = 20,
        coder_engine: Optional[Any] = None,
        refresh_interval: int = 10,
    ) -> None:
        self.model = model
        self.n_ctx = int(STANDARD_MODEL_N_CTX.get(model, 16384))
        self.repo_root = (repo_root or DEFAULT_REPO_ROOT).resolve()
        self.max_steps = max(1, min(30, int(max_steps)))
        self.refresh_interval = max(5, int(refresh_interval))
        if coder_engine is None:
            from core_mini_engine.F24_hf_qwen_coder_engine import get_mini_coder_engine
            coder_engine = get_mini_coder_engine()
        self.coder: Any = coder_engine
        self.system_prompt = build_studio_system_prompt()

    def iter_task_steps(
        self,
        user_task: str,
        session_id: Optional[str] = None,
        max_steps: Optional[int] = None,
    ) -> Generator[Dict[str, Any], None, None]:
        limit_steps = max(1, min(30, int(max_steps or self.max_steps)))
        sid = (session_id or f"studio_act_{int(time.time())}").strip()
        t0 = time.perf_counter()

        history: List[str] = []
        written_files: List[str] = []
        last_sig = ""
        repeat_count = 0
        finished = False
        final_summary = ""
        steps_done = 0

        yield {
            "type": "start",
            "model": self.model,
            "n_ctx": self.n_ctx,
            "max_steps": limit_steps,
            "session_id": sid,
        }

        preset = "C3_REFACTOR_PRO" if self.model == "7b_q8" else "C2_WRITE_CODE"

        for step_idx in range(1, limit_steps + 1):
            yield {"type": "thinking", "step": step_idx, "max_steps": limit_steps}

            if step_idx == 1:
                u_prompt = user_task
            else:
                recent = "\n\n".join(history[-6:])
                u_prompt = f"User:\n{user_task}\n\nTool results so far:\n{recent}"

            gen = self.coder.generate_code(
                user_prompt=u_prompt,
                system_prompt=self.system_prompt,
                preset_code=preset,
                model=self.model,
                n_ctx=self.n_ctx,
                max_tokens=4096,
                session_id=sid,
                reset_kv=(step_idx == 1),
                task_tag=f"STUDIO_FREE_S{step_idx}",
            )

            if not gen.get("ok"):
                yield {
                    "type": "error",
                    "step": step_idx,
                    "error": str(gen.get("error") or "Ralat panggilan model."),
                }
                break

            raw_text = str(gen.get("text") or "").strip()
            sm = gen.get("space_metrics") if isinstance(gen.get("space_metrics"), dict) else {}
            prompt_tok = int(gen.get("prompt_tokens") or 0)
            comp_tok = int(gen.get("completion_tokens") or 0)
            kv_reset_flag = bool(gen.get("kv_was_reset", step_idx == 1))
            infer_sec = round(float(sm.get("infer_sec") or gen.get("elapsed_sec") or 0.0), 3)

            t_name, t_args = _extract_tool_call(raw_text)

            # Tiada tool call -> semak jika ada blok kod berlaluan fail selamat, kalau tidak balas biasa.
            if not t_name:
                auto_writes = _extract_fenced_file_writes(raw_text, self.repo_root)
                steps_done += 1
                finished = True
                final_summary = raw_text
                yield {
                    "type": "step",
                    "step": step_idx,
                    "max_steps": limit_steps,
                    "tool_name": "reply",
                    "ok": True,
                    "reason": "",
                    "summary": raw_text[:600],
                    "infer_sec": infer_sec,
                    "p_tok": prompt_tok,
                    "c_tok": comp_tok,
                    "kv_reset": kv_reset_flag,
                }
                if auto_writes:
                    saved_list: List[str] = []
                    for w_idx, (rel_p, code_body) in enumerate(auto_writes, start=1):
                        w_obs = execute_tool(
                            "write_new_file",
                            {"path": rel_p, "content": code_body},
                            repo_root=self.repo_root,
                        )
                        w_ok = bool(w_obs.get("ok"))
                        if w_ok and rel_p not in written_files:
                            written_files.append(rel_p)
                            saved_list.append(rel_p)
                        steps_done += 1
                        yield {
                            "type": "step",
                            "step": step_idx + w_idx,
                            "max_steps": limit_steps,
                            "tool_name": "write_new_file",
                            "ok": w_ok,
                            "reason": "Auto-simpan daripada blok kod chat",
                            "summary": rel_p if w_ok else str(w_obs.get("error") or rel_p)[:200],
                            "infer_sec": 0.0,
                            "p_tok": 0,
                            "c_tok": 0,
                            "kv_reset": False,
                        }
                    if saved_list:
                        final_summary = (
                            "Fail berjaya disimpan automatik:\n- "
                            + "\n- ".join(saved_list)
                            + "\n\n"
                            + raw_text
                        )
                break

            sig = f"{t_name}:{json.dumps(t_args, sort_keys=True, ensure_ascii=False)}"
            if sig == last_sig:
                repeat_count += 1
            else:
                last_sig = sig
                repeat_count = 1

            t_exec = time.perf_counter()
            if repeat_count >= 3:
                obs: Dict[str, Any] = {
                    "ok": False,
                    "error": f"Repeated {t_name} 3 times. Answer the user directly or pick a different action.",
                }
            elif t_name in WEB_TOOL_NAMES:
                obs = execute_web_tool(t_name, t_args)
            else:
                obs = execute_tool(t_name, t_args, repo_root=self.repo_root)
            exec_sec = round(time.perf_counter() - t_exec, 3)

            ok = bool(obs.get("ok"))
            obs_str = _format_obs(obs)
            steps_done += 1
            history.append(f"Called {t_name}({json.dumps(t_args, ensure_ascii=False)[:300]}) => {obs_str}")

            norm_path = str(t_args.get("path") or "").strip()
            if t_name == "write_new_file" and ok and norm_path and norm_path not in written_files:
                written_files.append(norm_path)

            if t_name in WEB_TOOL_NAMES:
                preview = str(t_args.get("query") or t_args.get("url") or "")[:180]
                if ok and t_name == "web_search":
                    preview = f"{preview} ({obs.get('count', 0)} hasil)"
            elif not ok and obs.get("error"):
                preview = str(obs.get("error"))[:240]
            else:
                preview = norm_path or str(obs.get("summary") or "")[:240]

            note_before_tool = _TOOL_CALL_RE.sub("", raw_text).strip()[:200]
            yield {
                "type": "step",
                "step": step_idx,
                "max_steps": limit_steps,
                "tool_name": t_name,
                "ok": ok,
                "reason": note_before_tool,
                "summary": preview,
                "infer_sec": infer_sec or exec_sec,
                "p_tok": prompt_tok,
                "c_tok": comp_tok,
                "kv_reset": kv_reset_flag,
            }

        yield {
            "type": "done",
            "finished": finished,
            "steps_taken": steps_done,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "final_summary": final_summary or ("Tamat had langkah." if not finished else "Selesai."),
            "written_files": written_files,
        }
