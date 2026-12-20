# [PENANDA FUNGSI: STUDIO_CODER_AGENT]
"""Standalone MCP Coding Agent for Local Web Studio (Qwen2.5-Coder 7B).

Cloned & upgraded from core_mini_engine/F28_hf_coder_mcp_agent.py so the
original F28 stays untouched for EXP03 bugfix benchmarks.
Features:
- Unified, strict English system prompt with anti-hallucination rules.
- Written-file & syntax-check progress tracker (prevents rewriting done files).
- Anti-loop (A->A) and anti-ping-pong (A->B->A->B) local guard.
- Full task instruction refresh every 10 loops for long coding tasks.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Set

from tools.local_qwen_coder.studio_web_tools import (
    WEB_TOOL_NAMES,
    WEB_TOOL_SCHEMAS,
    execute_web_tool,
)
from core_mini_engine.F27_hf_coder_tools_registry import (
    DEFAULT_REPO_ROOT,
    STANDARD_MODEL_N_CTX,
    TOOL_SCHEMAS,
    execute_tool,
)

# [PENANDA FUNGSI: STUDIO_SYSTEM_PROMPT]
def build_studio_system_prompt() -> str:
    tool_lines = []
    for sch in TOOL_SCHEMAS:
        name = sch.get("name")
        desc = sch.get("description", "")
        args = sch.get("parameters") or sch.get("args") or {}
        tool_lines.append(f"- {name}: {desc} | arguments={json.dumps(args, ensure_ascii=False)}")
    for sch in WEB_TOOL_SCHEMAS:
        tool_lines.append(
            f"- {sch['name']}: {sch['description']} | arguments={json.dumps(sch['parameters'], ensure_ascii=False)}"
        )
    tools_block = "\n".join(tool_lines)

    return f"""You are a disciplined, zero-hallucination autonomous software engineer executing real tool calls inside a local repository.

STRICT RESPONSE FORMAT (MANDATORY):
Respond with EXACTLY ONE JSON object and NOTHING ELSE (no markdown fences, no extra prose, no JSON arrays):
{{"tool_name": "<exact_tool_name>", "arguments": {{...}}, "thought": "<one concise English sentence explaining why this single step advances the user task>"}}

STRICT GROUNDING & ANTI-HALLUCINATION RULES:
1. Obey the user's exact specification: directory paths, exact filenames, constants, class/function names, signatures, return types, edge cases, and test requirements.
2. NEVER invent files, test results, syntax results, or imports that were not verified by tool output.
3. NEVER claim a file is created, fixed, or passing unless a tool returned "ok": true in THIS session.
4. NEVER write placeholder `pass` bodies or truncated TODO code. Implement complete, working logic for every file.

WORKFLOW RULES (APPLY TO ALL USER TASKS):
1. MULTI-FILE / NEW FILE CREATION:
   - You may call `read_file` on the target directory ONCE to see what already exists.
   - Then create each missing file ONE AT A TIME using `write_new_file(path, content)`.
   - Once a file appears in `FILES ALREADY WRITTEN`, DO NOT call `read_file` or `write_new_file` on it again unless `check_python_syntax` or `run_pytest` explicitly reports an error inside that file!
   - Immediately move on to the NEXT pending file.
2. EDITING / DEBUGGING EXISTING FILES:
   - Call `read_file` on the target file, then apply targeted edits with `replace_lines` or `apply_patch`.
3. VERIFICATION:
   - After all requested files exist, run `check_python_syntax` on each `.py` file (or run `run_pytest` on the test suite if tests are requested).
   - If any syntax check or pytest run fails, fix ONLY the failing file(s) reported in the error output, then re-verify.
3b. WEB RESEARCH (WHEN NEEDED):
   - If unsure about a library API, version, error message, or external concept, call `web_search(query)` first, then `fetch_webpage(url)` or `http_get(url)` on the best result.
   - Cite any URLs you relied on inside your final `finish(summary=...)`.
4. COMPLETION:
   - Call `finish(summary="...")` ONLY after every requested file is created/updated and verification succeeds.

ANTI-LOOP RULES:
- NEVER repeat an identical completed or failed tool call.
- NEVER alternate back and forth (`read_file` -> `write_new_file` -> `read_file`) on the same file.
- Always trust the `PROGRESS` block provided in each turn.

AVAILABLE TOOLS:
{tools_block}
"""


# [PENANDA FUNGSI: STUDIO_PROGRESS_HELPERS]
def _norm_rel(path_str: str, repo_root: Path) -> str:
    raw = str(path_str or "").strip().strip('"').strip("'")
    if not raw:
        return ""
    p = Path(raw)
    try:
        if p.is_absolute():
            return str(p.resolve().relative_to(repo_root.resolve())).replace("\\", "/").rstrip("/")
    except ValueError:
        pass
    return raw.replace("\\", "/").lstrip("./").rstrip("/")


def _extract_expected_files(task_text: str) -> List[str]:
    """Extract likely target filenames mentioned in numbered lists or backticks."""
    found: List[str] = []
    patterns = [
        r"(?m)^\s*\d+\.\s*`([^`]+\.(?:py|js|ts|html|css|json|md|txt|yaml|yml|toml))`",
        r"`([A-Za-z0-9_./-]+\.(?:py|js|ts|html|css|json|md|txt))`",
    ]
    seen: Set[str] = set()
    for pat in patterns:
        for m in re.findall(pat, task_text):
            name = m.strip().replace("\\", "/")
            base = Path(name).name
            # Skip generic command fragments or test invocations
            if " " in name or name.startswith("pytest") or name.startswith("python"):
                continue
            if base not in seen:
                seen.add(base)
                found.append(base)
    return found[:25]


def _extract_error_files(obs_text: str, known_files: Set[str]) -> Set[str]:
    """Identify files explicitly referenced in a syntax or pytest error."""
    hits: Set[str] = set()
    low = obs_text.lower()
    for f in known_files:
        base = Path(f).name.lower()
        if base and base in low:
            hits.add(f)
    return hits


def _format_obs_for_prompt(obs: Dict[str, Any], limit: int = 1800) -> str:
    txt = json.dumps(obs, ensure_ascii=False)
    if len(txt) <= limit:
        return txt
    return txt[:limit] + "... [truncated]"


# [PENANDA FUNGSI: STUDIO_CODER_AGENT_CLASS]
class StudioCoderAgent:
    """Web Studio coding agent with progress tracking, anti-loop, and 10-step refresh."""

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
            from core_mini_engine.F24_hf_qwen_coder_engine import get_qwen_coder_engine
            coder_engine = get_qwen_coder_engine()
        self.coder = coder_engine
        self.system_prompt = build_studio_system_prompt()

    def iter_task_steps(
        self,
        user_task: str,
        session_id: Optional[str] = None,
        max_steps: Optional[int] = None,
    ) -> Generator[Dict[str, Any], None, None]:
        """Yield live SSE-compatible event dicts for each step of the task."""
        limit_steps = max(1, min(30, int(max_steps or self.max_steps)))
        sid = (session_id or f"studio_act_{int(time.time())}").strip()
        t0 = time.perf_counter()

        expected_files = _extract_expected_files(user_task)
        written_files: List[str] = []
        written_set: Set[str] = set()
        syntax_ok_files: Set[str] = set()
        flagged_error_files: Set[str] = set()
        action_sigs: List[str] = []
        action_log: List[str] = []
        pytest_passed = False

        last_obs_text = ""
        finished = False
        final_summary = ""

        yield {
            "type": "start",
            "model": self.model,
            "n_ctx": self.n_ctx,
            "max_steps": limit_steps,
            "session_id": sid,
            "expected_files": expected_files,
        }

        for step_idx in range(1, limit_steps + 1):
            is_refresh = step_idx == 1 or ((step_idx - 1) % self.refresh_interval == 0)
            yield {
                "type": "thinking",
                "step": step_idx,
                "max_steps": limit_steps,
                "refresh": is_refresh,
            }

            written_bases = {Path(w).name for w in written_set}
            pending_bases = [f for f in expected_files if f not in written_bases]
            progress_block = (
                f"PROGRESS:\n"
                f"- Files written ({len(written_files)}): {written_files or 'none yet'}\n"
                f"- Pending target files: {pending_bases or 'none detected (verify syntax/tests or finish)'}\n"
                f"- Syntax verified OK: {sorted(syntax_ok_files) or 'none yet'}\n"
                f"- Files with reported errors (may edit): {sorted(flagged_error_files) or 'none'}\n"
                f"- Pytest passed: {pytest_passed}\n"
            )

            if is_refresh:
                refresh_label = (
                    "INITIAL TASK INSTRUCTIONS"
                    if step_idx == 1
                    else f"PERIODIC FULL TASK REFRESH (LOOP {step_idx} — re-read original prompt carefully!)"
                )
                u_prompt = (
                    f"=== {refresh_label} ===\n"
                    f"{user_task}\n\n"
                    f"{progress_block}"
                )
                if step_idx > 1:
                    u_prompt += (
                        f"Recent steps: {', '.join(action_log[-8:])}\n"
                        f"Last tool result:\n{last_obs_text}\n\n"
                    )
                u_prompt += (
                    "Choose the SINGLE best next tool call that strictly follows the original task. "
                    "Do NOT rewrite or re-read files already listed in 'Files written' unless they are in 'Files with reported errors'."
                )
            else:
                compact_goal = user_task[:600] + ("..." if len(user_task) > 600 else "")
                u_prompt = (
                    f"Task summary: {compact_goal}\n\n"
                    f"{progress_block}"
                    f"Recent steps: {', '.join(action_log[-8:])}\n"
                    f"Previous tool result:\n{last_obs_text}\n\n"
                    "Choose the SINGLE best next tool call. "
                    "If pending target files remain, call write_new_file for the NEXT pending file NOW. "
                    "If all files are written, run check_python_syntax or run_pytest. "
                    "Call finish ONLY after verification passes."
                )

            gen = self.coder.generate_json_strict(
                user_prompt=u_prompt,
                system_prompt=self.system_prompt,
                preset_code="C1_BUGFIX_STRICT",
                model=self.model,
                n_ctx=self.n_ctx,
                max_tokens=1024,
                session_id=sid,
                reset_kv=(step_idx == 1),
                max_json_retries=2,
                task_tag=f"STUDIO_ACT_S{step_idx}",
            )

            if not gen.get("ok") or not isinstance(gen.get("data"), dict):
                yield {
                    "type": "error",
                    "step": step_idx,
                    "error": str(gen.get("error") or "Invalid JSON tool call returned by model."),
                }
                break

            dec = gen["data"]
            t_name = str(dec.get("tool_name") or dec.get("name") or "").strip()
            t_args = dec.get("arguments")
            if not isinstance(t_args, dict):
                t_args = dec.get("args") if isinstance(dec.get("args"), dict) else {}
            thought = str(dec.get("thought") or "").strip()

            norm_path = _norm_rel(str(t_args.get("path") or ""), self.repo_root)
            call_sig = f"{t_name}|{norm_path}"

            # Hard anti-loop / anti-ping-pong / written-file guard
            blocked_msg = ""
            if t_name in ("read_file", "write_new_file") and norm_path:
                is_already_written = norm_path in written_set
                has_err = norm_path in flagged_error_files
                is_repeat_aa = len(action_sigs) >= 1 and action_sigs[-1] == call_sig
                is_ping_pong = (
                    len(action_sigs) >= 2
                    and action_sigs[-2] == call_sig
                    and Path(action_sigs[-1].split("|", 1)[1]).name == Path(norm_path).name
                )
                if is_already_written and not has_err:
                    next_hint = (
                        f"Create the next pending file ({pending_bases[0]}) with write_new_file."
                        if pending_bases
                        else "Run check_python_syntax or run_pytest now."
                    )
                    blocked_msg = (
                        f"BLOCKED (anti-loop): '{norm_path}' is already written and has NO reported error. "
                        f"Do NOT call {t_name} on it again. {next_hint}"
                    )
                elif is_repeat_aa or is_ping_pong:
                    next_hint = (
                        f"Start writing '{pending_bases[0]}' with write_new_file."
                        if pending_bases
                        else "Run check_python_syntax, run_pytest, or finish."
                    )
                    blocked_msg = (
                        f"BLOCKED (anti-loop): Repeated/ping-pong call {t_name}({norm_path}) stopped. "
                        f"{next_hint}"
                    )

            t_exec = time.perf_counter()
            if blocked_msg:
                obs = {"ok": False, "error": blocked_msg}
            elif t_name in WEB_TOOL_NAMES:
                obs = execute_web_tool(t_name, t_args)
            else:
                obs = execute_tool(t_name, t_args, repo_root=self.repo_root)
            exec_sec = round(time.perf_counter() - t_exec, 3)

            # Update progress trackers from REAL tool outputs only
            ok = bool(obs.get("ok"))
            obs_str = _format_obs_for_prompt(obs)
            if t_name == "write_new_file" and ok and norm_path:
                if norm_path not in written_set:
                    written_files.append(norm_path)
                    written_set.add(norm_path)
                flagged_error_files.discard(norm_path)
                syntax_ok_files.discard(norm_path)
            elif t_name in ("replace_lines", "apply_patch") and ok and norm_path:
                flagged_error_files.discard(norm_path)
                syntax_ok_files.discard(norm_path)
            elif t_name == "check_python_syntax":
                if ok and norm_path:
                    syntax_ok_files.add(norm_path)
                    flagged_error_files.discard(norm_path)
                elif not ok and norm_path:
                    flagged_error_files.add(norm_path)
            elif t_name == "run_pytest":
                if ok and obs.get("passed") is True:
                    pytest_passed = True
                    flagged_error_files.clear()
                else:
                    pytest_passed = False
                    flagged_error_files.update(_extract_error_files(obs_str, written_set))
            elif t_name == "finish" and ok:
                finished = True
                final_summary = str(obs.get("summary") or t_args.get("summary") or "Task finished.")

            action_sigs.append(call_sig)
            action_log.append(f"{t_name}({norm_path or '...'})={'OK' if ok else 'FAIL'}")
            last_obs_text = obs_str

            meta = gen.get("meta") if isinstance(gen.get("meta"), dict) else {}
            prompt_tok = meta.get("prompt_tokens") or gen.get("prompt_tokens")
            comp_tok = meta.get("completion_tokens") or gen.get("completion_tokens")
            kv_reset_flag = bool(meta.get("kv_reset", step_idx == 1))
            infer_sec = round(float(meta.get("infer_sec") or gen.get("elapsed_sec") or exec_sec), 3)

            if t_name in WEB_TOOL_NAMES:
                preview = str(t_args.get("query") or t_args.get("url") or "")[:180]
                if ok and t_name == "web_search":
                    preview = f"{preview} ({obs.get('count', 0)} hasil)"
            else:
                preview = norm_path or str(obs.get("summary") or obs.get("error") or obs.get("hint") or "")[:180]
            if not ok and obs.get("error"):
                preview = str(obs.get("error"))[:240]

            yield {
                "type": "step",
                "step": step_idx,
                "max_steps": limit_steps,
                "tool_name": t_name,
                "ok": ok,
                "thought": thought,
                "preview": preview,
                "infer_sec": infer_sec,
                "prompt_tokens": prompt_tok,
                "completion_tokens": comp_tok,
                "kv_reset": kv_reset_flag,
                "refresh": is_refresh,
            }

            if finished:
                break

        yield {
            "type": "done",
            "finished": finished,
            "steps": len(action_log),
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "summary": final_summary or ("Tamat had langkah tanpa finish." if not finished else "Selesai."),
            "written_files": written_files,
            "pytest_passed": pytest_passed,
        }
