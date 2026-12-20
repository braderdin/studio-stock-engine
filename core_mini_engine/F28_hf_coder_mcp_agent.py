#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE - EJEN MCP & TOOL-CALLING CODER (F28)
# LOKASI: /home/braderdin/studio-stock-engine/core_mini_engine/F28_hf_coder_mcp_agent.py
#
# FUNGSI TERAS:
# 1. Mengurus gelung agentic: JSON Tool Call (F24) -> Execute Sandboxed Tool (F27)
#    -> Pemerhatian Ringkas -> Ulangan hingga `finish` atau had `max_steps`.
# 2. Mematuhi peraturan penanda aras EXP01/EXP02:
#    - Default `7b_q4` dengan `n_ctx=16384` tetap (elak worker duplikat dalam RAM).
#    - `session_id` kekal sepanjang tugasan (`reset_kv=True` langkah 1 sahaja).
#    - Pemerhatian alat dipotong kemas (had 2400 aksara) untuk jaga CPU prefill.
# 3. Menyokong cangkuk pilihan log ke F26 (`braderdin007/qwen2.5-coder-engine-dataset`).
# ==============================================================================

from __future__ import annotations

import argparse
import inspect
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core_mini_engine.F24_hf_qwen_coder_engine import get_mini_coder_engine
from core_mini_engine.F26_hf_coder_dataset_vault import get_coder_dataset_vault
from core_mini_engine.F27_hf_coder_tools_registry import (
    DEFAULT_REPO_ROOT,
    STANDARD_MODEL_N_CTX,
    VALID_TOOL_NAMES,
    execute_tool,
    format_tool_schemas_for_prompt,
)

MAX_OBSERVATION_CHARS = 2400
DEFAULT_AGENT_MODEL = "7b_q4"
DEFAULT_MAX_STEPS = 15


# [PENANDA FUNGSI: F28_01_BINA_PROMPT_SISTEM_MCP]
def build_mcp_system_prompt() -> str:
    schemas = format_tool_schemas_for_prompt()
    return (
        "You are a focused local coding agent operating through sandboxed tools.\n"
        "Return ONLY ONE valid JSON object (no markdown fences, no extra prose) matching:\n"
        '{"tool_name": "<name>", "arguments": { ... }, "reason": "max 15 words"}\n\n'
        "Rules:\n"
        "1. First use read_file on the buggy file.\n"
        "2. Prefer replace_lines (using exact line numbers from read_file) or apply_patch to fix the bug before running checks.\n"
        "3. After apply_patch, verify with check_python_syntax and run_pytest on the test_*.py file (NEVER on the source file).\n"
        "4. Call finish ONLY after run_pytest passes.\n"
        'Example: {"tool_name": "read_file", "arguments": {"path": "app.py", "start_line": 1, "end_line": 50}, "reason": "Inspect code"}\n\n'
        f"Available tools:\n{schemas}"
    )


def _truncate_obs(obj: Any, max_chars: int = MAX_OBSERVATION_CHARS) -> str:
    txt = json.dumps(obj, ensure_ascii=False)
    if len(txt) <= max_chars:
        return txt
    return txt[:max_chars] + "...(truncated)"


# [PENANDA FUNGSI: F28_02_CANGKUK_LOG_DATASET_SELAMAT]
def _try_log_to_f26(
    *,
    task: str,
    summary: str,
    model_alias: str,
    steps: List[Dict[str, Any]],
    push_remote: bool = False,
) -> Dict[str, Any]:
    try:
        vault = get_coder_dataset_vault()
        fn = vault.record_error_fix
        params = set(inspect.signature(fn).parameters.keys())
        candidate_kwargs: Dict[str, Any] = {
            "language": "python",
            "root_cause": task[:1000],
            "fixed_code": summary[:1000],
            "error_text": task[:1000],
            "fix_text": summary[:1000],
            "model_used": model_alias,
            "model": model_alias,
            "notes": f"mcp_steps={len(steps)}",
            "tags": ["mcp", "f28"],
            "push": push_remote,
        }
        filtered = {k: v for k, v in candidate_kwargs.items() if k in params}
        rec_res = fn(**filtered)
        push_res = vault.push_file(kind="error_fix") if push_remote else None
        return {"ok": True, "record": rec_res, "push": push_res}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


# [PENANDA FUNGSI: F28_03_KELAS_EJEN_MCP]
class MiniCoderMcpAgent:
    """Ejen orkestrasi MCP menggunakan Qwen2.5-Coder (F24) + alat selamat (F27)."""

    def __init__(
        self,
        *,
        model: str = DEFAULT_AGENT_MODEL,
        repo_root: Optional[Path] = None,
        max_steps: int = DEFAULT_MAX_STEPS,
    ) -> None:
        self.model = model if model in STANDARD_MODEL_N_CTX and model != "qwen3_embed" else DEFAULT_AGENT_MODEL
        self.n_ctx = STANDARD_MODEL_N_CTX[self.model]
        self.repo_root = (repo_root or DEFAULT_REPO_ROOT).resolve()
        self.max_steps = max(1, min(20, int(max_steps or DEFAULT_MAX_STEPS)))
        self.system_prompt = build_mcp_system_prompt()
        self.coder = get_mini_coder_engine()

    def run_task(
        self,
        task: str,
        *,
        session_id: Optional[str] = None,
        auto_log_dataset: bool = False,
        push_dataset: bool = False,
        verbose: bool = True,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        sid = session_id or f"mcp_{self.model}_{int(time.time())}"
        history: List[Dict[str, Any]] = []
        last_obs_text = ""
        last_call_sig = ""
        action_log: List[str] = []
        final_summary = ""
        finished = False
        error_msg: Optional[str] = None

        for step_idx in range(1, self.max_steps + 1):
            if step_idx == 1:
                user_prompt = (
                    f"Task:\n{task.strip()}\n\n"
                    "Choose the SINGLE best first tool call."
                )
            else:
                done_str = ", ".join(action_log[-8:])
                user_prompt = (
                    f"Goal reminder: {task.strip()}\n"
                    f"Steps done: [{done_str}]\n"
                    f"Previous tool result:\n{last_obs_text}\n\n"
                    "Do NOT repeat an identical tool call that already ran. Choose the SINGLE next tool call."
                )

            if verbose:
                print(f"[F28 step {step_idx}/{self.max_steps}] Memanggil {self.model} (session={sid}, n_ctx={self.n_ctx})...", flush=True)

            gen = self.coder.generate_json_strict(
                user_prompt=user_prompt,
                system_prompt=self.system_prompt,
                preset_code="C1_BUGFIX_STRICT",
                model=self.model,
                n_ctx=self.n_ctx,
                max_tokens=1024,
                session_id=sid,
                reset_kv=(step_idx == 1),
                max_json_retries=2,
                task_tag=f"F28_MCP_STEP{step_idx}",
            )

            if not gen.get("ok") or not isinstance(gen.get("data"), dict):
                error_msg = str(gen.get("error") or "Output JSON alat tidak sah.")
                history.append({"step": step_idx, "ok": False, "error": error_msg, "raw": gen.get("text")})
                break

            decision = gen["data"]
            tool_name = str(decision.get("tool_name") or "").strip()
            if isinstance(decision.get("arguments"), dict) and decision["arguments"]:
                tool_args = decision["arguments"]
            elif isinstance(decision.get("args"), dict) and decision["args"]:
                tool_args = decision["args"]
            else:
                tool_args = {k: v for k, v in decision.items() if k not in {"tool_name", "reason", "arguments", "args"}}
            reason = str(decision.get("reason") or "").strip()

            if tool_name not in VALID_TOOL_NAMES:
                obs = {"ok": False, "error": f"tool_name tidak sah: {tool_name}. Pilihan: {sorted(VALID_TOOL_NAMES)}"}
                last_obs_text = _truncate_obs(obs)
                history.append({
                    "step": step_idx,
                    "tool_name": tool_name,
                    "arguments": tool_args,
                    "reason": reason,
                    "tool_ok": False,
                    "observation": obs,
                })
                continue

            if verbose:
                print(f"  -> Tool: {tool_name} | args={json.dumps(tool_args, ensure_ascii=False)[:140]}", flush=True)

            call_sig = f"{tool_name}:{json.dumps(tool_args, sort_keys=True, ensure_ascii=False)}"
            tool_res = execute_tool(tool_name, tool_args, repo_root=self.repo_root)
            status_tag = "ok" if tool_res.get("ok") else "fail"
            action_log.append(f"{step_idx}:{tool_name}({status_tag})")
            last_obs_text = _truncate_obs(tool_res)
            if call_sig == last_call_sig:
                last_obs_text += "\n[ANTI-LOOP] You just repeated the exact same call. Pick a DIFFERENT tool (e.g. replace_lines, run_pytest on test_*.py, or finish)."
            last_call_sig = call_sig

            sm = gen.get("space_metrics") or {}
            history.append({
                "step": step_idx,
                "tool_name": tool_name,
                "arguments": tool_args,
                "reason": reason,
                "kv_was_reset": gen.get("kv_was_reset"),
                "infer_sec": sm.get("infer_sec"),
                "prompt_tokens": gen.get("prompt_tokens"),
                "completion_tokens": gen.get("completion_tokens"),
                "tool_ok": bool(tool_res.get("ok")),
                "observation": tool_res,
            })

            if tool_name == "finish":
                finished = True
                final_summary = str((tool_res.get("result") or {}).get("summary") or reason)
                break

        dataset_log = None
        if finished and auto_log_dataset:
            dataset_log = _try_log_to_f26(
                task=task,
                summary=final_summary,
                model_alias=self.model,
                steps=history,
                push_remote=push_dataset,
            )

        return {
            "ok": finished and error_msg is None,
            "finished": finished,
            "model": self.model,
            "n_ctx": self.n_ctx,
            "session_id": sid,
            "steps_taken": len(history),
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "final_summary": final_summary,
            "error": error_msg,
            "dataset_log": dataset_log,
            "history": history,
        }

    def get_settings_summary(self) -> Dict[str, Any]:
        return {
            "module": "F28_hf_coder_mcp_agent",
            "default_model": self.model,
            "fixed_n_ctx": self.n_ctx,
            "max_steps": self.max_steps,
            "max_observation_chars": MAX_OBSERVATION_CHARS,
            "repo_root": str(self.repo_root),
            "available_tools": sorted(VALID_TOOL_NAMES),
            "system_prompt_chars": len(self.system_prompt),
        }


def get_mcp_agent(
    *,
    model: str = DEFAULT_AGENT_MODEL,
    repo_root: Optional[Path] = None,
    max_steps: int = DEFAULT_MAX_STEPS,
) -> MiniCoderMcpAgent:
    return MiniCoderMcpAgent(model=model, repo_root=repo_root, max_steps=max_steps)


def main() -> None:
    parser = argparse.ArgumentParser(description="F28 HF Coder MCP Agent")
    parser.add_argument("--dry-run", action="store_true", help="Sahkan integrasi F24/F26/F27 & prompt sistem tanpa panggil Space.")
    parser.add_argument("--model", default=DEFAULT_AGENT_MODEL, help="Alias model (default: 7b_q4).")
    args = parser.parse_args()

    agent = get_mcp_agent(model=args.model)
    print(json.dumps(agent.get_settings_summary(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
