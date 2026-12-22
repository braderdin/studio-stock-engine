# -*- coding: utf-8 -*-
"""
Auto-Compaction pintar ala Cline untuk sesi Redis (`session_id`).
Strategi: Rolling Markdown Summary (thinking=enabled, temp=0.1) + Keep Recent Verbatim.
Pelindung: 1x mampatan sahaja per panggilan (tiada gelung rekursif) + fallback sliding window.
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Tuple

from .config import COHERE_CONFIG

COMPACT_MARKER = "[AUTO_COMPACTED_SESSION_MEMORY]"

COMPACTION_SYSTEM_PROMPT = (
    "You are a precision technical session compactor for an autonomous coding and planning agent.\n"
    "Compress the older conversation history below into a dense, factual Markdown memory document.\n"
    "Rules:\n"
    "1. Preserve ALL exact filenames, paths, identifiers, API routes, commit hashes, numbers, and config values.\n"
    "2. Never invent, guess, or soften facts. Omit small talk and repetitive logs.\n"
    "3. Explicitly list every FAILED attempt and its exact error so the agent NEVER repeats it in a loop.\n"
    "4. Output ONLY the clean Markdown document using these exact headings:\n\n"
    "## Goal & Scope\n"
    "## Verified Facts & Completed Work\n"
    "## Key Decisions & Architecture\n"
    "## Files & Exact Identifiers\n"
    "## Failed Attempts (DO NOT REPEAT)\n"
    "## Active Errors & Open Questions\n"
    "## Exact Next Step\n"
)


def _content_to_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, dict):
                t = item.get("text")
                if t:
                    parts.append(str(t))
                elif item.get("type") == "image_url":
                    parts.append("[image]")
            else:
                parts.append(str(item))
        return " ".join(parts)
    return json.dumps(content, ensure_ascii=False)


def estimate_messages_tokens(messages: List[Dict[str, Any]]) -> int:
    """Anggaran konservatif (~3.5 aksara ≈ 1 token) supaya mampatan berlaku sebelum langgar had."""
    total_chars = 0
    for msg in messages:
        total_chars += len(_content_to_text(msg.get("content"))) + 16
        if msg.get("tool_calls"):
            total_chars += len(json.dumps(msg.get("tool_calls"), ensure_ascii=False))
    return int(total_chars / 3.5) + (len(messages) * 4)


def get_compaction_threshold(model_name: Optional[str]) -> int:
    m = (model_name or COHERE_CONFIG.default_model or "").lower()
    if "aya-vision" in m:
        return 10000
    if "command-a-plus" in m:
        return 85000  # ~66% daripada 128K
    if "north-mini-code" in m or "command-a-reasoning" in m:
        return 175000  # ~67% daripada 256K
    return 175000


def _supports_thinking(model_name: Optional[str]) -> bool:
    m = (model_name or COHERE_CONFIG.default_model or "").lower()
    if m.startswith(("c4ai-aya", "aya-", "command-a-vision")):
        return False
    return True


def _serialize_for_compaction(messages: List[Dict[str, Any]]) -> str:
    lines: List[str] = []
    for i, msg in enumerate(messages, start=1):
        role = str(msg.get("role") or "user").upper()
        body = _content_to_text(msg.get("content")).strip()
        if len(body) > 12000:
            body = body[:9000] + "\n...[truncated]...\n" + body[-2000:]
        lines.append(f"[{i}] {role}: {body}")
    return "\n\n".join(lines)


def _find_safe_split_index(messages: List[Dict[str, Any]], keep_recent: int) -> int:
    """Pastikan bahagian recent bermula pada mesej `user` jika boleh (elak potong tengah giliran)."""
    if len(messages) <= keep_recent:
        return 0
    split_idx = len(messages) - keep_recent
    for idx in range(split_idx, max(0, split_idx - 4) - 1, -1):
        if str(messages[idx].get("role") or "").lower() == "user":
            return idx
    return split_idx


def _fallback_local_trim(messages: List[Dict[str, Any]], threshold: int, keep_recent: int) -> List[Dict[str, Any]]:
    """Pemangkasan kecemasan lokal (0 API call) jika mampatan model gagal."""
    if not messages:
        return []
    head = messages[0] if COMPACT_MARKER in _content_to_text(messages[0].get("content")) else None
    tail = messages[-keep_recent:] if len(messages) > keep_recent else list(messages)
    out = ([head] + tail) if (head and head not in tail) else tail
    while len(out) > 2 and estimate_messages_tokens(out) > threshold:
        drop_idx = 1 if (head and out[0] is head and len(out) > 2) else 0
        out.pop(drop_idx)
    return out


def compact_session_messages(
    client: Any,
    model: Optional[str],
    messages: List[Dict[str, Any]],
    *,
    enabled: Optional[bool] = None,
    threshold_override: Optional[int] = None,
    keep_recent_override: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    is_enabled = COHERE_CONFIG.auto_compact_enabled if enabled is None else bool(enabled)
    keep_recent = int(keep_recent_override if keep_recent_override is not None else COHERE_CONFIG.auto_compact_keep_recent)
    keep_recent = max(2, min(40, keep_recent))
    threshold = int(threshold_override) if (threshold_override and int(threshold_override) > 0) else get_compaction_threshold(model)
    before_tokens = estimate_messages_tokens(messages)

    if not is_enabled or before_tokens < threshold or len(messages) <= keep_recent + 1:
        return messages, {
            "enabled": is_enabled,
            "compacted": False,
            "before_tokens_est": before_tokens,
            "after_tokens_est": before_tokens,
            "threshold_tokens": threshold,
            "keep_recent": keep_recent,
        }

    split_idx = _find_safe_split_index(messages, keep_recent)
    if split_idx <= 0:
        return messages, {
            "enabled": is_enabled,
            "compacted": False,
            "reason": "no_safe_split",
            "before_tokens_est": before_tokens,
            "after_tokens_est": before_tokens,
            "threshold_tokens": threshold,
            "keep_recent": keep_recent,
        }

    older = messages[:split_idx]
    recent = messages[split_idx:]
    compact_model = str(model or COHERE_CONFIG.default_model)
    transcript = _serialize_for_compaction(older)

    thinking_cfg = None
    if _supports_thinking(compact_model):
        max_tok = int(COHERE_CONFIG.auto_compact_max_tokens)
        budget = min(int(COHERE_CONFIG.auto_compact_thinking_budget), max(256, max_tok - 1024))
        thinking_cfg = {"type": "enabled", "token_budget": budget}

    try:
        res = client.chat(
            messages=[
                {"role": "system", "content": COMPACTION_SYSTEM_PROMPT},
                {"role": "user", "content": f"Compress these {len(older)} older messages:\n\n{transcript}"},
            ],
            model=compact_model,
            stream=False,
            max_tokens=int(COHERE_CONFIG.auto_compact_max_tokens),
            temperature=float(COHERE_CONFIG.auto_compact_temperature),
            thinking=thinking_cfg,
        )
        summary_text = str(res.get("text") or "").strip()
        if not summary_text:
            raise RuntimeError("Jawapan mampatan kosong.")

        summary_msg = {
            "role": "system",
            "content": (
                f"{COMPACT_MARKER}\n"
                f"(Compressed {len(older)} earlier messages; last {len(recent)} kept verbatim.)\n\n"
                f"{summary_text}"
            ),
        }
        new_messages = [summary_msg] + recent
        after_tokens = estimate_messages_tokens(new_messages)
        return new_messages, {
            "enabled": True,
            "compacted": True,
            "fallback_trim": False,
            "model_used": compact_model,
            "older_compressed_count": len(older),
            "recent_kept_count": len(recent),
            "before_tokens_est": before_tokens,
            "after_tokens_est": after_tokens,
            "threshold_tokens": threshold,
            "compact_key_index": res.get("key_index"),
            "summary_preview": summary_text[:500],
        }
    except Exception as exc:
        trimmed = _fallback_local_trim(messages, threshold, keep_recent)
        after_tokens = estimate_messages_tokens(trimmed)
        return trimmed, {
            "enabled": True,
            "compacted": True,
            "fallback_trim": True,
            "error": str(exc)[:220],
            "before_tokens_est": before_tokens,
            "after_tokens_est": after_tokens,
            "threshold_tokens": threshold,
            "recent_kept_count": len(trimmed),
        }
