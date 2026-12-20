# [PENANDA FUNGSI: STUDIO_PREVIEW_SERVER]
"""Safe local static preview server helpers for Web Studio Live Canvas."""
from __future__ import annotations

import mimetypes
from pathlib import Path
from typing import List, Tuple
from urllib.parse import unquote

SKIP_DIRS = {
    ".git",
    "venv",
    ".venv",
    "__pycache__",
    "node_modules",
    "tmp_coder_dataset",
    "temp",
    "tmp",
    "logs",
    "debug",
    ".pytest_cache",
    "hf-space",
}

PREVIEW_EXTS = {".html", ".htm"}


def list_preview_files(repo_root: Path, max_files: int = 120) -> List[str]:
    """List relative .html/.htm files inside repo_root (prioritizing qwen_coder_exp)."""
    root = repo_root.resolve()
    hits: List[str] = []
    for p in root.rglob("*"):
        if any(part in SKIP_DIRS for part in p.parts):
            continue
        if p.is_file() and p.suffix.lower() in PREVIEW_EXTS:
            try:
                rel = str(p.resolve().relative_to(root)).replace("\\", "/")
            except ValueError:
                continue
            hits.append(rel)
    hits.sort(key=lambda s: (0 if s.startswith("qwen_coder_exp/") else 1, s.lower()))
    return hits[:max_files]


def resolve_preview_asset(repo_root: Path, raw_rel_path: str) -> Tuple[Path, str]:
    """Safely resolve a /preview/<path> request inside repo_root."""
    root = repo_root.resolve()
    clean = unquote(str(raw_rel_path or "")).lstrip("/").replace("\\", "/")
    if not clean:
        raise ValueError("Laluan pratonton kosong.")
    target = (root / clean).resolve()
    try:
        target.relative_to(root)
    except ValueError as exc:
        raise PermissionError("Akses di luar repo root disekat.") from exc
    if not target.is_file():
        raise FileNotFoundError(f"Fail pratonton tidak dijumpai: {clean}")
    ctype, _ = mimetypes.guess_type(str(target))
    if not ctype:
        ctype = "text/plain; charset=utf-8"
    elif ctype.startswith("text/") or ctype in ("application/javascript", "application/json"):
        if "charset=" not in ctype:
            ctype = f"{ctype}; charset=utf-8"
    return target, ctype


def save_preview_draft(
    repo_root: Path,
    code: str,
    lang: str = "html",
    rel_path: str = "qwen_coder_exp/qwen_sandbox_exp/canvas_draft.html",
) -> str:
    """Save a Chat/Plan code block safely inside repo_root as a previewable HTML file."""
    root = repo_root.resolve()
    clean = str(rel_path or "qwen_coder_exp/qwen_sandbox_exp/canvas_draft.html").lstrip("/").replace("\\", "/")
    target = (root / clean).resolve()
    try:
        target.relative_to(root)
    except ValueError as exc:
        raise PermissionError("Laluan simpanan di luar repo root disekat.") from exc
    if target.suffix.lower() not in PREVIEW_EXTS:
        raise ValueError("Hanya fail .html/.htm dibenarkan untuk draf pratonton.")

    body = str(code or "")
    l = str(lang or "").strip().lower()
    low = body.lower()
    if l == "css" or ("<html" not in low and "<body" not in low and l in ("css", "style")):
        html_out = f"<!DOCTYPE html>\n<html lang='en'>\n<head><meta charset='UTF-8'/><meta name='viewport' content='width=device-width,initial-scale=1.0'/><style>\n{body}\n</style></head>\n<body><div class='demo'>CSS Preview</div></body>\n</html>\n"
    elif l in ("js", "javascript") and "<html" not in low and "<script" not in low:
        html_out = f"<!DOCTYPE html>\n<html lang='en'>\n<head><meta charset='UTF-8'/><meta name='viewport' content='width=device-width,initial-scale=1.0'/></head>\n<body style='font-family:system-ui;padding:20px;'><div id='app'></div><script>\n{body}\n</script></body>\n</html>\n"
    elif "<html" not in low and "<!doctype" not in low:
        html_out = f"<!DOCTYPE html>\n<html lang='en'>\n<head><meta charset='UTF-8'/><meta name='viewport' content='width=device-width,initial-scale=1.0'/></head>\n<body>\n{body}\n</body>\n</html>\n"
    else:
        html_out = body

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(html_out, encoding="utf-8")
    return str(target.relative_to(root)).replace("\\", "/")
