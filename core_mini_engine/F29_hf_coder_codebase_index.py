#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE - INDEKS SEMANTIK SQLITE KOD (F29)
# LOKASI: /home/braderdin/studio-stock-engine/core_mini_engine/F29_hf_coder_codebase_index.py
#
# FUNGSI TERAS:
# 1. Membina indeks vektor lokal menggunakan SQLite (tiada pelayan tambahan)
#    dengan SATU model embedding standard sahaja: `qwen3_embed` (1024-dim).
# 2. Memecah fail Python mengikut AST (function/class) beserta nombor baris
#    tepat supaya ejen MCP (F28) terus boleh guna `read_file(start_line, end_line)`.
# 3. Menggunakan SHA-256 `content_hash` supaya hanya chunk yang berubah sahaja
#    dihantar semula ke `/embed_text`.
# ==============================================================================

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core_mini_engine.F25_hf_coder_embed_engine import cosine_similarity, embed_qwen3

DEFAULT_DB_PATH = ROOT_DIR / "tmp_coder_dataset" / "codebase_index.db"
EMBED_MODEL_STANDARD = "qwen3_embed"
INDEXABLE_EXTS = {".py", ".md", ".js", ".ts", ".html", ".css"}
IGNORE_DIRS = {".git", "__pycache__", "venv", ".venv", "node_modules", "tmp_coder_dataset"}
MAX_CHUNK_CHARS = 1800
BATCH_SIZE = 8


# [PENANDA FUNGSI: F29_01_UTILITI_DB_DAN_HASH]
def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def _init_db(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS code_chunks (
            chunk_id TEXT PRIMARY KEY,
            rel_path TEXT NOT NULL,
            symbol_name TEXT NOT NULL,
            start_line INTEGER NOT NULL,
            end_line INTEGER NOT NULL,
            content_hash TEXT NOT NULL,
            content_preview TEXT NOT NULL,
            embed_model TEXT NOT NULL,
            vector_json TEXT NOT NULL,
            updated_at REAL NOT NULL
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_chunks_path ON code_chunks(rel_path)")
    conn.commit()
    return conn


# [PENANDA FUNGSI: F29_02_PEMECAHAN_CHUNK_AST_DAN_TEKS]
def extract_file_chunks(file_path: Path, repo_root: Path) -> List[Dict[str, Any]]:
    rel_path = str(file_path.resolve().relative_to(repo_root.resolve()))
    text = file_path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    chunks: List[Dict[str, Any]] = []

    if file_path.suffix == ".py":
        try:
            tree = ast.parse(text, filename=str(file_path))
            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    s_line = int(getattr(node, "lineno", 1))
                    e_line = int(getattr(node, "end_lineno", s_line) or s_line)
                    body_text = "\n".join(lines[s_line - 1 : e_line])[:MAX_CHUNK_CHARS]
                    symbol = f"{node.__class__.__name__}:{node.name}"
                    cid = f"{rel_path}::{symbol}::{s_line}"
                    chunks.append({
                        "chunk_id": cid,
                        "rel_path": rel_path,
                        "symbol_name": symbol,
                        "start_line": s_line,
                        "end_line": e_line,
                        "text_for_embed": f"File: {rel_path}\nSymbol: {symbol}\n{body_text}",
                        "content_preview": body_text[:320],
                        "content_hash": _sha256_text(body_text),
                    })
        except SyntaxError:
            pass

    if not chunks and lines:
        step = 60
        for idx in range(0, len(lines), step):
            s_line = idx + 1
            e_line = min(len(lines), idx + step)
            body_text = "\n".join(lines[idx:e_line])[:MAX_CHUNK_CHARS]
            if not body_text.strip():
                continue
            symbol = f"lines_{s_line}_{e_line}"
            cid = f"{rel_path}::{symbol}"
            chunks.append({
                "chunk_id": cid,
                "rel_path": rel_path,
                "symbol_name": symbol,
                "start_line": s_line,
                "end_line": e_line,
                "text_for_embed": f"File: {rel_path}\nLines: {s_line}-{e_line}\n{body_text}",
                "content_preview": body_text[:320],
                "content_hash": _sha256_text(body_text),
            })

    return chunks


# [PENANDA FUNGSI: F29_03_INDEKS_DAN_CARIAN_QWEN3_EMBED]
def index_directory(
    target_dir: Path,
    *,
    repo_root: Optional[Path] = None,
    db_path: Optional[Path] = None,
    max_files: int = 100,
) -> Dict[str, Any]:
    root = (repo_root or ROOT_DIR).resolve()
    db_fp = (db_path or DEFAULT_DB_PATH).resolve()
    scan_dir = target_dir.resolve()
    if not scan_dir.exists():
        return {"ok": False, "error": f"Folder tidak dijumpai: {target_dir}"}

    t0 = time.perf_counter()
    files: List[Path] = []
    for p in sorted(scan_dir.rglob("*")):
        if not p.is_file() or p.suffix not in INDEXABLE_EXTS:
            continue
        if any(part in IGNORE_DIRS for part in p.parts):
            continue
        files.append(p)
        if len(files) >= max_files:
            break

    all_chunks: List[Dict[str, Any]] = []
    for fp in files:
        all_chunks.extend(extract_file_chunks(fp, root))

    conn = _init_db(db_fp)
    existing_hashes = {
        row[0]: row[1]
        for row in conn.execute("SELECT chunk_id, content_hash FROM code_chunks").fetchall()
    }
    to_embed = [c for c in all_chunks if existing_hashes.get(c["chunk_id"]) != c["content_hash"]]

    embedded_count = 0
    errors: List[str] = []
    for i in range(0, len(to_embed), BATCH_SIZE):
        batch = to_embed[i : i + BATCH_SIZE]
        texts = [c["text_for_embed"] for c in batch]
        res = embed_qwen3(texts, task_type="document")
        if not res.get("ok"):
            errors.append(str(res.get("error") or "embed_qwen3 gagal"))
            continue
        vectors: Sequence[Sequence[float]] = res.get("embeddings") or []
        if len(vectors) != len(batch):
            errors.append(f"Bilangan vektor ({len(vectors)}) != batch ({len(batch)})")
            continue
        now_ts = time.time()
        rows_sql = [
            (
                c["chunk_id"],
                c["rel_path"],
                c["symbol_name"],
                c["start_line"],
                c["end_line"],
                c["content_hash"],
                c["content_preview"],
                EMBED_MODEL_STANDARD,
                json.dumps(list(vec)),
                now_ts,
            )
            for c, vec in zip(batch, vectors)
        ]
        conn.executemany(
            """
            INSERT OR REPLACE INTO code_chunks (
                chunk_id, rel_path, symbol_name, start_line, end_line,
                content_hash, content_preview, embed_model, vector_json, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows_sql,
        )
        conn.commit()
        embedded_count += len(batch)

    total_db = conn.execute("SELECT COUNT(*) FROM code_chunks").fetchone()[0]
    conn.close()
    return {
        "ok": len(errors) == 0,
        "embed_model": EMBED_MODEL_STANDARD,
        "db_path": str(db_fp),
        "files_scanned": len(files),
        "chunks_found": len(all_chunks),
        "chunks_embedded_new_or_changed": embedded_count,
        "chunks_skipped_unchanged": len(all_chunks) - len(to_embed),
        "total_chunks_in_db": total_db,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "errors": errors,
    }


def search_codebase(
    query: str,
    top_k: int = 3,
    *,
    repo_root: Optional[Path] = None,
    db_path: Optional[Path] = None,
) -> Dict[str, Any]:
    db_fp = (db_path or DEFAULT_DB_PATH).resolve()
    if not db_fp.is_file():
        return {"ok": False, "error": f"Indeks SQLite belum wujud: {db_fp}", "matches": []}

    q_res = embed_qwen3([str(query)], task_type="query")
    if not q_res.get("ok") or not (q_res.get("embeddings") or []):
        return {"ok": False, "error": str(q_res.get("error") or "Gagal embed query."), "matches": []}
    q_vec = q_res["embeddings"][0]

    conn = _init_db(db_fp)
    rows = conn.execute(
        "SELECT rel_path, symbol_name, start_line, end_line, content_preview, vector_json FROM code_chunks"
    ).fetchall()
    conn.close()

    scored: List[Dict[str, Any]] = []
    for rel_path, symbol, s_line, e_line, preview, vec_json in rows:
        vec = json.loads(vec_json)
        score = cosine_similarity(q_vec, vec)
        scored.append({
            "path": rel_path,
            "symbol": symbol,
            "start_line": s_line,
            "end_line": e_line,
            "score": round(float(score), 4),
            "preview": preview,
        })
    scored.sort(key=lambda x: x["score"], reverse=True)
    return {
        "ok": True,
        "embed_model": EMBED_MODEL_STANDARD,
        "query": query,
        "matches": scored[: max(1, min(10, int(top_k or 3)))],
    }


def get_settings_summary() -> Dict[str, Any]:
    return {
        "module": "F29_hf_coder_codebase_index",
        "embed_model_standard": EMBED_MODEL_STANDARD,
        "db_path": str(DEFAULT_DB_PATH),
        "indexable_exts": sorted(INDEXABLE_EXTS),
        "batch_size": BATCH_SIZE,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="F29 SQLite Codebase Semantic Index (qwen3_embed)")
    parser.add_argument("--dry-run", action="store_true", help="Uji pemecahan AST lokal tanpa panggil HF Space.")
    parser.add_argument("--index", type=str, default="", help="Folder untuk diindeks (contoh: core_mini_engine).")
    parser.add_argument("--search", type=str, default="", help="Carian semantik menggunakan qwen3_embed.")
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()

    if args.dry_run:
        sample = extract_file_chunks(ROOT_DIR / "core_mini_engine" / "F27_hf_coder_tools_registry.py", ROOT_DIR)
        out = get_settings_summary()
        out["dry_run_sample_file"] = "core_mini_engine/F27_hf_coder_tools_registry.py"
        out["dry_run_ast_chunks"] = len(sample)
        out["sample_symbols"] = [c["symbol_name"] for c in sample[:5]]
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return

    if args.index:
        print(json.dumps(index_directory(ROOT_DIR / args.index), indent=2, ensure_ascii=False))
        return

    if args.search:
        print(json.dumps(search_codebase(args.search, top_k=args.top_k), indent=2, ensure_ascii=False))
        return

    print(json.dumps(get_settings_summary(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
