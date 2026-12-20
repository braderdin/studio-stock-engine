#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE
# MODUL : tools/Z86_sync_qwen_coder_engine_vault.py
# FUNGSI:
#   Menyegerakkan 6 model GGUF (Qwen2.5-Coder 7B Q4_K_M & Q8_0, 3B Q8_0, 1.5B Q8_0,
#   Nomic Embed Text v1.5 Q8_0, dan Qwen3 Embedding 0.6B Q8_0) ke repositori
#   sasaran `braderdin007/qwen2.5-coder-engine-gguf` menggunakan `SSE_HF_TOKEN`.
#   Menyokong pengesanan automatik fail GGUF berpecah (split shards).
# ==============================================================================

from __future__ import annotations

import argparse
import os
import re
import shutil
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

from huggingface_hub import HfApi, hf_hub_download

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ENV_LOCAL = PROJECT_ROOT / ".env.local"
DEFAULT_TARGET_REPO = "braderdin007/qwen2.5-coder-engine-gguf"

# [PENANDA FUNGSI: Z86_01_MANIFEST_6_MODEL_CODER_DAN_EMBEDDING]
SYNC_MANIFEST: List[Dict[str, str]] = [
    {
        "source_repo": "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF",
        "source_file": "qwen2.5-coder-7b-instruct-q4_k_m.gguf",
        "target_file": "qwen2.5-coder-7b-instruct-q4_k_m.gguf",
        "label": "Qwen2.5-Coder 7B Instruct Q4_K_M (4.68 GB)",
    },
    {
        "source_repo": "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF",
        "source_file": "qwen2.5-coder-7b-instruct-q8_0.gguf",
        "target_file": "qwen2.5-coder-7b-instruct-q8_0.gguf",
        "label": "Qwen2.5-Coder 7B Instruct Q8_0 (8.10 GB)",
    },
    {
        "source_repo": "Qwen/Qwen2.5-Coder-3B-Instruct-GGUF",
        "source_file": "qwen2.5-coder-3b-instruct-q8_0.gguf",
        "target_file": "qwen2.5-coder-3b-instruct-q8_0.gguf",
        "label": "Qwen2.5-Coder 3B Instruct Q8_0 (3.62 GB)",
    },
    {
        "source_repo": "Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF",
        "source_file": "qwen2.5-coder-1.5b-instruct-q8_0.gguf",
        "target_file": "qwen2.5-coder-1.5b-instruct-q8_0.gguf",
        "label": "Qwen2.5-Coder 1.5B Instruct Q8_0 (1.89 GB)",
    },
    {
        "source_repo": "nomic-ai/nomic-embed-text-v1.5-GGUF",
        "source_file": "nomic-embed-text-v1.5.Q8_0.gguf",
        "target_file": "nomic-embed-text-v1.5.Q8_0.gguf",
        "label": "Nomic Embed Text v1.5 Q8_0 (146 MB)",
    },
    {
        "source_repo": "Qwen/Qwen3-Embedding-0.6B-GGUF",
        "source_file": "Qwen3-Embedding-0.6B-Q8_0.gguf",
        "target_file": "Qwen3-Embedding-0.6B-Q8_0.gguf",
        "label": "Qwen3 Embedding 0.6B Q8_0 (639 MB)",
    },
]


def _ts() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _log(msg: str) -> None:
    print(f"[{_ts()}] [Z86-SYNC] {msg}", flush=True)


# [PENANDA FUNGSI: Z86_02_PENGESANAN_TOKEN_DAN_SEMAKAN_REPO]
def resolve_hf_token(env_local: Path = DEFAULT_ENV_LOCAL) -> str:
    for key in ("SSE_HF_TOKEN", "HF_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        val = os.getenv(key, "").strip()
        if val:
            return val

    if env_local.exists():
        for raw_line in env_local.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() in ("SSE_HF_TOKEN", "HF_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
                cleaned = v.strip().strip('"').strip("'")
                if cleaned:
                    return cleaned
    return ""


def get_remote_file_sizes(api: HfApi, repo_id: str, token: str) -> Dict[str, int]:
    """Memulangkan peta `{nama_fail: saiz_bait}` bagi fail yang sudah wujud dalam repo."""
    sizes: Dict[str, int] = {}
    try:
        info = api.repo_info(repo_id=repo_id, repo_type="model", files_metadata=True, token=token)
        siblings = getattr(info, "siblings", None) or []
        for sib in siblings:
            rfilename = getattr(sib, "rfilename", "")
            size = getattr(sib, "size", None)
            if rfilename and isinstance(size, int):
                sizes[rfilename] = size
    except Exception:
        pass
    return sizes


def resolve_source_entries(
    api: HfApi,
    repo_id: str,
    requested_file: str,
    target_file: str,
    token: str,
    repo_cache: Dict[str, Dict[str, int]],
) -> List[Tuple[str, str, int]]:
    """
    Memulangkan senarai `(source_file, target_file, size_bytes)`.
    Jika fail tunggal tidak ditemui, ia mencari fail split `stem-00001-of-0000N.gguf`.
    """
    if repo_id not in repo_cache:
        repo_cache[repo_id] = get_remote_file_sizes(api, repo_id, token)
    remote_files = repo_cache[repo_id]

    if requested_file in remote_files:
        return [(requested_file, target_file, remote_files[requested_file])]

    req_path = Path(requested_file)
    stem = req_path.stem
    suffix = req_path.suffix
    pattern = re.compile(rf"^{re.escape(stem)}-\d+-of-\d+{re.escape(suffix)}$", re.IGNORECASE)

    shards = sorted(name for name in remote_files if pattern.match(name))
    if shards:
        target_stem = Path(target_file).stem
        target_suffix = Path(target_file).suffix
        resolved: List[Tuple[str, str, int]] = []
        for shard_name in shards:
            shard_part = shard_name[len(stem) : len(shard_name) - len(suffix)]
            dst_shard = f"{target_stem}{shard_part}{target_suffix}"
            resolved.append((shard_name, dst_shard, remote_files[shard_name]))
        return resolved

    raise FileNotFoundError(
        f"Fail sumber (tunggal atau split shards) tidak ditemui: {repo_id}/{requested_file}"
    )


# [PENANDA FUNGSI: Z86_03_ALIRAN_SEGERAK_DAN_NAMAKAN_SEMULA]
def run_sync(
    target_repo: str = DEFAULT_TARGET_REPO,
    dry_run: bool = False,
    force: bool = False,
) -> None:
    t0 = time.perf_counter()
    token = resolve_hf_token()
    if not token:
        raise RuntimeError(
            "SSE_HF_TOKEN tidak ditemui dalam environment / GitHub Secrets atau .env.local."
        )

    api = HfApi(token=token)
    source_cache: Dict[str, Dict[str, int]] = {}
    expanded_tasks: List[Tuple[str, str, str, int, str]] = []

    for item in SYNC_MANIFEST:
        entries = resolve_source_entries(
            api=api,
            repo_id=item["source_repo"],
            requested_file=item["source_file"],
            target_file=item["target_file"],
            token=token,
            repo_cache=source_cache,
        )
        for src_file, dst_file, size_bytes in entries:
            expanded_tasks.append(
                (item["source_repo"], src_file, dst_file, size_bytes, item["label"])
            )

    total_tasks = len(expanded_tasks)
    total_gb = sum(t[3] for t in expanded_tasks) / (1024 ** 3)
    _log(
        f"Mula penyegerakan {total_tasks} fail (~{total_gb:.2f} GB) daripada "
        f"{len(SYNC_MANIFEST)} entri ke '{target_repo}' (dry_run={dry_run}, force={force})"
    )

    if dry_run:
        for idx, (src_repo, src_file, dst_file, expected_size, _label) in enumerate(expanded_tasks, start=1):
            sz_mb = round(expected_size / (1024 * 1024), 2)
            _log(
                f"[DRY-RUN {idx:02d}/{total_tasks}] OK ({sz_mb} MB) | "
                f"{src_repo}/{src_file} -> {target_repo}/{dst_file}"
            )
        _log(f"Semakan dry-run selesai dalam {time.perf_counter() - t0:.2f}s.")
        return

    api.create_repo(repo_id=target_repo, repo_type="model", private=False, exist_ok=True)
    existing_target_sizes = get_remote_file_sizes(api, target_repo, token)

    work_root = Path(tempfile.mkdtemp(prefix="z86_hf_sync_"))
    uploaded_count = 0
    skipped_count = 0

    try:
        for idx, (src_repo, src_file, dst_file, expected_size, _label) in enumerate(expanded_tasks, start=1):
            step_t0 = time.perf_counter()
            sz_mb = round(expected_size / (1024 * 1024), 2)

            if not force and dst_file in existing_target_sizes and existing_target_sizes[dst_file] == expected_size:
                skipped_count += 1
                _log(
                    f"[{idx:02d}/{total_tasks}] LANGKAU (sudah wujud & saiz sepadan: "
                    f"{sz_mb} MB) -> {dst_file}"
                )
                continue

            item_dir = work_root / f"item_{idx:02d}"
            item_dir.mkdir(parents=True, exist_ok=True)

            _log(f"[{idx:02d}/{total_tasks}] Muat turun {src_repo}/{src_file} ({sz_mb} MB)...")
            local_downloaded = Path(
                hf_hub_download(
                    repo_id=src_repo,
                    filename=src_file,
                    repo_type="model",
                    token=token,
                    local_dir=str(item_dir),
                )
            )

            _log(f"[{idx:02d}/{total_tasks}] Muat naik sebagai {target_repo}/{dst_file}...")
            api.upload_file(
                path_or_fileobj=str(local_downloaded),
                path_in_repo=dst_file,
                repo_id=target_repo,
                repo_type="model",
                commit_message=f"Sync {dst_file} from {src_repo}/{src_file}",
            )

            # Padam fail sementara serta-merta untuk menjimatkan ruang disk runner
            shutil.rmtree(item_dir, ignore_errors=True)
            uploaded_count += 1
            _log(f"[{idx:02d}/{total_tasks}] Selesai dalam {time.perf_counter() - step_t0:.2f}s -> {dst_file}")
    finally:
        shutil.rmtree(work_root, ignore_errors=True)

    _log(
        f"Penyegerakan tamat dalam {time.perf_counter() - t0:.2f}s | "
        f"Dimuat naik={uploaded_count} | Dilangkau={skipped_count} | Jumlah={total_tasks}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Z86: Sync Qwen2.5-Coder (7B/3B/1.5B) & Embedding (Nomic/Qwen3) GGUF to HF Vault"
    )
    parser.add_argument("--target-repo", type=str, default=DEFAULT_TARGET_REPO, help="Repositori model HF sasaran.")
    parser.add_argument("--dry-run", action="store_true", help="Sahkan kewujudan semua fail sumber tanpa memuat naik.")
    parser.add_argument("--force", action="store_true", help="Muat naik semula walaupun fail sasaran sudah wujud.")
    args = parser.parse_args()

    run_sync(
        target_repo=args.target_repo,
        dry_run=args.dry_run,
        force=args.force,
    )
