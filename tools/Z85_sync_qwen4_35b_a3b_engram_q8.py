#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE
# MODUL : tools/Z85_sync_qwen4_35b_a3b_engram_q8.py
# FUNGSI:
#   Menyegerakkan 9 fail terpilih daripada `unsloth/Qwen4-35B-A3B-GGUF`
#   (UD-Q4_K_M + mmproj-BF16 + Engram Q8_0 + MTP Q8_0 + lesen/README) ke repositori sasaran
#   `braderdin007/qwen4-35b-a3b-engram-q8-gguf` menggunakan `SSE_HF_TOKEN`.
# ==============================================================================

from __future__ import annotations

import argparse
import os
import shutil
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List

from huggingface_hub import HfApi, hf_hub_download

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ENV_LOCAL = PROJECT_ROOT / ".env.local"
DEFAULT_SOURCE_REPO = "unsloth/Qwen4-35B-A3B-GGUF"
DEFAULT_TARGET_REPO = "braderdin007/qwen4-35b-a3b-engram-q8-gguf"

# [PENANDA FUNGSI: Z85_01_MANIFEST_7_FAIL_QWEN4_35B_A3B_ENGRAM_Q8]
SYNC_MANIFEST: List[Dict[str, str]] = [
    {
        "source_repo": DEFAULT_SOURCE_REPO,
        "source_file": ".gitattributes",
        "target_file": ".gitattributes",
        "label": "Git Attributes (9.93 kB)",
    },
    {
        "source_repo": DEFAULT_SOURCE_REPO,
        "source_file": "LICENSE",
        "target_file": "LICENSE",
        "label": "Apache-2.0 LICENSE (11.5 kB)",
    },
    {
        "source_repo": DEFAULT_SOURCE_REPO,
        "source_file": "README.md",
        "target_file": "README.md",
        "label": "Upstream README (16.2 kB)",
    },
    {
        "source_repo": DEFAULT_SOURCE_REPO,
        "source_file": "engram/README.md",
        "target_file": "engram/README.md",
        "label": "Engram README (5.02 kB)",
    },
    {
        "source_repo": DEFAULT_SOURCE_REPO,
        "source_file": "mmproj-BF16.gguf",
        "target_file": "UD-Q4_K_M/mmproj-BF16.gguf",
        "label": "Vision Projector BF16 (903 MB)",
    },
    {
        "source_repo": DEFAULT_SOURCE_REPO,
        "source_file": "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
        "target_file": "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
        "label": "Qwen4-35B-A3B UD-Q4_K_M + Built-in MTP (23.7 GB)",
    },
    {
        "source_repo": DEFAULT_SOURCE_REPO,
        "source_file": "engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file",
        "target_file": "engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file",
        "label": "Qwen4-35B-A3B Engram Q8_0 (21.8 GB)",
    },
    {
        "source_repo": DEFAULT_SOURCE_REPO,
        "source_file": "MTP/README.md",
        "target_file": "MTP/README.md",
        "label": "MTP README (2.26 kB)",
    },
    {
        "source_repo": DEFAULT_SOURCE_REPO,
        "source_file": "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf",
        "target_file": "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf",
        "label": "Qwen4-35B-A3B MTP Draft Head Q8_0 (2.01 GB)",
    },
]


def _ts() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _log(msg: str) -> None:
    print(f"[{_ts()}] [Z85-SYNC] {msg}", flush=True)


def _fmt_size(num_bytes: int) -> str:
    if num_bytes >= 1024 ** 3:
        return f"{num_bytes / (1024 ** 3):.2f} GiB"
    if num_bytes >= 1024 ** 2:
        return f"{num_bytes / (1024 ** 2):.2f} MiB"
    return f"{num_bytes / 1024:.2f} KiB"


# [PENANDA FUNGSI: Z85_02_PENGESANAN_TOKEN_DAN_SEMAKAN_REPO]
def resolve_hf_token(env_local: Path = DEFAULT_ENV_LOCAL) -> str:
    for key in ("SSE_HF_TOKEN", "HF_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        val = os.getenv(key, "").strip()
        if val:
            return val

    if env_local.exists():
        for raw_line in env_local.read_text(encoding="utf-8", errors="ignore").splitlines():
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


# [PENANDA FUNGSI: Z85_03_ALIRAN_SEGERAK_QWEN4_ENGRAM_Q8]
def run_sync(
    target_repo: str = DEFAULT_TARGET_REPO,
    dry_run: bool = False,
    force: bool = False,
    work_dir: str = "",
) -> None:
    t0 = time.perf_counter()
    token = resolve_hf_token()
    if not token:
        raise RuntimeError(
            "SSE_HF_TOKEN tidak ditemui dalam environment / GitHub Secrets atau .env.local."
        )

    api = HfApi(token=token)
    _log(
        f"Mula penyegerakan {len(SYNC_MANIFEST)} fail ke '{target_repo}' "
        f"(dry_run={dry_run}, force={force})"
    )

    total_bytes = 0
    resolved_items: List[Dict[str, object]] = []
    for idx, item in enumerate(SYNC_MANIFEST, start=1):
        src_info = api.get_paths_info(
            repo_id=item["source_repo"],
            paths=[item["source_file"]],
            repo_type="model",
            token=token,
        )
        if not src_info:
            raise FileNotFoundError(
                f"Fail sumber tidak ditemui: {item['source_repo']}/{item['source_file']}"
            )
        expected_size = int(getattr(src_info[0], "size", 0) or 0)
        total_bytes += expected_size
        resolved_items.append({**item, "expected_size": expected_size})

        if dry_run:
            _log(
                f"[DRY-RUN {idx:02d}/{len(SYNC_MANIFEST)}] OK ({_fmt_size(expected_size)}) | "
                f"{item['source_repo']}/{item['source_file']} -> {target_repo}/{item['target_file']}"
            )

    if dry_run:
        _log(
            f"Semakan dry-run selesai dalam {time.perf_counter() - t0:.2f}s | "
            f"Jumlah saiz: {_fmt_size(total_bytes)}"
        )
        return

    api.create_repo(repo_id=target_repo, repo_type="model", private=False, exist_ok=True)
    existing_target_sizes = get_remote_file_sizes(api, target_repo, token)

    base_tmp = Path(work_dir).resolve() if work_dir else None
    if base_tmp:
        base_tmp.mkdir(parents=True, exist_ok=True)
    work_root = Path(tempfile.mkdtemp(prefix="z85_qwen4_sync_", dir=str(base_tmp) if base_tmp else None))

    uploaded_count = 0
    skipped_count = 0

    try:
        for idx, item in enumerate(resolved_items, start=1):
            step_t0 = time.perf_counter()
            src_repo = str(item["source_repo"])
            src_file = str(item["source_file"])
            dst_file = str(item["target_file"])
            expected_size = int(item["expected_size"])

            if (
                not force
                and dst_file in existing_target_sizes
                and existing_target_sizes[dst_file] == expected_size
            ):
                skipped_count += 1
                _log(
                    f"[{idx:02d}/{len(resolved_items)}] LANGKAU (sudah wujud & saiz sepadan: "
                    f"{_fmt_size(expected_size)}) -> {dst_file}"
                )
                continue

            item_dir = work_root / f"item_{idx:02d}"
            item_dir.mkdir(parents=True, exist_ok=True)

            _log(
                f"[{idx:02d}/{len(resolved_items)}] Muat turun {src_repo}/{src_file} "
                f"({_fmt_size(expected_size)})..."
            )
            local_downloaded = Path(
                hf_hub_download(
                    repo_id=src_repo,
                    filename=src_file,
                    repo_type="model",
                    token=token,
                    local_dir=str(item_dir),
                )
            )

            dl_sec = time.perf_counter() - step_t0
            _log(
                f"[{idx:02d}/{len(resolved_items)}] Muat naik sebagai {target_repo}/{dst_file} "
                f"(muat turun siap {dl_sec:.1f}s)..."
            )
            up_t0 = time.perf_counter()
            api.upload_file(
                path_or_fileobj=str(local_downloaded),
                path_in_repo=dst_file,
                repo_id=target_repo,
                repo_type="model",
                commit_message=f"Sync {dst_file} from {src_repo}/{src_file}",
            )
            up_sec = time.perf_counter() - up_t0

            # Padam fail sementara serta-merta untuk menjimatkan ruang disk runner
            shutil.rmtree(item_dir, ignore_errors=True)
            uploaded_count += 1
            _log(
                f"[{idx:02d}/{len(resolved_items)}] Selesai "
                f"(dl={dl_sec:.1f}s | up={up_sec:.1f}s | total={time.perf_counter() - step_t0:.1f}s) "
                f"-> {dst_file}"
            )
    finally:
        shutil.rmtree(work_root, ignore_errors=True)

    _log(
        f"Penyegerakan tamat dalam {time.perf_counter() - t0:.2f}s | "
        f"Dimuat naik={uploaded_count} | Dilangkau={skipped_count} | Jumlah={len(resolved_items)}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Z85: Sync Qwen4-35B-A3B UD-Q4_K_M + mmproj-BF16 + Engram Q8_0 to HF Vault"
    )
    parser.add_argument(
        "--target-repo",
        type=str,
        default=DEFAULT_TARGET_REPO,
        help="Repositori model HF sasaran.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Sahkan kewujudan & saiz semua fail sumber tanpa memuat naik.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Muat naik semula walaupun fail sasaran sudah wujud.",
    )
    parser.add_argument(
        "--work-dir",
        type=str,
        default="",
        help="Folder sementara pilihan untuk muat turun (contoh: /tmp).",
    )
    args = parser.parse_args()

    run_sync(
        target_repo=args.target_repo,
        dry_run=args.dry_run,
        force=args.force,
        work_dir=args.work_dir,
    )
