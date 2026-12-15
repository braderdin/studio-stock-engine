#!/usr/bin/env python3
"""
Z95 - Sync Qwen-Image-2.1-Turbo & Qwen3-VL Support Files to Public HF Repo
Menyokong pelaksanaan terus di WSL Ubuntu (.env.local) dan GitHub Actions (Secrets).
"""

import argparse
import os
import sys
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download

DEFAULT_TARGET_REPO = "braderdin007/qwen-turbo-engine"
ENV_LOCAL_PATH = Path("/home/braderdin/studio-stock-engine/.env.local")

MODELS_TO_SYNC = [
    (
        "unsloth/Qwen-Image-2.1-Turbo-GGUF",
        "qwen-image-2.1-turbo-Q4_K_M.gguf",
        "qwen-image-2.1-turbo-Q4_K_M.gguf",
    ),
    (
        "unsloth/Qwen3-VL-8B-Instruct-GGUF",
        "Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf",
        "Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf",
    ),
    (
        "unsloth/Qwen-Image-2.1-FP8",
        "vae/qwen_image_2.1_vae_bf16.safetensors",
        "qwen_image_2.1_vae_bf16.safetensors",
    ),
    (
        "unsloth/Qwen3-VL-8B-Instruct-GGUF",
        "mmproj-F16.gguf",
        "mmproj-F16.gguf",
    ),
]


# ==============================================================================
# 1. PEMUAT TOKEN SSE_HF_TOKEN (ENV / .ENV.LOCAL)
# ==============================================================================
def load_sse_hf_token() -> str:
    token = os.environ.get("SSE_HF_TOKEN", "").strip()
    if token:
        print("[TOKEN] Menggunakan SSE_HF_TOKEN daripada persekitaran/GitHub Secret.", flush=True)
        return token

    if ENV_LOCAL_PATH.exists():
        for raw_line in ENV_LOCAL_PATH.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            if key.strip() == "SSE_HF_TOKEN":
                cleaned = val.strip().strip('"').strip("'")
                if cleaned:
                    print(f"[TOKEN] Menggunakan SSE_HF_TOKEN daripada {ENV_LOCAL_PATH}.", flush=True)
                    return cleaned

    raise RuntimeError(
        "SSE_HF_TOKEN tidak ditemui dalam os.environ mahupun /home/braderdin/studio-stock-engine/.env.local"
    )


# ==============================================================================
# 2. PENYELARASAN FAIL MODEL KE REPO PUBLIC HF
# ==============================================================================
def sync_models(target_repo: str, dry_run: bool = False) -> None:
    token = load_sse_hf_token()
    api = HfApi(token=token)

    user_info = api.whoami()
    print(f"[AUTH] Log masuk HF sah sebagai: {user_info.get('name', 'unknown')}", flush=True)

    if dry_run:
        print(f"[DRY-RUN] Akan mencipta/menyemak repo PUBLIC: https://huggingface.co/{target_repo}", flush=True)
        for src_repo, src_path, dest_name in MODELS_TO_SYNC:
            print(f"[DRY-RUN] Rancangan salin: {src_repo}/{src_path} -> {target_repo}/{dest_name}", flush=True)
        print("[DRY-RUN] Semakan selesai tanpa muat turun/muat naik sebenar.", flush=True)
        return

    api.create_repo(
        repo_id=target_repo,
        repo_type="model",
        private=False,
        exist_ok=True,
    )
    print(f"[REPO PUBLIC SEDIA] https://huggingface.co/{target_repo}", flush=True)

    existing_files = set(api.list_repo_files(repo_id=target_repo, repo_type="model"))

    for idx, (src_repo, src_path, dest_name) in enumerate(MODELS_TO_SYNC, start=1):
        if dest_name in existing_files:
            print(f"[{idx}/{len(MODELS_TO_SYNC)} LANGKAU] {dest_name} sudah wujud dalam {target_repo}", flush=True)
            continue

        print(f"[{idx}/{len(MODELS_TO_SYNC)} TARIK] {src_repo}/{src_path} ...", flush=True)
        local_tmp = hf_hub_download(
            repo_id=src_repo,
            filename=src_path,
            token=token,
        )

        try:
            print(f"[{idx}/{len(MODELS_TO_SYNC)} HANTAR] -> {target_repo}/{dest_name} ...", flush=True)
            api.upload_file(
                path_or_fileobj=local_tmp,
                path_in_repo=dest_name,
                repo_id=target_repo,
                repo_type="model",
            )
            print(f"[{idx}/{len(MODELS_TO_SYNC)} SIAP] {dest_name}", flush=True)
        finally:
            if os.path.exists(local_tmp):
                os.remove(local_tmp)

    print(f"[SELESAI] Semua 4 fail model Qwen-Image-2.1-Turbo sedia di {target_repo}!", flush=True)


# ==============================================================================
# 3. TITIK MASUK CLI
# ==============================================================================
def main() -> int:
    parser = argparse.ArgumentParser(description="Z95 Sync Qwen-Image-2.1-Turbo Models to Public HF Repo")
    parser.add_argument(
        "--target-repo",
        default=DEFAULT_TARGET_REPO,
        help="Nama repo model public sasaran di Hugging Face",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Sahkan token SSE_HF_TOKEN dan senarai fail tanpa memuat naik",
    )
    args = parser.parse_args()

    try:
        sync_models(target_repo=args.target_repo.strip(), dry_run=args.dry_run)
        return 0
    except Exception as exc:
        print(f"[RALAT Z95] {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
