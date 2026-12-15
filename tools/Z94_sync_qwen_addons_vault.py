#!/usr/bin/env python3
"""
Z94 - Sync Qwen-Image-2.1-Turbo Addon Models (Upscalers, LoRAs & ONNX RMBG/BiRefNet)
Menyalin 12 fail model tambahan ke braderdin007/qwen-turbo-engine menggunakan SSE_HF_TOKEN.
"""

import argparse
import os
import sys
from pathlib import Path
from typing import List, Tuple
from huggingface_hub import HfApi, hf_hub_download

DEFAULT_TARGET_REPO = "braderdin007/qwen-turbo-engine"
ENV_LOCAL_PATH = Path("/home/braderdin/studio-stock-engine/.env.local")

ADDON_MODELS_TO_SYNC: List[Tuple[str, str, str]] = [
    # 1. Photorealistic & Texture 4x Upscalers
    (
        "hlky/RealESRGAN_x4plus",
        "diffusion_pytorch_model.safetensors",
        "RealESRGAN_x4plus.safetensors",
    ),
    (
        "lokCX/4x-Ultrasharp",
        "4x-UltraSharp.pth",
        "4x-UltraSharp.pth",
    ),
    # 2. Qwen-Image / Qwen-Image-Edit LoRAs
    (
        "flymy-ai/qwen-image-realism-lora",
        "flymy_realism.safetensors",
        "flymy_realism.safetensors",
    ),
    (
        "prithivMLmods/Qwen-Image-Edit-2511-Hyper-Realistic-Portrait",
        "HRP_20.safetensors",
        "qwenImage-2511-hyper-realistic-portrait-HRP_20.safetensors",
    ),
    (
        "artificialguybr/ISOMETRIC-REDMOND-QWENIMAGE",
        "[Qwen.Image]Isometric_Redmond.safetensors",
        "ISOMETRIC-REDMOND-QWENIMAGE.safetensors",
    ),
    (
        "alvdansen/illustration-1.0-qwen-image",
        "illustration-1.0-qwen-image.safetensors",
        "illustration-1.0-qwen-image.safetensors",
    ),
    (
        "dx8152/Qwen-Image-Edit-2509-Relight",
        "Qwen-Edit-Relight.safetensors",
        "Qwen-Edit-Relight.safetensors",
    ),
    (
        "Kun1009/qwen-image-edit-2511-lora-relight",
        "epoch-2.safetensors",
        "qwenimage-2511-lora-relight-epoch-2.safetensors",
    ),
    # 3. CPU ONNX Background Removal (RMBG-2.0 & BiRefNet)
    (
        "yamura4/RMBG-2.0-ONNX",
        "onnx/model_fp16.onnx",
        "RMBG-2.0-ONNX-model_fp16.onnx",
    ),
    (
        "yamura4/RMBG-2.0-ONNX",
        "onnx/model_int8.onnx",
        "RMBG-2.0-ONNX-model_int8.onnx",
    ),
    (
        "onnx-community/BiRefNet-ONNX",
        "onnx/model.onnx",
        "BiRefNet-ONNX-model.onnx",
    ),
    (
        "onnx-community/BiRefNet-ONNX",
        "onnx/model_fp16.onnx",
        "BiRefNet-ONNX-model_fp16.onnx",
    ),
]


# ==============================================================================
# 1. PEMUAT TOKEN SSE_HF_TOKEN (GITHUB SECRET / .ENV.LOCAL)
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
# 2. PENYELARASAN 12 MODEL TAMBAHAN KE REPO PUBLIC HF
# ==============================================================================
def sync_addon_models(target_repo: str, dry_run: bool = False) -> None:
    token = load_sse_hf_token()
    api = HfApi(token=token)

    user_info = api.whoami()
    print(f"[AUTH] Log masuk HF sah sebagai: {user_info.get('name', 'unknown')}", flush=True)

    if dry_run:
        print(f"[DRY-RUN] Sasaran repo PUBLIC: https://huggingface.co/{target_repo}", flush=True)
        for idx, (src_repo, src_path, dest_name) in enumerate(ADDON_MODELS_TO_SYNC, start=1):
            print(f"[DRY-RUN {idx:02d}/12] {src_repo}/{src_path} -> {target_repo}/{dest_name}", flush=True)
        print("[DRY-RUN] Pengesahan skrip Z94 selesai tanpa muat turun/muat naik.", flush=True)
        return

    api.create_repo(
        repo_id=target_repo,
        repo_type="model",
        private=False,
        exist_ok=True,
    )
    print(f"[REPO PUBLIC SEDIA] https://huggingface.co/{target_repo}", flush=True)

    existing_files = set(api.list_repo_files(repo_id=target_repo, repo_type="model"))
    total = len(ADDON_MODELS_TO_SYNC)

    for idx, (src_repo, src_path, dest_name) in enumerate(ADDON_MODELS_TO_SYNC, start=1):
        if dest_name in existing_files:
            print(f"[{idx:02d}/{total} LANGKAU] {dest_name} sudah wujud dalam {target_repo}", flush=True)
            continue

        print(f"[{idx:02d}/{total} TARIK] {src_repo}/{src_path} ...", flush=True)
        local_tmp = hf_hub_download(
            repo_id=src_repo,
            filename=src_path,
            token=token,
        )

        try:
            print(f"[{idx:02d}/{total} HANTAR] -> {target_repo}/{dest_name} ...", flush=True)
            api.upload_file(
                path_or_fileobj=local_tmp,
                path_in_repo=dest_name,
                repo_id=target_repo,
                repo_type="model",
            )
            print(f"[{idx:02d}/{total} SIAP] {dest_name}", flush=True)
        finally:
            if os.path.exists(local_tmp):
                os.remove(local_tmp)

    print(f"[SELESAI] Semua {total} fail model tambahan berjaya diselaraskan ke {target_repo}!", flush=True)


# ==============================================================================
# 3. TITIK MASUK CLI
# ==============================================================================
def main() -> int:
    parser = argparse.ArgumentParser(description="Z94 Sync Qwen-Image-2.1-Turbo Addon Models to Public HF Repo")
    parser.add_argument(
        "--target-repo",
        default=DEFAULT_TARGET_REPO,
        help="Nama repo model public sasaran di Hugging Face",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Sahkan token SSE_HF_TOKEN dan senarai 12 fail tanpa memuat naik",
    )
    args = parser.parse_args()

    try:
        sync_addon_models(target_repo=args.target_repo.strip(), dry_run=args.dry_run)
        return 0
    except Exception as exc:
        print(f"[RALAT Z94] {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
