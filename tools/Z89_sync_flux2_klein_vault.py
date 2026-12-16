#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE
# MODUL : tools/Z89_sync_flux2_klein_vault.py
# FUNGSI:
#   Menyegerakkan dan menamakan semula 12 fail model FLUX.2-klein-4B-Q8_0,
#   Qwen3-4B-Q8_0, VAE, sd-cli, LoRA, dan Upscaler ke repositori sasaran
#   `braderdin007/qwen3.5-4b-vlm-gguf` menggunakan `SSE_HF_TOKEN`.
# ==============================================================================

from __future__ import annotations

import argparse
import os
import shutil
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from huggingface_hub import HfApi, hf_hub_download

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ENV_LOCAL = PROJECT_ROOT / ".env.local"
DEFAULT_TARGET_REPO = "braderdin007/qwen3.5-4b-vlm-gguf"

# [PENANDA FUNGSI: Z89_01_MANIFEST_12_FAIL_MODEL_DAN_NAMA_BAHARU]
SYNC_MANIFEST: List[Dict[str, str]] = [
    {
        "source_repo": "unsloth/FLUX.2-klein-4B-GGUF",
        "source_file": "flux-2-klein-4b-Q8_0.gguf",
        "target_file": "flux-2-klein-4b-Q8_0.gguf",
        "label": "FLUX.2-klein-4B Q8_0 (4.3 GB)",
    },
    {
        "source_repo": "unsloth/Qwen3-4B-GGUF",
        "source_file": "Qwen3-4B-Q8_0.gguf",
        "target_file": "Qwen3-4B-Q8_0.gguf",
        "label": "Qwen3-4B Q8_0 Text Encoder (4.28 GB)",
    },
    {
        "source_repo": "braderdin007/chibi-models-vault",
        "source_file": "flux2-vae.safetensors",
        "target_file": "flux2-vae.safetensors",
        "label": "FLUX.2 VAE Safetensors (336 MB)",
    },
    {
        "source_repo": "braderdin007/chibi-models-vault",
        "source_file": "sd-cli",
        "target_file": "sd-cli",
        "label": "stable-diffusion.cpp CLI Binary (60.8 MB)",
    },
    {
        "source_repo": "braderdin007/chibi-models-vault",
        "source_file": "hlky__RealESRGAN_x4plus_anime_6B__diffusion_pytorch_model.safetensors",
        "target_file": "RealESRGAN_x4plus_anime_6B_diffusion_pytorch_model.safetensors",
        "label": "RealESRGAN x4plus Anime 6B Safetensors (17.9 MB)",
    },
    {
        "source_repo": "braderdin007/chibi-models-vault",
        "source_file": "ximso__RealESRGAN_x4plus_anime_6B.pth",
        "target_file": "RealESRGAN_x4plus_anime_6B.pth",
        "label": "RealESRGAN x4plus Anime 6B PTH (17.9 MB)",
    },
    {
        "source_repo": "braderdin007/chibi-models-vault",
        "source_file": "adirik__flux2-klein-4B__pixelart_lora.safetensors",
        "target_file": "flux2-klein-4B_pixelart_lora.safetensors",
        "label": "FLUX.2-klein-4B PixelArt LoRA (370 MB)",
    },
    {
        "source_repo": "braderdin007/chibi-models-vault",
        "source_file": "itslenoid__flux2-klein-4b__comic-illustration-lora.safetensors",
        "target_file": "flux2-klein-4b_comic-illustration-lora.safetensors",
        "label": "FLUX.2-klein-4B Comic Illustration LoRA (97.2 MB)",
    },
    {
        "source_repo": "braderdin007/chibi-models-vault",
        "source_file": "xocialize__f2k_4B_consist_20260314.safetensors",
        "target_file": "flux2-klein-4b_consist_20260314.safetensors",
        "label": "FLUX.2-klein-4B Consistency LoRA (385 MB)",
    },
    {
        "source_repo": "braderdin007/chibi-models-vault",
        "source_file": "xocialize__refcontrol-pose-klein-4b.safetensors",
        "target_file": "flux2-klein-4b_refcontrol-pose.safetensors",
        "label": "FLUX.2-klein-4B RefControl Pose LoRA (92.4 MB)",
    },
    {
        "source_repo": "braderdin007/qwen-turbo-engine",
        "source_file": "4x-UltraSharp.pth",
        "target_file": "4x-UltraSharp.pth",
        "label": "4x-UltraSharp Upscaler PTH (67 MB)",
    },
    {
        "source_repo": "braderdin007/qwen-turbo-engine",
        "source_file": "RealESRGAN_x4plus.safetensors",
        "target_file": "RealESRGAN_x4plus.safetensors",
        "label": "RealESRGAN x4plus Photo Upscaler (66.9 MB)",
    },
]


def _ts() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _log(msg: str) -> None:
    print(f"[{_ts()}] [Z89-SYNC] {msg}", flush=True)


# [PENANDA FUNGSI: Z89_02_PENGESANAN_TOKEN_DAN_SEMAKAN_REPO]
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


# [PENANDA FUNGSI: Z89_03_ALIRAN_SEGERAK_DAN_NAMAKAN_SEMULA]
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
    _log(f"Mula penyegerakan {len(SYNC_MANIFEST)} fail ke '{target_repo}' (dry_run={dry_run}, force={force})")

    if dry_run:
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
            sz_mb = round((getattr(src_info[0], "size", 0) or 0) / (1024 * 1024), 2)
            _log(
                f"[DRY-RUN {idx:02d}/{len(SYNC_MANIFEST)}] OK ({sz_mb} MB) | "
                f"{item['source_repo']}/{item['source_file']} -> {target_repo}/{item['target_file']}"
            )
        _log(f"Semakan dry-run selesai dalam {time.perf_counter() - t0:.2f}s.")
        return

    api.create_repo(repo_id=target_repo, repo_type="model", private=False, exist_ok=True)
    existing_target_sizes = get_remote_file_sizes(api, target_repo, token)

    work_root = Path(tempfile.mkdtemp(prefix="z89_hf_sync_"))
    uploaded_count = 0
    skipped_count = 0

    try:
        for idx, item in enumerate(SYNC_MANIFEST, start=1):
            step_t0 = time.perf_counter()
            src_repo = item["source_repo"]
            src_file = item["source_file"]
            dst_file = item["target_file"]

            src_info = api.get_paths_info(
                repo_id=src_repo,
                paths=[src_file],
                repo_type="model",
                token=token,
            )
            if not src_info:
                raise FileNotFoundError(f"Fail sumber tidak ditemui: {src_repo}/{src_file}")
            expected_size = int(getattr(src_info[0], "size", 0) or 0)

            if not force and dst_file in existing_target_sizes and existing_target_sizes[dst_file] == expected_size:
                skipped_count += 1
                _log(
                    f"[{idx:02d}/{len(SYNC_MANIFEST)}] LANGKAU (sudah wujud & saiz sepadan: "
                    f"{round(expected_size / (1024 * 1024), 2)} MB) -> {dst_file}"
                )
                continue

            item_dir = work_root / f"item_{idx:02d}"
            item_dir.mkdir(parents=True, exist_ok=True)

            _log(
                f"[{idx:02d}/{len(SYNC_MANIFEST)}] Muat turun {src_repo}/{src_file} "
                f"({round(expected_size / (1024 * 1024), 2)} MB)..."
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

            _log(f"[{idx:02d}/{len(SYNC_MANIFEST)}] Muat naik sebagai {target_repo}/{dst_file}...")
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
            _log(
                f"[{idx:02d}/{len(SYNC_MANIFEST)}] Selesai dalam {time.perf_counter() - step_t0:.2f}s -> {dst_file}"
            )
    finally:
        shutil.rmtree(work_root, ignore_errors=True)

    _log(
        f"Penyegerakan tamat dalam {time.perf_counter() - t0:.2f}s | "
        f"Dimuat naik={uploaded_count} | Dilangkau={skipped_count} | Jumlah={len(SYNC_MANIFEST)}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Z89: Sync 12 FLUX.2-klein-4B-Q8_0 & Asset Files to HF Vault")
    parser.add_argument("--target-repo", type=str, default=DEFAULT_TARGET_REPO, help="Repositori model HF sasaran.")
    parser.add_argument("--dry-run", action="store_true", help="Sahkan kewujudan semua fail sumber tanpa memuat naik.")
    parser.add_argument("--force", action="store_true", help="Muat naik semula walaupun fail sasaran sudah wujud.")
    args = parser.parse_args()

    run_sync(
        target_repo=args.target_repo,
        dry_run=args.dry_run,
        force=args.force,
    )
