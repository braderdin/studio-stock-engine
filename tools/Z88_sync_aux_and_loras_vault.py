#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE
# MODUL : tools/Z88_sync_aux_and_loras_vault.py
# FUNGSI:
#   Menyegerakkan dan menamakan semula 12 fail model sokongan (RMBG-2.0, BiRefNet,
#   DWPose, Depth Anything V2) serta 6 LoRA FLUX.2-klein-4B ke repositori sasaran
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
from typing import Dict, List

from huggingface_hub import HfApi, hf_hub_download

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ENV_LOCAL = PROJECT_ROOT / ".env.local"
DEFAULT_TARGET_REPO = "braderdin007/qwen3.5-4b-vlm-gguf"

# [PENANDA FUNGSI: Z88_01_MANIFEST_12_FAIL_MODEL_SOKONGAN_DAN_LORA]
SYNC_MANIFEST: List[Dict[str, str]] = [
    {
        "source_repo": "braderdin007/qwen-turbo-engine",
        "source_file": "RMBG-2.0-ONNX-model_int8.onnx",
        "target_file": "RMBG-2.0-ONNX-model_int8.onnx",
        "label": "RMBG-2.0 ONNX INT8 (365 MB)",
    },
    {
        "source_repo": "braderdin007/qwen-turbo-engine",
        "source_file": "BiRefNet-ONNX-model.onnx",
        "target_file": "BiRefNet-ONNX-model.onnx",
        "label": "BiRefNet ONNX FP32 (973 MB)",
    },
    {
        "source_repo": "yzd-v/DWPose",
        "source_file": "yolox_l.onnx",
        "target_file": "DWPose-yolox_l.onnx",
        "label": "DWPose YOLOX-L Detector ONNX (217 MB)",
    },
    {
        "source_repo": "yzd-v/DWPose",
        "source_file": "dw-ll_ucoco_384.onnx",
        "target_file": "DWPose-dw-ll_ucoco_384.onnx",
        "label": "DWPose Keypoint Estimator ONNX (134 MB)",
    },
    {
        "source_repo": "onnx-community/depth-anything-v2-base-ONNX",
        "source_file": "onnx/model.onnx",
        "target_file": "depth-anything-v2-base-ONNX-model.onnx",
        "label": "Depth Anything V2 Base ONNX Graph (133 kB)",
    },
    {
        "source_repo": "onnx-community/depth-anything-v2-base-ONNX",
        "source_file": "onnx/model.onnx_data",
        "target_file": "depth-anything-v2-base-ONNX-model.onnx_data",
        "label": "Depth Anything V2 Base ONNX Weights (389 MB)",
    },
    {
        "source_repo": "fal/flux-2-klein-4B-outpaint-lora",
        "source_file": "flux-outpaint-lora.safetensors",
        "target_file": "flux2-klein-4B_outpaint-lora.safetensors",
        "label": "FLUX.2-klein-4B Outpaint LoRA (76 MB)",
    },
    {
        "source_repo": "fal/flux-2-klein-4B-object-remove-lora",
        "source_file": "flux-object-remove-lora.safetensors",
        "target_file": "flux2-klein-4B_object-remove-lora.safetensors",
        "label": "FLUX.2-klein-4B Object Remove LoRA (58.4 MB)",
    },
    {
        "source_repo": "fal/flux-2-klein-4B-zoom-lora",
        "source_file": "flux-red-zoom-lora.safetensors",
        "target_file": "flux2-klein-4B_red-zoom-lora.safetensors",
        "label": "FLUX.2-klein-4B Red Zoom LoRA (76 MB)",
    },
    {
        "source_repo": "Atomic-Germ/flux2_4b_koni_animestyle-lora",
        "source_file": "pytorch_lora_weights.safetensors",
        "target_file": "flux2-klein-4B_koni_animestyle-lora.safetensors",
        "label": "FLUX.2-klein-4B Koni AnimeStyle LoRA (185 MB)",
    },
    {
        "source_repo": "fal/flux-2-klein-4b-spritesheet-lora",
        "source_file": "flux-spritesheet-lora.safetensors",
        "target_file": "flux2-klein-4B_spritesheet-lora.safetensors",
        "label": "FLUX.2-klein-4B Spritesheet LoRA (76 MB)",
    },
    {
        "source_repo": "reverentelusarca/flux2-klein-9b-4b-scribbly-doodle-lora",
        "source_file": "klein4b-doodle_v1.safetensors",
        "target_file": "flux2-klein-4B_scribbly-doodle-lora.safetensors",
        "label": "FLUX.2-klein-4B Scribbly Doodle LoRA (23.1 MB)",
    },
]


def _ts() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _log(msg: str) -> None:
    print(f"[{_ts()}] [Z88-SYNC] {msg}", flush=True)


# [PENANDA FUNGSI: Z88_02_PENGESANAN_TOKEN_DAN_SEMAKAN_REPO]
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


# [PENANDA FUNGSI: Z88_03_ALIRAN_SEGERAK_DAN_NAMAKAN_SEMULA]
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

    work_root = Path(tempfile.mkdtemp(prefix="z88_hf_sync_"))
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
    parser = argparse.ArgumentParser(
        description="Z88: Sync 12 Aux Models (RMBG/BiRefNet/DWPose/Depth) & FLUX.2-klein-4B LoRAs to HF Vault"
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
