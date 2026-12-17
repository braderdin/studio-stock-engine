#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE
# MODUL : tools/Z87_fix_fal_flux2_loras.py
# FUNGSI:
#   1. Muat turun 4 LoRA FLUX.2-klein-4B keluaran fal (`F14`, `F15`, `F16`, `F18`).
#   2. Semak integriti saiz fail berbanding `data_offsets` dalam header safetensors.
#      Bagi `F15` (`object-remove`), menyokong fallback ke repo `xocialize`.
#   3. Tukar awalan kunci tensor PEFT `base_model.model.` -> `diffusion_model.`
#      secara bersih pada header JSON safetensors (tanpa mengubah bait tensor).
#   4. Muat naik semula ke `braderdin007/qwen3.5-4b-vlm-gguf` (menimpa fail lama)
#      dan pilihan `--restart-space` untuk `braderdin007/mini-engine`.
# ==============================================================================

from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

from huggingface_hub import HfApi, hf_hub_download

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ENV_LOCAL = PROJECT_ROOT / ".env.local"
DEFAULT_TARGET_REPO = "braderdin007/qwen3.5-4b-vlm-gguf"
DEFAULT_SPACE_ID = "braderdin007/mini-engine"

OLD_PREFIX = "base_model.model."
NEW_PREFIX = "diffusion_model."

# [PENANDA FUNGSI: Z87_01_MANIFEST_4_LORA_FAL_DAN_FALLBACK_F15]
FIX_MANIFEST: List[Dict[str, Any]] = [
    {
        "code": "F14_OUTPAINT",
        "target_file": "flux2-klein-4B_outpaint-lora.safetensors",
        "sources": [
            ("fal/flux-2-klein-4B-outpaint-lora", "flux-outpaint-lora.safetensors"),
        ],
    },
    {
        "code": "F15_OBJECT_REMOVE",
        "target_file": "flux2-klein-4B_object-remove-lora.safetensors",
        "sources": [
            ("fal/flux-2-klein-4B-object-remove-lora", "kDEkt5q7tDLKOpQJIVMPx_pytorch_lora_weights_comfy_converted.safetensors"),
            ("fal/flux-2-klein-4B-object-remove-lora", "flux-object-remove-lora.safetensors"),
        ],
    },
    {
        "code": "F16_RED_ZOOM",
        "target_file": "flux2-klein-4B_red-zoom-lora.safetensors",
        "sources": [
            ("fal/flux-2-klein-4B-zoom-lora", "flux-red-zoom-lora.safetensors"),
        ],
    },
    {
        "code": "F18_SPRITESHEET",
        "target_file": "flux2-klein-4B_spritesheet-lora.safetensors",
        "sources": [
            ("fal/flux-2-klein-4b-spritesheet-lora", "flux-spritesheet-lora.safetensors"),
        ],
    },
]


def _ts() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _log(msg: str) -> None:
    print(f"[{_ts()}] [Z87-FIX] {msg}", flush=True)


# [PENANDA FUNGSI: Z87_02_TOKEN_DAN_PEMBAIKAN_HEADER_SAFETENSORS]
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


def inspect_safetensors_file(path: Path) -> Dict[str, Any]:
    file_size = path.stat().st_size
    with open(path, "rb") as f:
        raw_len = f.read(8)
        if len(raw_len) < 8:
            return {"ok": False, "error": "Fail terlalu kecil (< 8 bait)."}
        hdr_len = struct.unpack("<Q", raw_len)[0]
        hdr_bytes = f.read(hdr_len)
        if len(hdr_bytes) < hdr_len:
            return {"ok": False, "error": "Header safetensors terpotong."}
        hdr = json.loads(hdr_bytes.decode("utf-8"))

    keys = [k for k in hdr.keys() if k != "__metadata__"]
    max_end = max((v["data_offsets"][1] for k, v in hdr.items() if k != "__metadata__"), default=0)
    expected_min = 8 + hdr_len + max_end
    truncated = expected_min > file_size
    old_prefix_count = sum(1 for k in keys if k.startswith(OLD_PREFIX))
    new_prefix_count = sum(1 for k in keys if k.startswith(NEW_PREFIX))
    return {
        "ok": True,
        "file_size": file_size,
        "header_len": hdr_len,
        "expected_min_size": expected_min,
        "truncated": truncated,
        "total_keys": len(keys),
        "old_prefix_count": old_prefix_count,
        "new_prefix_count": new_prefix_count,
        "sample_keys": keys[:3],
    }


def rewrite_safetensors_prefix(
    src_path: Path,
    dst_path: Path,
    old_prefix: str = OLD_PREFIX,
    new_prefix: str = NEW_PREFIX,
) -> Tuple[int, int]:
    """Menukar awalan kunci dalam header JSON safetensors & mengekalkan data tensor asal."""
    with open(src_path, "rb") as fin:
        hdr_len = struct.unpack("<Q", fin.read(8))[0]
        hdr = json.loads(fin.read(hdr_len).decode("utf-8"))

        new_hdr: Dict[str, Any] = {}
        renamed = 0
        total_keys = 0
        for k, v in hdr.items():
            if k == "__metadata__":
                new_hdr[k] = v
                continue
            total_keys += 1
            if k.startswith(old_prefix):
                nk = new_prefix + k[len(old_prefix):]
                new_hdr[nk] = v
                renamed += 1
            else:
                new_hdr[k] = v

        new_hdr_bytes = json.dumps(new_hdr, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        # Penjajaran 8-bait untuk keserasian pembaca safetensors / ggml
        pad = (8 - (len(new_hdr_bytes) % 8)) % 8
        if pad:
            new_hdr_bytes += b" " * pad

        dst_path.parent.mkdir(parents=True, exist_ok=True)
        with open(dst_path, "wb") as fout:
            fout.write(struct.pack("<Q", len(new_hdr_bytes)))
            fout.write(new_hdr_bytes)
            shutil.copyfileobj(fin, fout, length=1024 * 1024)

    return renamed, total_keys


# [PENANDA FUNGSI: Z87_03_ALIRAN_BAIKI_DAN_MUAT_NAIK]
def run_fix(
    target_repo: str = DEFAULT_TARGET_REPO,
    space_id: str = DEFAULT_SPACE_ID,
    dry_run: bool = False,
    restart_space: bool = False,
    only_codes: List[str] | None = None,
) -> None:
    t0 = time.perf_counter()
    token = resolve_hf_token()
    if not token:
        raise RuntimeError("SSE_HF_TOKEN tidak ditemui dalam environment / GitHub Secrets atau .env.local.")

    api = HfApi(token=token)
    manifest = FIX_MANIFEST
    if only_codes:
        wanted = {c.strip().upper() for c in only_codes if c.strip()}
        manifest = [m for m in FIX_MANIFEST if m["code"].upper() in wanted]
        if not manifest:
            raise ValueError(f"Tiada kod sepadan untuk --only: {sorted(wanted)}")
    _log(f"Mula semakan & pembaikan {len(manifest)} LoRA fal -> '{target_repo}' (dry_run={dry_run})")

    if dry_run:
        for item in manifest:
            for s_repo, s_file in item["sources"]:
                try:
                    info = api.get_paths_info(repo_id=s_repo, paths=[s_file], repo_type="model", token=token)
                    if info:
                        sz = int(getattr(info[0], "size", 0) or 0)
                        _log(f"[DRY-RUN][{item['code']}] OK ({sz/1024/1024:.2f} MB) | {s_repo}/{s_file}")
                    else:
                        _log(f"[DRY-RUN][{item['code']}] TIADA | {s_repo}/{s_file}")
                except Exception as exc:
                    _log(f"[DRY-RUN][{item['code']}] RALAT {s_repo}/{s_file}: {exc}")
        _log(f"Dry-run selesai dalam {time.perf_counter() - t0:.2f}s.")
        return

    work_root = Path(tempfile.mkdtemp(prefix="z87_fix_loras_"))
    uploaded: List[str] = []
    skipped: List[str] = []

    try:
        for idx, item in enumerate(manifest, start=1):
            code = item["code"]
            dst_name = item["target_file"]
            item_dir = work_root / f"item_{idx:02d}"
            item_dir.mkdir(parents=True, exist_ok=True)

            chosen_file: Path | None = None
            chosen_src = ""

            for s_repo, s_file in item["sources"]:
                _log(f"[{code}] Muat turun {s_repo}/{s_file} ...")
                try:
                    dl_dir = item_dir / s_repo.replace("/", "__")
                    dl_dir.mkdir(parents=True, exist_ok=True)
                    dl_path = Path(
                        hf_hub_download(
                            repo_id=s_repo,
                            filename=s_file,
                            repo_type="model",
                            token=token,
                            local_dir=str(dl_dir),
                        )
                    )
                    meta = inspect_safetensors_file(dl_path)
                    _log(
                        f"[{code}] Semak {s_repo}: size={meta.get('file_size')} | "
                        f"expected={meta.get('expected_min_size')} | truncated={meta.get('truncated')} | "
                        f"old_prefix={meta.get('old_prefix_count')}/{meta.get('total_keys')}"
                    )
                    if meta.get("ok") and not meta.get("truncated"):
                        chosen_file = dl_path
                        chosen_src = f"{s_repo}/{s_file}"
                        break
                    else:
                        _log(f"[{code}] AMARAN: Fail dari {s_repo} terpotong/rosak. Cuba sumber seterusnya jika ada...")
                except Exception as exc:
                    _log(f"[{code}] RALAT muat turun {s_repo}/{s_file}: {exc}")

            if chosen_file is None:
                skipped.append(code)
                _log(f"[{code}] LANGKAU muat naik {dst_name} kerana tiada fail sumber yang lengkap (tidak truncated).")
                shutil.rmtree(item_dir, ignore_errors=True)
                continue

            fixed_path = item_dir / dst_name
            renamed, total_keys = rewrite_safetensors_prefix(chosen_file, fixed_path)
            fixed_meta = inspect_safetensors_file(fixed_path)
            _log(
                f"[{code}] Kunci ditukar: {renamed}/{total_keys} ({OLD_PREFIX} -> {NEW_PREFIX}) | "
                f"fixed_truncated={fixed_meta.get('truncated')} | sample={fixed_meta.get('sample_keys')}"
            )
            if fixed_meta.get("truncated"):
                skipped.append(code)
                _log(f"[{code}] RALAT: Fail selepas baiki masih truncated — dibatalkan.")
                shutil.rmtree(item_dir, ignore_errors=True)
                continue

            _log(f"[{code}] Muat naik ke {target_repo}/{dst_name} (sumber: {chosen_src})...")
            api.upload_file(
                path_or_fileobj=str(fixed_path),
                path_in_repo=dst_name,
                repo_id=target_repo,
                repo_type="model",
                commit_message=f"Fix {dst_name}: remap {OLD_PREFIX} -> {NEW_PREFIX} (from {chosen_src})",
            )
            uploaded.append(dst_name)
            shutil.rmtree(item_dir, ignore_errors=True)
            _log(f"[{code}] SELESAI muat naik {dst_name}")
    finally:
        shutil.rmtree(work_root, ignore_errors=True)

    if restart_space and uploaded:
        _log(f"Memulakan semula Space {space_id} ...")
        api.restart_space(repo_id=space_id, factory_reboot=False)
        _log(f"Arahan restart dihantar ke {space_id}.")

    _log(
        f"Tamat dalam {time.perf_counter() - t0:.2f}s | "
        f"Dimuat naik={len(uploaded)} ({uploaded}) | Dilangkau={skipped}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Z87: Baiki 4 LoRA fal FLUX.2-klein-4B & muat naik semula ke HF Vault")
    parser.add_argument("--target-repo", type=str, default=DEFAULT_TARGET_REPO)
    parser.add_argument("--space-id", type=str, default=DEFAULT_SPACE_ID)
    parser.add_argument("--dry-run", action="store_true", help="Semak kewujudan & saiz fail sumber sahaja.")
    parser.add_argument("--restart-space", action="store_true", help="Restart HF Space selepas muat naik.")
    parser.add_argument("--only", type=str, default="", help="Kod modul dipisahkan koma, cth: F15_OBJECT_REMOVE")
    args = parser.parse_args()

    only_list = [x.strip() for x in args.only.split(",") if x.strip()] if args.only else None
    run_fix(
        target_repo=args.target_repo,
        space_id=args.space_id,
        dry_run=args.dry_run,
        restart_space=args.restart_space,
        only_codes=only_list,
    )
