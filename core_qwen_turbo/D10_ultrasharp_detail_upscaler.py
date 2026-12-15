#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE - PENINGKAT RESOLUSI 4X KETAJAMAN MIKRO (D10)
# LOKASI: /home/braderdin/studio-stock-engine/core_qwen_turbo/D10_ultrasharp_detail_upscaler.py
# MODEL : 4x-UltraSharp.pth (~63.9 MB)
#
# RUJUKAN SPESIFIKASI & POLISI TANPA KUOTA (ZERO-QUOTA):
# - Tujuan Utama       : Membesarkan imej produk komersial, tekstur mikro
#                        (marmar, logam, fabrik, kayu), ilustrasi vektor, dan
#                        render 3D isometrik sebanyak 4x dengan ketajaman tepi tinggi.
# - Kawalan RAM        : Menggunakan `vault.acquire_inference_slot(lane="LIGHT")`.
# - Kontrak API Space  : Menghantar `model="4x-UltraSharp.pth"` ke titik akhir
#                        `/upscale_qwen` pada `braderdin007/qwen-turbo-engine`.
# ==============================================================================

import argparse
import base64
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core_qwen_turbo.D01_qwen_vault_cache_manager import get_qwen_vault_manager

# [PENANDA FUNGSI: D10_01_TETAPAN_LALAI_ULTRASHARP_4X]
ULTRASHARP_MODEL_KEY = "upscale_ultrasharp"
ULTRASHARP_FILENAME = "4x-UltraSharp.pth"

DEFAULT_UPSCALE_REPEATS: int = 1
DEFAULT_TILE_SIZE: int = 512
COMMERCIAL_MIN_MEGAPIXELS: float = 4.0
DEFAULT_CPU_THREADS: int = int(os.getenv("SSE_SD_THREADS", str(min(16, max(4, os.cpu_count() or 4)))))


# [PENANDA FUNGSI: D10_02_KELAS_ENJIN_ULTRASHARP_DETAIL_UPSCALER]
class UltraSharpDetailUpscaler:
    """Enjin pembesaran 4x ketajaman tinggi berasaskan 4x-UltraSharp.pth."""

    def __init__(self, default_backend: str = "AUTO") -> None:
        self.vault = get_qwen_vault_manager()
        self.default_backend = default_backend.strip().upper()
        self._sd_help_cache: Optional[str] = None

    def _get_sd_cli_help(self, sd_bin: Path) -> str:
        if self._sd_help_cache is not None:
            return self._sd_help_cache
        env = os.environ.copy()
        prev_ld = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{sd_bin.parent}:{prev_ld}" if prev_ld else str(sd_bin.parent)
        try:
            proc = subprocess.run([str(sd_bin), "--help"], env=env, capture_output=True, text=True, timeout=10)
            self._sd_help_cache = f"{proc.stdout}\n{proc.stderr}"
        except Exception:
            self._sd_help_cache = ""
        return self._sd_help_cache

    @staticmethod
    def _compute_sha256_and_size(filepath: Path) -> Tuple[str, int]:
        h = hashlib.sha256()
        total = 0
        with open(filepath, "rb") as f:
            while True:
                chunk = f.read(65536)
                if not chunk:
                    break
                h.update(chunk)
                total += len(chunk)
        return h.hexdigest(), total

    @staticmethod
    def _inspect_image_metrics(filepath: Path) -> Dict[str, Any]:
        with Image.open(filepath) as im:
            w, h = im.size
        mp = round((w * h) / 1_000_000.0, 2)
        return {
            "width": int(w),
            "height": int(h),
            "dimensions": f"{w}x{h}",
            "megapixels": mp,
            "meets_4mp_stock_standard": mp >= COMMERCIAL_MIN_MEGAPIXELS,
        }

    def get_capabilities(self) -> Dict[str, Any]:
        sd_bin = self.vault.find_sd_cli_binary()
        model_p = self.vault.find_local_model(ULTRASHARP_MODEL_KEY)
        local_ready = bool(sd_bin and model_p)

        return {
            "module": "D10_ultrasharp_detail_upscaler",
            "model_key": ULTRASHARP_MODEL_KEY,
            "model_filename": ULTRASHARP_FILENAME,
            "default_backend": self.default_backend,
            "local_sd_cli_ready": local_ready,
            "sd_cli_binary": str(sd_bin) if sd_bin else None,
            "upscale_model_cached": str(model_p) if model_p else None,
            "hf_space_id": self.vault.space_id,
            "hf_token_configured": bool(self.vault.hf_token),
            "scale_factor_per_pass": 4,
            "commercial_min_megapixels": COMMERCIAL_MIN_MEGAPIXELS,
        }

    def _run_local_sd_cli(
        self,
        *,
        input_image_path: Path,
        output_path: Path,
        upscale_repeats: int,
        tile_size: int,
        threads: int,
        auto_download_models: bool,
        auto_install_sd_cli: bool,
        queue_meta: Dict[str, Any],
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()

        bin_info = self.vault.ensure_sd_cli_binary(auto_install=auto_install_sd_cli)
        if not bin_info["ok"] or not bin_info.get("binary_path"):
            return {"ok": False, "backend_used": "LOCAL_SD_CLI", "error": bin_info.get("error")}
        sd_bin = Path(str(bin_info["binary_path"]))

        model_res = self.vault.ensure_model(ULTRASHARP_MODEL_KEY, auto_download=auto_download_models)
        if not model_res["ok"] or not model_res.get("path"):
            return {
                "ok": False,
                "backend_used": "LOCAL_SD_CLI",
                "error": f"Model {ULTRASHARP_FILENAME} gagal dimuatkan: {model_res.get('error')}",
            }

        in_metrics = self._inspect_image_metrics(input_image_path)
        scale_mult = 4 ** max(1, int(upscale_repeats))
        expected_w = int(in_metrics["width"] * scale_mult)
        expected_h = int(in_metrics["height"] * scale_mult)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        help_txt = self._get_sd_cli_help(sd_bin)

        cmd: List[str] = [
            str(sd_bin),
            "--upscale-model",
            str(model_res["path"]),
            "-i",
            str(input_image_path),
            "-o",
            str(output_path),
            "-t",
            str(int(threads)),
        ]
        if "-M" in help_txt or "--mode" in help_txt:
            cmd.extend(["-M", "upscale"])
        if "--upscale-repeats" in help_txt:
            cmd.extend(["--upscale-repeats", str(max(1, int(upscale_repeats)))])
        if "--upscale-tile-size" in help_txt and tile_size > 0:
            cmd.extend(["--upscale-tile-size", str(int(tile_size))])

        env = os.environ.copy()
        prev_ld = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{sd_bin.parent}:{prev_ld}" if prev_ld else str(sd_bin.parent)

        try:
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=900)
            elapsed = round(time.perf_counter() - t0, 2)
            if proc.returncode != 0 or not output_path.exists() or output_path.stat().st_size < 1024:
                err_tail = (proc.stderr or proc.stdout or "")[-600:].strip()
                return {
                    "ok": False,
                    "backend_used": "LOCAL_SD_CLI",
                    "elapsed_sec": elapsed,
                    "error": f"sd-cli 4x-UltraSharp gagal (rc={proc.returncode}): {err_tail}",
                }

            with Image.open(output_path) as chk_im:
                rw, rh = chk_im.size
                in_ratio = in_metrics["width"] / max(1, in_metrics["height"])
                out_ratio = rw / max(1, rh)
                if abs(in_ratio - out_ratio) > 0.05:
                    fixed = chk_im.convert("RGB").resize((expected_w, expected_h), Image.Resampling.LANCZOS)
                    fixed.save(output_path, format="PNG", optimize=True)

            out_metrics = self._inspect_image_metrics(output_path)
            sha256_hex, file_size = self._compute_sha256_and_size(output_path)

            return {
                "ok": True,
                "backend_used": "LOCAL_SD_CLI",
                "model_used": ULTRASHARP_FILENAME,
                "input_path": str(input_image_path),
                "output_path": str(output_path),
                "input_dimensions": in_metrics["dimensions"],
                "input_megapixels": in_metrics["megapixels"],
                "output_width": out_metrics["width"],
                "output_height": out_metrics["height"],
                "output_dimensions": out_metrics["dimensions"],
                "output_megapixels": out_metrics["megapixels"],
                "meets_4mp_stock_standard": out_metrics["meets_4mp_stock_standard"],
                "upscale_repeats": int(upscale_repeats),
                "file_size_bytes": file_size,
                "sha256_hash": sha256_hex,
                "queue_wait_sec": queue_meta.get("queue_wait_sec", 0.0),
                "elapsed_sec": elapsed,
                "error": None,
            }
        except Exception as exc:
            return {
                "ok": False,
                "backend_used": "LOCAL_SD_CLI",
                "elapsed_sec": round(time.perf_counter() - t0, 2),
                "error": str(exc),
            }

    def _run_hf_space_fifo(
        self,
        *,
        input_image_path: Path,
        output_path: Path,
        upscale_repeats: int,
        tile_size: int,
        queue_meta: Dict[str, Any],
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        in_metrics = self._inspect_image_metrics(input_image_path)

        try:
            client = self.vault.create_space_client()
            scale_mult = 4 ** max(1, int(upscale_repeats))
            expected_w = int(in_metrics["width"] * scale_mult)
            expected_h = int(in_metrics["height"] * scale_mult)

            in_b64 = base64.b64encode(input_image_path.read_bytes()).decode("utf-8")
            payload_json = json.dumps(
                {
                    "task": "UPSCALE_ULTRASHARP_4X",
                    "mode": "upscale",
                    "model": ULTRASHARP_FILENAME,
                    "image_b64": in_b64,
                    "input_image_b64": in_b64,
                    "target_width": expected_w,
                    "target_height": expected_h,
                    "width": expected_w,
                    "height": expected_h,
                    "tile_size": int(tile_size),
                    "upscale_repeats": max(1, int(upscale_repeats)),
                },
                ensure_ascii=False,
            )

            raw_result = client.predict(payload_json, api_name="/upscale_qwen")
            elapsed = round(time.perf_counter() - t0, 2)
            if isinstance(raw_result, str):
                try:
                    raw_result = json.loads(raw_result)
                except Exception:
                    pass

            output_path.parent.mkdir(parents=True, exist_ok=True)
            saved_ok = False

            if isinstance(raw_result, dict):
                if raw_result.get("ok") is False:
                    return {
                        "ok": False,
                        "backend_used": "HF_SPACE_API",
                        "space_id": self.vault.space_id,
                        "elapsed_sec": elapsed,
                        "error": f"HF Space 4x-UltraSharp Error: {json.dumps(raw_result, ensure_ascii=False)}",
                    }
                b64_str = raw_result.get("image_b64") or raw_result.get("b64_json") or raw_result.get("image_base64")
                if isinstance(b64_str, str) and len(b64_str) > 100:
                    if "," in b64_str[:64]:
                        b64_str = b64_str.split(",", 1)[1]
                    output_path.write_bytes(base64.b64decode(b64_str))
                    saved_ok = True
                else:
                    cand = raw_result.get("image_path") or raw_result.get("path") or raw_result.get("output_path")
                    if cand and Path(str(cand)).exists():
                        shutil.copy2(str(cand), str(output_path))
                        saved_ok = True
            elif isinstance(raw_result, (str, Path)) and Path(str(raw_result)).exists():
                shutil.copy2(str(raw_result), str(output_path))
                saved_ok = True

            if not saved_ok or not output_path.exists() or output_path.stat().st_size < 512:
                return {
                    "ok": False,
                    "backend_used": "HF_SPACE_API",
                    "space_id": self.vault.space_id,
                    "elapsed_sec": elapsed,
                    "error": f"HF Space respons 4x-UltraSharp tidak sah: {str(raw_result)[:400]}",
                }

            out_metrics = self._inspect_image_metrics(output_path)
            sha256_hex, file_size = self._compute_sha256_and_size(output_path)

            return {
                "ok": True,
                "backend_used": "HF_SPACE_API",
                "space_id": self.vault.space_id,
                "model_used": ULTRASHARP_FILENAME,
                "input_path": str(input_image_path),
                "output_path": str(output_path),
                "input_dimensions": in_metrics["dimensions"],
                "input_megapixels": in_metrics["megapixels"],
                "output_width": out_metrics["width"],
                "output_height": out_metrics["height"],
                "output_dimensions": out_metrics["dimensions"],
                "output_megapixels": out_metrics["megapixels"],
                "meets_4mp_stock_standard": out_metrics["meets_4mp_stock_standard"],
                "upscale_repeats": int(upscale_repeats),
                "file_size_bytes": file_size,
                "sha256_hash": sha256_hex,
                "queue_wait_sec": queue_meta.get("queue_wait_sec", 0.0),
                "elapsed_sec": elapsed,
                "error": None,
            }
        except Exception as exc:
            return {
                "ok": False,
                "backend_used": "HF_SPACE_API",
                "space_id": self.vault.space_id,
                "elapsed_sec": round(time.perf_counter() - t0, 2),
                "error": str(exc),
            }

    def upscale_ultrasharp_4x(
        self,
        *,
        input_image_path: str | Path,
        output_path: str | Path,
        upscale_repeats: int = DEFAULT_UPSCALE_REPEATS,
        tile_size: int = DEFAULT_TILE_SIZE,
        threads: int = DEFAULT_CPU_THREADS,
        backend: Optional[str] = None,
        auto_download_models: bool = True,
        auto_install_sd_cli: bool = False,
    ) -> Dict[str, Any]:
        """Membesarkan imej dengan ketajaman tinggi 4x menggunakan 4x-UltraSharp.pth."""
        src_img = Path(input_image_path)
        if not src_img.exists() or not src_img.is_file():
            raise FileNotFoundError(f"Imej input untuk upscale UltraSharp tidak ditemui: {src_img}")

        out_p = Path(output_path)
        chosen_backend = (backend or self.default_backend).strip().upper()

        if chosen_backend == "AUTO":
            caps = self.get_capabilities()
            chosen_backend = "LOCAL_SD_CLI" if caps["local_sd_cli_ready"] else "HF_SPACE_API"

        with self.vault.acquire_inference_slot(lane="LIGHT", model_tag="ultrasharp_detail_4x") as queue_meta:
            if chosen_backend == "LOCAL_SD_CLI":
                return self._run_local_sd_cli(
                    input_image_path=src_img,
                    output_path=out_p,
                    upscale_repeats=upscale_repeats,
                    tile_size=tile_size,
                    threads=threads,
                    auto_download_models=auto_download_models,
                    auto_install_sd_cli=auto_install_sd_cli,
                    queue_meta=queue_meta,
                )

            if chosen_backend == "HF_SPACE_API":
                return self._run_hf_space_fifo(
                    input_image_path=src_img,
                    output_path=out_p,
                    upscale_repeats=upscale_repeats,
                    tile_size=tile_size,
                    queue_meta=queue_meta,
                )

        raise ValueError(f"Mod backend tidak sah: '{chosen_backend}'. Pilihan: AUTO, LOCAL_SD_CLI, HF_SPACE_API.")


# [PENANDA FUNGSI: D10_03_SINGLETON_DAN_HELPER_IMPORT]
_DEFAULT_ULTRASHARP_UPSCALER: Optional[UltraSharpDetailUpscaler] = None


def get_ultrasharp_upscaler() -> UltraSharpDetailUpscaler:
    global _DEFAULT_ULTRASHARP_UPSCALER
    if _DEFAULT_ULTRASHARP_UPSCALER is None:
        _DEFAULT_ULTRASHARP_UPSCALER = UltraSharpDetailUpscaler()
    return _DEFAULT_ULTRASHARP_UPSCALER


def qwen_upscale_ultrasharp_4x(
    input_image_path: str | Path,
    output_path: str | Path,
    upscale_repeats: int = DEFAULT_UPSCALE_REPEATS,
    backend: str = "AUTO",
) -> Dict[str, Any]:
    return get_ultrasharp_upscaler().upscale_ultrasharp_4x(
        input_image_path=input_image_path,
        output_path=output_path,
        upscale_repeats=upscale_repeats,
        backend=backend,
    )



# [PENANDA FUNGSI: D_TELEMETRY_TIMESTAMP_WRAPPER]
def _wrap_timed_step(fn, tag: str):
    import functools, time as _t
    from datetime import datetime as _dt
    if getattr(fn, "_has_timer_wrap", False):
        return fn
    @functools.wraps(fn)
    def _wrapped(*args, **kwargs):
        ts0 = _dt.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"[{ts0}] [{tag}] Mula proses...", flush=True)
        t0 = _t.perf_counter()
        res = fn(*args, **kwargs)
        dt_sec = _t.perf_counter() - t0
        ts1 = _dt.now().strftime("%Y-%m-%d %H:%M:%S")
        ok_flag = res.get("ok", True) if isinstance(res, dict) else True
        print(f"[{ts1}] [{tag}] Selesai (ok={ok_flag} | {dt_sec:.2f}s)", flush=True)
        return res
    setattr(_wrapped, "_has_timer_wrap", True)
    return _wrapped

UltraSharpDetailUpscaler.upscale_ultrasharp_4x = _wrap_timed_step(UltraSharpDetailUpscaler.upscale_ultrasharp_4x, "D10-UPSCALE-SHARP")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="D10: Enjin Upscaler 4x Ketajaman Tinggi (4x-UltraSharp)")
    parser.add_argument("--dry-run", action="store_true", help="Papar status keupayaan UltraSharp Upscaler 4x.")
    args = parser.parse_args()
    print(json.dumps(get_ultrasharp_upscaler().get_capabilities(), indent=2, ensure_ascii=False))
