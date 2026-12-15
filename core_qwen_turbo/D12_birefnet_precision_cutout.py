#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE - PEMOTONG SUBJEK KETEPATAN TINGGI BIREFNET (D12)
# LOKASI: /home/braderdin/studio-stock-engine/core_qwen_turbo/D12_birefnet_precision_cutout.py
# MODEL : - `BIREFNET_FP32` -> BiRefNet-ONNX-model.onnx (~927.6 MB)
#         - `BIREFNET_FP16` -> BiRefNet-ONNX-model_fp16.onnx (~467.0 MB)
#
# RUJUKAN SPESIFIKASI & POLISI TANPA KUOTA (ZERO-QUOTA):
# - Tujuan Utama       : Pemotongan latar belakang berketepatan tinggi untuk tepi
#                        halus (helaian rambut, bulu haiwan, kaca lutsinar,
#                        dedaun, & aksesori kompleks) dalam format PNG RGBA
#                        atau komposit latar putih tulen (#FFFFFF).
# - Kawalan RAM        : Menggunakan `vault.acquire_inference_slot(lane="LIGHT")`.
# - Kontrak API Space  : Menghantar `model_key="BIREFNET_FP32"` atau `"BIREFNET_FP16"`
#                        ke titik akhir `/remove_bg` pada `braderdin007/qwen-turbo-engine`.
# ==============================================================================

import argparse
import base64
import hashlib
import importlib
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core_qwen_turbo.D01_qwen_vault_cache_manager import get_qwen_vault_manager

# [PENANDA FUNGSI: D12_01_TETAPAN_LALAI_BIREFNET_ONNX]
BIREFNET_VARIANTS: Dict[str, Dict[str, str]] = {
    "BIREFNET_FP32": {
        "model_key": "bg_birefnet_fp32",
        "filename": "BiRefNet-ONNX-model.onnx",
    },
    "BIREFNET_FP16": {
        "model_key": "bg_birefnet_fp16",
        "filename": "BiRefNet-ONNX-model_fp16.onnx",
    },
}

DEFAULT_BIREFNET_VARIANT = "BIREFNET_FP16"
DEFAULT_CPU_THREADS: int = int(os.getenv("SSE_SD_THREADS", str(min(16, max(4, os.cpu_count() or 4)))))


# [PENANDA FUNGSI: D12_02_KELAS_ENJIN_BIREFNET_PRECISION_CUTOUT]
class BiRefNetPrecisionCutout:
    """Enjin pemotongan subjek ketepatan tinggi berasaskan BiRefNet ONNX."""

    def __init__(self, default_backend: str = "AUTO") -> None:
        self.vault = get_qwen_vault_manager()
        self.default_backend = default_backend.strip().upper()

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
    def _has_local_onnxruntime() -> bool:
        try:
            importlib.import_module("onnxruntime")
            return True
        except Exception:
            return False

    @staticmethod
    def _compose_white_background(rgba_path: Path, white_out_path: Path) -> Dict[str, Any]:
        white_out_path.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(rgba_path) as im:
            rgba = im.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            comp = Image.alpha_composite(bg, rgba).convert("RGB")
            ext = white_out_path.suffix.lower()
            if ext in (".jpg", ".jpeg"):
                comp.save(white_out_path, format="JPEG", quality=96, subsampling=0, dpi=(300, 300))
            else:
                comp.save(white_out_path, format="PNG", optimize=True, dpi=(300, 300))
        return {
            "white_bg_path": str(white_out_path),
            "white_bg_bytes": white_out_path.stat().st_size,
        }

    def get_capabilities(self) -> Dict[str, Any]:
        ort_ok = self._has_local_onnxruntime()
        variants_info: Dict[str, Any] = {}
        for v_key, spec in BIREFNET_VARIANTS.items():
            mp = self.vault.find_local_model(spec["model_key"])
            variants_info[v_key] = {
                "filename": spec["filename"],
                "cached": mp is not None,
                "local_ready": bool(ort_ok and mp is not None),
            }

        return {
            "module": "D12_birefnet_precision_cutout",
            "default_variant": DEFAULT_BIREFNET_VARIANT,
            "default_backend": self.default_backend,
            "local_onnxruntime_available": ort_ok,
            "variants": variants_info,
            "hf_space_id": self.vault.space_id,
            "hf_token_configured": bool(self.vault.hf_token),
        }

    def _run_local_onnx(
        self,
        *,
        variant_key: str,
        var_spec: Dict[str, str],
        input_image_path: Path,
        output_path: Path,
        threads: int,
        auto_download_models: bool,
        queue_meta: Dict[str, Any],
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        try:
            ort: Any = importlib.import_module("onnxruntime")
        except Exception as exc:
            return {
                "ok": False,
                "backend_used": "LOCAL_ONNX",
                "error": f"Pustaka onnxruntime tidak dipasang secara tempatan: {exc}",
            }

        model_res = self.vault.ensure_model(var_spec["model_key"], auto_download=auto_download_models)
        if not model_res["ok"] or not model_res.get("path"):
            return {
                "ok": False,
                "backend_used": "LOCAL_ONNX",
                "error": f"Model {var_spec['filename']} gagal dimuatkan: {model_res.get('error')}",
            }

        try:
            with Image.open(input_image_path) as im_orig:
                rgba_orig = im_orig.convert("RGBA")
                orig_w, orig_h = rgba_orig.size
                rgb_resized = rgba_orig.convert("RGB").resize((1024, 1024), Image.Resampling.BILINEAR)

            arr = np.asarray(rgb_resized, dtype=np.float32) / 255.0
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            arr = (arr - mean) / std
            chw = np.transpose(arr, (2, 0, 1))[None, ...]

            sess_opts = ort.SessionOptions()
            sess_opts.intra_op_num_threads = int(threads)
            sess = ort.InferenceSession(
                str(model_res["path"]),
                sess_options=sess_opts,
                providers=["CPUExecutionProvider"],
            )
            inp_meta = sess.get_inputs()[0]
            inp_tensor = chw.astype(np.float16) if "float16" in inp_meta.type else chw.astype(np.float32)

            outputs = sess.run(None, {inp_meta.name: inp_tensor})
            pred = outputs[-1].astype(np.float32)
            while pred.ndim > 2:
                pred = pred[0]

            if pred.min() < 0.0 or pred.max() > 1.0:
                pred = 1.0 / (1.0 + np.exp(-np.clip(pred, -30.0, 30.0)))
            p_min, p_max = float(pred.min()), float(pred.max())
            if p_max > p_min:
                pred = (pred - p_min) / (p_max - p_min)

            mask_u8 = (pred * 255.0).clip(0, 255).astype(np.uint8)
            mask_img = Image.fromarray(mask_u8, mode="L").resize((orig_w, orig_h), Image.Resampling.LANCZOS)
            rgba_orig.putalpha(mask_img)

            output_path.parent.mkdir(parents=True, exist_ok=True)
            rgba_orig.save(output_path, format="PNG", optimize=True)
            del sess

            sha256_hex, file_size = self._compute_sha256_and_size(output_path)
            return {
                "ok": True,
                "backend_used": "LOCAL_ONNX",
                "variant": variant_key,
                "model_used": var_spec["filename"],
                "input_path": str(input_image_path),
                "output_path": str(output_path),
                "width": int(orig_w),
                "height": int(orig_h),
                "color_mode": "RGBA",
                "file_size_bytes": file_size,
                "sha256_hash": sha256_hex,
                "queue_wait_sec": queue_meta.get("queue_wait_sec", 0.0),
                "elapsed_sec": round(time.perf_counter() - t0, 2),
                "error": None,
            }
        except Exception as exc:
            return {
                "ok": False,
                "backend_used": "LOCAL_ONNX",
                "elapsed_sec": round(time.perf_counter() - t0, 2),
                "error": str(exc),
            }

    def _run_hf_space_fifo(
        self,
        *,
        variant_key: str,
        var_spec: Dict[str, str],
        input_image_path: Path,
        output_path: Path,
        queue_meta: Dict[str, Any],
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        try:
            client = self.vault.create_space_client()
            in_b64 = base64.b64encode(input_image_path.read_bytes()).decode("utf-8")
            payload_json = json.dumps(
                {
                    "task": f"CUTOUT_{variant_key}",
                    "model_key": variant_key,
                    "model": var_spec["filename"],
                    "image_b64": in_b64,
                },
                ensure_ascii=False,
            )

            raw_result = client.predict(payload_json, api_name="/remove_bg")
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
                        "error": f"HF Space BiRefNet Error: {json.dumps(raw_result, ensure_ascii=False)}",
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
                    "error": f"HF Space respons BiRefNet tidak sah: {str(raw_result)[:400]}",
                }

            with Image.open(output_path) as im:
                actual_w, actual_h = im.size
                color_mode = im.mode
            sha256_hex, file_size = self._compute_sha256_and_size(output_path)

            return {
                "ok": True,
                "backend_used": "HF_SPACE_API",
                "space_id": self.vault.space_id,
                "variant": variant_key,
                "model_used": var_spec["filename"],
                "input_path": str(input_image_path),
                "output_path": str(output_path),
                "width": int(actual_w),
                "height": int(actual_h),
                "color_mode": color_mode,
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

    def precision_cutout(
        self,
        *,
        input_image_path: str | Path,
        output_path: str | Path,
        variant: str = DEFAULT_BIREFNET_VARIANT,
        white_bg_output_path: Optional[str | Path] = None,
        threads: int = DEFAULT_CPU_THREADS,
        backend: Optional[str] = None,
        auto_download_models: bool = True,
    ) -> Dict[str, Any]:
        """Memotong latar belakang berketepatan tinggi (helaian halus) ke PNG RGBA."""
        src_img = Path(input_image_path)
        if not src_img.exists() or not src_img.is_file():
            raise FileNotFoundError(f"Imej input tidak ditemui: {src_img}")

        norm_var = variant.strip().upper()
        if norm_var not in BIREFNET_VARIANTS:
            raise ValueError(f"Varian BiRefNet tidak sah: '{variant}'. Pilihan: {list(BIREFNET_VARIANTS.keys())}")

        var_spec = BIREFNET_VARIANTS[norm_var]
        out_p = Path(output_path)
        if out_p.suffix.lower() != ".png":
            out_p = out_p.with_suffix(".png")

        caps = self.get_capabilities()
        chosen_backend = (backend or self.default_backend).strip().upper()
        if chosen_backend == "AUTO":
            chosen_backend = "LOCAL_ONNX" if caps["variants"][norm_var]["local_ready"] else "HF_SPACE_API"

        with self.vault.acquire_inference_slot(lane="LIGHT", model_tag=f"birefnet_{norm_var.lower()}") as queue_meta:
            if chosen_backend == "LOCAL_ONNX":
                res = self._run_local_onnx(
                    variant_key=norm_var,
                    var_spec=var_spec,
                    input_image_path=src_img,
                    output_path=out_p,
                    threads=threads,
                    auto_download_models=auto_download_models,
                    queue_meta=queue_meta,
                )
            elif chosen_backend == "HF_SPACE_API":
                res = self._run_hf_space_fifo(
                    variant_key=norm_var,
                    var_spec=var_spec,
                    input_image_path=src_img,
                    output_path=out_p,
                    queue_meta=queue_meta,
                )
            else:
                raise ValueError(f"Mod backend tidak sah: '{chosen_backend}'. Pilihan: AUTO, LOCAL_ONNX, HF_SPACE_API.")

        if res.get("ok") and white_bg_output_path is not None:
            wb_info = self._compose_white_background(out_p, Path(white_bg_output_path))
            res.update(wb_info)

        return res


# [PENANDA FUNGSI: D12_03_SINGLETON_DAN_HELPER_IMPORT]
_DEFAULT_BIREFNET_CUTOUT: Optional[BiRefNetPrecisionCutout] = None


def get_birefnet_cutout() -> BiRefNetPrecisionCutout:
    global _DEFAULT_BIREFNET_CUTOUT
    if _DEFAULT_BIREFNET_CUTOUT is None:
        _DEFAULT_BIREFNET_CUTOUT = BiRefNetPrecisionCutout()
    return _DEFAULT_BIREFNET_CUTOUT


def qwen_cutout_birefnet(
    input_image_path: str | Path,
    output_path: str | Path,
    variant: str = DEFAULT_BIREFNET_VARIANT,
    white_bg_output_path: Optional[str | Path] = None,
    backend: str = "AUTO",
) -> Dict[str, Any]:
    return get_birefnet_cutout().precision_cutout(
        input_image_path=input_image_path,
        output_path=output_path,
        variant=variant,
        white_bg_output_path=white_bg_output_path,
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

BiRefNetPrecisionCutout.precision_cutout = _wrap_timed_step(BiRefNetPrecisionCutout.precision_cutout, "D12-BIREFNET")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="D12: Pemotong Subjek Ketepatan Tinggi BiRefNet ONNX")
    parser.add_argument("--dry-run", action="store_true", help="Papar status keupayaan BiRefNet.")
    args = parser.parse_args()
    print(json.dumps(get_birefnet_cutout().get_capabilities(), indent=2, ensure_ascii=False))
