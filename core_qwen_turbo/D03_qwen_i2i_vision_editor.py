#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE - ENJIN PENYUNTINGAN IMEJ VISION I2I QWEN (D03)
# LOKASI: /home/braderdin/studio-stock-engine/core_qwen_turbo/D03_qwen_i2i_vision_editor.py
# MODEL : qwen-image-2.1-turbo-Q4_K_M.gguf + Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf +
#         qwen_image_2.1_vae_bf16.safetensors + mmproj-F16.gguf
#
# RUJUKAN SPESIFIKASI & POLISI TANPA KUOTA (ZERO-QUOTA):
# - Tujuan Utama       : Penyuntingan imej berasaskan penglihatan (menukar latar
#                        belakang, objek, pakaian, atau gaya daripada gambar rujukan)
#                        menggunakan projektor visual `mmproj-F16.gguf` (`--llm_vision`)
#                        serta bendera `-r` (Vision Ref Edit) atau `--init-img`.
# - Mod Pelaksanaan    : `AUTO`, `LOCAL_SD_CLI`, atau `HF_SPACE_API` (`/generate_qwen_turbo`).
# ==============================================================================

import argparse
import base64
import hashlib
import json
import os
import random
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

# [PENANDA FUNGSI: D03_01_TETAPAN_LALAI_QWEN_I2I_VISION]
DEFAULT_I2I_STEPS: int = 8
DEFAULT_I2I_CFG_SCALE: float = 1.0
DEFAULT_I2I_STRENGTH: float = 0.65
DEFAULT_I2I_SAMPLER: str = "euler"
DEFAULT_CPU_THREADS: int = int(os.getenv("SSE_SD_THREADS", str(min(16, max(4, os.cpu_count() or 4)))))

DEFAULT_NEGATIVE_PROMPT: str = (
    "blurry, low quality, distorted anatomy, extra fingers, watermark, signature, "
    "text artifacts, jpeg noise, oversaturated, deformed, mutated"
)


# [PENANDA FUNGSI: D03_02_KELAS_ENJIN_I2I_VISION_QWEN]
class QwenI2IVisionEditor:
    """Enjin penyuntingan imej I2I berasaskan penglihatan Qwen3-VL-8B + mmproj-F16."""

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
    def _resolve_dimensions(
        ref_image_path: Path,
        width: Optional[int],
        height: Optional[int],
    ) -> Tuple[int, int]:
        if width is not None and height is not None and width > 0 and height > 0:
            return int(width), int(height)
        with Image.open(ref_image_path) as im:
            orig_w, orig_h = im.size
        # Hadkan sisi terpanjang kepada 768px untuk keselamatan RAM CPU jika tiada saiz eksplisit
        scale = min(1.0, 768.0 / max(1, max(orig_w, orig_h)))
        aligned_w = max(256, (int(round(orig_w * scale)) // 16) * 16)
        aligned_h = max(256, (int(round(orig_h * scale)) // 16) * 16)
        return (int(width) if width else aligned_w), (int(height) if height else aligned_h)

    def get_capabilities(self) -> Dict[str, Any]:
        sd_bin = self.vault.find_sd_cli_binary()
        denoiser = self.vault.find_local_model("denoiser_qwen")
        llm_te = self.vault.find_local_model("llm_qwen3_vl")
        vae = self.vault.find_local_model("vae_qwen21")
        mmproj = self.vault.find_local_model("mmproj_qwen_vl")
        local_ready = bool(sd_bin and denoiser and llm_te and vae and mmproj)

        return {
            "module": "D03_qwen_i2i_vision_editor",
            "default_backend": self.default_backend,
            "local_sd_cli_ready": local_ready,
            "sd_cli_binary": str(sd_bin) if sd_bin else None,
            "denoiser_cached": str(denoiser) if denoiser else None,
            "llm_vl_encoder_cached": str(llm_te) if llm_te else None,
            "vae_cached": str(vae) if vae else None,
            "mmproj_vision_cached": str(mmproj) if mmproj else None,
            "hf_space_id": self.vault.space_id,
            "hf_token_configured": bool(self.vault.hf_token),
            "default_steps": DEFAULT_I2I_STEPS,
            "default_cfg_scale": DEFAULT_I2I_CFG_SCALE,
            "default_strength": DEFAULT_I2I_STRENGTH,
        }

    def _run_local_sd_cli(
        self,
        *,
        reference_image_path: Path,
        edit_prompt: str,
        negative_prompt: str,
        output_path: Path,
        width: int,
        height: int,
        steps: int,
        cfg_scale: float,
        strength: float,
        use_init_img: bool,
        resize_ref_to_output: bool,
        seed: int,
        sampler: str,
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

        resolved: Dict[str, str] = {}
        for m_key, m_label in (
            ("denoiser_qwen", "Qwen-Image-2.1-Turbo"),
            ("llm_qwen3_vl", "Qwen3-VL-8B Encoder"),
            ("vae_qwen21", "Qwen-Image-2.1 VAE"),
            ("mmproj_qwen_vl", "Qwen3-VL mmproj-F16"),
        ):
            res = self.vault.ensure_model(m_key, auto_download=auto_download_models)
            if not res["ok"] or not res.get("path"):
                return {"ok": False, "backend_used": "LOCAL_SD_CLI", "error": f"{m_label} gagal: {res.get('error')}"}
            resolved[m_key] = str(res["path"])

        output_path.parent.mkdir(parents=True, exist_ok=True)
        temp_ref = output_path.parent / f".tmp_d03_ref_{os.getpid()}_{int(time.time() * 1000)}.png"
        try:
            with Image.open(reference_image_path) as rim:
                rgb_ref = rim.convert("RGB")
                if resize_ref_to_output:
                    rgb_ref = rgb_ref.resize((width, height), Image.Resampling.LANCZOS)
                rgb_ref.save(temp_ref, format="PNG")

            help_txt = self._get_sd_cli_help(sd_bin)
            model_flag = "--diffusion-model" if "--diffusion-model" in help_txt else "-m"

            cmd: List[str] = [
                str(sd_bin),
                model_flag,
                resolved["denoiser_qwen"],
                "--llm",
                resolved["llm_qwen3_vl"],
                "--vae",
                resolved["vae_qwen21"],
                "-p",
                edit_prompt.strip(),
                "-n",
                negative_prompt.strip(),
                "-W",
                str(int(width)),
                "-H",
                str(int(height)),
                "--steps",
                str(int(steps)),
                "--cfg-scale",
                f"{float(cfg_scale):.2f}",
                "-s",
                str(int(seed)),
                "-t",
                str(int(threads)),
                "-o",
                str(output_path),
            ]
            if "--vae-tiling" in help_txt and (int(width) * int(height)) >= 1048576:
                cmd.append("--vae-tiling")
            if "--llm_vision" in help_txt:
                cmd.extend(["--llm_vision", resolved["mmproj_qwen_vl"]])
            if "--sampling-method" in help_txt and sampler:
                cmd.extend(["--sampling-method", sampler])

            if use_init_img:
                init_flag = "--init-img" if "--init-img" in help_txt else "-i"
                cmd.extend([init_flag, str(temp_ref), "--strength", f"{float(strength):.2f}"])
                i2i_strategy = "init_img_denoise"
            else:
                cmd.extend(["-r", str(temp_ref)])
                i2i_strategy = "qwen_vl_ref_edit"

            env = os.environ.copy()
            prev_ld = env.get("LD_LIBRARY_PATH", "")
            env["LD_LIBRARY_PATH"] = f"{sd_bin.parent}:{prev_ld}" if prev_ld else str(sd_bin.parent)

            proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=900)
            elapsed = round(time.perf_counter() - t0, 2)
            if proc.returncode != 0 or not output_path.exists() or output_path.stat().st_size < 1024:
                err_tail = (proc.stderr or proc.stdout or "")[-600:].strip()
                return {
                    "ok": False,
                    "backend_used": "LOCAL_SD_CLI",
                    "elapsed_sec": elapsed,
                    "error": f"sd-cli Qwen I2I gagal (rc={proc.returncode}): {err_tail}",
                }

            sha256_hex, file_size = self._compute_sha256_and_size(output_path)
            return {
                "ok": True,
                "backend_used": "LOCAL_SD_CLI",
                "i2i_strategy": i2i_strategy,
                "reference_image_path": str(reference_image_path),
                "output_path": str(output_path),
                "width": int(width),
                "height": int(height),
                "steps": int(steps),
                "cfg_scale": float(cfg_scale),
                "strength": float(strength),
                "seed": int(seed),
                "prompt": edit_prompt.strip(),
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
        finally:
            temp_ref.unlink(missing_ok=True)

    def _run_hf_space_fifo(
        self,
        *,
        reference_image_path: Path,
        edit_prompt: str,
        negative_prompt: str,
        output_path: Path,
        width: int,
        height: int,
        steps: int,
        cfg_scale: float,
        strength: float,
        use_init_img: bool,
        resize_ref_to_output: bool,
        seed: int,
        sampler: str,
        queue_meta: Dict[str, Any],
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        try:
            client = self.vault.create_space_client()
            ref_b64 = base64.b64encode(reference_image_path.read_bytes()).decode("utf-8")

            payload_json = json.dumps(
                {
                    "task": "QWEN_TURBO_I2I_EDIT",
                    "mode": "I2I",
                    "prompt": edit_prompt.strip(),
                    "negative_prompt": negative_prompt.strip(),
                    "reference_image_b64": ref_b64,
                    "init_image_b64": ref_b64,
                    "width": int(width),
                    "height": int(height),
                    "steps": int(steps),
                    "cfg_scale": float(cfg_scale),
                    "strength": float(strength),
                    "use_init_img": bool(use_init_img),
                    "resize_ref_to_output": bool(resize_ref_to_output),
                    "sampling_method": sampler,
                    "seed": int(seed),
                    "lora_enabled": False,
                },
                ensure_ascii=False,
            )

            raw_result = client.predict(payload_json, api_name="/generate_qwen_turbo")
            elapsed = round(time.perf_counter() - t0, 2)
            if isinstance(raw_result, str):
                try:
                    raw_result = json.loads(raw_result)
                except Exception:
                    pass

            output_path.parent.mkdir(parents=True, exist_ok=True)
            saved_ok = False
            metrics_obj: Dict[str, Any] = {}

            if isinstance(raw_result, dict):
                if raw_result.get("ok") is False:
                    return {
                        "ok": False,
                        "backend_used": "HF_SPACE_API",
                        "space_id": self.vault.space_id,
                        "elapsed_sec": elapsed,
                        "error": f"HF Space Qwen I2I Error: {json.dumps(raw_result, ensure_ascii=False)}",
                    }
                if isinstance(raw_result.get("metrics"), dict):
                    metrics_obj = raw_result["metrics"]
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
                    "error": f"HF Space respons Qwen I2I tidak sah: {str(raw_result)[:400]}",
                }

            with Image.open(output_path) as im:
                actual_w, actual_h = im.size
            sha256_hex, file_size = self._compute_sha256_and_size(output_path)

            return {
                "ok": True,
                "backend_used": "HF_SPACE_API",
                "space_id": self.vault.space_id,
                "i2i_strategy": metrics_obj.get("i2i_strategy", "init_img_denoise" if use_init_img else "qwen_vl_ref_edit"),
                "reference_image_path": str(reference_image_path),
                "output_path": str(output_path),
                "width": int(actual_w),
                "height": int(actual_h),
                "steps": int(steps),
                "cfg_scale": float(cfg_scale),
                "strength": float(strength),
                "seed": int(seed),
                "prompt": edit_prompt.strip(),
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

    def edit_image_vision(
        self,
        *,
        reference_image_path: str | Path,
        edit_prompt: str,
        output_path: str | Path,
        negative_prompt: str = DEFAULT_NEGATIVE_PROMPT,
        width: Optional[int] = None,
        height: Optional[int] = None,
        steps: int = DEFAULT_I2I_STEPS,
        cfg_scale: float = DEFAULT_I2I_CFG_SCALE,
        strength: float = DEFAULT_I2I_STRENGTH,
        use_init_img: bool = False,
        resize_ref_to_output: bool = False,
        seed: Optional[int] = None,
        sampler: str = DEFAULT_I2I_SAMPLER,
        threads: int = DEFAULT_CPU_THREADS,
        backend: Optional[str] = None,
        auto_download_models: bool = True,
        auto_install_sd_cli: bool = False,
    ) -> Dict[str, Any]:
        """Menyunting imej rujukan menggunakan penglihatan Qwen3-VL-8B + mmproj-F16."""
        ref_p = Path(reference_image_path)
        if not ref_p.exists() or not ref_p.is_file():
            raise FileNotFoundError(f"Imej rujukan I2I tidak ditemui: {ref_p}")
        if not edit_prompt or not edit_prompt.strip():
            raise ValueError("Parameter `edit_prompt` tidak boleh kosong.")

        target_w, target_h = self._resolve_dimensions(ref_p, width, height)
        active_seed = int(seed) if seed is not None else random.randint(1, 2_147_483_647)
        out_p = Path(output_path)
        chosen_backend = (backend or self.default_backend).strip().upper()

        if chosen_backend == "AUTO":
            caps = self.get_capabilities()
            chosen_backend = "LOCAL_SD_CLI" if caps["local_sd_cli_ready"] else "HF_SPACE_API"

        with self.vault.acquire_inference_slot(lane="HEAVY", model_tag="qwen_i2i_vision") as queue_meta:
            if chosen_backend == "LOCAL_SD_CLI":
                return self._run_local_sd_cli(
                    reference_image_path=ref_p,
                    edit_prompt=edit_prompt,
                    negative_prompt=negative_prompt,
                    output_path=out_p,
                    width=target_w,
                    height=target_h,
                    steps=steps,
                    cfg_scale=cfg_scale,
                    strength=strength,
                    use_init_img=use_init_img,
                    resize_ref_to_output=resize_ref_to_output,
                    seed=active_seed,
                    sampler=sampler,
                    threads=threads,
                    auto_download_models=auto_download_models,
                    auto_install_sd_cli=auto_install_sd_cli,
                    queue_meta=queue_meta,
                )

            if chosen_backend == "HF_SPACE_API":
                return self._run_hf_space_fifo(
                    reference_image_path=ref_p,
                    edit_prompt=edit_prompt,
                    negative_prompt=negative_prompt,
                    output_path=out_p,
                    width=target_w,
                    height=target_h,
                    steps=steps,
                    cfg_scale=cfg_scale,
                    strength=strength,
                    use_init_img=use_init_img,
                    resize_ref_to_output=resize_ref_to_output,
                    seed=active_seed,
                    sampler=sampler,
                    queue_meta=queue_meta,
                )

        raise ValueError(f"Mod backend tidak sah: '{chosen_backend}'. Pilihan: AUTO, LOCAL_SD_CLI, HF_SPACE_API.")


# [PENANDA FUNGSI: D03_03_SINGLETON_DAN_HELPER_IMPORT]
_DEFAULT_QWEN_I2I: Optional[QwenI2IVisionEditor] = None


def get_qwen_i2i_editor() -> QwenI2IVisionEditor:
    global _DEFAULT_QWEN_I2I
    if _DEFAULT_QWEN_I2I is None:
        _DEFAULT_QWEN_I2I = QwenI2IVisionEditor()
    return _DEFAULT_QWEN_I2I


def qwen_edit_image_vision(
    reference_image_path: str | Path,
    edit_prompt: str,
    output_path: str | Path,
    negative_prompt: str = DEFAULT_NEGATIVE_PROMPT,
    width: Optional[int] = None,
    height: Optional[int] = None,
    steps: int = DEFAULT_I2I_STEPS,
    cfg_scale: float = DEFAULT_I2I_CFG_SCALE,
    strength: float = DEFAULT_I2I_STRENGTH,
    use_init_img: bool = False,
    seed: Optional[int] = None,
    backend: str = "AUTO",
) -> Dict[str, Any]:
    return get_qwen_i2i_editor().edit_image_vision(
        reference_image_path=reference_image_path,
        edit_prompt=edit_prompt,
        output_path=output_path,
        negative_prompt=negative_prompt,
        width=width,
        height=height,
        steps=steps,
        cfg_scale=cfg_scale,
        strength=strength,
        use_init_img=use_init_img,
        seed=seed,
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

QwenI2IVisionEditor.edit_image_vision = _wrap_timed_step(QwenI2IVisionEditor.edit_image_vision, "D03-I2I")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="D03: Enjin Penyuntingan Imej Vision I2I Qwen3-VL")
    parser.add_argument("--dry-run", action="store_true", help="Papar status keupayaan I2I Vision tanpa menjana imej.")
    args = parser.parse_args()
    print(json.dumps(get_qwen_i2i_editor().get_capabilities(), indent=2, ensure_ascii=False))
