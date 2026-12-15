#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE - STUDIO POTRET HIPER-REALISTIK QWEN (D05)
# LOKASI: /home/braderdin/studio-stock-engine/core_qwen_turbo/D05_qwen_hyper_portrait_engine.py
# MODEL : qwen-image-2.1-turbo-Q4_K_M.gguf + Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf +
#         qwen_image_2.1_vae_bf16.safetensors +
#         qwenImage-2511-hyper-realistic-portrait-HRP_20.safetensors (~225.2 MB)
#
# RUJUKAN SPESIFIKASI & POLISI TANPA KUOTA (ZERO-QUOTA):
# - Tujuan Utama       : Menghasilkan potret komersial, gaya hidup, & pencahayaan
#                        studio semula jadi dengan tekstur kulit terperinci
#                        untuk pasaran mikrostok.
# - Sokongan Dwi-Mod   : Menyokong kedua-dua T2I (`init_image_path=None`) dan
#                        I2I penyempurnaan potret (`init_image_path=Path(...)`).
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

# [PENANDA FUNGSI: D05_01_TETAPAN_LALAI_HYPER_PORTRAIT_LORA]
PORTRAIT_LORA_KEY = "HYPER_PORTRAIT"
PORTRAIT_MODEL_KEY = "lora_hyper_portrait"
PORTRAIT_FILENAME = "qwenImage-2511-hyper-realistic-portrait-HRP_20.safetensors"
PORTRAIT_TRIGGER = "hyper realistic portrait, natural skin texture, studio lighting"

DEFAULT_PORTRAIT_WIDTH: int = 768
DEFAULT_PORTRAIT_HEIGHT: int = 960
DEFAULT_PORTRAIT_STEPS: int = 8
DEFAULT_PORTRAIT_CFG_SCALE: float = 1.0
DEFAULT_PORTRAIT_LORA_WEIGHT: float = 0.85
DEFAULT_PORTRAIT_STRENGTH: float = 0.60
DEFAULT_PORTRAIT_SAMPLER: str = "euler"
DEFAULT_CPU_THREADS: int = int(os.getenv("SSE_SD_THREADS", str(min(16, max(4, os.cpu_count() or 4)))))

DEFAULT_PORTRAIT_PROMPT_SUFFIX: str = (
    "hyper realistic portrait, natural skin texture, studio lighting, 85mm portrait lens, "
    "sharp eye focus, soft catchlight, authentic editorial photography"
)
DEFAULT_PORTRAIT_NEGATIVE: str = (
    "plastic skin, airbrushed, waxy face, 3d render, cgi, cartoon, anime, deformed eyes, "
    "extra fingers, mutated hands, blurry, watermark, signature"
)


# [PENANDA FUNGSI: D05_02_KELAS_ENJIN_HYPER_PORTRAIT]
class QwenHyperPortraitEngine:
    """Studio potret hiper-realistik berasaskan HRP_20.safetensors."""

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

    def get_capabilities(self) -> Dict[str, Any]:
        sd_bin = self.vault.find_sd_cli_binary()
        denoiser = self.vault.find_local_model("denoiser_qwen")
        llm_te = self.vault.find_local_model("llm_qwen3_vl")
        vae = self.vault.find_local_model("vae_qwen21")
        lora = self.vault.find_local_model(PORTRAIT_MODEL_KEY)
        local_ready = bool(sd_bin and denoiser and llm_te and vae and lora)

        return {
            "module": "D05_qwen_hyper_portrait_engine",
            "lora_key": PORTRAIT_LORA_KEY,
            "lora_filename": PORTRAIT_FILENAME,
            "default_backend": self.default_backend,
            "local_sd_cli_ready": local_ready,
            "lora_cached": str(lora) if lora else None,
            "hf_space_id": self.vault.space_id,
            "hf_token_configured": bool(self.vault.hf_token),
            "default_resolution": f"{DEFAULT_PORTRAIT_WIDTH}x{DEFAULT_PORTRAIT_HEIGHT}",
            "default_lora_weight": DEFAULT_PORTRAIT_LORA_WEIGHT,
            "default_steps": DEFAULT_PORTRAIT_STEPS,
            "default_cfg_scale": DEFAULT_PORTRAIT_CFG_SCALE,
        }

    def generate_hyper_portrait(
        self,
        *,
        prompt: str,
        output_path: str | Path,
        init_image_path: Optional[str | Path] = None,
        negative_prompt: str = DEFAULT_PORTRAIT_NEGATIVE,
        width: Optional[int] = None,
        height: Optional[int] = None,
        steps: int = DEFAULT_PORTRAIT_STEPS,
        cfg_scale: float = DEFAULT_PORTRAIT_CFG_SCALE,
        lora_weight: float = DEFAULT_PORTRAIT_LORA_WEIGHT,
        strength: float = DEFAULT_PORTRAIT_STRENGTH,
        apply_portrait_enhancers: bool = True,
        seed: Optional[int] = None,
        sampler: str = DEFAULT_PORTRAIT_SAMPLER,
        threads: int = DEFAULT_CPU_THREADS,
        backend: Optional[str] = None,
        auto_download_models: bool = True,
        auto_install_sd_cli: bool = False,
    ) -> Dict[str, Any]:
        """Menjana atau menyempurnakan potret hiper-realistik menggunakan HRP_20."""
        if not prompt or not prompt.strip():
            raise ValueError("Parameter `prompt` tidak boleh kosong.")

        src_img: Optional[Path] = Path(init_image_path) if init_image_path is not None else None
        if src_img is not None and (not src_img.exists() or not src_img.is_file()):
            raise FileNotFoundError(f"Imej rujukan I2I tidak ditemui: {src_img}")

        if width and height and width > 0 and height > 0:
            target_w, target_h = int(width), int(height)
        elif src_img is not None:
            with Image.open(src_img) as im:
                ow, oh = im.size
            scale = min(1.0, 960.0 / max(1, max(ow, oh)))
            target_w = max(256, (int(round(ow * scale)) // 16) * 16)
            target_h = max(256, (int(round(oh * scale)) // 16) * 16)
        else:
            target_w, target_h = DEFAULT_PORTRAIT_WIDTH, DEFAULT_PORTRAIT_HEIGHT

        active_seed = int(seed) if seed is not None else random.randint(1, 2_147_483_647)
        out_p = Path(output_path)

        styled_prompt = prompt.strip()
        if "hyper realistic portrait" not in styled_prompt.lower():
            styled_prompt = f"{styled_prompt}, {PORTRAIT_TRIGGER}"
        if apply_portrait_enhancers and "85mm portrait lens" not in styled_prompt.lower():
            styled_prompt = f"{styled_prompt}, {DEFAULT_PORTRAIT_PROMPT_SUFFIX}"

        chosen_backend = (backend or self.default_backend).strip().upper()
        if chosen_backend == "AUTO":
            caps = self.get_capabilities()
            chosen_backend = "LOCAL_SD_CLI" if caps["local_sd_cli_ready"] else "HF_SPACE_API"

        mode_label = "I2I" if src_img is not None else "T2I"

        with self.vault.acquire_inference_slot(lane="HEAVY", model_tag="qwen_hyper_portrait") as queue_meta:
            if chosen_backend == "LOCAL_SD_CLI":
                return self._execute_local(
                    mode_label=mode_label,
                    src_img=src_img,
                    styled_prompt=styled_prompt,
                    negative_prompt=negative_prompt.strip(),
                    output_path=out_p,
                    width=target_w,
                    height=target_h,
                    steps=steps,
                    cfg_scale=cfg_scale,
                    lora_weight=lora_weight,
                    strength=strength,
                    seed=active_seed,
                    sampler=sampler,
                    threads=threads,
                    auto_download_models=auto_download_models,
                    auto_install_sd_cli=auto_install_sd_cli,
                    queue_meta=queue_meta,
                )

            if chosen_backend == "HF_SPACE_API":
                return self._execute_hf_space(
                    mode_label=mode_label,
                    src_img=src_img,
                    styled_prompt=styled_prompt,
                    negative_prompt=negative_prompt.strip(),
                    output_path=out_p,
                    width=target_w,
                    height=target_h,
                    steps=steps,
                    cfg_scale=cfg_scale,
                    lora_weight=lora_weight,
                    strength=strength,
                    seed=active_seed,
                    sampler=sampler,
                    queue_meta=queue_meta,
                )

        raise ValueError(f"Mod backend tidak sah: '{chosen_backend}'.")

    def _execute_local(
        self,
        *,
        mode_label: str,
        src_img: Optional[Path],
        styled_prompt: str,
        negative_prompt: str,
        output_path: Path,
        width: int,
        height: int,
        steps: int,
        cfg_scale: float,
        lora_weight: float,
        strength: float,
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

        req_keys = ["denoiser_qwen", "llm_qwen3_vl", "vae_qwen21", PORTRAIT_MODEL_KEY]
        if src_img is not None:
            req_keys.append("mmproj_qwen_vl")

        resolved: Dict[str, str] = {}
        for k in req_keys:
            res = self.vault.ensure_model(k, auto_download=auto_download_models)
            if not res["ok"] or not res.get("path"):
                return {"ok": False, "backend_used": "LOCAL_SD_CLI", "error": f"Gagal muat {k}: {res.get('error')}"}
            resolved[k] = str(res["path"])

        lora_path_obj = Path(resolved[PORTRAIT_MODEL_KEY])
        lora_tag = f"<lora:{lora_path_obj.stem}:{float(lora_weight):.2f}>"
        final_prompt = styled_prompt if f"<lora:{lora_path_obj.stem}" in styled_prompt else f"{styled_prompt}, {lora_tag}"

        output_path.parent.mkdir(parents=True, exist_ok=True)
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
            final_prompt,
            "-n",
            negative_prompt,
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
        if "--lora-model-dir" in help_txt:
            cmd.extend(["--lora-model-dir", str(lora_path_obj.parent)])
        if "--sampling-method" in help_txt and sampler:
            cmd.extend(["--sampling-method", sampler])

        if src_img is not None:
            if "--llm_vision" in help_txt and "mmproj_qwen_vl" in resolved:
                cmd.extend(["--llm_vision", resolved["mmproj_qwen_vl"]])
            cmd.extend(["-r", str(src_img)])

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
                    "error": f"sd-cli Hyper Portrait gagal (rc={proc.returncode}): {err_tail}",
                }

            sha256_hex, file_size = self._compute_sha256_and_size(output_path)
            return {
                "ok": True,
                "backend_used": "LOCAL_SD_CLI",
                "mode": mode_label,
                "lora_used": PORTRAIT_FILENAME,
                "lora_weight": float(lora_weight),
                "output_path": str(output_path),
                "width": int(width),
                "height": int(height),
                "seed": int(seed),
                "prompt": final_prompt,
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

    def _execute_hf_space(
        self,
        *,
        mode_label: str,
        src_img: Optional[Path],
        styled_prompt: str,
        negative_prompt: str,
        output_path: Path,
        width: int,
        height: int,
        steps: int,
        cfg_scale: float,
        lora_weight: float,
        strength: float,
        seed: int,
        sampler: str,
        queue_meta: Dict[str, Any],
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        try:
            client = self.vault.create_space_client()
            payload: Dict[str, Any] = {
                "task": f"QWEN_PORTRAIT_{mode_label}",
                "mode": mode_label,
                "prompt": styled_prompt,
                "negative_prompt": negative_prompt,
                "width": int(width),
                "height": int(height),
                "steps": int(steps),
                "cfg_scale": float(cfg_scale),
                "sampling_method": sampler,
                "lora_enabled": True,
                "lora_key": PORTRAIT_LORA_KEY,
                "lora_name": PORTRAIT_FILENAME,
                "lora_weight": float(lora_weight),
                "seed": int(seed),
            }
            if src_img is not None:
                ref_b64 = base64.b64encode(src_img.read_bytes()).decode("utf-8")
                payload["reference_image_b64"] = ref_b64
                payload["init_image_b64"] = ref_b64
                payload["strength"] = float(strength)

            raw_result = client.predict(json.dumps(payload, ensure_ascii=False), api_name="/generate_qwen_turbo")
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
                        "error": f"HF Space Hyper Portrait Error: {json.dumps(raw_result, ensure_ascii=False)}",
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
                    "error": f"HF Space respons Hyper Portrait tidak sah: {str(raw_result)[:400]}",
                }

            with Image.open(output_path) as im:
                actual_w, actual_h = im.size
            sha256_hex, file_size = self._compute_sha256_and_size(output_path)

            return {
                "ok": True,
                "backend_used": "HF_SPACE_API",
                "space_id": self.vault.space_id,
                "mode": mode_label,
                "lora_used": PORTRAIT_FILENAME,
                "lora_weight": float(lora_weight),
                "output_path": str(output_path),
                "width": int(actual_w),
                "height": int(actual_h),
                "seed": int(seed),
                "prompt": styled_prompt,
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


# [PENANDA FUNGSI: D05_03_SINGLETON_DAN_HELPER_IMPORT]
_DEFAULT_PORTRAIT_ENGINE: Optional[QwenHyperPortraitEngine] = None


def get_qwen_portrait_engine() -> QwenHyperPortraitEngine:
    global _DEFAULT_PORTRAIT_ENGINE
    if _DEFAULT_PORTRAIT_ENGINE is None:
        _DEFAULT_PORTRAIT_ENGINE = QwenHyperPortraitEngine()
    return _DEFAULT_PORTRAIT_ENGINE


def qwen_generate_hyper_portrait(
    prompt: str,
    output_path: str | Path,
    init_image_path: Optional[str | Path] = None,
    width: Optional[int] = None,
    height: Optional[int] = None,
    lora_weight: float = DEFAULT_PORTRAIT_LORA_WEIGHT,
    seed: Optional[int] = None,
    backend: str = "AUTO",
) -> Dict[str, Any]:
    return get_qwen_portrait_engine().generate_hyper_portrait(
        prompt=prompt,
        output_path=output_path,
        init_image_path=init_image_path,
        width=width,
        height=height,
        lora_weight=lora_weight,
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

QwenHyperPortraitEngine.generate_hyper_portrait = _wrap_timed_step(QwenHyperPortraitEngine.generate_hyper_portrait, "D05-PORTRAIT")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="D05: Studio Potret Hiper-Realistik (HRP_20)")
    parser.add_argument("--dry-run", action="store_true", help="Papar status keupayaan Hyper Portrait Engine.")
    args = parser.parse_args()
    print(json.dumps(get_qwen_portrait_engine().get_capabilities(), indent=2, ensure_ascii=False))
