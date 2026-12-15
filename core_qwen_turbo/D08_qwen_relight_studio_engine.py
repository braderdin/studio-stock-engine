#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE - STUDIO PENUKARAN PENCAHAYAAN I2I QWEN (D08)
# LOKASI: /home/braderdin/studio-stock-engine/core_qwen_turbo/D08_qwen_relight_studio_engine.py
# MODEL : qwen-image-2.1-turbo-Q4_K_M.gguf + Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf +
#         qwen_image_2.1_vae_bf16.safetensors + mmproj-F16.gguf +
#         - `RELIGHT_2509` -> Qwen-Edit-Relight.safetensors (~225.2 MB)
#         - `RELIGHT_2511` -> qwenimage-2511-lora-relight-epoch-2.safetensors (~450.2 MB)
#
# RUJUKAN SPESIFIKASI & POLISI TANPA KUOTA (ZERO-QUOTA):
# - Tujuan Utama       : Mengubah suasana dan arah pencahayaan gambar sedia ada
#                        (contoh: siang ke golden hour, cahaya studio lembut, rim light,
#                        atau suasana neon) sambil mengekalkan struktur subjek asal.
# - Pratetap Suasana   : Menyediakan pratetap siap guna (`GOLDEN_HOUR`, `STUDIO_SOFT`,
#                        `DRAMATIC_RIM`, `MORNING_SUNLIGHT`, `NEON_NIGHT`).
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

# [PENANDA FUNGSI: D08_01_TETAPAN_LALAI_DAN_PRATETAP_RELIGHT]
RELIGHT_VARIANTS: Dict[str, Dict[str, str]] = {
    "RELIGHT_2509": {
        "model_key": "lora_relight_2509",
        "filename": "Qwen-Edit-Relight.safetensors",
        "trigger": "relight scene with balanced directional lighting",
    },
    "RELIGHT_2511": {
        "model_key": "lora_relight_2511",
        "filename": "qwenimage-2511-lora-relight-epoch-2.safetensors",
        "trigger": "cinematic relight, natural soft shadows",
    },
}

RELIGHT_LIGHTING_PRESETS: Dict[str, str] = {
    "GOLDEN_HOUR": "warm golden hour sunlight from the side, long soft shadows, rich amber highlights",
    "STUDIO_SOFT": "clean softbox commercial studio lighting, even diffused illumination, subtle natural shadow",
    "MORNING_SUNLIGHT": "crisp morning window sunlight, fresh airy brightness, soft natural bounce light",
    "DRAMATIC_RIM": "dramatic warm rim lighting with deep moody contrast and soft key light",
    "NEON_NIGHT": "ambient twilight blue and magenta neon reflections, atmospheric evening glow",
}

DEFAULT_RELIGHT_VARIANT = "RELIGHT_2511"
DEFAULT_RELIGHT_STEPS: int = 8
DEFAULT_RELIGHT_CFG_SCALE: float = 1.0
DEFAULT_RELIGHT_LORA_WEIGHT: float = 0.85
DEFAULT_RELIGHT_STRENGTH: float = 0.60
DEFAULT_RELIGHT_SAMPLER: str = "euler"
DEFAULT_CPU_THREADS: int = int(os.getenv("SSE_SD_THREADS", str(min(16, max(4, os.cpu_count() or 4)))))

DEFAULT_RELIGHT_NEGATIVE: str = (
    "overexposed, blown highlights, flat harsh flash, distorted subject, changed identity, "
    "blurry, watermark, signature, jpeg artifacts"
)


# [PENANDA FUNGSI: D08_02_KELAS_ENJIN_RELIGHT_STUDIO]
class QwenRelightStudioEngine:
    """Enjin penukaran arah & suasana pencahayaan I2I berasaskan Relight LoRA."""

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
        base_ok = bool(sd_bin and denoiser and llm_te and vae and mmproj)

        variants_status: Dict[str, Any] = {}
        for v_key, spec in RELIGHT_VARIANTS.items():
            lp = self.vault.find_local_model(spec["model_key"])
            variants_status[v_key] = {
                "filename": spec["filename"],
                "cached": lp is not None,
                "local_ready": bool(base_ok and lp is not None),
            }

        return {
            "module": "D08_qwen_relight_studio_engine",
            "default_variant": DEFAULT_RELIGHT_VARIANT,
            "default_backend": self.default_backend,
            "variants": variants_status,
            "lighting_presets": list(RELIGHT_LIGHTING_PRESETS.keys()),
            "hf_space_id": self.vault.space_id,
            "hf_token_configured": bool(self.vault.hf_token),
            "default_lora_weight": DEFAULT_RELIGHT_LORA_WEIGHT,
        }

    def relight_image(
        self,
        *,
        reference_image_path: str | Path,
        output_path: str | Path,
        lighting_prompt: str = "",
        lighting_preset: Optional[str] = "GOLDEN_HOUR",
        relight_variant: str = DEFAULT_RELIGHT_VARIANT,
        negative_prompt: str = DEFAULT_RELIGHT_NEGATIVE,
        width: Optional[int] = None,
        height: Optional[int] = None,
        steps: int = DEFAULT_RELIGHT_STEPS,
        cfg_scale: float = DEFAULT_RELIGHT_CFG_SCALE,
        lora_weight: float = DEFAULT_RELIGHT_LORA_WEIGHT,
        strength: float = DEFAULT_RELIGHT_STRENGTH,
        use_init_img: bool = False,
        seed: Optional[int] = None,
        sampler: str = DEFAULT_RELIGHT_SAMPLER,
        threads: int = DEFAULT_CPU_THREADS,
        backend: Optional[str] = None,
        auto_download_models: bool = True,
        auto_install_sd_cli: bool = False,
    ) -> Dict[str, Any]:
        """Menukar suasana pencahayaan gambar rujukan menggunakan Qwen Relight LoRA."""
        ref_p = Path(reference_image_path)
        if not ref_p.exists() or not ref_p.is_file():
            raise FileNotFoundError(f"Imej rujukan relight tidak ditemui: {ref_p}")

        norm_var = relight_variant.strip().upper()
        if norm_var not in RELIGHT_VARIANTS:
            raise ValueError(f"Varian relight tidak sah: '{relight_variant}'. Pilihan: {list(RELIGHT_VARIANTS.keys())}")

        preset_desc = ""
        if lighting_preset:
            p_key = lighting_preset.strip().upper()
            preset_desc = RELIGHT_LIGHTING_PRESETS.get(p_key, lighting_preset.strip())

        combined_light = ", ".join(part for part in (lighting_prompt.strip(), preset_desc) if part).strip()
        if not combined_light:
            combined_light = RELIGHT_LIGHTING_PRESETS["GOLDEN_HOUR"]

        var_spec = RELIGHT_VARIANTS[norm_var]
        trig = var_spec["trigger"]
        full_prompt = combined_light if trig.lower() in combined_light.lower() else f"{combined_light}, {trig}"

        target_w, target_h = self._resolve_dimensions(ref_p, width, height)
        active_seed = int(seed) if seed is not None else random.randint(1, 2_147_483_647)
        out_p = Path(output_path)

        caps = self.get_capabilities()
        var_cap = caps["variants"][norm_var]
        chosen_backend = (backend or self.default_backend).strip().upper()
        if chosen_backend == "AUTO":
            chosen_backend = "LOCAL_SD_CLI" if var_cap["local_ready"] else "HF_SPACE_API"

        with self.vault.acquire_inference_slot(lane="HEAVY", model_tag=f"qwen_{norm_var.lower()}") as queue_meta:
            if chosen_backend == "LOCAL_SD_CLI":
                return self._execute_local(
                    variant_key=norm_var,
                    var_spec=var_spec,
                    ref_p=ref_p,
                    full_prompt=full_prompt,
                    negative_prompt=negative_prompt.strip(),
                    output_path=out_p,
                    width=target_w,
                    height=target_h,
                    steps=steps,
                    cfg_scale=cfg_scale,
                    lora_weight=lora_weight,
                    strength=strength,
                    use_init_img=use_init_img,
                    seed=active_seed,
                    sampler=sampler,
                    threads=threads,
                    auto_download_models=auto_download_models,
                    auto_install_sd_cli=auto_install_sd_cli,
                    queue_meta=queue_meta,
                )

            if chosen_backend == "HF_SPACE_API":
                return self._execute_hf_space(
                    variant_key=norm_var,
                    var_spec=var_spec,
                    ref_p=ref_p,
                    full_prompt=full_prompt,
                    negative_prompt=negative_prompt.strip(),
                    output_path=out_p,
                    width=target_w,
                    height=target_h,
                    steps=steps,
                    cfg_scale=cfg_scale,
                    lora_weight=lora_weight,
                    strength=strength,
                    use_init_img=use_init_img,
                    seed=active_seed,
                    sampler=sampler,
                    queue_meta=queue_meta,
                )

        raise ValueError(f"Mod backend tidak sah: '{chosen_backend}'.")

    def _execute_local(
        self,
        *,
        variant_key: str,
        var_spec: Dict[str, str],
        ref_p: Path,
        full_prompt: str,
        negative_prompt: str,
        output_path: Path,
        width: int,
        height: int,
        steps: int,
        cfg_scale: float,
        lora_weight: float,
        strength: float,
        use_init_img: bool,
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

        lora_mkey = var_spec["model_key"]
        resolved: Dict[str, str] = {}
        for k in ("denoiser_qwen", "llm_qwen3_vl", "vae_qwen21", "mmproj_qwen_vl", lora_mkey):
            res = self.vault.ensure_model(k, auto_download=auto_download_models)
            if not res["ok"] or not res.get("path"):
                return {"ok": False, "backend_used": "LOCAL_SD_CLI", "error": f"Gagal muat {k}: {res.get('error')}"}
            resolved[k] = str(res["path"])

        lora_path_obj = Path(resolved[lora_mkey])
        lora_tag = f"<lora:{lora_path_obj.stem}:{float(lora_weight):.2f}>"
        final_prompt = full_prompt if f"<lora:{lora_path_obj.stem}" in full_prompt else f"{full_prompt}, {lora_tag}"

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
        if "--llm_vision" in help_txt:
            cmd.extend(["--llm_vision", resolved["mmproj_qwen_vl"]])
        if "--sampling-method" in help_txt and sampler:
            cmd.extend(["--sampling-method", sampler])

        if use_init_img:
            init_flag = "--init-img" if "--init-img" in help_txt else "-i"
            cmd.extend([init_flag, str(ref_p), "--strength", f"{float(strength):.2f}"])
        else:
            cmd.extend(["-r", str(ref_p)])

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
                    "error": f"sd-cli Relight gagal (rc={proc.returncode}): {err_tail}",
                }

            sha256_hex, file_size = self._compute_sha256_and_size(output_path)
            return {
                "ok": True,
                "backend_used": "LOCAL_SD_CLI",
                "relight_variant": variant_key,
                "lora_used": var_spec["filename"],
                "lora_weight": float(lora_weight),
                "reference_image_path": str(ref_p),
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
        variant_key: str,
        var_spec: Dict[str, str],
        ref_p: Path,
        full_prompt: str,
        negative_prompt: str,
        output_path: Path,
        width: int,
        height: int,
        steps: int,
        cfg_scale: float,
        lora_weight: float,
        strength: float,
        use_init_img: bool,
        seed: int,
        sampler: str,
        queue_meta: Dict[str, Any],
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        try:
            client = self.vault.create_space_client()
            ref_b64 = base64.b64encode(ref_p.read_bytes()).decode("utf-8")
            payload: Dict[str, Any] = {
                "task": f"QWEN_{variant_key}",
                "mode": "I2I",
                "prompt": full_prompt,
                "negative_prompt": negative_prompt,
                "reference_image_b64": ref_b64,
                "init_image_b64": ref_b64,
                "width": int(width),
                "height": int(height),
                "steps": int(steps),
                "cfg_scale": float(cfg_scale),
                "strength": float(strength),
                "use_init_img": bool(use_init_img),
                "sampling_method": sampler,
                "lora_enabled": True,
                "lora_key": variant_key,
                "lora_name": var_spec["filename"],
                "lora_weight": float(lora_weight),
                "seed": int(seed),
            }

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
                        "error": f"HF Space Relight Error: {json.dumps(raw_result, ensure_ascii=False)}",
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
                    "error": f"HF Space respons Relight tidak sah: {str(raw_result)[:400]}",
                }

            with Image.open(output_path) as im:
                actual_w, actual_h = im.size
            sha256_hex, file_size = self._compute_sha256_and_size(output_path)

            return {
                "ok": True,
                "backend_used": "HF_SPACE_API",
                "space_id": self.vault.space_id,
                "relight_variant": variant_key,
                "lora_used": var_spec["filename"],
                "lora_weight": float(lora_weight),
                "reference_image_path": str(ref_p),
                "output_path": str(output_path),
                "width": int(actual_w),
                "height": int(actual_h),
                "seed": int(seed),
                "prompt": full_prompt,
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


# [PENANDA FUNGSI: D08_03_SINGLETON_DAN_HELPER_IMPORT]
_DEFAULT_RELIGHT_ENGINE: Optional[QwenRelightStudioEngine] = None


def get_qwen_relight_engine() -> QwenRelightStudioEngine:
    global _DEFAULT_RELIGHT_ENGINE
    if _DEFAULT_RELIGHT_ENGINE is None:
        _DEFAULT_RELIGHT_ENGINE = QwenRelightStudioEngine()
    return _DEFAULT_RELIGHT_ENGINE


def qwen_relight_image(
    reference_image_path: str | Path,
    output_path: str | Path,
    lighting_prompt: str = "",
    lighting_preset: Optional[str] = "GOLDEN_HOUR",
    relight_variant: str = DEFAULT_RELIGHT_VARIANT,
    lora_weight: float = DEFAULT_RELIGHT_LORA_WEIGHT,
    seed: Optional[int] = None,
    backend: str = "AUTO",
) -> Dict[str, Any]:
    return get_qwen_relight_engine().relight_image(
        reference_image_path=reference_image_path,
        output_path=output_path,
        lighting_prompt=lighting_prompt,
        lighting_preset=lighting_preset,
        relight_variant=relight_variant,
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

QwenRelightStudioEngine.relight_image = _wrap_timed_step(QwenRelightStudioEngine.relight_image, "D08-RELIGHT")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="D08: Studio Penukaran Pencahayaan I2I Qwen Relight")
    parser.add_argument("--dry-run", action="store_true", help="Papar status keupayaan Relight Studio Engine.")
    args = parser.parse_args()
    print(json.dumps(get_qwen_relight_engine().get_capabilities(), indent=2, ensure_ascii=False))
