#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE - STUDIO MULTI-LORA GAYA ILUSTRASI (A11)
# LOKASI: /home/braderdin/studio-stock-engine/core/A11_flux_style_lora_studio.py
# MODEL : flux-2-klein-4b-Q4_K_M.gguf + flux2-vae.safetensors +
#         Qwen3-4B-Q4_K_M.gguf (--llm) + Multi-LoRA Vault:
#         - `COMIC`     -> itslenoid__flux2-klein-4b__comic-illustration-lora.safetensors
#         - `PIXEL_ART` -> adirik__flux2-klein-4B__pixelart_lora.safetensors
#         - `CONSIST`   -> xocialize__f2k_4B_consist_20260314.safetensors
#         - `POSE`      -> xocialize__refcontrol-pose-klein-4b.safetensors
#
# RUJUKAN SPESIFIKASI & POLISI TANPA KUOTA (ZERO-QUOTA):
# - Menyokong kedua-dua aliran **T2I** (`init_image_path=None`) dan **I2I**
#   (`init_image_path=Path(...)`) dengan penalaan gaya automatik untuk
#   pasaran ilustrasi komersial.
# - Kawalan RAM: Menggunakan `vault.acquire_inference_slot(lane="HEAVY")` supaya
#   selamat di bawah had 16 GB RAM walaupun banyak workflow berjalan serentak.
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

PROJECT_ROOT = Path("/home/braderdin/studio-stock-engine")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.A06_hf_vault_cache_manager import get_vault_manager

# [PENANDA FUNGSI: A11_01_PROFIL_GAYA_MULTI_LORA]
STYLE_LORA_PRESETS: Dict[str, Dict[str, Any]] = {
    "COMIC": {
        "model_key": "lora_comic",
        "filename": "itslenoid__flux2-klein-4b__comic-illustration-lora.safetensors",
        "default_lora_strength": 0.85,
        "default_denoise_strength": 0.65,
        "prompt_prefix": "comic book illustration style, clean ink linework, expressive cel shading",
        "negative_extra": "3d render, raw photograph, blurry lines, muddy colors",
    },
    "PIXEL_ART": {
        "model_key": "lora_pixelart",
        "filename": "adirik__flux2-klein-4B__pixelart_lora.safetensors",
        "default_lora_strength": 0.88,
        "default_denoise_strength": 0.68,
        "prompt_prefix": "pixel art style, crisp retro 16-bit pixel grid, clean dithering, vibrant palette",
        "negative_extra": "smooth gradient, blurry, anti-aliased photo, 3d realistic",
    },
    "CONSIST": {
        "model_key": "lora_consist",
        "filename": "xocialize__f2k_4B_consist_20260314.safetensors",
        "default_lora_strength": 0.85,
        "default_denoise_strength": 0.55,
        "prompt_prefix": "",
        "negative_extra": "",
    },
    "POSE": {
        "model_key": "lora_pose_refcontrol",
        "filename": "xocialize__refcontrol-pose-klein-4b.safetensors",
        "default_lora_strength": 0.85,
        "default_denoise_strength": 0.62,
        "prompt_prefix": "",
        "negative_extra": "",
    },
}

DEFAULT_STUDIO_WIDTH: int = 768
DEFAULT_STUDIO_HEIGHT: int = 1024
DEFAULT_STUDIO_STEPS: int = 4
DEFAULT_STUDIO_CFG_SCALE: float = 1.0
DEFAULT_STUDIO_SAMPLER: str = "euler"
DEFAULT_CPU_THREADS: int = int(os.getenv("SSE_SD_THREADS", str(min(8, max(4, os.cpu_count() or 4)))))

BASE_NEGATIVE_PROMPT: str = (
    "blurry, low quality, distorted anatomy, extra fingers, watermark, signature, "
    "text overlay, jpeg artifacts, deformed"
)


# [PENANDA FUNGSI: A11_02_KELAS_STUDIO_MULTI_LORA]
class FluxStyleLoRAStudio:
    """Studio penjanaan imej bergaya (Comic, Pixel Art, Consist, Pose) T2I & I2I."""

    def __init__(self, default_backend: str = "AUTO") -> None:
        self.vault = get_vault_manager()
        self.default_backend = default_backend.strip().upper()
        self._sd_help_cache: Optional[str] = None

    def _get_sd_cli_help(self, sd_bin: Path) -> str:
        if self._sd_help_cache is not None:
            return self._sd_help_cache
        try:
            proc = subprocess.run(
                [str(sd_bin), "--help"],
                capture_output=True,
                text=True,
                timeout=10,
            )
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
        """Memulangkan status ketersediaan kesemua profil gaya LoRA dalam Studio."""
        sd_bin = self.vault.find_sd_cli_binary()
        flux_path = self.vault.find_local_model("diffusion_flux")
        vae_path = self.vault.find_local_model("vae_flux2")
        llm_enc_path = self.vault.find_local_model("llm_qwen3")
        base_local_ok = bool(sd_bin and flux_path and vae_path and llm_enc_path)

        styles_status: Dict[str, Any] = {}
        for s_code, spec in STYLE_LORA_PRESETS.items():
            lp = self.vault.find_local_model(str(spec["model_key"]))
            styles_status[s_code] = {
                "filename": spec["filename"],
                "cached": lp is not None,
                "local_ready": bool(base_local_ok and lp is not None),
                "default_lora_strength": spec["default_lora_strength"],
            }

        return {
            "module": "A11_flux_style_lora_studio",
            "default_backend": self.default_backend,
            "hf_space_id": self.vault.space_id,
            "hf_token_configured": bool(self.vault.hf_token),
            "available_styles": styles_status,
        }

    def generate_styled_image(
        self,
        *,
        style_code: str,
        prompt: str,
        output_path: str | Path,
        init_image_path: Optional[str | Path] = None,
        negative_prompt: str = BASE_NEGATIVE_PROMPT,
        width: Optional[int] = None,
        height: Optional[int] = None,
        steps: int = DEFAULT_STUDIO_STEPS,
        cfg_scale: float = DEFAULT_STUDIO_CFG_SCALE,
        denoise_strength: Optional[float] = None,
        lora_strength: Optional[float] = None,
        apply_style_prefix: bool = True,
        seed: Optional[int] = None,
        sampler: str = DEFAULT_STUDIO_SAMPLER,
        threads: int = DEFAULT_CPU_THREADS,
        backend: Optional[str] = None,
        auto_download_models: bool = True,
        auto_install_sd_cli: bool = True,
        use_distributed_lock: bool = False,
    ) -> Dict[str, Any]:
        """
        Menjana imej dengan profil gaya LoRA (`COMIC`, `PIXEL_ART`, `CONSIST`, `POSE`)
        sama ada dalam mod T2I (`init_image_path=None`) atau I2I.
        """
        norm_style = style_code.strip().upper()
        if norm_style not in STYLE_LORA_PRESETS:
            raise ValueError(f"Kod gaya tidak sah: '{style_code}'. Pilihan: {list(STYLE_LORA_PRESETS.keys())}")
        if not prompt or not prompt.strip():
            raise ValueError("Parameter `prompt` tidak boleh kosong.")

        preset = STYLE_LORA_PRESETS[norm_style]
        active_lora_w = float(lora_strength) if lora_strength is not None else float(preset["default_lora_strength"])
        active_denoise = (
            float(denoise_strength)
            if denoise_strength is not None
            else float(preset["default_denoise_strength"])
        )
        active_seed = int(seed) if seed is not None else random.randint(1, 2_147_483_647)

        src_img: Optional[Path] = Path(init_image_path) if init_image_path is not None else None
        if src_img is not None and (not src_img.exists() or not src_img.is_file()):
            raise FileNotFoundError(f"Imej input I2I tidak ditemui: {src_img}")

        if width and height and width > 0 and height > 0:
            target_w, target_h = int(width), int(height)
        elif src_img is not None:
            with Image.open(src_img) as im:
                ow, oh = im.size
            target_w = max(256, (ow // 16) * 16)
            target_h = max(256, (oh // 16) * 16)
        else:
            target_w, target_h = DEFAULT_STUDIO_WIDTH, DEFAULT_STUDIO_HEIGHT

        styled_prompt = prompt.strip()
        prefix = str(preset.get("prompt_prefix") or "").strip()
        if apply_style_prefix and prefix and prefix.lower() not in styled_prompt.lower():
            styled_prompt = f"{prefix}, {styled_prompt}"

        neg_full = negative_prompt.strip()
        neg_extra = str(preset.get("negative_extra") or "").strip()
        if neg_extra:
            neg_full = f"{neg_full}, {neg_extra}"

        caps = self.get_capabilities()
        style_cap = caps["available_styles"][norm_style]
        chosen_backend = (backend or self.default_backend).strip().upper()
        if chosen_backend == "AUTO":
            chosen_backend = "LOCAL_SD_CLI" if style_cap["local_ready"] else "HF_SPACE_API"

        out_p = Path(output_path)
        mode_label = "I2I_STYLE" if src_img is not None else "T2I_STYLE"

        with self.vault.acquire_inference_slot(
            lane="HEAVY",
            model_tag=f"flux2_style_{norm_style.lower()}",
            use_distributed_lock=use_distributed_lock,
        ) as queue_meta:
            if chosen_backend == "LOCAL_SD_CLI":
                return self._execute_local(
                    preset=preset,
                    style_code=norm_style,
                    mode_label=mode_label,
                    src_img=src_img,
                    styled_prompt=styled_prompt,
                    neg_full=neg_full,
                    output_path=out_p,
                    width=target_w,
                    height=target_h,
                    steps=steps,
                    cfg_scale=cfg_scale,
                    denoise_strength=active_denoise,
                    lora_strength=active_lora_w,
                    seed=active_seed,
                    sampler=sampler,
                    threads=threads,
                    auto_download_models=auto_download_models,
                    auto_install_sd_cli=auto_install_sd_cli,
                    queue_meta=queue_meta,
                )

            if chosen_backend == "HF_SPACE_API":
                return self._execute_hf_space(
                    preset=preset,
                    style_code=norm_style,
                    mode_label=mode_label,
                    src_img=src_img,
                    styled_prompt=styled_prompt,
                    neg_full=neg_full,
                    output_path=out_p,
                    width=target_w,
                    height=target_h,
                    steps=steps,
                    cfg_scale=cfg_scale,
                    denoise_strength=active_denoise,
                    lora_strength=active_lora_w,
                    seed=active_seed,
                    queue_meta=queue_meta,
                )

        raise ValueError(f"Mod backend tidak sah: '{chosen_backend}'.")

    def _execute_local(
        self,
        *,
        preset: Dict[str, Any],
        style_code: str,
        mode_label: str,
        src_img: Optional[Path],
        styled_prompt: str,
        neg_full: str,
        output_path: Path,
        width: int,
        height: int,
        steps: int,
        cfg_scale: float,
        denoise_strength: float,
        lora_strength: float,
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

        lora_key = str(preset["model_key"])
        resolved: Dict[str, str] = {}
        for k in ("diffusion_flux", "vae_flux2", "llm_qwen3", lora_key):
            res = self.vault.ensure_model(k, auto_download=auto_download_models)
            if not res["ok"] or not res.get("path"):
                return {"ok": False, "backend_used": "LOCAL_SD_CLI", "error": f"Gagal muat {k}: {res.get('error')}"}
            resolved[k] = str(res["path"])

        lora_path_obj = Path(resolved[lora_key])
        lora_tag = f"<lora:{lora_path_obj.stem}:{float(lora_strength):.2f}>"
        final_prompt = styled_prompt if f"<lora:{lora_path_obj.stem}" in styled_prompt else f"{styled_prompt}, {lora_tag}"

        output_path.parent.mkdir(parents=True, exist_ok=True)
        help_txt = self._get_sd_cli_help(sd_bin)
        model_flag = "--diffusion-model" if "--diffusion-model" in help_txt else "-m"
        llm_flag = "--llm" if "--llm" in help_txt or "--diffusion-model" in help_txt else "--t5xxl"

        cmd: List[str] = [
            str(sd_bin),
            model_flag,
            resolved["diffusion_flux"],
            "--vae",
            resolved["vae_flux2"],
            llm_flag,
            resolved["llm_qwen3"],
            "-p",
            final_prompt,
            "-n",
            neg_full,
            "-W",
            str(int(width)),
            "-H",
            str(int(height)),
            "--steps",
            str(int(steps)),
            "--cfg-scale",
            str(float(cfg_scale)),
            "-s",
            str(int(seed)),
            "-t",
            str(int(threads)),
            "-o",
            str(output_path),
        ]

        if src_img is not None:
            init_flag = "--init-img" if "--init-img" in help_txt else "-i"
            cmd.extend([init_flag, str(src_img), "--strength", str(float(denoise_strength))])
        if "--lora-model-dir" in help_txt:
            cmd.extend(["--lora-model-dir", str(lora_path_obj.parent)])
        if "--sampling-method" in help_txt and sampler:
            cmd.extend(["--sampling-method", sampler])

        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
            elapsed = round(time.perf_counter() - t0, 2)
            if proc.returncode != 0 or not output_path.exists() or output_path.stat().st_size < 1024:
                err_tail = (proc.stderr or proc.stdout or "")[-600:].strip()
                return {
                    "ok": False,
                    "backend_used": "LOCAL_SD_CLI",
                    "elapsed_sec": elapsed,
                    "error": f"sd-cli Style LoRA gagal (rc={proc.returncode}): {err_tail}",
                }

            sha256_hex, file_size = self._compute_sha256_and_size(output_path)
            return {
                "ok": True,
                "backend_used": "LOCAL_SD_CLI",
                "style_code": style_code,
                "generation_mode": mode_label,
                "lora_used": lora_path_obj.name,
                "lora_strength": float(lora_strength),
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
        preset: Dict[str, Any],
        style_code: str,
        mode_label: str,
        src_img: Optional[Path],
        styled_prompt: str,
        neg_full: str,
        output_path: Path,
        width: int,
        height: int,
        steps: int,
        cfg_scale: float,
        denoise_strength: float,
        lora_strength: float,
        seed: int,
        queue_meta: Dict[str, Any],
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        try:
            client = self.vault.create_space_client()
            lora_filename = str(preset["filename"])
            payload: Dict[str, Any] = {
                "task": mode_label,
                "mode": "i2i" if src_img is not None else "t2i",
                "prompt": styled_prompt,
                "negative_prompt": neg_full,
                "width": int(width),
                "height": int(height),
                "steps": int(steps),
                "cfg_scale": float(cfg_scale),
                "lora_enabled": True,
                "use_lora": True,
                "lora_name": lora_filename,
                "lora_filename": lora_filename,
                "lora_strength": float(lora_strength),
                "lora_weight": float(lora_strength),
                "seed": int(seed),
                "upscale_4x": False,
            }

            if src_img is not None:
                ref_b64 = base64.b64encode(src_img.read_bytes()).decode("utf-8")
                payload["reference_image_b64"] = ref_b64
                payload["init_image_b64"] = ref_b64
                payload["image_b64"] = ref_b64
                payload["strength"] = float(denoise_strength)

            raw_result = client.predict(json.dumps(payload, ensure_ascii=False), api_name="/generate_flux")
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
                        "error": f"HF Space Style Studio Error: {json.dumps(raw_result, ensure_ascii=False)}",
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
                    "error": f"HF Space respons Style Studio tidak sah: {str(raw_result)[:400]}",
                }

            sha256_hex, file_size = self._compute_sha256_and_size(output_path)
            return {
                "ok": True,
                "backend_used": "HF_SPACE_API",
                "space_id": self.vault.space_id,
                "style_code": style_code,
                "generation_mode": mode_label,
                "lora_used": lora_filename,
                "lora_strength": float(lora_strength),
                "output_path": str(output_path),
                "width": int(width),
                "height": int(height),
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


# [PENANDA FUNGSI: A11_03_SINGLETON_DAN_HELPER_IMPORT]
_DEFAULT_STYLE_STUDIO: Optional[FluxStyleLoRAStudio] = None


def get_style_lora_studio() -> FluxStyleLoRAStudio:
    global _DEFAULT_STYLE_STUDIO
    if _DEFAULT_STYLE_STUDIO is None:
        _DEFAULT_STYLE_STUDIO = FluxStyleLoRAStudio()
    return _DEFAULT_STYLE_STUDIO


def flux_generate_styled_art(
    style_code: str,
    prompt: str,
    output_path: str | Path,
    init_image_path: Optional[str | Path] = None,
    width: Optional[int] = None,
    height: Optional[int] = None,
    lora_strength: Optional[float] = None,
    seed: Optional[int] = None,
    backend: str = "AUTO",
) -> Dict[str, Any]:
    return get_style_lora_studio().generate_styled_image(
        style_code=style_code,
        prompt=prompt,
        output_path=output_path,
        init_image_path=init_image_path,
        width=width,
        height=height,
        lora_strength=lora_strength,
        seed=seed,
        backend=backend,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="A11: Studio Multi-LoRA Gaya Ilustrasi Flux.2 Klein 4B")
    parser.add_argument("--dry-run", action="store_true", help="Papar status keupayaan Style LoRA Studio.")
    args = parser.parse_args()
    print(json.dumps(get_style_lora_studio().get_capabilities(), indent=2, ensure_ascii=False))
