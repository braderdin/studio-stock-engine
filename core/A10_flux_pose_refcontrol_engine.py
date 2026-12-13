#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE - MODUL TERAS POSE & REFCONTROL LORA (A10)
# LOKASI: /home/braderdin/studio-stock-engine/core/A10_flux_pose_refcontrol_engine.py
# MODEL : flux-2-klein-4b-Q4_K_M.gguf + flux2-vae.safetensors +
#         Qwen3-4B-Q4_K_M.gguf (--llm) +
#         xocialize__refcontrol-pose-klein-4b.safetensors (~88.15 MB)
#
# RUJUKAN SPESIFIKASI & POLISI TANPA KUOTA (ZERO-QUOTA):
# - Tujuan Utama       : Mengekalkan identiti subjek/watak daripada 1 imej
#                        rujukan (`reference_image_path`) sambil mengubah pose,
#                        aksi, sudut kamera, atau latar belakang untuk siri
#                        aset stok komersial.
# - Kawalan RAM        : Menggunakan `vault.acquire_inference_slot(lane="HEAVY")`
#                        supaya tidak bertembung dengan tugas difusi lain (<16GB).
# - Kontrak API Space  : Menghantar 1 argumen `payload_json` (wajib mengandungi
#                        `reference_image_b64` + `lora_name`) ke `/generate_flux`
#                        pada `braderdin007/mini-engine` (FIFO Queue).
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

# [PENANDA FUNGSI: A10_01_TETAPAN_LALAI_POSE_REFCONTROL]
DEFAULT_POSE_STEPS: int = 4
DEFAULT_POSE_CFG_SCALE: float = 1.0
DEFAULT_POSE_DENOISE_STRENGTH: float = 0.62
DEFAULT_POSE_LORA_STRENGTH: float = 0.85
DEFAULT_POSE_SAMPLER: str = "euler"
DEFAULT_CPU_THREADS: int = int(os.getenv("SSE_SD_THREADS", str(min(8, max(4, os.cpu_count() or 4)))))

DEFAULT_NEGATIVE_PROMPT: str = (
    "blurry, low quality, distorted anatomy, extra limbs, extra fingers, mutated hands, "
    "watermark, signature, text overlay, jpeg artifacts, deformed face, duplicate body"
)


# [PENANDA FUNGSI: A10_02_KELAS_ENJIN_POSE_REFCONTROL]
class FluxPoseRefControlEngine:
    """Enjin kawalan pose & rujukan identiti subjek berasaskan Flux.2 Klein 4B."""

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
        aligned_w = max(256, (orig_w // 16) * 16)
        aligned_h = max(256, (orig_h // 16) * 16)
        return (int(width) if width else aligned_w), (int(height) if height else aligned_h)

    def get_capabilities(self) -> Dict[str, Any]:
        """Memulangkan ringkasan ketersediaan backend Pose RefControl LoRA."""
        sd_bin = self.vault.find_sd_cli_binary()
        flux_path = self.vault.find_local_model("diffusion_flux")
        vae_path = self.vault.find_local_model("vae_flux2")
        llm_enc_path = self.vault.find_local_model("llm_qwen3")
        pose_lora_path = self.vault.find_local_model("lora_pose_refcontrol")
        local_ready = bool(sd_bin and flux_path and vae_path and llm_enc_path and pose_lora_path)

        return {
            "module": "A10_flux_pose_refcontrol_engine",
            "default_backend": self.default_backend,
            "local_sd_cli_ready": local_ready,
            "sd_cli_binary": str(sd_bin) if sd_bin else None,
            "flux_model_cached": str(flux_path) if flux_path else None,
            "vae_model_cached": str(vae_path) if vae_path else None,
            "llm_text_encoder_cached": str(llm_enc_path) if llm_enc_path else None,
            "pose_lora_cached": str(pose_lora_path) if pose_lora_path else None,
            "hf_space_id": self.vault.space_id,
            "hf_token_configured": bool(self.vault.hf_token),
            "default_denoise_strength": DEFAULT_POSE_DENOISE_STRENGTH,
            "default_lora_strength": DEFAULT_POSE_LORA_STRENGTH,
        }

    def _run_local_sd_cli(
        self,
        *,
        reference_image_path: Path,
        pose_prompt: str,
        negative_prompt: str,
        output_path: Path,
        width: int,
        height: int,
        steps: int,
        cfg_scale: float,
        strength: float,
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
            return {
                "ok": False,
                "backend_used": "LOCAL_SD_CLI",
                "error": bin_info.get("error") or "Binari sd-cli tidak tersedia.",
            }
        sd_bin = Path(str(bin_info["binary_path"]))

        req_models = {
            "diffusion_flux": "Flux.2 Klein 4B",
            "vae_flux2": "Flux2 VAE",
            "llm_qwen3": "Qwen3-4B Text Encoder",
            "lora_pose_refcontrol": "RefControl Pose LoRA",
        }
        resolved_paths: Dict[str, str] = {}
        for m_key, m_label in req_models.items():
            res = self.vault.ensure_model(m_key, auto_download=auto_download_models)
            if not res["ok"] or not res.get("path"):
                return {
                    "ok": False,
                    "backend_used": "LOCAL_SD_CLI",
                    "error": f"{m_label} gagal dimuatkan: {res.get('error')}",
                }
            resolved_paths[m_key] = str(res["path"])

        lora_path_obj = Path(resolved_paths["lora_pose_refcontrol"])
        lora_stem = lora_path_obj.stem
        lora_tag = f"<lora:{lora_stem}:{float(lora_strength):.2f}>"
        effective_prompt = pose_prompt.strip()
        if f"<lora:{lora_stem}" not in effective_prompt:
            effective_prompt = f"{effective_prompt}, {lora_tag}"

        output_path.parent.mkdir(parents=True, exist_ok=True)
        help_txt = self._get_sd_cli_help(sd_bin)
        model_flag = "--diffusion-model" if "--diffusion-model" in help_txt else "-m"
        llm_flag = "--llm" if "--llm" in help_txt or "--diffusion-model" in help_txt else "--t5xxl"
        init_flag = "--init-img" if "--init-img" in help_txt else "-i"

        cmd: List[str] = [
            str(sd_bin),
            model_flag,
            resolved_paths["diffusion_flux"],
            "--vae",
            resolved_paths["vae_flux2"],
            llm_flag,
            resolved_paths["llm_qwen3"],
            init_flag,
            str(reference_image_path),
            "--strength",
            str(float(strength)),
            "-p",
            effective_prompt,
            "-n",
            negative_prompt.strip(),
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
                    "error": f"sd-cli Pose RefControl gagal (rc={proc.returncode}): {err_tail}",
                }

            sha256_hex, file_size = self._compute_sha256_and_size(output_path)
            return {
                "ok": True,
                "backend_used": "LOCAL_SD_CLI",
                "lora_used": lora_path_obj.name,
                "lora_strength": float(lora_strength),
                "denoise_strength": float(strength),
                "reference_image_path": str(reference_image_path),
                "output_path": str(output_path),
                "width": int(width),
                "height": int(height),
                "steps": int(steps),
                "cfg_scale": float(cfg_scale),
                "seed": int(seed),
                "prompt": effective_prompt,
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
        reference_image_path: Path,
        pose_prompt: str,
        negative_prompt: str,
        output_path: Path,
        width: int,
        height: int,
        steps: int,
        cfg_scale: float,
        strength: float,
        lora_strength: float,
        seed: int,
        queue_meta: Dict[str, Any],
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        try:
            client = self.vault.create_space_client()
            ref_b64 = base64.b64encode(reference_image_path.read_bytes()).decode("utf-8")
            lora_filename = "xocialize__refcontrol-pose-klein-4b.safetensors"

            payload_json = json.dumps(
                {
                    "task": "I2I_POSE_REFCONTROL",
                    "mode": "i2i",
                    "prompt": pose_prompt.strip(),
                    "negative_prompt": negative_prompt.strip(),
                    "reference_image_b64": ref_b64,
                    "init_image_b64": ref_b64,
                    "image_b64": ref_b64,
                    "width": int(width),
                    "height": int(height),
                    "steps": int(steps),
                    "cfg_scale": float(cfg_scale),
                    "strength": float(strength),
                    "lora_enabled": True,
                    "use_lora": True,
                    "lora_name": lora_filename,
                    "lora_filename": lora_filename,
                    "lora_strength": float(lora_strength),
                    "lora_weight": float(lora_strength),
                    "seed": int(seed),
                    "upscale_4x": False,
                },
                ensure_ascii=False,
            )

            raw_result = client.predict(payload_json, api_name="/generate_flux")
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
                        "error": f"HF Space Pose RefControl Error: {json.dumps(raw_result, ensure_ascii=False)}",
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
                    "error": f"HF Space respons Pose RefControl tidak sah: {str(raw_result)[:400]}",
                }

            sha256_hex, file_size = self._compute_sha256_and_size(output_path)
            return {
                "ok": True,
                "backend_used": "HF_SPACE_API",
                "space_id": self.vault.space_id,
                "lora_used": lora_filename,
                "lora_strength": float(lora_strength),
                "denoise_strength": float(strength),
                "reference_image_path": str(reference_image_path),
                "output_path": str(output_path),
                "width": int(width),
                "height": int(height),
                "steps": int(steps),
                "cfg_scale": float(cfg_scale),
                "seed": int(seed),
                "prompt": pose_prompt.strip(),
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

    def generate_pose_variation(
        self,
        *,
        reference_image_path: str | Path,
        pose_prompt: str,
        output_path: str | Path,
        negative_prompt: str = DEFAULT_NEGATIVE_PROMPT,
        width: Optional[int] = None,
        height: Optional[int] = None,
        steps: int = DEFAULT_POSE_STEPS,
        cfg_scale: float = DEFAULT_POSE_CFG_SCALE,
        strength: float = DEFAULT_POSE_DENOISE_STRENGTH,
        lora_strength: float = DEFAULT_POSE_LORA_STRENGTH,
        seed: Optional[int] = None,
        sampler: str = DEFAULT_POSE_SAMPLER,
        threads: int = DEFAULT_CPU_THREADS,
        backend: Optional[str] = None,
        auto_download_models: bool = True,
        auto_install_sd_cli: bool = True,
        use_distributed_lock: bool = False,
    ) -> Dict[str, Any]:
        """Menjana variasi pose/sudut baharu daripada imej rujukan dengan kawalan giliran RAM."""
        ref_img = Path(reference_image_path)
        if not ref_img.exists() or not ref_img.is_file():
            raise FileNotFoundError(f"Imej rujukan pose tidak ditemui: {ref_img}")
        if not pose_prompt or not pose_prompt.strip():
            raise ValueError("Parameter `pose_prompt` tidak boleh kosong.")

        target_w, target_h = self._resolve_dimensions(ref_img, width, height)
        active_seed = int(seed) if seed is not None else random.randint(1, 2_147_483_647)
        out_p = Path(output_path)
        chosen_backend = (backend or self.default_backend).strip().upper()

        if chosen_backend == "AUTO":
            caps = self.get_capabilities()
            chosen_backend = "LOCAL_SD_CLI" if caps["local_sd_cli_ready"] else "HF_SPACE_API"

        with self.vault.acquire_inference_slot(
            lane="HEAVY",
            model_tag="flux2_pose_refcontrol",
            use_distributed_lock=use_distributed_lock,
        ) as queue_meta:
            if chosen_backend == "LOCAL_SD_CLI":
                return self._run_local_sd_cli(
                    reference_image_path=ref_img,
                    pose_prompt=pose_prompt,
                    negative_prompt=negative_prompt,
                    output_path=out_p,
                    width=target_w,
                    height=target_h,
                    steps=steps,
                    cfg_scale=cfg_scale,
                    strength=strength,
                    lora_strength=lora_strength,
                    seed=active_seed,
                    sampler=sampler,
                    threads=threads,
                    auto_download_models=auto_download_models,
                    auto_install_sd_cli=auto_install_sd_cli,
                    queue_meta=queue_meta,
                )

            if chosen_backend == "HF_SPACE_API":
                return self._run_hf_space_fifo(
                    reference_image_path=ref_img,
                    pose_prompt=pose_prompt,
                    negative_prompt=negative_prompt,
                    output_path=out_p,
                    width=target_w,
                    height=target_h,
                    steps=steps,
                    cfg_scale=cfg_scale,
                    strength=strength,
                    lora_strength=lora_strength,
                    seed=active_seed,
                    queue_meta=queue_meta,
                )

        raise ValueError(f"Mod backend tidak sah: '{chosen_backend}'.")


# [PENANDA FUNGSI: A10_03_SINGLETON_DAN_HELPER_IMPORT]
_DEFAULT_POSE_ENGINE: Optional[FluxPoseRefControlEngine] = None


def get_pose_refcontrol_engine() -> FluxPoseRefControlEngine:
    global _DEFAULT_POSE_ENGINE
    if _DEFAULT_POSE_ENGINE is None:
        _DEFAULT_POSE_ENGINE = FluxPoseRefControlEngine()
    return _DEFAULT_POSE_ENGINE


def flux_generate_pose_variation(
    reference_image_path: str | Path,
    pose_prompt: str,
    output_path: str | Path,
    lora_strength: float = DEFAULT_POSE_LORA_STRENGTH,
    strength: float = DEFAULT_POSE_DENOISE_STRENGTH,
    width: Optional[int] = None,
    height: Optional[int] = None,
    seed: Optional[int] = None,
    backend: str = "AUTO",
) -> Dict[str, Any]:
    return get_pose_refcontrol_engine().generate_pose_variation(
        reference_image_path=reference_image_path,
        pose_prompt=pose_prompt,
        output_path=output_path,
        lora_strength=lora_strength,
        strength=strength,
        width=width,
        height=height,
        seed=seed,
        backend=backend,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="A10: Enjin Pose & RefControl LoRA Flux.2 Klein 4B")
    parser.add_argument("--dry-run", action="store_true", help="Papar status keupayaan Pose RefControl.")
    args = parser.parse_args()
    print(json.dumps(get_pose_refcontrol_engine().get_capabilities(), indent=2, ensure_ascii=False))
