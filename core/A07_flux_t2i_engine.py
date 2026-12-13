#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE - MODUL TERAS TEXT-TO-IMAGE FLUX.2 KLEIN 4B (A07)
# LOKASI: /home/braderdin/studio-stock-engine/core/A07_flux_t2i_engine.py
# MODEL : flux-2-klein-4b-Q4_K_M.gguf + flux2-vae.safetensors + Qwen3-4B-Q4_K_M.gguf
#
# RUJUKAN SPESIFIKASI & POLISI TANPA KUOTA (ZERO-QUOTA):
# - Enjin Pemaparan    : Binari C++ `sd_cli` (CPU AVX2/AVX-512) atau HF Space
#                        `braderdin007/mini-engine` (CPU Basic 16GB RAM + FIFO)
# - Polisi Kuota       : Sifar `@spaces.GPU` (ZeroGPU). Tidak tertakluk kepada
#                        had 5 minit/hari.
# - Mod Pelaksanaan    :
#   1. `AUTO`         -> Guna `sd_cli` tempatan jika tersedia; jika tidak,
#                        hantar muatan kerja ke FIFO Queue HF Space (`mini-engine`).
#   2. `LOCAL_SD_CLI` -> Jalankan binari `sd_cli` secara terus pada mesin semasa.
#   3. `HF_SPACE_API` -> Hantar 1 argumen `payload_json` ke endpoint `/generate_flux`
#                        pada `braderdin007/mini-engine` (respons `{"ok": True, "image_b64": ...}`).
# - Text Encoder Wajib : `Qwen3-4B-Q4_K_M.gguf` (`--llm`) wajib disertakan bersama
#                        `flux-2-klein-4b-Q4_K_M.gguf` & `flux2-vae.safetensors`.
# - Stateless          : Tiada fail `.db` di dalam modul; memulangkan metadata
#                        penuh (`output_path`, `seed`, `width`, `height`, `sha256`,
#                        `elapsed_sec`, `backend_used`) untuk rekod `.db` engine.
# ==============================================================================

import argparse
import hashlib
import importlib
import json
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path("/home/braderdin/studio-stock-engine")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.A06_hf_vault_cache_manager import get_vault_manager

# [PENANDA FUNGSI: A07_01_TETAPAN_LALAI_FLUX_KLEIN_T2I]
DEFAULT_T2I_WIDTH: int = 768
DEFAULT_T2I_HEIGHT: int = 1024
DEFAULT_T2I_STEPS: int = 4
DEFAULT_T2I_CFG_SCALE: float = 1.0
DEFAULT_T2I_SAMPLER: str = "euler"
DEFAULT_CPU_THREADS: int = int(os.getenv("SSE_SD_THREADS", str(min(8, max(4, os.cpu_count() or 4)))))

DEFAULT_NEGATIVE_PROMPT: str = (
    "blurry, low quality, distorted anatomy, extra fingers, watermark, signature, "
    "text overlay, jpeg artifacts, oversaturated, deformed"
)


# [PENANDA FUNGSI: A07_02_KELAS_ENJIN_T2I_HIBRID]
class FluxKleinT2IEngine:
    """Enjin penjanaan imej Text-to-Image berasaskan Flux.2 Klein 4B (Q4_K_M + VAE)."""

    def __init__(self, default_backend: str = "AUTO") -> None:
        self.vault = get_vault_manager()
        self.default_backend = default_backend.strip().upper()
        self._sd_help_cache: Optional[str] = None

    def _get_sd_cli_help(self, sd_bin: Path) -> str:
        """Membaca output `--help` daripada `sd_cli` sekali untuk pengesanan bendera CLI tepat."""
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
        """Memulangkan ringkasan ketersediaan backend T2I (Local sd_cli vs HF Space)."""
        sd_bin = self.vault.find_sd_cli_binary()
        flux_path = self.vault.find_local_model("diffusion_flux")
        vae_path = self.vault.find_local_model("vae_flux2")
        llm_enc_path = self.vault.find_local_model("llm_qwen3")
        local_ready = bool(sd_bin and flux_path and vae_path and llm_enc_path)

        return {
            "module": "A07_flux_t2i_engine",
            "default_backend": self.default_backend,
            "local_sd_cli_ready": local_ready,
            "sd_cli_binary": str(sd_bin) if sd_bin else None,
            "flux_model_cached": str(flux_path) if flux_path else None,
            "vae_model_cached": str(vae_path) if vae_path else None,
            "llm_text_encoder_cached": str(llm_enc_path) if llm_enc_path else None,
            "hf_space_id": self.vault.space_id,
            "hf_token_configured": bool(self.vault.hf_token),
            "default_resolution": f"{DEFAULT_T2I_WIDTH}x{DEFAULT_T2I_HEIGHT}",
            "default_steps": DEFAULT_T2I_STEPS,
            "default_cfg_scale": DEFAULT_T2I_CFG_SCALE,
        }

    def _run_local_sd_cli(
        self,
        *,
        prompt: str,
        negative_prompt: str,
        output_path: Path,
        width: int,
        height: int,
        steps: int,
        cfg_scale: float,
        seed: int,
        sampler: str,
        threads: int,
        auto_download_models: bool,
        auto_install_sd_cli: bool,
    ) -> Dict[str, Any]:
        """Melaksanakan penjanaan T2I terus menggunakan binari C++ `sd_cli` pada CPU."""
        t0 = time.perf_counter()

        bin_info = self.vault.ensure_sd_cli_binary(auto_install=auto_install_sd_cli)
        if not bin_info["ok"] or not bin_info.get("binary_path"):
            return {
                "ok": False,
                "backend_used": "LOCAL_SD_CLI",
                "error": bin_info.get("error") or "Binari sd_cli tidak tersedia.",
            }
        sd_bin = Path(str(bin_info["binary_path"]))

        flux_res = self.vault.ensure_model("diffusion_flux", auto_download=auto_download_models)
        if not flux_res["ok"] or not flux_res.get("path"):
            return {
                "ok": False,
                "backend_used": "LOCAL_SD_CLI",
                "error": f"Model Flux.2 Klein 4B gagal dimuatkan: {flux_res.get('error')}",
            }

        vae_res = self.vault.ensure_model("vae_flux2", auto_download=auto_download_models)
        if not vae_res["ok"] or not vae_res.get("path"):
            return {
                "ok": False,
                "backend_used": "LOCAL_SD_CLI",
                "error": f"Model Flux2 VAE gagal dimuatkan: {vae_res.get('error')}",
            }

        llm_enc_res = self.vault.ensure_model("llm_qwen3", auto_download=auto_download_models)
        if not llm_enc_res["ok"] or not llm_enc_res.get("path"):
            return {
                "ok": False,
                "backend_used": "LOCAL_SD_CLI",
                "error": f"Text Encoder Qwen3-4B gagal dimuatkan: {llm_enc_res.get('error')}",
            }

        output_path.parent.mkdir(parents=True, exist_ok=True)
        help_txt = self._get_sd_cli_help(sd_bin)
        model_flag = "--diffusion-model" if "--diffusion-model" in help_txt else "-m"
        llm_flag = "--llm" if "--llm" in help_txt or "--diffusion-model" in help_txt else "--t5xxl"

        cmd: List[str] = [
            str(sd_bin),
            model_flag,
            str(flux_res["path"]),
            "--vae",
            str(vae_res["path"]),
            llm_flag,
            str(llm_enc_res["path"]),
            "-p",
            prompt.strip(),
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
        if "--sampling-method" in help_txt and sampler:
            cmd.extend(["--sampling-method", sampler])

        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=900,
            )
            elapsed = round(time.perf_counter() - t0, 2)
            if proc.returncode != 0 or not output_path.exists() or output_path.stat().st_size < 1024:
                err_tail = (proc.stderr or proc.stdout or "")[-600:].strip()
                return {
                    "ok": False,
                    "backend_used": "LOCAL_SD_CLI",
                    "elapsed_sec": elapsed,
                    "error": f"sd_cli gagal (rc={proc.returncode}): {err_tail}",
                }

            sha256_hex, file_size = self._compute_sha256_and_size(output_path)
            return {
                "ok": True,
                "backend_used": "LOCAL_SD_CLI",
                "output_path": str(output_path),
                "width": int(width),
                "height": int(height),
                "steps": int(steps),
                "cfg_scale": float(cfg_scale),
                "seed": int(seed),
                "prompt": prompt.strip(),
                "negative_prompt": negative_prompt.strip(),
                "file_size_bytes": file_size,
                "sha256_hash": sha256_hex,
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
        prompt: str,
        negative_prompt: str,
        output_path: Path,
        width: int,
        height: int,
        steps: int,
        cfg_scale: float,
        seed: int,
        api_name: str = "/generate_t2i",
    ) -> Dict[str, Any]:
        """Menghantar tugasan T2I ke FIFO Queue HF Space (`braderdin007/mini-engine`)."""
        import base64 as _b64
        t0 = time.perf_counter()
        try:
            client = self.vault.create_space_client()

            payload_json = json.dumps(
                {
                    "task": "T2I",
                    "mode": "t2i",
                    "prompt": prompt.strip(),
                    "negative_prompt": negative_prompt.strip(),
                    "width": int(width),
                    "height": int(height),
                    "steps": int(steps),
                    "cfg_scale": float(cfg_scale),
                    "seed": int(seed),
                    "lora_enabled": False,
                    "upscale_4x": False,
                },
                ensure_ascii=False,
            )

            try:
                raw_result = client.predict(payload_json, api_name="/generate_flux")
            except Exception:
                raw_result = client.predict(payload_json, api_name=api_name)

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
                        "error": f"HF Space T2I Error: {json.dumps(raw_result, ensure_ascii=False)}",
                    }
                b64_str = raw_result.get("image_b64") or raw_result.get("b64_json") or raw_result.get("image_base64")
                if isinstance(b64_str, str) and len(b64_str) > 100:
                    if "," in b64_str[:64]:
                        b64_str = b64_str.split(",", 1)[1]
                    output_path.write_bytes(_b64.b64decode(b64_str))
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
                debug_preview = {k: (f"<b64:{len(str(v))}B>" if "b64" in str(k) else v) for k, v in raw_result.items()} if isinstance(raw_result, dict) else str(raw_result)[:500]
                return {
                    "ok": False,
                    "backend_used": "HF_SPACE_API",
                    "space_id": self.vault.space_id,
                    "elapsed_sec": elapsed,
                    "error": f"HF Space respons tidak mengandungi image_b64/fail sah: {debug_preview}",
                }
            sha256_hex, file_size = self._compute_sha256_and_size(output_path)

            return {
                "ok": True,
                "backend_used": "HF_SPACE_API",
                "space_id": self.vault.space_id,
                "output_path": str(output_path),
                "width": int(width),
                "height": int(height),
                "steps": int(steps),
                "cfg_scale": float(cfg_scale),
                "seed": int(seed),
                "prompt": prompt.strip(),
                "negative_prompt": negative_prompt.strip(),
                "file_size_bytes": file_size,
                "sha256_hash": sha256_hex,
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

    def generate_t2i(
        self,
        *,
        prompt: str,
        output_path: str | Path,
        negative_prompt: str = DEFAULT_NEGATIVE_PROMPT,
        width: int = DEFAULT_T2I_WIDTH,
        height: int = DEFAULT_T2I_HEIGHT,
        steps: int = DEFAULT_T2I_STEPS,
        cfg_scale: float = DEFAULT_T2I_CFG_SCALE,
        seed: Optional[int] = None,
        sampler: str = DEFAULT_T2I_SAMPLER,
        threads: int = DEFAULT_CPU_THREADS,
        backend: Optional[str] = None,
        auto_download_models: bool = True,
        auto_install_sd_cli: bool = False,
    ) -> Dict[str, Any]:
        """
        Menjana imej Text-to-Image menggunakan Flux.2 Klein 4B secara stateless.
        `backend` boleh ditetapkan kepada 'AUTO', 'LOCAL_SD_CLI', atau 'HF_SPACE_API'.
        """
        if not prompt or not prompt.strip():
            raise ValueError("Parameter `prompt` tidak boleh kosong untuk penjanaan T2I.")

        active_seed = int(seed) if seed is not None else random.randint(1, 2_147_483_647)
        out_p = Path(output_path)
        chosen_backend = (backend or self.default_backend).strip().upper()

        if chosen_backend == "AUTO":
            caps = self.get_capabilities()
            chosen_backend = "LOCAL_SD_CLI" if caps["local_sd_cli_ready"] else "HF_SPACE_API"

        if chosen_backend == "LOCAL_SD_CLI":
            return self._run_local_sd_cli(
                prompt=prompt,
                negative_prompt=negative_prompt,
                output_path=out_p,
                width=width,
                height=height,
                steps=steps,
                cfg_scale=cfg_scale,
                seed=active_seed,
                sampler=sampler,
                threads=threads,
                auto_download_models=auto_download_models,
                auto_install_sd_cli=auto_install_sd_cli,
            )

        if chosen_backend == "HF_SPACE_API":
            return self._run_hf_space_fifo(
                prompt=prompt,
                negative_prompt=negative_prompt,
                output_path=out_p,
                width=width,
                height=height,
                steps=steps,
                cfg_scale=cfg_scale,
                seed=active_seed,
            )

        raise ValueError(f"Mod backend tidak sah: '{chosen_backend}'. Pilihan: AUTO, LOCAL_SD_CLI, HF_SPACE_API.")


# [PENANDA FUNGSI: A07_03_SINGLETON_DAN_HELPER_IMPORT]
_DEFAULT_T2I_ENGINE: Optional[FluxKleinT2IEngine] = None


def get_t2i_engine() -> FluxKleinT2IEngine:
    """Memulangkan instance singleton FluxKleinT2IEngine untuk import pantas."""
    global _DEFAULT_T2I_ENGINE
    if _DEFAULT_T2I_ENGINE is None:
        _DEFAULT_T2I_ENGINE = FluxKleinT2IEngine()
    return _DEFAULT_T2I_ENGINE


def flux_generate_t2i(
    prompt: str,
    output_path: str | Path,
    negative_prompt: str = DEFAULT_NEGATIVE_PROMPT,
    width: int = DEFAULT_T2I_WIDTH,
    height: int = DEFAULT_T2I_HEIGHT,
    steps: int = DEFAULT_T2I_STEPS,
    cfg_scale: float = DEFAULT_T2I_CFG_SCALE,
    seed: Optional[int] = None,
    backend: str = "AUTO",
) -> Dict[str, Any]:
    """Fungsi terus untuk menjana imej T2I daripada mana-mana engine lain."""
    return get_t2i_engine().generate_t2i(
        prompt=prompt,
        output_path=output_path,
        negative_prompt=negative_prompt,
        width=width,
        height=height,
        steps=steps,
        cfg_scale=cfg_scale,
        seed=seed,
        backend=backend,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="A07: Enjin Text-to-Image Flux.2 Klein 4B (Zero-Quota)")
    parser.add_argument("--dry-run", action="store_true", help="Papar status keupayaan T2I tanpa menjana imej.")
    args = parser.parse_args()
    print(json.dumps(get_t2i_engine().get_capabilities(), indent=2, ensure_ascii=False))
