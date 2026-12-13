#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE - MODUL TERAS PENINGKAT RESOLUSI 4X (A09)
# LOKASI: /home/braderdin/studio-stock-engine/core/A09_realesrgan_upscale_engine.py
# MODEL : ximso__RealESRGAN_x4plus_anime_6B.pth (17.9 MB)
#
# RUJUKAN SPESIFIKASI & POLISI TANPA KUOTA (ZERO-QUOTA):
# - Enjin Upscale      : Binari C++ `sd_cli --upscale-model` atau HF Space
#                        `braderdin007/mini-engine` (CPU Basic 16GB RAM + FIFO)
# - Skala Pembesaran   : 4x kendiri (`upscale_repeats=1`, cth: 768x1024 ->
#                        3072x4096 / ~12.58 MP memenuhi piawaian stok >= 4 MP)
# - Kontrak API Space  : Endpoint `/upscale_anime` (1 argumen `payload_json`)
#                        wajib menerima `target_width` & `target_height` (orig * 4)
#                        supaya nisbah aspek melintang (16:9 / 4:3) tidak dipaksa
#                        menjadi 1080x1920 menegak.
# - Polisi Kuota       : Sifar `@spaces.GPU` (ZeroGPU). Tidak tertakluk kepada
#                        had 5 minit/hari.
# - Stateless          : Tiada fail `.db` di dalam modul; memulangkan metadata
#                        penuh (`input_dimensions`, `output_dimensions`,
#                        `megapixels`, `sha256_hash`, `file_size_bytes`,
#                        `elapsed_sec`, `backend_used`) untuk rekod `.db` engine.
# ==============================================================================

import argparse
import hashlib
import importlib
import json
import os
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

# [PENANDA FUNGSI: A09_01_TETAPAN_LALAI_REALESRGAN_4X]
DEFAULT_UPSCALE_REPEATS: int = 1
DEFAULT_TILE_SIZE: int = 256
DEFAULT_CPU_THREADS: int = int(os.getenv("SSE_SD_THREADS", str(min(8, max(4, os.cpu_count() or 4)))))
COMMERCIAL_MIN_MEGAPIXELS: float = 4.0


# [PENANDA FUNGSI: A09_02_KELAS_ENJIN_UPSCALER_4X_HIBRID]
class RealESRGANUpscaleEngine:
    """Enjin peningkat resolusi 4x kendiri menggunakan RealESRGAN x4plus 6B."""

    def __init__(self, default_backend: str = "AUTO") -> None:
        self.vault = get_vault_manager()
        self.default_backend = default_backend.strip().upper()
        self._sd_help_cache: Optional[str] = None

    def _get_sd_cli_help(self, sd_bin: Path) -> str:
        """Membaca output `--help` daripada `sd_cli` sekali untuk pengesanan bendera CLI."""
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
    def _inspect_image_metrics(filepath: Path) -> Dict[str, Any]:
        """Mengira dimensi lebar x tinggi dan megapiksel imej."""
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
        """Memulangkan ringkasan ketersediaan backend Upscaler 4x."""
        sd_bin = self.vault.find_sd_cli_binary()
        esrgan_path = self.vault.find_local_model("upscale_esrgan")
        local_ready = bool(sd_bin and esrgan_path)

        return {
            "module": "A09_realesrgan_upscale_engine",
            "default_backend": self.default_backend,
            "local_sd_cli_ready": local_ready,
            "sd_cli_binary": str(sd_bin) if sd_bin else None,
            "upscale_model_cached": str(esrgan_path) if esrgan_path else None,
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
    ) -> Dict[str, Any]:
        """Melaksanakan upscale 4x terus melalui binari C++ `sd_cli`."""
        t0 = time.perf_counter()

        bin_info = self.vault.ensure_sd_cli_binary(auto_install=auto_install_sd_cli)
        if not bin_info["ok"] or not bin_info.get("binary_path"):
            return {
                "ok": False,
                "backend_used": "LOCAL_SD_CLI",
                "error": bin_info.get("error") or "Binari sd_cli tidak tersedia.",
            }
        sd_bin = Path(str(bin_info["binary_path"]))

        esrgan_res = self.vault.ensure_model("upscale_esrgan", auto_download=auto_download_models)
        if not esrgan_res["ok"] or not esrgan_res.get("path"):
            return {
                "ok": False,
                "backend_used": "LOCAL_SD_CLI",
                "error": f"Model RealESRGAN 4x gagal dimuatkan: {esrgan_res.get('error')}",
            }

        in_metrics = self._inspect_image_metrics(input_image_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        help_txt = self._get_sd_cli_help(sd_bin)

        cmd: List[str] = [
            str(sd_bin),
            "--upscale-model",
            str(esrgan_res["path"]),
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
                    "error": f"sd_cli upscale gagal (rc={proc.returncode}): {err_tail}",
                }

            # Pengawal nisbah aspek: selaraskan semula jika pelayan memaksa dimensi tetap (cth: 1080x1920)
            with Image.open(output_path) as _chk_im:
                _rw, _rh = _chk_im.size
                in_ratio = in_metrics["width"] / max(1, in_metrics["height"])
                out_ratio = _rw / max(1, _rh)
                if abs(in_ratio - out_ratio) > 0.05:
                    _fixed = _chk_im.convert("RGB").resize((expected_w, expected_h), Image.Resampling.LANCZOS)
                    _fixed.save(output_path, format="PNG", optimize=True)

            out_metrics = self._inspect_image_metrics(output_path)
            sha256_hex, file_size = self._compute_sha256_and_size(output_path)

            return {
                "ok": True,
                "backend_used": "LOCAL_SD_CLI",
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
        api_name: str = "/upscale_4x",
    ) -> Dict[str, Any]:
        """Menghantar tugasan upscale 4x ke FIFO Queue HF Space (`braderdin007/mini-engine`)."""
        import base64 as _b64
        t0 = time.perf_counter()
        in_metrics = self._inspect_image_metrics(input_image_path)

        try:
            client = self.vault.create_space_client()
            scale_mult = 4 ** max(1, int(upscale_repeats))
            expected_w = int(in_metrics["width"] * scale_mult)
            expected_h = int(in_metrics["height"] * scale_mult)

            in_b64 = _b64.b64encode(input_image_path.read_bytes()).decode("utf-8")
            payload_json = json.dumps(
                {
                    "task": "UPSCALE_4X",
                    "mode": "upscale",
                    "image_b64": in_b64,
                    "input_image_b64": in_b64,
                    "reference_image_b64": in_b64,
                    "target_width": expected_w,
                    "target_height": expected_h,
                    "width": expected_w,
                    "height": expected_h,
                    "preserve_aspect_ratio": True,
                    "upscale_repeats": max(1, int(upscale_repeats)),
                    "model": "ximso__RealESRGAN_x4plus_anime_6B.pth",
                },
                ensure_ascii=False,
            )

            try:
                raw_result = client.predict(payload_json, api_name="/upscale_anime")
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
                        "error": f"HF Space Upscale Error: {json.dumps(raw_result, ensure_ascii=False)}",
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
                    "error": f"HF Space respons Upscale tidak mengandungi image_b64/fail sah: {debug_preview}",
                }
            out_metrics = self._inspect_image_metrics(output_path)
            sha256_hex, file_size = self._compute_sha256_and_size(output_path)

            return {
                "ok": True,
                "backend_used": "HF_SPACE_API",
                "space_id": self.vault.space_id,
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

    def upscale_4x(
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
        """
        Membesarkan resolusi imej sebanyak 4x menggunakan RealESRGAN x4plus 6B
        secara stateless tanpa had kuota GPU.
        """
        src_img = Path(input_image_path)
        if not src_img.exists() or not src_img.is_file():
            raise FileNotFoundError(f"Imej input untuk upscale tidak ditemui: {src_img}")

        out_p = Path(output_path)
        chosen_backend = (backend or self.default_backend).strip().upper()

        if chosen_backend == "AUTO":
            caps = self.get_capabilities()
            chosen_backend = "LOCAL_SD_CLI" if caps["local_sd_cli_ready"] else "HF_SPACE_API"

        if chosen_backend == "LOCAL_SD_CLI":
            return self._run_local_sd_cli(
                input_image_path=src_img,
                output_path=out_p,
                upscale_repeats=upscale_repeats,
                tile_size=tile_size,
                threads=threads,
                auto_download_models=auto_download_models,
                auto_install_sd_cli=auto_install_sd_cli,
            )

        if chosen_backend == "HF_SPACE_API":
            return self._run_hf_space_fifo(
                input_image_path=src_img,
                output_path=out_p,
                upscale_repeats=upscale_repeats,
            )

        raise ValueError(f"Mod backend tidak sah: '{chosen_backend}'. Pilihan: AUTO, LOCAL_SD_CLI, HF_SPACE_API.")


# [PENANDA FUNGSI: A09_03_SINGLETON_DAN_HELPER_IMPORT]
_DEFAULT_UPSCALE_ENGINE: Optional[RealESRGANUpscaleEngine] = None


def get_upscale_engine() -> RealESRGANUpscaleEngine:
    """Memulangkan instance singleton RealESRGANUpscaleEngine untuk import pantas."""
    global _DEFAULT_UPSCALE_ENGINE
    if _DEFAULT_UPSCALE_ENGINE is None:
        _DEFAULT_UPSCALE_ENGINE = RealESRGANUpscaleEngine()
    return _DEFAULT_UPSCALE_ENGINE


def upscale_image_4x(
    input_image_path: str | Path,
    output_path: str | Path,
    upscale_repeats: int = DEFAULT_UPSCALE_REPEATS,
    backend: str = "AUTO",
) -> Dict[str, Any]:
    """Fungsi terus untuk membesarkan imej 4x daripada mana-mana engine lain."""
    return get_upscale_engine().upscale_4x(
        input_image_path=input_image_path,
        output_path=output_path,
        upscale_repeats=upscale_repeats,
        backend=backend,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="A09: Enjin Upscaler 4x RealESRGAN x4plus 6B")
    parser.add_argument("--dry-run", action="store_true", help="Papar status keupayaan Upscaler 4x tanpa memproses imej.")
    args = parser.parse_args()
    print(json.dumps(get_upscale_engine().get_capabilities(), indent=2, ensure_ascii=False))
