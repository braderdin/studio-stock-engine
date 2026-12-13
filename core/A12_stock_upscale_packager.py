#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE - PENINGKAT 4X & PEMBUNGKUS STOK KOMERSIAL (A12)
# LOKASI: /home/braderdin/studio-stock-engine/core/A12_stock_upscale_packager.py
# MODEL : hlky__RealESRGAN_x4plus_anime_6B__diffusion_pytorch_model.safetensors
#         (~17.06 MB, selamat tanpa pickle; fallback ke ximso .pth jika perlu)
#
# RUJUKAN SPESIFIKASI & POLISI TANPA KUOTA (ZERO-QUOTA):
# - Tujuan Utama       : Membesarkan imej 4x dan membungkusnya mengikut piawaian
#                        komersial Adobe Stock / Shutterstock:
#                        1. Resolusi minimum >= 4.0 MP (lalai sasaran >= 4.2 MP).
#                        2. Metadata resolusi cetakan **300 DPI** (`dpi=(300, 300)`).
#                        3. Pengekalan nisbah aspek asal (melintang kekal
#                           melintang, menegak kekal menegak).
#                        4. Kawalan julat saiz fail (`min_file_mb` - `max_file_mb`)
#                           serta penjanaan pratonton ringan pilihan (`preview_path`).
# - Kawalan RAM        : Menggunakan `vault.acquire_inference_slot(lane="LIGHT")`
#                        supaya boleh berjalan serentak jika RAM bebas >= 5.0 GB,
#                        atau beratur secara automatik jika memori sempit.
# - Kontrak API Space  : Menghantar `target_width`, `target_height` & `image_b64`
#                        ke `/upscale_anime` pada `braderdin007/mini-engine`.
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

from PIL import Image, PngImagePlugin

PROJECT_ROOT = Path("/home/braderdin/studio-stock-engine")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.A06_hf_vault_cache_manager import get_vault_manager

# [PENANDA FUNGSI: A12_01_TETAPAN_PIAWAIAN_STOK_KOMERSIAL]
DEFAULT_UPSCALE_REPEATS: int = 1
DEFAULT_TILE_SIZE: int = 256
DEFAULT_STOCK_DPI: int = 300
COMMERCIAL_MIN_MEGAPIXELS: float = 4.0
DEFAULT_TARGET_MIN_MP: float = 4.2
DEFAULT_CPU_THREADS: int = int(os.getenv("SSE_SD_THREADS", str(min(8, max(4, os.cpu_count() or 4)))))


# [PENANDA FUNGSI: A12_02_KELAS_ENJIN_UPSCALE_DAN_PACKAGER]
class StockUpscalePackager:
    """Enjin pembesaran 4x (.safetensors) & pembungkus piawaian stok 300 DPI >= 4 MP."""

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
    def _inspect_image_metrics(filepath: Path) -> Dict[str, Any]:
        with Image.open(filepath) as im:
            w, h = im.size
            dpi_val = im.info.get("dpi", (0, 0))
        mp = round((w * h) / 1_000_000.0, 2)
        return {
            "width": int(w),
            "height": int(h),
            "dimensions": f"{w}x{h}",
            "megapixels": mp,
            "dpi": dpi_val,
            "meets_4mp_stock_standard": mp >= COMMERCIAL_MIN_MEGAPIXELS,
        }

    def get_capabilities(self) -> Dict[str, Any]:
        """Memulangkan status ketersediaan model upscaler .safetensors & backend."""
        sd_bin = self.vault.find_sd_cli_binary()
        st_model = self.vault.find_local_model("upscale_esrgan_safetensors")
        pth_model = self.vault.find_local_model("upscale_esrgan")
        active_model = st_model or pth_model
        local_ready = bool(sd_bin and active_model)

        return {
            "module": "A12_stock_upscale_packager",
            "default_backend": self.default_backend,
            "local_sd_cli_ready": local_ready,
            "sd_cli_binary": str(sd_bin) if sd_bin else None,
            "safetensors_model_cached": str(st_model) if st_model else None,
            "pth_fallback_cached": str(pth_model) if pth_model else None,
            "hf_space_id": self.vault.space_id,
            "hf_token_configured": bool(self.vault.hf_token),
            "commercial_min_megapixels": COMMERCIAL_MIN_MEGAPIXELS,
            "commercial_dpi": DEFAULT_STOCK_DPI,
        }

    @staticmethod
    def _finalize_commercial_package(
        *,
        raw_upscaled_path: Path,
        final_output_path: Path,
        expected_aspect_ratio: float,
        min_megapixels: float,
        dpi: int,
        min_file_mb: Optional[float],
        max_file_mb: Optional[float],
        title: str,
        description: str,
        keywords: Optional[List[str]],
        preview_path: Optional[Path],
    ) -> Dict[str, Any]:
        """
        Membungkus fail imej akhir mengikut spesifikasi stok komersial:
        - Menyelaraskan nisbah aspek & memastikan resolusi >= `min_megapixels`.
        - Menyuntik metadata 300 DPI serta tajuk/kata kunci bersih.
        - Mengawal julat saiz fail (`min_file_mb` - `max_file_mb`).
        - Menjana pratonton JPEG ringan jika `preview_path` diberikan.
        """
        with Image.open(raw_upscaled_path) as im_src:
            im_work = im_src.convert("RGB")
            cur_w, cur_h = im_work.size

            # 1. Betulkan nisbah aspek jika pelayan mengubah orientasi
            cur_ratio = cur_w / max(1, cur_h)
            if abs(cur_ratio - expected_aspect_ratio) > 0.05:
                if expected_aspect_ratio >= 1.0:
                    new_w = max(cur_w, cur_h)
                    new_h = max(16, int(round(new_w / expected_aspect_ratio)))
                else:
                    new_h = max(cur_w, cur_h)
                    new_w = max(16, int(round(new_h * expected_aspect_ratio)))
                im_work = im_work.resize((new_w, new_h), Image.Resampling.LANCZOS)
                cur_w, cur_h = im_work.size

            # 2. Pastikan megapiksel memenuhi syarat minimum komersial (>= min_megapixels)
            cur_mp = (cur_w * cur_h) / 1_000_000.0
            if min_megapixels > 0 and cur_mp < min_megapixels:
                scale_needed = (min_megapixels / max(0.01, cur_mp)) ** 0.5
                target_w = int(round(cur_w * scale_needed))
                target_h = int(round(cur_h * scale_needed))
                im_work = im_work.resize((target_w, target_h), Image.Resampling.LANCZOS)
                cur_w, cur_h = im_work.size

            # 3. Jana pratonton ringan (< 350 KB) jika diminta
            preview_kb: Optional[float] = None
            if preview_path is not None:
                preview_path.parent.mkdir(parents=True, exist_ok=True)
                im_prev = im_work.copy()
                im_prev.thumbnail((960, 960), Image.Resampling.LANCZOS)
                im_prev.save(preview_path, format="JPEG", quality=82, optimize=True, dpi=(dpi, dpi))
                preview_kb = round(preview_path.stat().st_size / 1024.0, 2)

            # 4. Sediakan metadata PNG bersih + 300 DPI
            png_meta = PngImagePlugin.PngInfo()
            png_meta.add_text("Software", "Studio-Stock-Engine A12 Packager")
            if title.strip():
                png_meta.add_text("Title", title.strip())
            if description.strip():
                png_meta.add_text("Description", description.strip())
            if keywords:
                clean_kw = ", ".join(k.strip() for k in keywords if k and k.strip())
                if clean_kw:
                    png_meta.add_text("Keywords", clean_kw)

            final_output_path.parent.mkdir(parents=True, exist_ok=True)
            ext = final_output_path.suffix.lower()
            if ext not in (".png", ".jpg", ".jpeg"):
                final_output_path = final_output_path.with_suffix(".png")
                ext = ".png"

            if ext == ".png":
                im_work.save(final_output_path, format="PNG", pnginfo=png_meta, dpi=(dpi, dpi), compress_level=2)

                # Jika min_file_mb ditetapkan dan fail terlalu kecil, tingkatkan skala secara halus
                if min_file_mb is not None and min_file_mb > 0:
                    for _ in range(4):
                        sz_mb = final_output_path.stat().st_size / (1024.0 * 1024.0)
                        if sz_mb >= min_file_mb:
                            break
                        im_work = im_work.resize(
                            (int(im_work.width * 1.25), int(im_work.height * 1.25)),
                            Image.Resampling.LANCZOS,
                        )
                        im_work.save(
                            final_output_path,
                            format="PNG",
                            pnginfo=png_meta,
                            dpi=(dpi, dpi),
                            compress_level=1,
                        )

                # Jika max_file_mb ditetapkan dan fail melebihi had, laraskan mampatan PNG
                if max_file_mb is not None and max_file_mb > 0:
                    sz_mb = final_output_path.stat().st_size / (1024.0 * 1024.0)
                    if sz_mb > max_file_mb:
                        for c_lvl in (5, 7, 9):
                            im_work.save(
                                final_output_path,
                                format="PNG",
                                pnginfo=png_meta,
                                dpi=(dpi, dpi),
                                compress_level=c_lvl,
                                optimize=True,
                            )
                            sz_mb = final_output_path.stat().st_size / (1024.0 * 1024.0)
                            if sz_mb <= max_file_mb:
                                break
            else:
                q_sel = 95
                if max_file_mb is not None and max_file_mb > 0:
                    for q in (97, 95, 92, 88, 84):
                        im_work.save(final_output_path, format="JPEG", quality=q, subsampling=0, dpi=(dpi, dpi))
                        if (final_output_path.stat().st_size / (1024.0 * 1024.0)) <= max_file_mb:
                            q_sel = q
                            break
                im_work.save(final_output_path, format="JPEG", quality=q_sel, subsampling=0, dpi=(dpi, dpi))

            final_w, final_h = im_work.size
            final_mp = round((final_w * final_h) / 1_000_000.0, 2)

        return {
            "final_path": str(final_output_path),
            "final_width": int(final_w),
            "final_height": int(final_h),
            "final_dimensions": f"{final_w}x{final_h}",
            "final_megapixels": final_mp,
            "dpi": int(dpi),
            "meets_4mp_stock_standard": final_mp >= COMMERCIAL_MIN_MEGAPIXELS,
            "preview_path": str(preview_path) if preview_path else None,
            "preview_kb": preview_kb,
        }

    def _run_local_sd_cli(
        self,
        *,
        input_image_path: Path,
        temp_upscaled_path: Path,
        upscale_repeats: int,
        tile_size: int,
        threads: int,
        auto_download_models: bool,
        auto_install_sd_cli: bool,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()

        bin_info = self.vault.ensure_sd_cli_binary(auto_install=auto_install_sd_cli)
        if not bin_info["ok"] or not bin_info.get("binary_path"):
            return {"ok": False, "backend_used": "LOCAL_SD_CLI", "error": bin_info.get("error")}
        sd_bin = Path(str(bin_info["binary_path"]))

        model_res = self.vault.ensure_model("upscale_esrgan_safetensors", auto_download=auto_download_models)
        if not model_res["ok"] or not model_res.get("path"):
            model_res = self.vault.ensure_model("upscale_esrgan", auto_download=auto_download_models)
        if not model_res["ok"] or not model_res.get("path"):
            return {
                "ok": False,
                "backend_used": "LOCAL_SD_CLI",
                "error": f"Model RealESRGAN gagal dimuatkan: {model_res.get('error')}",
            }

        temp_upscaled_path.parent.mkdir(parents=True, exist_ok=True)
        help_txt = self._get_sd_cli_help(sd_bin)

        cmd: List[str] = [
            str(sd_bin),
            "--upscale-model",
            str(model_res["path"]),
            "-i",
            str(input_image_path),
            "-o",
            str(temp_upscaled_path),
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
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
            elapsed = round(time.perf_counter() - t0, 2)
            if proc.returncode != 0 or not temp_upscaled_path.exists() or temp_upscaled_path.stat().st_size < 1024:
                err_tail = (proc.stderr or proc.stdout or "")[-600:].strip()
                return {
                    "ok": False,
                    "backend_used": "LOCAL_SD_CLI",
                    "elapsed_sec": elapsed,
                    "error": f"sd-cli upscale gagal (rc={proc.returncode}): {err_tail}",
                }
            return {
                "ok": True,
                "backend_used": "LOCAL_SD_CLI",
                "model_used": str(model_res["filename"]),
                "raw_upscaled_path": str(temp_upscaled_path),
                "upscale_elapsed_sec": elapsed,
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
        temp_upscaled_path: Path,
        in_metrics: Dict[str, Any],
        upscale_repeats: int,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        try:
            client = self.vault.create_space_client()
            scale_mult = 4 ** max(1, int(upscale_repeats))
            expected_w = int(in_metrics["width"] * scale_mult)
            expected_h = int(in_metrics["height"] * scale_mult)
            model_name = "hlky__RealESRGAN_x4plus_anime_6B__diffusion_pytorch_model.safetensors"

            in_b64 = base64.b64encode(input_image_path.read_bytes()).decode("utf-8")
            payload_json = json.dumps(
                {
                    "task": "UPSCALE_4X_STOCK",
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
                    "model": model_name,
                },
                ensure_ascii=False,
            )

            raw_result = client.predict(payload_json, api_name="/upscale_anime")
            elapsed = round(time.perf_counter() - t0, 2)
            if isinstance(raw_result, str):
                try:
                    raw_result = json.loads(raw_result)
                except Exception:
                    pass

            temp_upscaled_path.parent.mkdir(parents=True, exist_ok=True)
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
                    temp_upscaled_path.write_bytes(base64.b64decode(b64_str))
                    saved_ok = True
                else:
                    cand = raw_result.get("image_path") or raw_result.get("path") or raw_result.get("output_path")
                    if cand and Path(str(cand)).exists():
                        shutil.copy2(str(cand), str(temp_upscaled_path))
                        saved_ok = True
            elif isinstance(raw_result, (str, Path)) and Path(str(raw_result)).exists():
                shutil.copy2(str(raw_result), str(temp_upscaled_path))
                saved_ok = True

            if not saved_ok or not temp_upscaled_path.exists() or temp_upscaled_path.stat().st_size < 512:
                return {
                    "ok": False,
                    "backend_used": "HF_SPACE_API",
                    "space_id": self.vault.space_id,
                    "elapsed_sec": elapsed,
                    "error": f"HF Space respons Upscale tidak sah: {str(raw_result)[:400]}",
                }

            return {
                "ok": True,
                "backend_used": "HF_SPACE_API",
                "model_used": model_name,
                "raw_upscaled_path": str(temp_upscaled_path),
                "upscale_elapsed_sec": elapsed,
            }
        except Exception as exc:
            return {
                "ok": False,
                "backend_used": "HF_SPACE_API",
                "space_id": self.vault.space_id,
                "elapsed_sec": round(time.perf_counter() - t0, 2),
                "error": str(exc),
            }

    def package_stock_image(
        self,
        *,
        input_image_path: str | Path,
        output_path: str | Path,
        preview_path: Optional[str | Path] = None,
        upscale_repeats: int = DEFAULT_UPSCALE_REPEATS,
        min_megapixels: float = DEFAULT_TARGET_MIN_MP,
        dpi: int = DEFAULT_STOCK_DPI,
        min_file_mb: Optional[float] = None,
        max_file_mb: Optional[float] = None,
        title: str = "",
        description: str = "",
        keywords: Optional[List[str]] = None,
        tile_size: int = DEFAULT_TILE_SIZE,
        threads: int = DEFAULT_CPU_THREADS,
        backend: Optional[str] = None,
        auto_download_models: bool = True,
        auto_install_sd_cli: bool = True,
        use_distributed_lock: bool = False,
    ) -> Dict[str, Any]:
        """
        Membesarkan imej 4x (lorong LIGHT RAM-aware queue) dan membungkusnya
        kepada aset stok komersial 300 DPI >= 4.0 MP.
        """
        t_start = time.perf_counter()
        src_img = Path(input_image_path)
        if not src_img.exists() or not src_img.is_file():
            raise FileNotFoundError(f"Imej input tidak ditemui: {src_img}")

        in_metrics = self._inspect_image_metrics(src_img)
        expected_ratio = in_metrics["width"] / max(1, in_metrics["height"])
        out_p = Path(output_path)
        prev_p = Path(preview_path) if preview_path is not None else None
        temp_raw_up = out_p.parent / f".tmp_a12_up_{os.getpid()}_{int(time.time() * 1000)}.png"

        chosen_backend = (backend or self.default_backend).strip().upper()
        if chosen_backend == "AUTO":
            caps = self.get_capabilities()
            chosen_backend = "LOCAL_SD_CLI" if caps["local_sd_cli_ready"] else "HF_SPACE_API"

        try:
            with self.vault.acquire_inference_slot(
                lane="LIGHT",
                model_tag="realesrgan_4x_packager",
                use_distributed_lock=use_distributed_lock,
            ) as queue_meta:
                if chosen_backend == "LOCAL_SD_CLI":
                    up_res = self._run_local_sd_cli(
                        input_image_path=src_img,
                        temp_upscaled_path=temp_raw_up,
                        upscale_repeats=upscale_repeats,
                        tile_size=tile_size,
                        threads=threads,
                        auto_download_models=auto_download_models,
                        auto_install_sd_cli=auto_install_sd_cli,
                    )
                elif chosen_backend == "HF_SPACE_API":
                    up_res = self._run_hf_space_fifo(
                        input_image_path=src_img,
                        temp_upscaled_path=temp_raw_up,
                        in_metrics=in_metrics,
                        upscale_repeats=upscale_repeats,
                    )
                else:
                    raise ValueError(f"Mod backend tidak sah: '{chosen_backend}'.")

            if not up_res.get("ok"):
                return up_res

            pkg_info = self._finalize_commercial_package(
                raw_upscaled_path=temp_raw_up,
                final_output_path=out_p,
                expected_aspect_ratio=expected_ratio,
                min_megapixels=min_megapixels,
                dpi=dpi,
                min_file_mb=min_file_mb,
                max_file_mb=max_file_mb,
                title=title,
                description=description,
                keywords=keywords,
                preview_path=prev_p,
            )

            final_file = Path(str(pkg_info["final_path"]))
            sha256_hex, file_size_bytes = self._compute_sha256_and_size(final_file)
            total_elapsed = round(time.perf_counter() - t_start, 2)

            return {
                "ok": True,
                "backend_used": up_res["backend_used"],
                "model_used": up_res.get("model_used"),
                "input_path": str(src_img),
                "input_dimensions": in_metrics["dimensions"],
                "input_megapixels": in_metrics["megapixels"],
                "output_path": str(final_file),
                "output_width": pkg_info["final_width"],
                "output_height": pkg_info["final_height"],
                "output_dimensions": pkg_info["final_dimensions"],
                "output_megapixels": pkg_info["final_megapixels"],
                "dpi": pkg_info["dpi"],
                "meets_4mp_stock_standard": pkg_info["meets_4mp_stock_standard"],
                "file_size_bytes": file_size_bytes,
                "file_size_mb": round(file_size_bytes / (1024.0 * 1024.0), 2),
                "sha256_hash": sha256_hex,
                "preview_path": pkg_info["preview_path"],
                "preview_kb": pkg_info["preview_kb"],
                "queue_wait_sec": queue_meta.get("queue_wait_sec", 0.0),
                "elapsed_sec": total_elapsed,
                "error": None,
            }
        finally:
            temp_raw_up.unlink(missing_ok=True)


# [PENANDA FUNGSI: A12_03_SINGLETON_DAN_HELPER_IMPORT]
_DEFAULT_STOCK_PACKAGER: Optional[StockUpscalePackager] = None


def get_stock_packager() -> StockUpscalePackager:
    global _DEFAULT_STOCK_PACKAGER
    if _DEFAULT_STOCK_PACKAGER is None:
        _DEFAULT_STOCK_PACKAGER = StockUpscalePackager()
    return _DEFAULT_STOCK_PACKAGER


def package_commercial_stock_image(
    input_image_path: str | Path,
    output_path: str | Path,
    preview_path: Optional[str | Path] = None,
    min_megapixels: float = DEFAULT_TARGET_MIN_MP,
    dpi: int = DEFAULT_STOCK_DPI,
    min_file_mb: Optional[float] = None,
    max_file_mb: Optional[float] = None,
    title: str = "",
    description: str = "",
    keywords: Optional[List[str]] = None,
    backend: str = "AUTO",
) -> Dict[str, Any]:
    return get_stock_packager().package_stock_image(
        input_image_path=input_image_path,
        output_path=output_path,
        preview_path=preview_path,
        min_megapixels=min_megapixels,
        dpi=dpi,
        min_file_mb=min_file_mb,
        max_file_mb=max_file_mb,
        title=title,
        description=description,
        keywords=keywords,
        backend=backend,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="A12: Peningkat 4x & Pembungkus Stok Komersial 300 DPI")
    parser.add_argument("--dry-run", action="store_true", help="Papar status keupayaan Stock Packager.")
    args = parser.parse_args()
    print(json.dumps(get_stock_packager().get_capabilities(), indent=2, ensure_ascii=False))
