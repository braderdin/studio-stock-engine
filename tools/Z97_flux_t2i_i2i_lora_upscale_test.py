#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE - UJIAN T2I, I2I + LORA & UPSCALE 4X (Z97)
# LOKASI: /home/braderdin/studio-stock-engine/tools/Z97_flux_t2i_i2i_lora_upscale_test.py
#
# ALIRAN UJIAN (ZERO-QUOTA CPU BASIC 16GB RAM + FIFO):
# 1. Mengesahkan konfigurasi A06 (Vault & HF Space `braderdin007/mini-engine`)
#    tanpa sebarang penggunaan `@spaces.GPU` / ZeroGPU.
# 2. Menjana prompt terperinci Bahasa Inggeris menggunakan A04 LLM Stateless
#    dan 1 fail templat `.txt` dari `/home/braderdin/studio-stock-engine/tools/prompts/`.
# 3. Menjalankan T2I (A07) merentasi pelbagai nisbah aspek:
#    - Lukisan Minyak (16:9 melintang - 480x272)
#    - Pemandangan Gaya Realistik (9:16 menegak - 320x576)
#    - Lukisan Lakaran Crayon (4:3 melintang - 448x336)
# 4. Menjalankan I2I + Consistency LoRA (A08) pada nisbah 3:4 menegak (336x448).
# 5. Membesarkan kesemua hasil menggunakan RealESRGAN 4x (A09) dengan sasaran
#    saiz fail ~3-5 MB per aset serta menyimpan salinan kecil (< 350 KB)
#    untuk perkongsian mudah ke Gemini.
# ==============================================================================

import argparse
import json
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

PROJECT_ROOT = Path("/home/braderdin/studio-stock-engine")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Import 5 Modul Teras Sahaja (A04, A06, A07, A08, A09)
from core.A04_llm_stateless_engine import clean_generated_line, get_llm_engine
from core.A06_hf_vault_cache_manager import get_vault_manager
from core.A07_flux_t2i_engine import get_t2i_engine
from core.A08_flux_i2i_lora_engine import get_i2i_lora_engine
from core.A09_realesrgan_upscale_engine import get_upscale_engine

TOOLS_DIR = PROJECT_ROOT / "tools"
PROMPTS_DIR = TOOLS_DIR / "prompts"
DATA_SUBDIR = TOOLS_DIR / "data" / "Z97_flux_t2i_i2i_lora_upscale_test"

PROMPT_TEMPLATE_FILE = PROMPTS_DIR / "Z97_english_art_prompt_template.txt"
REPORT_JSON_FILE = DATA_SUBDIR / "z97_pipeline_report.json"

console = Console()

# Pelan 3 Tugasan T2I (16:9, 9:16, 4:3) + 1 Tugasan I2I LoRA (3:4)
T2I_JOBS: List[Dict[str, Any]] = [
    {
        "job_code": "01_oil_painting_16x9",
        "title_bm": "Lukisan Minyak (16:9 Melintang)",
        "art_style": "Classical Impasto Oil Painting on textured linen canvas, visible palette knife brushstrokes, rich layered pigments",
        "scene_concept": "Golden sunset over a quiet European riverside village with stone bridge, warm lantern reflections on rippling water, cypress trees",
        "aspect_label": "16:9 Landscape",
        "width": 480,
        "height": 272,
    },
    {
        "job_code": "02_realistic_scenery_9x16",
        "title_bm": "Pemandangan Realistik (9:16 Menegak)",
        "art_style": "Photorealistic natural landscape photography, crisp morning sunlight, natural atmospheric depth, authentic foliage textures",
        "scene_concept": "Misty highland tea plantation valley at sunrise in Malaysia with winding dirt path, dramatic sunbeams piercing mountain clouds",
        "aspect_label": "9:16 Portrait",
        "width": 320,
        "height": 576,
    },
    {
        "job_code": "03_crayon_sketch_4x3",
        "title_bm": "Lukisan Lakaran Crayon (4:3 Melintang)",
        "art_style": "Hand-drawn wax crayon and oil pastel sketch illustration on rough cold-press cotton paper, expressive textured strokes",
        "scene_concept": "Cozy vintage wooden bookstore corner with stacked books, steaming ceramic mug on desk, warm afternoon window light",
        "aspect_label": "4:3 Landscape",
        "width": 448,
        "height": 336,
    },
]

I2I_LORA_JOB: Dict[str, Any] = {
    "job_code": "04_i2i_lora_consist_3x4",
    "title_bm": "I2I + Consistency LoRA (3:4 Menegak)",
    "source_job_code": "01_oil_painting_16x9",
    "art_style": "Refined painterly oil & gouache illustration maintaining consistent architectural and lighting identity",
    "scene_concept": "Same riverside village stone bridge transformed into tranquil twilight blue hour with glowing warm cottage windows and mist",
    "aspect_label": "3:4 Portrait",
    "width": 336,
    "height": 448,
    "strength": 0.58,
    "lora_strength": 0.85,
}


def now_ts() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log_step(tag: str, msg: str, elapsed: Optional[float] = None) -> None:
    dur = f" [bold yellow]({elapsed:.2f}s)[/bold yellow]" if elapsed is not None else ""
    console.print(f"[dim][{now_ts()}][/dim] [bold cyan]{tag}[/bold cyan] {msg}{dur}")


def print_detailed_error(exc: BaseException, context_label: str = "") -> None:
    """Memaparkan fail, nombor baris kod, dan punca ralat secara terperinci di terminal."""
    tb_entries = traceback.extract_tb(exc.__traceback__)
    lines_info: List[str] = []
    for frame in tb_entries:
        lines_info.append(
            f"• Fail: [yellow]{frame.filename}[/yellow] | Baris: [bold red]{frame.lineno}[/bold red] | "
            f"Fungsi: [cyan]{frame.name}[/cyan]\n  Kod : [dim]{frame.line}[/dim]"
        )
    header = f"[bold red]RALAT DIKESAN ({context_label})[/bold red]\n" if context_label else "[bold red]RALAT DIKESAN[/bold red]\n"
    body = (
        f"{header}"
        f"[bold white]Jenis Ralat:[/bold white] {type(exc).__name__}: {exc}\n\n"
        f"[bold underline]Jejak Baris Kod:[/bold underline]\n" + ("\n".join(lines_info) or "Tiada traceback.")
    )
    console.print(Panel(body, title="Diagnostik Ralat Z97", border_style="red"))


# [PENANDA FUNGSI: Z97_01_PENYELARAS_SAIZ_3_HINGGA_5MB_DAN_PREVIEW]
def save_target_3_to_5mb_and_preview(
    upscaled_raw_path: Path,
    final_3_5mb_path: Path,
    small_preview_path: Path,
    target_min_mb: float = 3.0,
    target_max_mb: float = 5.0,
) -> Dict[str, Any]:
    """
    Menyelaraskan fail hasil upscale supaya berada dalam julat sasaran ~3.0 - 5.0 MB
    dan menjana salinan kecil (< 350 KB) untuk dikongsi kepada Gemini.
    """
    with Image.open(upscaled_raw_path) as im_orig:
        im_rgb = im_orig.convert("RGB")
        orig_w, orig_h = im_rgb.size

        # 1. Simpan salinan kecil (< 350 KB, max sisi 960px) untuk perkongsian pantas
        small_preview_path.parent.mkdir(parents=True, exist_ok=True)
        im_small = im_rgb.copy()
        im_small.thumbnail((960, 960), Image.Resampling.LANCZOS)
        im_small.save(small_preview_path, format="JPEG", quality=82, optimize=True)
        small_kb = round(small_preview_path.stat().st_size / 1024.0, 2)

        # 2. Bina fail beresolusi tinggi sasaran 3.0 - 5.0 MB
        final_3_5mb_path.parent.mkdir(parents=True, exist_ok=True)
        work_im = im_rgb.copy()

        # Jika dimensi masih terlalu kecil untuk mencapai >= 3 MB, tingkatkan skala secara halus
        for _ in range(4):
            work_im.save(final_3_5mb_path, format="PNG", compress_level=1)
            cur_mb = final_3_5mb_path.stat().st_size / (1024.0 * 1024.0)
            if cur_mb >= target_min_mb:
                break
            nw = int(work_im.width * 1.35)
            nh = int(work_im.height * 1.35)
            work_im = work_im.resize((nw, nh), Image.Resampling.LANCZOS)

        cur_mb = final_3_5mb_path.stat().st_size / (1024.0 * 1024.0)
        # Jika melebihi 5.0 MB pada PNG, laraskan tahap mampatan PNG atau simpan JPEG kualiti tinggi
        if cur_mb > target_max_mb:
            for c_lvl in (4, 6, 9):
                work_im.save(final_3_5mb_path, format="PNG", compress_level=c_lvl, optimize=True)
                cur_mb = final_3_5mb_path.stat().st_size / (1024.0 * 1024.0)
                if cur_mb <= target_max_mb:
                    break

        if cur_mb > target_max_mb:
            # Jika masih > 5.0 MB, simpan sebagai JPEG kualiti tinggi (96 -> 88) pada sambungan .jpg
            jpg_target = final_3_5mb_path.with_suffix(".jpg")
            for q in (97, 95, 92, 89, 85):
                work_im.save(jpg_target, format="JPEG", quality=q, subsampling=0)
                cur_mb = jpg_target.stat().st_size / (1024.0 * 1024.0)
                if cur_mb <= target_max_mb:
                    break
            if final_3_5mb_path.exists() and final_3_5mb_path != jpg_target:
                final_3_5mb_path.unlink(missing_ok=True)
            final_3_5mb_path = jpg_target

        final_w, final_h = work_im.size
        final_mb = round(final_3_5mb_path.stat().st_size / (1024.0 * 1024.0), 2)
        final_mp = round((final_w * final_h) / 1_000_000.0, 2)

    return {
        "upscaled_raw_dimensions": f"{orig_w}x{orig_h}",
        "final_hd_path": str(final_3_5mb_path),
        "final_hd_dimensions": f"{final_w}x{final_h}",
        "final_hd_megapixels": final_mp,
        "final_hd_size_mb": final_mb,
        "small_preview_path": str(small_preview_path),
        "small_preview_kb": small_kb,
    }


# [PENANDA FUNGSI: Z97_02_PENJANA_PROMPT_ENGLISH_VIA_A04]
def generate_english_prompts_with_llm(template_text: str) -> Tuple[List[Dict[str, Any]], Dict[str, Any], float]:
    """Menjana prompt Bahasa Inggeris terperinci menggunakan A04 LLM Stateless (1 tugasan = 1 reset)."""
    t0 = time.perf_counter()
    llm = get_llm_engine()
    sys_prompt = (
        "You are an expert visual prompt writer for Flux.2 Klein 4B image generation. "
        "Follow the user template strictly and output ONLY one English prompt paragraph."
    )

    enriched_t2i: List[Dict[str, Any]] = []
    try:
        for job in T2I_JOBS:
            user_prompt = template_text.format(
                art_style=job["art_style"],
                scene_concept=job["scene_concept"],
                aspect_label=job["aspect_label"],
                width=job["width"],
                height=job["height"],
            )
            res = llm.generate_stateless(
                system_prompt=sys_prompt,
                user_prompt=user_prompt,
                mood_code="M6_KREATIF_INSPIRASI",
                max_tokens=1200,
                auto_unload=False,
            )
            if not res.get("ok") or not str(res.get("text") or "").strip():
                raise RuntimeError(f"A04 LLM gagal menjana prompt untuk {job['job_code']}: {res.get('error')}")
            clean_p = clean_generated_line(str(res["text"]))
            item = dict(job)
            item["generated_prompt_en"] = clean_p
            item["llm_elapsed_sec"] = res["elapsed_sec"]
            enriched_t2i.append(item)

        # Prompt untuk I2I + Consistency LoRA
        i2i_user_prompt = template_text.format(
            art_style=I2I_LORA_JOB["art_style"],
            scene_concept=I2I_LORA_JOB["scene_concept"],
            aspect_label=I2I_LORA_JOB["aspect_label"],
            width=I2I_LORA_JOB["width"],
            height=I2I_LORA_JOB["height"],
        )
        i2i_res = llm.generate_stateless(
            system_prompt=sys_prompt,
            user_prompt=i2i_user_prompt,
            mood_code="M6_KREATIF_INSPIRASI",
            max_tokens=1200,
            auto_unload=True,
        )
        if not i2i_res.get("ok") or not str(i2i_res.get("text") or "").strip():
            raise RuntimeError(f"A04 LLM gagal menjana prompt I2I: {i2i_res.get('error')}")

        enriched_i2i = dict(I2I_LORA_JOB)
        enriched_i2i["generated_prompt_en"] = clean_generated_line(str(i2i_res["text"]))
        enriched_i2i["llm_elapsed_sec"] = i2i_res["elapsed_sec"]
    finally:
        llm.unload()

    return enriched_t2i, enriched_i2i, round(time.perf_counter() - t0, 2)


# [PENANDA FUNGSI: Z97_03_ALIRAN_UTAMA_UJIAN_Z97]
def run_z97_pipeline(backend_override: str = "AUTO") -> None:
    t_global_start = time.perf_counter()
    DATA_SUBDIR.mkdir(parents=True, exist_ok=True)
    run_id = f"z97_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    console.print(
        Panel.fit(
            f"[bold cyan]STUDIO-STOCK-ENGINE :: UJIAN T2I, I2I + LORA & UPSCALE 4X (Z97)[/bold cyan]\n"
            f"[dim]Run ID: {run_id} | Polisi: Zero-Quota CPU Basic 16GB RAM + FIFO (Tiada @spaces.GPU)[/dim]",
            border_style="cyan",
        )
    )

    # Langkah 1: Pengesahan Vault & Polisi Zero-Quota (A06, A07, A08, A09)
    t0 = time.perf_counter()
    log_step("[1/5 INFRA]", "Menyemak konfigurasi Vault & keupayaan T2I / I2I / Upscale (A06-A09)...")
    vault_info = get_vault_manager().get_inventory_status()
    t2i_engine = get_t2i_engine()
    i2i_engine = get_i2i_lora_engine()
    upscale_engine = get_upscale_engine()

    t2i_caps = t2i_engine.get_capabilities()
    i2i_caps = i2i_engine.get_capabilities()
    up_caps = upscale_engine.get_capabilities()
    t_infra = round(time.perf_counter() - t0, 2)

    active_mode = backend_override.upper() if backend_override.upper() != "AUTO" else (
        "LOCAL_SD_CLI" if t2i_caps["local_sd_cli_ready"] else "HF_SPACE_API"
    )
    log_step(
        "[1/5 INFRA]",
        f"Vault: [green]{vault_info['vault_repo']}[/green] | Space: [green]{vault_info['hf_space_id']}[/green] | "
        f"Backend Aktif: [bold yellow]{active_mode}[/bold yellow] (ZeroGPU=False)",
        elapsed=t_infra,
    )

    # Langkah 2: Jana Prompt Bahasa Inggeris Terperinci menggunakan A04 LLM
    t0 = time.perf_counter()
    log_step("[2/5 LLM EN]", "Menjana 4 prompt terperinci dalam Bahasa Inggeris menggunakan A04 LLM...")
    template_text = PROMPT_TEMPLATE_FILE.read_text(encoding="utf-8").strip()
    t2i_jobs_ready, i2i_job_ready, t_llm = generate_english_prompts_with_llm(template_text)
    log_step("[2/5 LLM EN]", f"4 prompt Bahasa Inggeris siap dijana secara stateless", elapsed=t_llm)

    for j in t2i_jobs_ready + [i2i_job_ready]:
        console.print(
            Panel(
                f"[bold yellow]{j['title_bm']} ({j['width']}x{j['height']}):[/bold yellow]\n{j['generated_prompt_en']}",
                border_style="blue",
            )
        )

    # Langkah 3: Penjanaan T2I (A07) untuk 3 Gaya & Nisbah Aspek (16:9, 9:16, 4:3)
    log_step("[3/5 T2I]", "Memulakan penjanaan 3 imej Text-to-Image (A07)...")
    generated_assets: Dict[str, Dict[str, Any]] = {}

    for idx, job in enumerate(t2i_jobs_ready, start=1):
        t_step = time.perf_counter()
        raw_t2i_path = DATA_SUBDIR / f"{run_id}_{job['job_code']}_raw.png"
        log_step(
            f"[3.{idx}/5 T2I]",
            f"Menjana {job['title_bm']} ({job['width']}x{job['height']})...",
        )
        t2i_res = t2i_engine.generate_t2i(
            prompt=job["generated_prompt_en"],
            output_path=raw_t2i_path,
            width=job["width"],
            height=job["height"],
            backend=backend_override,
        )
        step_dur = round(time.perf_counter() - t_step, 2)
        if not t2i_res.get("ok"):
            raise RuntimeError(f"T2I gagal bagi {job['job_code']}: {t2i_res.get('error')}")

        log_step(
            f"[3.{idx}/5 T2I]",
            f"Siap -> {raw_t2i_path.name} ({t2i_res['file_size_bytes']/1024:.1f} KB | Backend: {t2i_res['backend_used']})",
            elapsed=step_dur,
        )
        generated_assets[job["job_code"]] = {
            "meta": job,
            "gen_result": t2i_res,
            "raw_path": raw_t2i_path,
        }

    # Langkah 4: Penjanaan I2I + Consistency LoRA (A08) pada nisbah 3:4
    t_step = time.perf_counter()
    src_entry = generated_assets[i2i_job_ready["source_job_code"]]
    raw_i2i_path = DATA_SUBDIR / f"{run_id}_{i2i_job_ready['job_code']}_raw.png"
    log_step(
        "[4/5 I2I+LORA]",
        f"Menjana {i2i_job_ready['title_bm']} ({i2i_job_ready['width']}x{i2i_job_ready['height']}) "
        f"dari sumber {src_entry['raw_path'].name}...",
    )
    i2i_res = i2i_engine.generate_i2i_lora(
        init_image_path=src_entry["raw_path"],
        prompt=i2i_job_ready["generated_prompt_en"],
        output_path=raw_i2i_path,
        width=i2i_job_ready["width"],
        height=i2i_job_ready["height"],
        strength=i2i_job_ready["strength"],
        enable_lora=True,
        lora_strength=i2i_job_ready["lora_strength"],
        backend=backend_override,
    )
    t_i2i = round(time.perf_counter() - t_step, 2)
    if not i2i_res.get("ok"):
        raise RuntimeError(f"I2I + LoRA gagal: {i2i_res.get('error')}")

    log_step(
        "[4/5 I2I+LORA]",
        f"Siap -> {raw_i2i_path.name} ({i2i_res['file_size_bytes']/1024:.1f} KB | LoRA={i2i_job_ready['lora_strength']})",
        elapsed=t_i2i,
    )
    generated_assets[i2i_job_ready["job_code"]] = {
        "meta": i2i_job_ready,
        "gen_result": i2i_res,
        "raw_path": raw_i2i_path,
    }

    # Langkah 5: Upscale 4x (A09) -> Sasaran 3-5 MB + Salinan Kecil untuk Gemini
    log_step("[5/5 UPSCALE]", "Memulakan RealESRGAN 4x Upscale (A09) & penyediaan fail 3-5 MB + salinan kecil...")
    final_records: List[Dict[str, Any]] = []

    for idx, (j_code, entry) in enumerate(generated_assets.items(), start=1):
        t_step = time.perf_counter()
        up_raw_path = DATA_SUBDIR / f"{run_id}_{j_code}_up4x_raw.png"
        hd_3_5mb_path = DATA_SUBDIR / f"{run_id}_{j_code}_HD_3to5MB.png"
        small_share_path = DATA_SUBDIR / f"{run_id}_{j_code}_SMALL_GEMINI.jpg"

        up_res = upscale_engine.upscale_4x(
            input_image_path=entry["raw_path"],
            output_path=up_raw_path,
            upscale_repeats=1,
            backend=backend_override,
        )
        if not up_res.get("ok"):
            raise RuntimeError(f"Upscale 4x gagal bagi {j_code}: {up_res.get('error')}")

        size_pack = save_target_3_to_5mb_and_preview(
            upscaled_raw_path=up_raw_path,
            final_3_5mb_path=hd_3_5mb_path,
            small_preview_path=small_share_path,
            target_min_mb=3.0,
            target_max_mb=5.0,
        )
        # Buang fail perantaraan _up4x_raw.png supaya folder kekal kemas
        up_raw_path.unlink(missing_ok=True)
        step_dur = round(time.perf_counter() - t_step, 2)

        log_step(
            f"[5.{idx}/5 UPSCALE]",
            f"{j_code} -> HD: [bold green]{size_pack['final_hd_size_mb']} MB[/bold green] "
            f"({size_pack['final_hd_dimensions']} / {size_pack['final_hd_megapixels']} MP) | "
            f"Small Gemini: [cyan]{size_pack['small_preview_kb']} KB[/cyan]",
            elapsed=step_dur,
        )

        final_records.append({
            "job_code": j_code,
            "title_bm": entry["meta"]["title_bm"],
            "aspect_label": entry["meta"]["aspect_label"],
            "prompt_en": entry["meta"]["generated_prompt_en"],
            "base_dimensions": f"{entry['meta']['width']}x{entry['meta']['height']}",
            "upscale_4x_dimensions": size_pack["upscaled_raw_dimensions"],
            "final_hd_dimensions": size_pack["final_hd_dimensions"],
            "final_hd_megapixels": size_pack["final_hd_megapixels"],
            "final_hd_size_mb": size_pack["final_hd_size_mb"],
            "final_hd_path": size_pack["final_hd_path"],
            "small_preview_kb": size_pack["small_preview_kb"],
            "small_preview_path": size_pack["small_preview_path"],
            "elapsed_sec": step_dur,
        })

    total_elapsed = round(time.perf_counter() - t_global_start, 2)
    report_payload = {
        "run_id": run_id,
        "timestamp": now_ts(),
        "total_elapsed_sec": total_elapsed,
        "hardware_policy": "CPU_BASIC_16GB_RAM_FIFO_ZERO_GPU_DISABLED",
        "hf_space_id": vault_info["hf_space_id"],
        "outputs": final_records,
    }
    REPORT_JSON_FILE.write_text(json.dumps(report_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Jadual Ringkasan Akhir Rich
    tbl = Table(title=f"Ringkasan Ujian Z97 ({run_id}) | Jumlah Masa: {total_elapsed:.2f}s", border_style="green")
    tbl.add_column("Gaya & Nisbah", style="cyan")
    tbl.add_column("Saiz Asal", style="white")
    tbl.add_column("Upscale 4x -> HD (3-5MB)", style="green")
    tbl.add_column("Fail Kecil Gemini", style="yellow")

    for rec in final_records:
        tbl.add_row(
            rec["title_bm"],
            rec["base_dimensions"],
            f"{rec['final_hd_dimensions']} ({rec['final_hd_megapixels']} MP | {rec['final_hd_size_mb']} MB)",
            f"{Path(rec['small_preview_path']).name} ({rec['small_preview_kb']} KB)",
        )
    console.print(tbl)


def run_dry_check() -> None:
    """Semakan dry-run tanpa panggilan API/model berat."""
    DATA_SUBDIR.mkdir(parents=True, exist_ok=True)
    v = get_vault_manager().get_inventory_status()
    t2i = get_t2i_engine().get_capabilities()
    i2i = get_i2i_lora_engine().get_capabilities()
    up = get_upscale_engine().get_capabilities()
    log_step(
        "[DRY-RUN Z97]",
        f"PromptTpl={PROMPT_TEMPLATE_FILE.exists()} | Space={v['hf_space_id']} | "
        f"HF_Token={v['hf_token_configured']} | T2I_Local={t2i['local_sd_cli_ready']} | "
        f"I2I_Local={i2i['local_sd_cli_ready']} | Upscale_Local={up['local_sd_cli_ready']} | ZeroGPU=DISABLED",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Z97: Ujian T2I, I2I + Consistency LoRA & RealESRGAN 4x")
    parser.add_argument("--dry-run", action="store_true", help="Jalankan semakan dry-run pantas.")
    parser.add_argument(
        "--backend",
        type=str,
        default="AUTO",
        choices=("AUTO", "LOCAL_SD_CLI", "HF_SPACE_API"),
        help="Pilih backend pelaksanaan (lalai: AUTO).",
    )
    args = parser.parse_args()

    try:
        if args.dry_run:
            run_dry_check()
        else:
            run_z97_pipeline(backend_override=args.backend)
    except Exception as exc:
        print_detailed_error(exc, context_label="Z97_flux_t2i_i2i_lora_upscale_test.py")
        sys.exit(1)
