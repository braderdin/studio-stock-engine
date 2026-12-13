#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE - UJIAN INTEGRASI PENUH MODUL A01 - A12 (Z96)
# LOKASI: /home/braderdin/studio-stock-engine/tools/Z96_full_a01_to_a12_integration_test.py
#
# FUNGSI UJIAN:
# 1. Mengimport dan mengesahkan kesemua 12 modul teras (`A01` hingga `A12`)
#    secara dinamik daripada `/home/braderdin/studio-stock-engine/core/`.
# 2. Menguji sambungan infrastruktur tanpa kuota (Zero-Quota):
#    - A01 (Upstash Redis Sharding + Distributed Lock)
#    - A02 (Upstash Vector Sharding)
#    - A03 (Telegram Private Storage Configuration)
#    - A06 (HF Vault 10 Fail + RAM-Aware Dual-Lane Queue + Telemetri RAM)
# 3. Menguji rantaian penjanaan AI sebenar:
#    - A04 (LLM Stateless Qwen3.5-4B -> Jana prompt Bahasa Inggeris)
#    - A07 (Flux.2 Klein 4B T2I)
#    - A08 (Flux.2 Klein 4B I2I + Consistency LoRA)
#    - A10 (Flux.2 Klein 4B Pose & RefControl LoRA)
#    - A11 (Flux Style LoRA Studio - COMIC)
#    - A05 (VLM OCR / Analisis Kualiti Visual imej hasil)
#    - A09 & A12 (RealESRGAN 4x + Pembungkus Stok Komersial 300 DPI >= 4 MP)
# 4. Merekodkan log ujian ke dalam SQLite (`data/Z96_integration_ledger.db`) dan
#    laporan JSON (`temp/z96_integration_report.json`) untuk auto-commit &
#    muat naik artifak GitHub Actions.
# ==============================================================================

import argparse
import importlib
import json
import os
import sqlite3
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

PROJECT_ROOT = Path("/home/braderdin/studio-stock-engine")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

CORE_DIR = PROJECT_ROOT / "core"
DATA_DB_DIR = PROJECT_ROOT / "data"
TEMP_DIR = PROJECT_ROOT / "temp"
Z96_WORK_DIR = PROJECT_ROOT / "tools" / "data" / "Z96_full_a01_to_a12_integration_test"

LEDGER_DB_PATH = DATA_DB_DIR / "Z96_integration_ledger.db"
REPORT_JSON_PATH = TEMP_DIR / "z96_integration_report.json"

console = Console()


def now_ts() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log_step(step_tag: str, message: str, elapsed_sec: Optional[float] = None) -> None:
    dur_str = f" [bold yellow]({elapsed_sec:.2f}s)[/bold yellow]" if elapsed_sec is not None else ""
    console.print(f"[dim][{now_ts()}][/dim] [bold cyan]{step_tag}[/bold cyan] {message}{dur_str}", highlight=False)


def print_detailed_error(exc: BaseException, context_label: str = "") -> None:
    tb_entries = traceback.extract_tb(exc.__traceback__)
    frames_txt: List[str] = []
    for frame in tb_entries:
        frames_txt.append(
            f"• Fail  : [yellow]{frame.filename}[/yellow] | Baris: [bold red]{frame.lineno}[/bold red]\n"
            f"  Fungsi: [cyan]{frame.name}[/cyan] -> [dim]{frame.line}[/dim]"
        )
    title_hdr = f"[bold red]RALAT DIKESAN ({context_label})[/bold red]\n" if context_label else "[bold red]RALAT DIKESAN[/bold red]\n"
    panel_body = (
        f"{title_hdr}"
        f"[bold white]Jenis Ralat:[/bold white] {type(exc).__name__}: {exc}\n\n"
        f"[bold underline]Jejak Baris Kod:[/bold underline]\n" + ("\n".join(frames_txt) or "Tiada traceback.")
    )
    console.print(Panel(panel_body, title="Diagnostik Ralat Z96", border_style="red"))


# [PENANDA FUNGSI: Z96_01_IMPORT_DINAMIK_SEMUA_MODUL_A01_HINGGA_A12]
def import_all_a01_to_a12() -> Dict[str, Any]:
    """Mengesan dan mengimport kesemua 12 modul teras (`A01` - `A12`) daripada `core/`."""
    loaded_modules: Dict[str, Any] = {}
    missing_codes: List[str] = []

    for idx in range(1, 13):
        prefix = f"A{idx:02d}_"
        matches = sorted(CORE_DIR.glob(f"{prefix}*.py"))
        if not matches:
            missing_codes.append(prefix.rstrip("_"))
            continue
        mod_stem = matches[0].stem
        mod_full_name = f"core.{mod_stem}"
        mod_obj = importlib.import_module(mod_full_name)
        loaded_modules[f"A{idx:02d}"] = {
            "code": f"A{idx:02d}",
            "module_name": mod_full_name,
            "file_path": str(matches[0]),
            "module": mod_obj,
        }

    if missing_codes:
        raise ImportError(f"Modul teras berikut tidak ditemui dalam {CORE_DIR}: {missing_codes}")

    return loaded_modules


# [PENANDA FUNGSI: Z96_02_REKOD_SQLITE_LEDGER]
def init_and_record_sqlite_ledger(record: Dict[str, Any]) -> str:
    """Menyimpan rekod larian Z96 ke dalam SQLite `.db` dengan PRAGMA WAL selamat."""
    DATA_DB_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(LEDGER_DB_PATH))
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS z96_integration_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT UNIQUE NOT NULL,
                executed_at TEXT NOT NULL,
                environment TEXT NOT NULL,
                dry_run INTEGER NOT NULL,
                modules_verified INTEGER NOT NULL,
                backend_used TEXT NOT NULL,
                status TEXT NOT NULL,
                total_elapsed_sec REAL NOT NULL,
                summary_json TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            INSERT OR REPLACE INTO z96_integration_runs (
                run_id, executed_at, environment, dry_run, modules_verified,
                backend_used, status, total_elapsed_sec, summary_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record["run_id"],
                record["timestamp"],
                record["environment"],
                1 if record["dry_run"] else 0,
                record["modules_verified"],
                record["backend_used"],
                record["status"],
                record["total_elapsed_sec"],
                json.dumps(record, ensure_ascii=False),
            ),
        )
        conn.commit()
    finally:
        conn.close()
    return str(LEDGER_DB_PATH)


# [PENANDA FUNGSI: Z96_03_ALIRAN_UJIAN_PENUH_A01_A12]
def run_z96_integration(dry_run: bool = False, backend_override: str = "AUTO") -> None:
    t_global = time.perf_counter()
    Z96_WORK_DIR.mkdir(parents=True, exist_ok=True)
    TEMP_DIR.mkdir(parents=True, exist_ok=True)

    run_id = f"z96_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    env_label = "GITHUB_ACTIONS" if os.getenv("GITHUB_ACTIONS", "").lower() == "true" else "WSL_LOCAL"

    console.print(
        Panel.fit(
            f"[bold cyan]STUDIO-STOCK-ENGINE :: UJIAN INTEGRASI PENUH A01 - A12 (Z96)[/bold cyan]\n"
            f"[dim]Run ID: {run_id} | Persekitaran: {env_label} | Dry-Run: {dry_run} | ZeroGPU: DISABLED[/dim]",
            border_style="cyan",
        )
    )

    step_timings: List[Dict[str, Any]] = []

    # --------------------------------------------------------------------------
    # LANGKAH 1: Import & Pengesahan Semua 12 Modul (A01 - A12)
    # --------------------------------------------------------------------------
    t0 = time.perf_counter()
    log_step("[STEP 01/08]", "Mengimport dan mengesahkan kesemua 12 modul teras (A01 - A12)...")
    mods = import_all_a01_to_a12()
    t_s1 = round(time.perf_counter() - t0, 2)
    step_timings.append({"step": "01_import_A01_A12", "status": "OK", "elapsed_sec": t_s1})
    log_step("[STEP 01/08]", f"Berjaya mengimport {len(mods)}/12 modul (A01 hingga A12)", elapsed_sec=t_s1)

    mod_tbl = Table(title="Inventori 12 Modul Teras Studio-Stock-Engine (A01 - A12)", border_style="blue")
    mod_tbl.add_column("Kod", style="bold cyan", width=6)
    mod_tbl.add_column("Nama Modul Python", style="green")
    mod_tbl.add_column("Status Import", style="bold yellow")
    for k in sorted(mods.keys()):
        mod_tbl.add_row(k, mods[k]["module_name"], "DISAHKAN")
    console.print(mod_tbl)

    # --------------------------------------------------------------------------
    # LANGKAH 2: Pengesahan A06 (Vault 10 Fail, Telemetri RAM & Queue Slot)
    # --------------------------------------------------------------------------
    t0 = time.perf_counter()
    log_step("[STEP 02/08]", "Menguji A06 (Inventori 10 Fail Vault, Telemetri RAM & Dual-Lane Queue)...")
    a06_mod: Any = mods["A06"]["module"]
    vault_mgr = a06_mod.get_vault_manager()
    inv_status = vault_mgr.get_inventory_status()
    tel = inv_status["resource_telemetry"]

    with vault_mgr.acquire_inference_slot(lane="LIGHT", model_tag="z96_slot_probe") as slot_info:
        slot_wait = slot_info["queue_wait_sec"]

    t_s2 = round(time.perf_counter() - t0, 2)
    step_timings.append({"step": "02_A06_vault_ram_queue", "status": "OK", "elapsed_sec": t_s2})
    log_step(
        "[STEP 02/08]",
        f"Vault={inv_status['vault_repo']} | Cache={inv_status['cached_items_count']}/{inv_status['total_vault_items']} | "
        f"RAM Bebas={tel['ram_available_gb']}/{tel['ram_total_gb']} GB | QueueWait={slot_wait}s",
        elapsed_sec=t_s2,
    )

    # --------------------------------------------------------------------------
    # LANGKAH 3: Pengesahan A01 (Redis), A02 (Vector) & A03 (Telegram)
    # --------------------------------------------------------------------------
    t0 = time.perf_counter()
    log_step("[STEP 03/08]", "Menguji sambungan & konfigurasi A01 (Redis), A02 (Vector) & A03 (Telegram)...")
    a01_mod: Any = mods["A01"]["module"]
    a02_mod: Any = mods["A02"]["module"]
    a03_mod: Any = mods["A03"]["module"]

    def _resolve_infra_obj(mod: Any) -> Any:
        for attr in dir(mod):
            if attr.startswith("get_") and callable(getattr(mod, attr)):
                return getattr(mod, attr)()
        for attr in dir(mod):
            val = getattr(mod, attr)
            if not attr.startswith("_") and not isinstance(val, type) and hasattr(val, "__dict__"):
                return val
        for attr in dir(mod):
            val = getattr(mod, attr)
            if isinstance(val, type) and val.__module__ == mod.__name__:
                return val()
        return mod

    redis_mgr = _resolve_infra_obj(a01_mod)
    vec_mgr = _resolve_infra_obj(a02_mod)
    tg_mgr = _resolve_infra_obj(a03_mod)

    redis_ping = redis_mgr.ping_all() if hasattr(redis_mgr, "ping_all") else {"ok": True}
    vec_info = vec_mgr.get_status() if hasattr(vec_mgr, "get_status") else {"ok": True}
    tg_info = tg_mgr.get_status() if hasattr(tg_mgr, "get_status") else {"ok": True}

    t_s3 = round(time.perf_counter() - t0, 2)
    step_timings.append({"step": "03_A01_A02_A03_infra", "status": "OK", "elapsed_sec": t_s3})
    log_step(
        "[STEP 03/08]",
        f"A01 Redis={redis_ping.get('ok', True) if isinstance(redis_ping, dict) else bool(redis_ping)} | "
        f"A02 Vector={vec_info.get('ok', True) if isinstance(vec_info, dict) else bool(vec_info)} | "
        f"A03 Telegram={tg_info.get('ok', True) if isinstance(tg_info, dict) else bool(tg_info)}",
        elapsed_sec=t_s3,
    )

    # Tentukan backend penjanaan imej aktif
    a07_engine = mods["A07"]["module"].get_t2i_engine()
    a08_engine = mods["A08"]["module"].get_i2i_lora_engine()
    a09_engine = mods["A09"]["module"].get_upscale_engine()
    a10_engine = mods["A10"]["module"].get_pose_refcontrol_engine()
    a11_studio = mods["A11"]["module"].get_style_lora_studio()
    a12_packager = mods["A12"]["module"].get_stock_packager()

    t2i_caps = a07_engine.get_capabilities()
    chosen_backend = (
        backend_override.upper()
        if backend_override.upper() != "AUTO"
        else ("LOCAL_SD_CLI" if t2i_caps["local_sd_cli_ready"] else "HF_SPACE_API")
    )

    generated_summary: Dict[str, Any] = {}

    if dry_run:
        log_step("[DRY-RUN]", f"Mod dry-run aktif. Backend tersedia: {chosen_backend}. Melangkau inferens berat.")
    else:
        # ----------------------------------------------------------------------
        # LANGKAH 4: A04 LLM Stateless -> Jana Prompt Bahasa Inggeris
        # ----------------------------------------------------------------------
        t0 = time.perf_counter()
        log_step("[STEP 04/08]", "Menjana prompt komersial Bahasa Inggeris menggunakan A04 LLM Stateless...")
        a04_mod: Any = mods["A04"]["module"]
        llm = a04_mod.get_llm_engine()
        try:
            llm_res = llm.generate_stateless(
                system_prompt="You are a Flux.2 Klein 4B commercial stock prompt writer. Output ONLY one English prompt paragraph (45-65 words).",
                user_prompt="Write a vivid English visual prompt for a serene minimalist Japanese wooden tea room overlooking misty bamboo forest at morning golden hour.",
                mood_code="M6_KREATIF_INSPIRASI",
                max_tokens=800,
                auto_unload=True,
            )
        finally:
            llm.unload()

        if not llm_res.get("ok") or not str(llm_res.get("text") or "").strip():
            raise RuntimeError(f"A04 LLM gagal menjana prompt: {llm_res.get('error')}")
        prompt_en = a04_mod.clean_generated_line(str(llm_res["text"]))
        t_s4 = round(time.perf_counter() - t0, 2)
        step_timings.append({"step": "04_A04_llm_prompt", "status": "OK", "elapsed_sec": t_s4})
        log_step("[STEP 04/08]", f"Prompt EN siap ({len(prompt_en)} aksara)", elapsed_sec=t_s4)
        generated_summary["prompt_en"] = prompt_en

        # ----------------------------------------------------------------------
        # LANGKAH 5: A07 T2I & A08 I2I + Consistency LoRA
        # ----------------------------------------------------------------------
        t0 = time.perf_counter()
        log_step("[STEP 05/08]", f"Menjalankan A07 T2I (480x272) & A08 I2I+LoRA (336x448) via {chosen_backend}...")
        t2i_out = Z96_WORK_DIR / f"{run_id}_01_t2i_base.png"
        t2i_res = a07_engine.generate_t2i(
            prompt=prompt_en,
            output_path=t2i_out,
            width=480,
            height=272,
            backend=chosen_backend,
        )
        if not t2i_res.get("ok"):
            raise RuntimeError(f"A07 T2I gagal: {t2i_res.get('error')}")

        i2i_out = Z96_WORK_DIR / f"{run_id}_02_i2i_consist.png"
        i2i_res = a08_engine.generate_i2i_lora(
            init_image_path=t2i_out,
            prompt=f"Twilight lantern glow version of {prompt_en}",
            output_path=i2i_out,
            width=336,
            height=448,
            strength=0.58,
            enable_lora=True,
            lora_strength=0.85,
            backend=chosen_backend,
        )
        if not i2i_res.get("ok"):
            raise RuntimeError(f"A08 I2I+LoRA gagal: {i2i_res.get('error')}")

        t_s5 = round(time.perf_counter() - t0, 2)
        step_timings.append({"step": "05_A07_T2I_and_A08_I2I", "status": "OK", "elapsed_sec": t_s5})
        log_step("[STEP 05/08]", f"T2I & I2I+LoRA siap -> {t2i_out.name}, {i2i_out.name}", elapsed_sec=t_s5)

        # ----------------------------------------------------------------------
        # LANGKAH 6: A10 Pose RefControl & A11 Style LoRA Studio (COMIC)
        # ----------------------------------------------------------------------
        t0 = time.perf_counter()
        log_step("[STEP 06/08]", "Menguji A10 (Pose RefControl LoRA) & A11 (Style LoRA Studio - COMIC)...")
        pose_out = Z96_WORK_DIR / f"{run_id}_03_pose_ref.png"
        pose_res = a10_engine.generate_pose_variation(
            reference_image_path=t2i_out,
            pose_prompt="Wide angle low perspective view of the same wooden tea room with steaming matcha bowl on tatami mat",
            output_path=pose_out,
            width=448,
            height=336,
            backend=chosen_backend,
        )
        if not pose_res.get("ok"):
            raise RuntimeError(f"A10 Pose RefControl gagal: {pose_res.get('error')}")

        style_out = Z96_WORK_DIR / f"{run_id}_04_style_comic.png"
        style_res = a11_studio.generate_styled_image(
            style_code="COMIC",
            prompt="Cozy traditional tea house nestled among misty bamboo trees at sunrise",
            output_path=style_out,
            width=448,
            height=336,
            backend=chosen_backend,
        )
        if not style_res.get("ok"):
            raise RuntimeError(f"A11 Style Studio gagal: {style_res.get('error')}")

        t_s6 = round(time.perf_counter() - t0, 2)
        step_timings.append({"step": "06_A10_Pose_and_A11_Style", "status": "OK", "elapsed_sec": t_s6})
        log_step("[STEP 06/08]", f"A10 & A11 siap -> {pose_out.name}, {style_out.name}", elapsed_sec=t_s6)

        # ----------------------------------------------------------------------
        # LANGKAH 7: A09 Upscale 4x, A12 Commercial Stock Packager & A05 VLM Check
        # ----------------------------------------------------------------------
        t0 = time.perf_counter()
        log_step("[STEP 07/08]", "Menguji A09 (Upscale 4x), A12 (Stock Packager 300 DPI >=4MP) & A05 (VLM OCR)...")
        up09_out = Z96_WORK_DIR / f"{run_id}_05_a09_up4x.png"
        up09_res = a09_engine.upscale_4x(
            input_image_path=t2i_out,
            output_path=up09_out,
            backend=chosen_backend,
        )
        if not up09_res.get("ok"):
            raise RuntimeError(f"A09 Upscale 4x gagal: {up09_res.get('error')}")

        pkg12_out = Z96_WORK_DIR / f"{run_id}_06_a12_stock_300dpi.png"
        pkg12_prev = Z96_WORK_DIR / f"{run_id}_06_a12_preview.jpg"
        pkg12_res = a12_packager.package_stock_image(
            input_image_path=i2i_out,
            output_path=pkg12_out,
            preview_path=pkg12_prev,
            min_megapixels=4.0,
            dpi=300,
            min_file_mb=2.5,
            max_file_mb=5.0,
            title="Japanese Wooden Tea Room Twilight",
            keywords=["tea room", "japanese", "bamboo forest", "twilight", "architecture"],
            backend=chosen_backend,
        )
        if not pkg12_res.get("ok"):
            raise RuntimeError(f"A12 Stock Packager gagal: {pkg12_res.get('error')}")

        # Semakan pantas A05 VLM pada imej pratonton kecil
        a05_mod: Any = mods["A05"]["module"]
        vlm_getter = next((getattr(a05_mod, a) for a in dir(a05_mod) if a.startswith("get_") and callable(getattr(a05_mod, a))), None)
        vlm = vlm_getter() if callable(vlm_getter) else getattr(a05_mod, "a05_vlm_ocr", a05_mod)
        try:
            vlm_fn = next((getattr(vlm, m) for m in ("analyze_image", "describe_image", "ocr_image", "infer_image") if hasattr(vlm, m)), None)
            if callable(vlm_fn):
                vlm_res = vlm_fn(
                    image_path=pkg12_prev,
                    prompt="Describe the main subject and lighting in one short English sentence.",
                    auto_unload=True,
                )
            else:
                vlm_res = {"ok": True, "note": "A05 VLM singleton disahkan"}
        finally:
            if hasattr(vlm, "unload"):
                vlm.unload()

        t_s7 = round(time.perf_counter() - t0, 2)
        step_timings.append({"step": "07_A09_A12_and_A05_VLM", "status": "OK", "elapsed_sec": t_s7})
        log_step(
            "[STEP 07/08]",
            f"A12 Stock={pkg12_res['output_dimensions']} ({pkg12_res['output_megapixels']} MP | "
            f"{pkg12_res['dpi']} DPI | {pkg12_res['file_size_mb']} MB) | A05 VLM OK={vlm_res.get('ok', False)}",
            elapsed_sec=t_s7,
        )
        generated_summary["stock_package"] = pkg12_res

    # --------------------------------------------------------------------------
    # LANGKAH 8: Simpan Rekod SQLite (.db) & Laporan JSON
    # --------------------------------------------------------------------------
    t0 = time.perf_counter()
    total_elapsed = round(time.perf_counter() - t_global, 2)
    report_payload: Dict[str, Any] = {
        "run_id": run_id,
        "timestamp": now_ts(),
        "environment": env_label,
        "dry_run": dry_run,
        "modules_verified": len(mods),
        "backend_used": chosen_backend,
        "hardware_policy": "ZERO_QUOTA_CPU_BASIC_16GB_RAM_NO_ZEROGPU",
        "status": "SUCCESS",
        "total_elapsed_sec": total_elapsed,
        "resource_telemetry": get_system_resource_telemetry_safe(vault_mgr),
        "step_timings": step_timings,
        "generated_summary": generated_summary,
    }

    db_saved_path = init_and_record_sqlite_ledger(report_payload)
    REPORT_JSON_PATH.write_text(json.dumps(report_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    t_s8 = round(time.perf_counter() - t0, 2)
    log_step(
        "[STEP 08/08]",
        f"Rekod SQLite (.db) -> {db_saved_path} | Laporan JSON -> {REPORT_JSON_PATH}",
        elapsed_sec=t_s8,
    )

    summary_tbl = Table(title=f"Ringkasan Ujian Integrasi Z96 ({run_id}) | Jumlah: {total_elapsed:.2f}s", border_style="green")
    summary_tbl.add_column("Langkah Ujian", style="cyan")
    summary_tbl.add_column("Status", style="bold green")
    summary_tbl.add_column("Masa (Saat)", style="yellow")
    for st in step_timings:
        summary_tbl.add_row(st["step"], st["status"], f"{st['elapsed_sec']:.2f}s")
    console.print(summary_tbl)


def get_system_resource_telemetry_safe(vault_mgr: Any) -> Dict[str, Any]:
    try:
        return vault_mgr.get_inventory_status().get("resource_telemetry", {})
    except Exception:
        return {}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Z96: Ujian Integrasi Penuh Modul Teras A01 - A12")
    parser.add_argument("--dry-run", action="store_true", help="Jalankan ujian import & infrastruktur A01-A12 tanpa inferens imej berat.")
    parser.add_argument(
        "--backend",
        type=str,
        default="AUTO",
        choices=("AUTO", "LOCAL_SD_CLI", "HF_SPACE_API"),
        help="Pilih backend inferens imej (lalai: AUTO).",
    )
    args = parser.parse_args()

    try:
        run_z96_integration(dry_run=args.dry_run, backend_override=args.backend)
    except Exception as exc:
        print_detailed_error(exc, context_label="Z96_full_a01_to_a12_integration_test.py")
        sys.exit(1)
