#!/usr/bin/env python3
"""
EKSPERIMEN 02 :: SEMAKAN 15 KUNCI TELEGRAM + UJIAN CHANNEL & TELETHON 1.9 GB
- Membaca kelayakan daripada /home/braderdin/studio-stock-engine/.env.local
- Hantar mesej & media ke SSE_TG_01_CHANNEL_ID sahaja (bukan ke PM bot)
- Menguji muat naik fail bersaiz 1.9 GB melalui Telethon (MTProto Bot API)
"""

import asyncio
import os
import shutil
import tempfile
import time
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import httpx
from dotenv import dotenv_values
from PIL import Image, ImageDraw
from rich.console import Console
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    DownloadColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
    TransferSpeedColumn,
)
from rich.table import Table
from telethon import TelegramClient
from telethon.sessions import MemorySession

console = Console()
ENV_FILE = Path("/home/braderdin/studio-stock-engine/.env.local")

REQUIRED_15_KEYS: List[Tuple[str, str]] = [
    ("SSE_TG_BOT_USERNAME", "Bot Username"),
    ("SSE_TG_BOT_LINK", "Bot Link"),
    ("SSE_TG_BOT_TOKEN", "Bot API Token"),
    ("SSE_TG_BOT_ID", "Bot Numeric ID"),
    ("SSE_TG_CHAT_ID", "Admin Chat ID (Rujukan Sahaja)"),
    ("SSE_TG_CHANNEL_URL", "Private Channel URL"),
    ("SSE_TG_01_CHANNEL_ID", "Private Channel ID (-100...)"),
    ("SSE_TG_APP_API_ID", "my.telegram.org API ID"),
    ("SSE_TG_APP_API_HASH", "my.telegram.org API Hash"),
    ("SSE_TG_APP_TITLE", "Telegram App Title"),
    ("SSE_TG_SHORT_NAME", "Telegram App Short Name"),
    ("SSE_TG_TEST_CONFIGURATION", "MTProto Test DC IP:Port"),
    ("SSE_TG_TEST_PUBLIC_KEY", "MTProto Test RSA Public Key"),
    ("SSE_TG_PRODUCTION_CONFIGURATION", "MTProto Prod DC IP:Port"),
    ("SSE_TG_PRODUCTION_PUBLIC_KEYS", "MTProto Prod RSA Public Keys"),
]


def mask_secret(key: str, val: str) -> str:
    clean = val.strip()
    if "PUBLIC_KEY" in key:
        lines = [ln.strip() for ln in clean.splitlines() if ln.strip()]
        has_rsa = "BEGIN RSA PUBLIC KEY" in clean and "END RSA PUBLIC KEY" in clean
        return f"RSA Block ({len(lines)} baris, {len(clean)} aksara, valid={has_rsa})"
    if any(tok in key for tok in ("TOKEN", "HASH")):
        if len(clean) <= 10:
            return "***"
        return f"{clean[:6]}...{clean[-4:]} ({len(clean)} aksara)"
    return clean


def audit_15_keys(env_map: Dict[str, str]) -> Tuple[int, List[Dict[str, str]]]:
    rows: List[Dict[str, str]] = []
    valid_count = 0
    for key, desc in REQUIRED_15_KEYS:
        raw = env_map.get(key)
        if raw is not None and raw.strip():
            valid_count += 1
            rows.append({
                "key": key,
                "desc": desc,
                "status": "OK",
                "preview": mask_secret(key, raw),
            })
        else:
            rows.append({
                "key": key,
                "desc": desc,
                "status": "MISSING",
                "preview": "KOSONG / TIDAK DITEMUI",
            })
    return valid_count, rows


def create_dummy_4mp_image(target_path: Path) -> Tuple[int, int, int]:
    """Menjana gambar ujian 2400x1750 (4.20 MP) untuk ujian sendDocument ke Channel."""
    width, height = 2400, 1750
    img = Image.new("RGB", (width, height), color=(18, 28, 46))
    draw = ImageDraw.Draw(img)
    for y in range(0, height, 70):
        shade = int(25 + (y / height) * 90)
        draw.rectangle([0, y, width, y + 35], fill=(16, shade, 110))
    draw.rectangle([120, 120, width - 120, height - 120], outline=(255, 210, 70), width=8)
    img.save(target_path, format="PNG", optimize=False)
    return width, height, target_path.stat().st_size


def generate_1_9gb_file(target_path: Path, size_bytes: int, progress: Progress, task_id: Any) -> None:
    """Menjana fail binari 1.9 GB dalam bongkah 8 MB dengan paparan progres."""
    chunk_size = 8 * 1024 * 1024  # 8 MB
    seed_block = os.urandom(1024 * 1024) * 8  # 8 MB blok rawak pantas
    written = 0
    with open(target_path, "wb") as f:
        while written < size_bytes:
            to_write = min(chunk_size, size_bytes - written)
            if to_write == chunk_size:
                f.write(seed_block)
            else:
                f.write(seed_block[:to_write])
            written += to_write
            progress.update(task_id, completed=written)


async def test_bot_api_channel(
    bot_token: str,
    expected_bot_id: str,
    channel_id: str,
    sample_image: Path,
) -> Dict[str, Any]:
    """Menguji Bot API: getMe, getChat, sendMessage & sendDocument ke Channel sahaja."""
    result: Dict[str, Any] = {
        "get_me": "PENDING",
        "get_chat": "PENDING",
        "send_msg": "PENDING",
        "send_doc": "PENDING",
        "msg_id": "-",
        "doc_msg_id": "-",
        "doc_file_id": "-",
        "error": "",
    }
    base_url = f"https://api.telegram.org/bot{bot_token}"
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    async with httpx.AsyncClient(timeout=60.0) as client:
        # 1. getMe
        r_me = await client.get(f"{base_url}/getMe")
        data_me = r_me.json()
        if not data_me.get("ok"):
            raise RuntimeError(f"getMe gagal: {data_me}")
        bot_info = data_me["result"]
        actual_id = str(bot_info.get("id", ""))
        id_match = "SEPADAN" if actual_id == str(expected_bot_id).strip() else f"BEZA ({actual_id})"
        result["get_me"] = f"@{bot_info.get('username')} | ID={actual_id} [{id_match}]"

        # 2. getChat (Sahkan bot sudah jadi Admin / ahli Channel)
        r_chat = await client.get(f"{base_url}/getChat", params={"chat_id": channel_id})
        data_chat = r_chat.json()
        if not data_chat.get("ok"):
            raise RuntimeError(
                f"getChat({channel_id}) gagal: {data_chat}. "
                "Pastikan bot telah dilantik sebagai Administrator dalam Private Channel!"
            )
        chat_info = data_chat["result"]
        result["get_chat"] = f"{chat_info.get('title')} (type={chat_info.get('type')})"

        # 3. sendMessage ke Channel sahaja
        text_body = (
            "🧪 <b>[EXP02 HEALTHCHECK]</b> Studio Stock Engine\n"
            f"• <b>Bot:</b> @{bot_info.get('username')}\n"
            f"• <b>Channel ID:</b> <code>{channel_id}</code>\n"
            f"• <b>Masa Ujian:</b> <code>{now_str}</code>\n"
            "• <b>Status:</b> Sambungan Bot API ke Private Channel berjaya."
        )
        r_msg = await client.post(
            f"{base_url}/sendMessage",
            json={
                "chat_id": channel_id,
                "text": text_body,
                "parse_mode": "HTML",
                "disable_notification": True,
            },
        )
        data_msg = r_msg.json()
        if not data_msg.get("ok"):
            raise RuntimeError(f"sendMessage gagal: {data_msg}")
        result["msg_id"] = str(data_msg["result"]["message_id"])
        result["send_msg"] = f"LULUS (message_id={result['msg_id']})"

        # 4. sendDocument (Tanpa mampatan >= 4MP) ke Channel sahaja
        with open(sample_image, "rb") as img_fp:
            r_doc = await client.post(
                f"{base_url}/sendDocument",
                data={
                    "chat_id": channel_id,
                    "caption": "🖼️ [EXP02] Ujian Simpanan Dokumen Tanpa Mampatan (2400x1750 / 4.20 MP)",
                    "disable_notification": "true",
                },
                files={"document": (sample_image.name, img_fp, "image/png")},
            )
        data_doc = r_doc.json()
        if not data_doc.get("ok"):
            raise RuntimeError(f"sendDocument gagal: {data_doc}")
        doc_res = data_doc["result"]
        doc_obj = doc_res.get("document", {})
        result["doc_msg_id"] = str(doc_res.get("message_id", "-"))
        result["doc_file_id"] = str(doc_obj.get("file_id", "-"))[:28] + "..."
        result["send_doc"] = f"LULUS (message_id={result['doc_msg_id']})"

    return result


async def test_telethon_1_9gb_upload(
    api_id: int,
    api_hash: str,
    bot_token: str,
    channel_id: int,
    large_file: Path,
    progress: Progress,
    upload_task: Any,
) -> Dict[str, Any]:
    """Menguji Telethon MTProto bot login & muat naik fail 1.9 GB ke Private Channel."""
    t0 = time.perf_counter()
    client = TelegramClient(MemorySession(), api_id, api_hash)

    def _on_progress(sent_bytes: int, total_bytes: int) -> None:
        progress.update(upload_task, completed=sent_bytes, total=total_bytes)

    try:
        await client.start(bot_token=bot_token)
        me = await client.get_me()
        entity = await client.get_entity(channel_id)

        sent_msg = await client.send_file(
            entity,
            file=str(large_file),
            caption=(
                "📦 <b>[EXP02 TELETHON MTPROTO TEST]</b>\n"
                f"• <b>Fail:</b> <code>{large_file.name}</code>\n"
                f"• <b>Saiz:</b> 1.90 GB ({large_file.stat().st_size:,} bytes)\n"
                "• <b>Enjin:</b> Telethon MTProto Bot Upload"
            ),
            parse_mode="html",
            force_document=True,
            part_size_kb=512,
            progress_callback=_on_progress,
        )
        elapsed = time.perf_counter() - t0
        speed_mbps = (large_file.stat().st_size / (1024 * 1024)) / max(elapsed, 0.001)
        return {
            "status": "PASS",
            "bot_user": f"@{getattr(me, 'username', '-')}",
            "message_id": str(getattr(sent_msg, "id", "-")),
            "elapsed_sec": elapsed,
            "avg_speed_mbps": speed_mbps,
            "error": "",
        }
    finally:
        await client.disconnect()


async def async_main() -> None:
    console.print(
        Panel.fit(
            "[bold cyan]EKSPERIMEN 02 :: SEMAKAN 15 KUNCI TELEGRAM & TELETHON 1.9 GB[/bold cyan]\n"
            f"Sumber Konfigurasi: [yellow]{ENV_FILE}[/yellow]\n"
            "Mod Penghantaran: [bold green]Private Channel Sahaja (SSE_TG_01_CHANNEL_ID)[/bold green]",
            border_style="bright_blue",
        )
    )

    if not ENV_FILE.exists():
        console.print(f"[bold red][RALAT][/bold red] Fail {ENV_FILE} tidak ditemui!")
        return

    env_map = dotenv_values(str(ENV_FILE))
    valid_count, key_rows = audit_15_keys(env_map)

    # Jadual 1: Audit 15 Kunci
    tbl_keys = Table(title=f"Audit 15 Kunci Telegram ({valid_count}/15 Ditemui)", header_style="bold cyan")
    tbl_keys.add_column("#", justify="right", style="dim")
    tbl_keys.add_column("Nama Pemboleh Ubah", style="bold white")
    tbl_keys.add_column("Keterangan", style="cyan")
    tbl_keys.add_column("Status", justify="center")
    tbl_keys.add_column("Nilai / Semakan Format", style="yellow")

    for idx, row in enumerate(key_rows, start=1):
        st = "[bold green]PASS[/bold green]" if row["status"] == "OK" else "[bold red]MISSING[/bold red]"
        tbl_keys.add_row(str(idx), row["key"], row["desc"], st, row["preview"])

    console.print(tbl_keys)

    if valid_count < 15:
        console.print("[bold red][HENTI][/bold red] Sila lengkapkan semua 15 kunci di dalam .env.local dahulu.")
        return

    bot_token = env_map["SSE_TG_BOT_TOKEN"].strip()
    bot_id = env_map["SSE_TG_BOT_ID"].strip()
    channel_id_str = env_map["SSE_TG_01_CHANNEL_ID"].strip()
    api_id = int(env_map["SSE_TG_APP_API_ID"].strip())
    api_hash = env_map["SSE_TG_APP_API_HASH"].strip()

    # Semak ruang cakera /tmp sebelum menjana fail 1.9 GB
    target_1_9gb_bytes = int(1.9 * 1024 * 1024 * 1024)  # 2,040,109,465 bytes
    tmp_dir = Path(tempfile.gettempdir())
    free_bytes = shutil.disk_usage(tmp_dir).free
    if free_bytes < target_1_9gb_bytes + (200 * 1024 * 1024):
        console.print(
            f"[bold red][RALAT RUANG CAKERA][/bold red] Ruang kosong di {tmp_dir} hanya "
            f"{free_bytes / (1024**3):.2f} GB, tidak mencukupi untuk fail ujian 1.90 GB."
        )
        return

    sample_img = tmp_dir / f"exp02_sample_4mp_{uuid.uuid4().hex[:6]}.png"
    large_bin = tmp_dir / f"exp02_telethon_1_9gb_{uuid.uuid4().hex[:6]}.bin"

    bot_api_res: Dict[str, Any] = {}
    telethon_res: Dict[str, Any] = {}

    try:
        # Fasa A: Ujian Bot API (Mesej + Dokumen 4.2 MP ke Channel)
        console.print("\n[bold cyan]▶ Fasa 1: Menguji Bot API (getMe, getChat, sendMessage & sendDocument 4.2 MP)...[/bold cyan]")
        w, h, img_bytes = create_dummy_4mp_image(sample_img)
        console.print(f"  [dim]Imej ujian dijana: {sample_img.name} ({w}x{h}, {img_bytes / 1024:.1f} KB)[/dim]")

        try:
            bot_api_res = await test_bot_api_channel(bot_token, bot_id, channel_id_str, sample_img)
            console.print(f"  [green]✔ Bot Info:[/green] {bot_api_res['get_me']}")
            console.print(f"  [green]✔ Channel Info:[/green] {bot_api_res['get_chat']}")
            console.print(f"  [green]✔ Mesej Teks:[/green] {bot_api_res['send_msg']}")
            console.print(f"  [green]✔ Media Dokumen:[/green] {bot_api_res['send_doc']} | file_id={bot_api_res['doc_file_id']}")
        except Exception as exc:
            bot_api_res["error"] = f"{type(exc).__name__}: {exc}"
            console.print(f"[bold red]✘ RALAT FASA 1 (Bot API):[/bold red] {bot_api_res['error']}")
            console.print(f"[dim]{traceback.format_exc()}[/dim]")

        # Fasa B: Ujian Telethon MTProto Upload 1.9 GB
        console.print("\n[bold magenta]▶ Fasa 2: Menjana & Memuat Naik Fail 1.90 GB melalui Telethon MTProto...[/bold magenta]")
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(bar_width=30),
            TaskProgressColumn(),
            DownloadColumn(),
            TransferSpeedColumn(),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            console=console,
        ) as progress:
            gen_task = progress.add_task("[yellow]Menjana fail ujian 1.90 GB...", total=target_1_9gb_bytes)
            generate_1_9gb_file(large_bin, target_1_9gb_bytes, progress, gen_task)

            up_task = progress.add_task("[magenta]Memuat naik 1.90 GB ke Channel...", total=target_1_9gb_bytes)
            try:
                telethon_res = await test_telethon_1_9gb_upload(
                    api_id=api_id,
                    api_hash=api_hash,
                    bot_token=bot_token,
                    channel_id=int(channel_id_str),
                    large_file=large_bin,
                    progress=progress,
                    upload_task=up_task,
                )
            except Exception as exc:
                telethon_res = {
                    "status": "FAIL",
                    "bot_user": "-",
                    "message_id": "-",
                    "elapsed_sec": 0.0,
                    "avg_speed_mbps": 0.0,
                    "error": f"{type(exc).__name__}: {exc}",
                }
                console.print(f"\n[bold red]✘ RALAT FASA 2 (Telethon 1.9 GB):[/bold red] {telethon_res['error']}")
                console.print(f"[dim]{traceback.format_exc()}[/dim]")

    finally:
        # Bersihkan fail sementara dari /tmp supaya cakera WSL tidak penuh
        for tmp_f in (sample_img, large_bin):
            if tmp_f.exists():
                try:
                    tmp_f.unlink()
                except Exception:
                    pass

    # Jadual Ringkasan Akhir
    tbl_summary = Table(title="Ringkasan Ujian Penghantaran ke Telegram Private Channel", header_style="bold green")
    tbl_summary.add_column("Ujian", style="bold white")
    tbl_summary.add_column("Status", justify="center")
    tbl_summary.add_column("Butiran & ID Mesej Channel", style="cyan")

    bot_ok = not bot_api_res.get("error")
    tbl_summary.add_row(
        "1. Semakan 15 Kunci .env.local",
        "[bold green]PASS[/bold green]" if valid_count == 15 else "[bold red]FAIL[/bold red]",
        f"{valid_count}/15 kunci lengkap (termasuk RSA Public Keys)",
    )
    tbl_summary.add_row(
        "2. Bot API sendMessage ke Channel",
        "[bold green]PASS[/bold green]" if bot_ok else "[bold red]FAIL[/bold red]",
        bot_api_res.get("send_msg") if bot_ok else bot_api_res.get("error", "-"),
    )
    tbl_summary.add_row(
        "3. Bot API sendDocument (4.2 MP PNG)",
        "[bold green]PASS[/bold green]" if bot_ok else "[bold red]FAIL[/bold red]",
        f"{bot_api_res.get('send_doc')} | {bot_api_res.get('doc_file_id')}" if bot_ok else bot_api_res.get("error", "-"),
    )

    tl_ok = telethon_res.get("status") == "PASS"
    tbl_summary.add_row(
        "4. Telethon MTProto Upload (1.90 GB)",
        "[bold green]PASS[/bold green]" if tl_ok else "[bold red]FAIL[/bold red]",
        (
            f"message_id={telethon_res.get('message_id')} | "
            f"Masa={telethon_res.get('elapsed_sec', 0):.1f}s | "
            f"Purata={telethon_res.get('avg_speed_mbps', 0):.2f} MB/s"
        )
        if tl_ok
        else telethon_res.get("error", "-"),
    )

    console.print()
    console.print(tbl_summary)
    console.print(
        Panel.fit(
            "[dim]Semua fail sementara (imej ujian & fail binari 1.90 GB) telah dipadam daripada /tmp secara automatik.[/dim]",
            border_style="green" if (bot_ok and tl_ok) else "red",
        )
    )


if __name__ == "__main__":
    asyncio.run(async_main())
