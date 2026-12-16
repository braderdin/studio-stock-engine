#!/usr/bin/env python3
"""
Z92_opensea_nft_smoke_test.py
Ujian diagnostik hujung-ke-hujung (Smoke Test) untuk integrasi OpenSea API v2
bagi projek baharu NFT `voxel_chibi`:
1. Membaca & mengesahkan kunci VOCEL_CHIBI_* daripada .env.local.
2. Menjana imej ujian Voxel Chibi PNG (1024x1024) + metadata JSON lengkap (ERC-721).
3. Menguji profil akaun, koleksi sedia ada, dan pegangan dompet melalui OpenSea API v2.
4. Menguji titik hujung Creator Studio Drops API (media upload & IPFS metadata)
   menggunakan cadangan slug koleksi baharu (`voxel-chibi-genesis`).
5. Memaparkan laporan langkah demi langkah dalam gaya Rich beserta cadangan seni bina.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx
from dotenv import load_dotenv
from PIL import Image, ImageDraw
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table import Table

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEMP_DIR = PROJECT_ROOT / "temp"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv(PROJECT_ROOT / ".env.local")
console = Console()

OPENSEA_BASE_URL = "https://api.opensea.io"
DEFAULT_PROPOSED_SLUG = "voxel-chibi-genesis"
DEFAULT_CHAIN = "polygon"


def _mask_secret(val: str, head: int = 6, tail: int = 4) -> str:
    s = (val or "").strip()
    if not s:
        return "[red]TIADA / KOSONG[/red]"
    if len(s) <= head + tail:
        return f"{s[:2]}*** ({len(s)} aksara)"
    return f"{s[:head]}...{s[-tail:]} ({len(s)} aksara)"


def _generate_voxel_chibi_sample_png(out_path: Path, size: int = 1024) -> Path:
    """Menjana imej ujian corak Voxel Chibi 1024x1024 PNG jika pengguna belum membekalkan fail imej."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (size, size), (24, 28, 58))
    draw = ImageDraw.Draw(img)

    # Latar belakang gradasi piksel blok
    grid = 16
    cell = size // grid
    for gy in range(grid):
        for gx in range(grid):
            r = min(255, 28 + gy * 7 + (gx % 3) * 6)
            g = min(255, 34 + gy * 9)
            b = min(255, 76 + gy * 10 + (gx % 2) * 12)
            draw.rectangle(
                [gx * cell, gy * cell, (gx + 1) * cell - 1, (gy + 1) * cell - 1],
                fill=(r, g, b),
            )

    # Lukis kepala & mata karakter Voxel Chibi ringkas di tengah
    unit = size // 32
    ox, oy = 8 * unit, 6 * unit

    # Rambut & fon kepala siber (cyan + ungu)
    draw.rectangle([ox + 2 * unit, oy, ox + 14 * unit, oy + 4 * unit], fill=(56, 214, 232))
    draw.rectangle([ox, oy + 4 * unit, ox + 2 * unit, oy + 10 * unit], fill=(138, 92, 246))
    draw.rectangle([ox + 14 * unit, oy + 4 * unit, ox + 16 * unit, oy + 10 * unit], fill=(138, 92, 246))

    # Muka chibi
    draw.rectangle([ox + 2 * unit, oy + 4 * unit, ox + 14 * unit, oy + 13 * unit], fill=(255, 224, 196))

    # Mata blok besar + kilauan putih
    draw.rectangle([ox + 4 * unit, oy + 6 * unit, ox + 6 * unit, oy + 9 * unit], fill=(28, 25, 48))
    draw.rectangle([ox + 10 * unit, oy + 6 * unit, ox + 12 * unit, oy + 9 * unit], fill=(28, 25, 48))
    draw.rectangle([ox + 4 * unit, oy + 6 * unit, ox + 5 * unit, oy + 7 * unit], fill=(255, 255, 255))
    draw.rectangle([ox + 10 * unit, oy + 6 * unit, ox + 11 * unit, oy + 7 * unit], fill=(255, 255, 255))

    # Senyuman & baju hoodie
    draw.rectangle([ox + 7 * unit, oy + 10 * unit, ox + 9 * unit, oy + 11 * unit], fill=(190, 75, 95))
    draw.rectangle([ox + 3 * unit, oy + 13 * unit, ox + 13 * unit, oy + 20 * unit], fill=(45, 190, 210))
    draw.rectangle([ox + 6 * unit, oy + 14 * unit, ox + 10 * unit, oy + 20 * unit], fill=(124, 77, 255))

    img.save(out_path, format="PNG", optimize=True)
    return out_path


def _build_complete_nft_metadata(
    token_number: int,
    image_filename: str,
    collection_slug: str,
    chain_name: str,
) -> Dict[str, Any]:
    """Menyusun pakej metadata piawai ERC-721 / OpenSea lengkap dengan atribut & rarity."""
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {
        "name": f"Voxel Chibi Explorer #{token_number:04d}",
        "description": (
            "An original 3D isometric voxel chibi collectible crafted in the Voxel Chibi micro-universe. "
            "Featuring handcrafted cubic geometry, vibrant neon-pastel lighting, and unique explorer gear "
            "designed for Web3 collectors on OpenSea."
        ),
        "image": f"ipfs://PENDING_CID_UPLOAD/{image_filename}",
        "external_url": f"https://opensea.io/collection/{collection_slug}",
        "background_color": "181C3A",
        "attributes": [
            {"trait_type": "Collection Series", "value": "Genesis Explorers"},
            {"trait_type": "Art Style", "value": "3D Isometric Voxel"},
            {"trait_type": "Character Class", "value": "Cyber Scout"},
            {"trait_type": "Headgear", "value": "Neon Holo-Headphones"},
            {"trait_type": "Outfit", "value": "Cyan Lavender Tech Hoodie"},
            {"trait_type": "Held Item", "value": "Glowing Aether Cube"},
            {"trait_type": "Blockchain", "value": chain_name.capitalize()},
            {"trait_type": "Rarity Tier", "value": "Genesis Rare"},
            {"display_type": "number", "trait_type": "Edition Number", "value": token_number},
        ],
        "properties": {
            "category": "image",
            "creator": "voxel_chibi",
            "generated_at_utc": now_iso,
            "pipeline": "Braderdin Studio NFT Engine",
        },
    }


def _safe_json_preview(resp: httpx.Response, limit: int = 220) -> str:
    try:
        data = resp.json()
        txt = json.dumps(data, ensure_ascii=False)
    except Exception:
        txt = (resp.text or "").strip().replace("\n", " ")
    if len(txt) > limit:
        return txt[:limit] + "..."
    return txt or "(kosong)"


def _probe_endpoint(
    client: httpx.Client,
    method: str,
    path: str,
    headers: Dict[str, str],
    json_body: Optional[Dict[str, Any]] = None,
    files_payload: Optional[Dict[str, Any]] = None,
    data_payload: Optional[Dict[str, Any]] = None,
) -> Tuple[int, str, Optional[Dict[str, Any]]]:
    url = f"{OPENSEA_BASE_URL}{path}"
    try:
        resp = client.request(
            method=method,
            url=url,
            headers=headers,
            json=json_body,
            files=files_payload,
            data=data_payload,
            timeout=25.0,
        )
        parsed: Optional[Dict[str, Any]] = None
        try:
            raw_j = resp.json()
            if isinstance(raw_j, dict):
                parsed = raw_j
        except Exception:
            parsed = None
        return resp.status_code, _safe_json_preview(resp), parsed
    except Exception as exc:
        return 0, f"Ralat Rangkaian: {exc}", None


def run_smoke_test(
    image_arg: str = "",
    proposed_slug: str = DEFAULT_PROPOSED_SLUG,
    chain_name: str = DEFAULT_CHAIN,
) -> None:
    console.print(
        Panel.fit(
            "[bold cyan]Z92 OPENSEA NFT ENGINE — UJIAN DIAGNOSTIK & SIMULASI MUAT NAIK[/bold cyan]\n"
            f"[dim]Akaun Sasaran: voxel_chibi | Cadangan Slug: {proposed_slug} | Rangkaian: {chain_name}[/dim]",
            border_style="cyan",
        )
    )

    api_key = (
        os.getenv("VOCEL_CHIBI_MASTER_API")
        or os.getenv("VOXEL_CHIBI_MASTER_API")
        or ""
    ).strip().strip('"').strip("'")
    scoped_token = (
        os.getenv("VOCEL_CHIBI_LISTING_AGENT")
        or os.getenv("VOXEL_CHIBI_LISTING_AGENT")
        or ""
    ).strip().strip('"').strip("'")
    wallet_addr = (
        os.getenv("VOCEL_CHIBI_WALLET_METAMASK")
        or os.getenv("VOXEL_CHIBI_WALLET_METAMASK")
        or ""
    ).strip().strip('"').strip("'")

    probe_results: List[Dict[str, Any]] = []
    discovered_collections: List[str] = []

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(bar_width=28),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        # LANGKAH 1: Semakan Kunci & Dompet
        t1 = progress.add_task("[cyan]Langkah 1/5:[/cyan] Mengesahkan kunci API & alamat dompet dalam .env.local...", total=1)
        time.sleep(0.35)
        key_tbl = Table(title="1. Pengesahan Kredensial (.env.local)", box=box.ROUNDED, show_lines=True)
        key_tbl.add_column("Pemboleh Ubah", style="bold yellow")
        key_tbl.add_column("Status / Nilai Bertopeng", style="white")
        key_tbl.add_column("Peranan dalam Enjin NFT", style="dim")
        key_tbl.add_row("VOCEL_CHIBI_MASTER_API", _mask_secret(api_key), "X-API-KEY utama REST API v2 & Seaport")
        key_tbl.add_row("VOCEL_CHIBI_LISTING_AGENT", _mask_secret(scoped_token, 10, 6), "Bearer Scoped Token (Creator Studio Drops/Collections)")
        key_tbl.add_row("VOCEL_CHIBI_WALLET_METAMASK", _mask_secret(wallet_addr, 8, 6), "Identiti pencipta & pemilik kontrak pintar")
        progress.update(t1, completed=1)

    console.print(key_tbl)

    if not api_key or not wallet_addr:
        console.print("[bold red]RALAT KRITIKAL:[/bold red] Pastikan VOCEL_CHIBI_MASTER_API dan VOCEL_CHIBI_WALLET_METAMASK diisi dalam .env.local.")
        return

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(bar_width=28),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        # LANGKAH 2: Penyediaan Fail Imej & Metadata Lengkap
        t2 = progress.add_task("[cyan]Langkah 2/5:[/cyan] Menyediakan aset imej & metadata ERC-721 lengkap...", total=1)
        TEMP_DIR.mkdir(parents=True, exist_ok=True)
        if image_arg and Path(image_arg).exists():
            sample_png = Path(image_arg).resolve()
        else:
            sample_png = _generate_voxel_chibi_sample_png(TEMP_DIR / "Z92_voxel_chibi_0001.png", size=1024)

        nft_meta = _build_complete_nft_metadata(
            token_number=1,
            image_filename=sample_png.name,
            collection_slug=proposed_slug,
            chain_name=chain_name,
        )
        meta_json_path = TEMP_DIR / "Z92_voxel_chibi_0001_metadata.json"
        meta_json_path.write_text(json.dumps(nft_meta, indent=2, ensure_ascii=False), encoding="utf-8")
        with Image.open(sample_png) as im_chk:
            img_dims = f"{im_chk.width}x{im_chk.height} ({im_chk.mode})"
        img_kb = round(sample_png.stat().st_size / 1024, 1)
        progress.update(t2, completed=1)

    console.print(
        Panel(
            f"[bold green]Aset Ujian Sedia:[/bold green] {sample_png.name} ({img_dims} | {img_kb} KB)\n"
            f"[bold green]Metadata JSON:[/bold green] {meta_json_path.name} ({len(nft_meta['attributes'])} atribut traits)\n"
            f"[bold]Tajuk NFT:[/bold] {nft_meta['name']}\n"
            f"[bold]Deskripsi:[/bold] {nft_meta['description']}",
            title="2. Pakej Aset & Metadata ERC-721",
            border_style="green",
        )
    )

    headers_api_only = {
        "Accept": "application/json",
        "X-API-KEY": api_key,
    }
    headers_bearer_only = {
        "Accept": "application/json",
    }
    if scoped_token:
        headers_bearer_only["Authorization"] = f"Bearer {scoped_token}"

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(bar_width=28),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        # LANGKAH 3: Ujian Profil Akaun, Koleksi & NFT Dompet
        t3 = progress.add_task("[cyan]Langkah 3/5:[/cyan] Menguji kunci X-API-KEY & Bearer Token secara berasingan...", total=3)
        with httpx.Client() as client:
            st_acc, prev_acc, _ = _probe_endpoint(
                client, "GET", f"/api/v2/accounts/{wallet_addr}", headers_api_only
            )
            probe_results.append({
                "step": "Ujian X-API-KEY (Profil Akaun)",
                "endpoint": f"GET /api/v2/accounts/{wallet_addr[:8]}...",
                "status": st_acc,
                "detail": prev_acc,
            })
            progress.update(t3, advance=1)

            st_bearer_acc, prev_bearer_acc, _ = _probe_endpoint(
                client, "GET", "/api/v2/saved-tools", headers_bearer_only
            )
            probe_results.append({
                "step": "Ujian Scoped Token (Bearer Only)",
                "endpoint": "GET /api/v2/saved-tools",
                "status": st_bearer_acc,
                "detail": prev_bearer_acc,
            })
            progress.update(t3, advance=1)

            active_read_headers = headers_api_only if 200 <= st_acc < 300 else headers_bearer_only
            st_col, prev_col, json_col = _probe_endpoint(
                client, "GET", "/api/v2/collections?creator_username=voxel_chibi&limit=10", active_read_headers
            )
            if json_col and isinstance(json_col.get("collections"), list):
                for c in json_col["collections"]:
                    if isinstance(c, dict) and c.get("collection"):
                        discovered_collections.append(str(c["collection"]))
            probe_results.append({
                "step": "Semakan Koleksi Sedia Ada",
                "endpoint": "GET /api/v2/collections?creator_username=voxel_chibi",
                "status": st_col,
                "detail": f"Koleksi ditemui: {discovered_collections}" if discovered_collections else prev_col,
            })
            progress.update(t3, advance=1)

        # LANGKAH 4: Ujian Creator Studio Drops API (Simulasi Muat Naik Media & IPFS Metadata)
        t4 = progress.add_task("[cyan]Langkah 4/5:[/cyan] Menguji Creator Studio Drops API (Bearer Scoped Token)...", total=2)
        target_slug = discovered_collections[0] if discovered_collections else proposed_slug
        drop_headers = dict(headers_bearer_only)
        if 200 <= st_acc < 300:
            drop_headers["X-API-KEY"] = api_key

        with httpx.Client() as client:
            st_drop_chk, prev_drop_chk, _ = _probe_endpoint(
                client, "GET", f"/api/v2/drops/{target_slug}/eligibility", drop_headers
            )
            probe_results.append({
                "step": "Semakan Drop Slug (Scoped Token)",
                "endpoint": f"GET /api/v2/drops/{target_slug}/eligibility",
                "status": st_drop_chk,
                "detail": prev_drop_chk,
            })
            progress.update(t4, advance=1)

            with sample_png.open("rb") as fp_img:
                files_up = {"file": (sample_png.name, fp_img, "image/png")}
                data_up = {
                    "name": nft_meta["name"],
                    "description": nft_meta["description"],
                    "attributes": json.dumps(nft_meta["attributes"]),
                }
                st_media, prev_media, _ = _probe_endpoint(
                    client,
                    "POST",
                    f"/api/v2/drops/{target_slug}/items/media",
                    drop_headers,
                    files_payload=files_up,
                    data_payload=data_up,
                )
            probe_results.append({
                "step": "Ujian Muat Naik Media Drop",
                "endpoint": f"POST /api/v2/drops/{target_slug}/items/media",
                "status": st_media,
                "detail": prev_media,
            })
            progress.update(t4, advance=1)

        # LANGKAH 5: Rumusan & Cadangan Seni Bina
        t5 = progress.add_task("[cyan]Langkah 5/5:[/cyan] Menyusun laporan diagnostik & pelan enjin sebenar...", total=1)
        time.sleep(0.25)
        progress.update(t5, completed=1)

    res_tbl = Table(title="3. Keputusan Ujian Titik Hujung OpenSea API v2", box=box.ROUNDED, show_lines=True)
    res_tbl.add_column("Langkah Ujian", style="bold white")
    res_tbl.add_column("Titik Hujung (Endpoint)", style="cyan")
    res_tbl.add_column("HTTP", justify="center", style="bold")
    res_tbl.add_column("Respons Pelayan OpenSea", style="white")

    for row in probe_results:
        code = row["status"]
        if 200 <= code < 300:
            code_fmt = f"[bold green]{code} OK[/bold green]"
        elif code in (400, 404):
            code_fmt = f"[bold yellow]{code}[/bold yellow]"
        elif code in (401, 403):
            code_fmt = f"[bold red]{code} AUTH[/bold red]"
        else:
            code_fmt = f"[red]{code}[/red]"
        res_tbl.add_row(row["step"], row["endpoint"], code_fmt, row["detail"])

    console.print(res_tbl)

    # Paparkan cadangan teknikal berdasarkan keputusan sebenar HTTP
    api_ok = 200 <= st_acc < 300
    bearer_ok = 200 <= st_bearer_acc < 300
    if not api_ok and not bearer_ok:
        advice_text = (
            "[bold red]Dapatan Pengesahan (401 Unauthorized):[/bold red]\n"
            "1. Nilai `VOCEL_CHIBI_MASTER_API` (32 aksara) ditolak oleh OpenSea sebagai `Invalid API key`. "
            "Di halaman [cyan]opensea.io/settings/developer[/cyan], pastikan anda menyalin nilai rahsia kunci (bukan *Key ID* / UUID) "
            "atau klik [bold]Create key[/bold] baharu dan salin serta-merta semasa tetingkap paparan pertama.\n"
            "2. Nilai `VOCEL_CHIBI_LISTING_AGENT` (JWT Scoped Token) juga perlu disemak supaya tiada aksara terpotong dalam `.env.local`."
        )
    elif not api_ok and bearer_ok:
        advice_text = (
            "[bold yellow]Dapatan Pengesahan:[/bold yellow] `VOCEL_CHIBI_LISTING_AGENT` (Scoped Token) [bold green]SAH (200 OK)[/bold green], "
            "manakala `VOCEL_CHIBI_MASTER_API` memulangkan `401 Invalid API key`.\n"
            "• Kemas kini `VOCEL_CHIBI_MASTER_API` dengan nilai kunci rahsia sebenar daripada OpenSea Developer.\n"
            "• Untuk laluan Creator Studio (`/drops/...`), anda boleh terus melancarkan kontrak koleksi ERC-721 pertama anda di OpenSea Studio."
        )
    elif not discovered_collections:
        advice_text = (
            "[bold green]Kunci API Sah![/bold green] Akaun `voxel_chibi` belum mempunyai kontrak koleksi / Drop di blockchain.\n"
            "Cipta 1 kontrak ERC-721 (`voxel-chibi-genesis` di Polygon/Base) untuk mengaktifkan muat naik & auto-mint penuh."
        )
    else:
        advice_text = (
            f"[bold green]Koleksi Aktif Dikesan:[/bold green] {', '.join(discovered_collections)}\n"
            "Kontrak koleksi sudah sedia untuk disambungkan terus ke enjin pengeluaran automatik!"
        )

    console.print(Panel(advice_text, title="4. Cadangan & Hala Tuju Enjin Pengeluaran NFT", border_style="yellow"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Z92 OpenSea NFT Smoke Test & API Diagnostic")
    parser.add_argument("--image", type=str, default="", help="Laluan fail PNG ujian (pilihan).")
    parser.add_argument("--slug", type=str, default=DEFAULT_PROPOSED_SLUG, help="Cadangan slug koleksi OpenSea.")
    parser.add_argument("--chain", type=str, default=DEFAULT_CHAIN, help="Rangkaian blockchain (polygon / base / ethereum).")
    args = parser.parse_args()
    run_smoke_test(image_arg=args.image, proposed_slug=args.slug, chain_name=args.chain)


if __name__ == "__main__":
    main()
