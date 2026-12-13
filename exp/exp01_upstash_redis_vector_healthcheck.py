#!/usr/bin/env python3
"""
EKSPERIMEN 01 :: SEMAKAN KESIHATAN & UJIAN BACA/TULIS 10 AKAUN UPSTASH REDIS + 10 VECTOR
Membaca kelayakan daripada /home/braderdin/studio-stock-engine/.env.local
"""

import os
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List

from dotenv import dotenv_values
from rich.console import Console
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Table
from upstash_redis import Redis
from upstash_vector import Index

console = Console()
ENV_FILE = Path("/home/braderdin/studio-stock-engine/.env.local")


def _extract_attr(obj: Any, key: str, default: Any = "-") -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def check_redis_account(idx_str: str, url: str, token: str) -> Dict[str, Any]:
    t0 = time.perf_counter()
    if not url or not token:
        return {
            "slot": idx_str,
            "host": "TIADA DALAM .env.local",
            "status": "MISSING",
            "latency_ms": 0.0,
            "dbsize": "-",
            "detail": "URL atau REST_TOKEN kosong",
        }

    host = url.replace("https://", "").replace("http://", "").split("/")[0]
    probe_key = f"exp01:healthcheck:{idx_str}:{uuid.uuid4().hex[:8]}"
    try:
        client = Redis(url=url.strip(), token=token.strip())
        pong = client.ping()
        client.set(probe_key, "studio-stock-engine-ok", ex=30)
        val = client.get(probe_key)
        client.delete(probe_key)
        dbsize = client.dbsize()
        latency_ms = (time.perf_counter() - t0) * 1000.0

        if val != "studio-stock-engine-ok":
            return {
                "slot": idx_str,
                "host": host,
                "status": "WARN",
                "latency_ms": latency_ms,
                "dbsize": dbsize,
                "detail": f"PING={pong}, tetapi nilai GET tidak sepadan ({val})",
            }

        return {
            "slot": idx_str,
            "host": host,
            "status": "OK",
            "latency_ms": latency_ms,
            "dbsize": dbsize,
            "detail": f"PING={pong} | SET/GET/DEL lulus",
        }
    except Exception as exc:
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "slot": idx_str,
            "host": host,
            "status": "FAIL",
            "latency_ms": latency_ms,
            "dbsize": "-",
            "detail": str(exc)[:90],
        }


def check_vector_account(idx_str: str, url: str, token: str) -> Dict[str, Any]:
    t0 = time.perf_counter()
    if not url or not token:
        return {
            "slot": idx_str,
            "host": "TIADA DALAM .env.local",
            "status": "MISSING",
            "latency_ms": 0.0,
            "dimension": "-",
            "similarity": "-",
            "vectors": "-",
            "detail": "URL atau REST_TOKEN kosong",
        }

    host = url.replace("https://", "").replace("http://", "").split("/")[0]
    probe_id = f"exp01-probe-{idx_str}-{uuid.uuid4().hex[:8]}"
    try:
        index = Index(url=url.strip(), token=token.strip())
        info = index.info()
        dim = _extract_attr(info, "dimension", "?")
        sim = _extract_attr(info, "similarity_function", "?")
        vec_count = _extract_attr(info, "vector_count", 0)

        # Ujian sebenar Dense text-embedding-3-small (Upsert Teks -> Query -> Delete)
        index.upsert(
            vectors=[
                {
                    "id": probe_id,
                    "data": "Minimalist natural sunlight studio workspace flat lay photography",
                    "metadata": {"exp": "exp01", "slot": idx_str},
                }
            ]
        )
        time.sleep(0.35)
        hits = index.query(
            data="Minimalist studio workspace photography",
            top_k=1,
            include_metadata=True,
        )
        index.delete(ids=[probe_id])

        latency_ms = (time.perf_counter() - t0) * 1000.0
        top_score = 0.0
        if hits:
            top_score = float(_extract_attr(hits[0], "score", 0.0))

        return {
            "slot": idx_str,
            "host": host,
            "status": "OK",
            "latency_ms": latency_ms,
            "dimension": dim,
            "similarity": sim,
            "vectors": vec_count,
            "detail": f"Embed+Query+Del lulus (skor={top_score:.3f})",
        }
    except Exception as exc:
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "slot": idx_str,
            "host": host,
            "status": "FAIL",
            "latency_ms": latency_ms,
            "dimension": "-",
            "similarity": "-",
            "vectors": "-",
            "detail": str(exc)[:90],
        }


def main() -> None:
    console.print(
        Panel.fit(
            "[bold cyan]EKSPERIMEN 01 :: SEMAKAN 10 AKAUN UPSTASH REDIS & 10 VECTOR[/bold cyan]\n"
            f"Sumber Konfigurasi: [yellow]{ENV_FILE}[/yellow]",
            border_style="bright_blue",
        )
    )

    if not ENV_FILE.exists():
        console.print(f"[bold red][RALAT][/bold red] Fail {ENV_FILE} tidak ditemui!")
        return

    env_map = dotenv_values(str(ENV_FILE))
    slots = [f"{i:03d}" for i in range(1, 11)]

    redis_results: List[Dict[str, Any]] = []
    vector_results: List[Dict[str, Any]] = []

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(bar_width=32),
        TaskProgressColumn(),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task_r = progress.add_task("[cyan]Menguji 10 Akaun Redis...", total=len(slots))
        for s in slots:
            progress.update(task_r, description=f"[cyan]Redis [{s}/010] :: PING + SET/GET/DEL...")
            r_url = env_map.get(f"UPSTASH_REDIS_{s}_REST_URL", "")
            r_tok = env_map.get(f"UPSTASH_REDIS_{s}_REST_TOKEN", "")
            redis_results.append(check_redis_account(s, r_url, r_tok))
            progress.advance(task_r)

        task_v = progress.add_task("[magenta]Menguji 10 Akaun Vector...", total=len(slots))
        for s in slots:
            progress.update(task_v, description=f"[magenta]Vector [{s}/010] :: INFO + EMBED/QUERY/DEL...")
            v_url = env_map.get(f"UPSTASH_VECTOR_{s}_REST_URL", "")
            v_tok = env_map.get(f"UPSTASH_VECTOR_{s}_REST_TOKEN", "")
            vector_results.append(check_vector_account(s, v_url, v_tok))
            progress.advance(task_v)

    # Jadual Keputusan Redis
    tbl_redis = Table(title="Keputusan Ujian 10 Akaun Upstash Redis", header_style="bold cyan")
    tbl_redis.add_column("Akaun", justify="center", style="bold")
    tbl_redis.add_column("Endpoint Host", style="white")
    tbl_redis.add_column("Status", justify="center")
    tbl_redis.add_column("Masa (ms)", justify="right")
    tbl_redis.add_column("Kunci Aktif", justify="right")
    tbl_redis.add_column("Catatan Ujian", style="dim")

    redis_ok = 0
    for r in redis_results:
        if r["status"] == "OK":
            redis_ok += 1
            st = "[bold green]PASS[/bold green]"
        elif r["status"] == "MISSING":
            st = "[bold yellow]MISSING[/bold yellow]"
        else:
            st = "[bold red]FAIL[/bold red]"
        tbl_redis.add_row(
            f"redis-{r['slot']}",
            r["host"],
            st,
            f"{r['latency_ms']:.1f}",
            str(r["dbsize"]),
            r["detail"],
        )

    console.print()
    console.print(tbl_redis)

    # Jadual Keputusan Vector
    tbl_vec = Table(
        title="Keputusan Ujian 10 Akaun Upstash Vector (text-embedding-3-small)",
        header_style="bold magenta",
    )
    tbl_vec.add_column("Akaun", justify="center", style="bold")
    tbl_vec.add_column("Endpoint Host", style="white")
    tbl_vec.add_column("Status", justify="center")
    tbl_vec.add_column("Masa (ms)", justify="right")
    tbl_vec.add_column("Dim / Metrik", justify="center")
    tbl_vec.add_column("Rekod", justify="right")
    tbl_vec.add_column("Catatan Ujian", style="dim")

    vec_ok = 0
    for v in vector_results:
        if v["status"] == "OK":
            vec_ok += 1
            st = "[bold green]PASS[/bold green]"
        elif v["status"] == "MISSING":
            st = "[bold yellow]MISSING[/bold yellow]"
        else:
            st = "[bold red]FAIL[/bold red]"
        tbl_vec.add_row(
            f"vector-{v['slot']}",
            v["host"],
            st,
            f"{v['latency_ms']:.1f}",
            f"{v['dimension']} / {v['similarity']}",
            str(v["vectors"]),
            v["detail"],
        )

    console.print()
    console.print(tbl_vec)

    # Ringkasan Akhir
    summary_color = "green" if (redis_ok == 10 and vec_ok == 10) else "yellow"
    console.print(
        Panel.fit(
            f"[bold]Ringkasan Keseluruhan:[/bold] "
            f"Redis Aktif: [bold cyan]{redis_ok}/10[/bold cyan]  |  "
            f"Vector Aktif: [bold magenta]{vec_ok}/10[/bold magenta]\n"
            "Semua kunci ujian sementara telah dipadam semula secara automatik.",
            border_style=summary_color,
        )
    )


if __name__ == "__main__":
    main()
