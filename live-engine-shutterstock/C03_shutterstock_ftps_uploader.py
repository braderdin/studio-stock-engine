#!/usr/bin/env python3
"""
C03_shutterstock_ftps_uploader.py
Penghantar rasmi fail JPEG bermetadata ke Shutterstock Contributor melalui
Explicit FTPS (AUTH TLS + PROT P pada ftps.shutterstock.com:21).
"""

from __future__ import annotations

import ftplib
import os
import socket
import ssl
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

from dotenv import load_dotenv
from rich.console import Console
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv(PROJECT_ROOT / ".env.local")
console = Console()


class ExplicitFTPS(ftplib.FTP_TLS):
    """Subkelas FTP_TLS dengan TLS session reuse untuk saluran data PASV (PROT P)."""

    def ntransfercmd(self, cmd: str, rest: Any = None) -> Tuple[socket.socket, Any]:
        conn, size = ftplib.FTP.ntransfercmd(self, cmd, rest)
        sock = self.sock
        if getattr(self, "_prot_p", False) and isinstance(sock, ssl.SSLSocket):
            conn = self.context.wrap_socket(
                conn,
                server_hostname=self.host,
                session=sock.session,
            )
        return conn, size


def get_shutterstock_ftps_config() -> Dict[str, Any]:
    host = os.getenv("SHUTTERSTOCK_FTPS_HOST", "ftps.shutterstock.com").strip()
    port = int(os.getenv("SHUTTERSTOCK_FTPS_PORT", "21"))
    user = os.getenv("SHUTTERSTOCK_FTPS_USER", "").strip()
    password = os.getenv("SHUTTERSTOCK_FTPS_PASSWORD", "").strip()
    if not user or not password or "MASUKKAN_PASSWORD" in password:
        raise RuntimeError(
            "Kredensial SHUTTERSTOCK_FTPS_USER / SHUTTERSTOCK_FTPS_PASSWORD tidak lengkap."
        )
    return {
        "host": host,
        "port": port,
        "user": user,
        "password": password,
    }


def _open_ftps_connection(cfg: Dict[str, Any], timeout: int = 45) -> ExplicitFTPS:
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE

    ftps = ExplicitFTPS(context=ctx)
    ftps.connect(host=cfg["host"], port=cfg["port"], timeout=timeout)
    ftps.login(user=cfg["user"], passwd=cfg["password"])
    ftps.prot_p()
    ftps.set_pasv(True)
    return ftps


def verify_ftps_connection() -> Dict[str, Any]:
    """Menguji log masuk Explicit FTPS ke pelayan Shutterstock tanpa memuat naik fail."""
    cfg = get_shutterstock_ftps_config()
    ftps = _open_ftps_connection(cfg, timeout=25)
    try:
        pwd_dir = ftps.pwd()
        items = ftps.nlst()
    finally:
        try:
            ftps.quit()
        except Exception:
            ftps.close()
    return {
        "ok": True,
        "host": cfg["host"],
        "port": cfg["port"],
        "user": cfg["user"],
        "remote_dir": pwd_dir,
        "entries": items,
    }


@retry(
    reraise=True,
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=2, min=3, max=15),
    retry=retry_if_exception_type((*ftplib.all_errors, OSError, TimeoutError)),
)
def upload_jpeg_via_ftps(
    local_jpeg_path: Path,
    remote_filename: str | None = None,
) -> Dict[str, Any]:
    """Memuat naik satu fail JPEG ke direktori akar '/' Shutterstock via Explicit FTPS."""
    if not local_jpeg_path.exists():
        raise FileNotFoundError(f"Fail JPEG tidak ditemui: {local_jpeg_path}")

    local_bytes = local_jpeg_path.stat().st_size
    if local_bytes < 50_000:
        raise ValueError(f"Saiz fail JPEG terlalu kecil ({local_bytes} bytes): {local_jpeg_path}")

    target_name = remote_filename or local_jpeg_path.name
    cfg = get_shutterstock_ftps_config()
    ftps = _open_ftps_connection(cfg, timeout=60)
    try:
        with local_jpeg_path.open("rb") as fp:
            resp = ftps.storbinary(f"STOR {target_name}", fp, blocksize=65536)

        remote_bytes = -1
        try:
            sz = ftps.size(target_name)
            if sz is not None:
                remote_bytes = int(sz)
        except Exception:
            listing = ftps.nlst()
            if target_name in listing:
                remote_bytes = local_bytes

        if remote_bytes > 0 and remote_bytes != local_bytes:
            raise IOError(
                f"Saiz muat naik FTPS tidak sepadan bagi {target_name}: "
                f"lokal={local_bytes}, pelayan={remote_bytes}"
            )
    finally:
        try:
            ftps.quit()
        except Exception:
            ftps.close()

    return {
        "ok": True,
        "remote_filename": target_name,
        "remote_path": f"/{target_name}",
        "bytes_uploaded": local_bytes,
        "server_response": str(resp),
    }


if __name__ == "__main__":
    info = verify_ftps_connection()
    console.print(
        f"[bold green]C03 FTPS HANDSHAKE OK:[/bold green] {info['host']}:{info['port']} | "
        f"User={info['user']} | Dir={info['remote_dir']} | Entries={info['entries']}"
    )
