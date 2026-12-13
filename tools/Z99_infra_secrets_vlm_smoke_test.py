#!/usr/bin/env python3
"""
Z99 :: UJIAN MENYELURUH GITHUB SECRETS, INFRASTRUKTUR & QWEN 3.5 4B VLM
Lokasi: /home/braderdin/studio-stock-engine/tools/Z99_infra_secrets_vlm_smoke_test.py
"""

import asyncio
import base64
import inspect
import io
import json
import os
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, cast

import httpx
from dotenv import dotenv_values
from huggingface_hub import HfApi, hf_hub_download
from PIL import Image, ImageDraw
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from telethon import TelegramClient
from telethon.sessions import MemorySession
from upstash_redis import Redis
from upstash_vector import Index

console = Console(force_terminal=True, width=118)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_LOCAL_FILE = PROJECT_ROOT / ".env.local"
HF_CACHE_DIR = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")).expanduser()

LLM_MODEL_FILENAME = "Qwen3.5-4B-Q4_K_M.gguf"
VLM_PROJ_FILENAME = "mmproj-F16.gguf"
HF_GGUF_REPOS: List[str] = [
    "unsloth/Qwen3.5-4B-GGUF",
    "bartowski/Qwen3.5-4B-GGUF",
    "lmstudio-community/Qwen3.5-4B-GGUF",
]


def mask_val(value: Optional[str]) -> str:
    if not value or not str(value).strip():
        return "KOSONG (TIADA)"
    return "*****"


def load_secret_value(secret_name: str, local_env: Dict[str, Optional[str]]) -> Tuple[str, str]:
    env_val = os.environ.get(secret_name, "").strip()
    if env_val:
        return env_val, "GitHub Actions Secret"
    raw_local = local_env.get(secret_name)
    local_val = raw_local.strip() if isinstance(raw_local, str) else ""
    if local_val:
        return local_val, ".env.local (Fallback)"
    return "", "TIDAK DITEMUI"


def find_cached_file(filename: str) -> Optional[Path]:
    if not HF_CACHE_DIR.exists():
        return None
    for candidate in HF_CACHE_DIR.rglob(filename):
        if candidate.is_file() and candidate.stat().st_size > 1024 * 1024:
            return candidate
    return None


def verify_gguf_header(filepath: Path) -> bool:
    try:
        with open(filepath, "rb") as f:
            return f.read(4) == b"GGUF"
    except Exception:
        return False


def scan_all_cached_models() -> List[Tuple[str, float, bool]]:
    found: List[Tuple[str, float, bool]] = []
    if not HF_CACHE_DIR.exists():
        return found
    exts = {".gguf", ".safetensors", ".pth", ".bin", ".onnx"}
    seen_real: set[str] = set()
    for p in HF_CACHE_DIR.rglob("*"):
        if p.is_file() and p.suffix.lower() in exts and p.stat().st_size > 1024 * 1024:
            real_p = str(p.resolve())
            if real_p in seen_real:
                continue
            seen_real.add(real_p)
            size_mb = p.stat().st_size / (1024 * 1024)
            is_valid = verify_gguf_header(p) if p.suffix.lower() == ".gguf" else True
            found.append((p.name, size_mb, is_valid))
    return sorted(found, key=lambda x: x[0].lower())


def test_all_redis_accounts(accounts: List[Dict[str, Any]]) -> Tuple[int, int, str]:
    """Menguji operasi sebenar PING + SET + GET + DELETE untuk semua akaun Redis."""
    if not accounts:
        return 0, 0, "Senarai akaun Redis kosong"

    ok_count = 0
    latencies: List[float] = []
    errors: List[str] = []

    for idx, acc in enumerate(accounts, start=1):
        alias = str(acc.get("alias", f"redis-{idx:03d}"))
        url = str(acc.get("url", "")).strip()
        token = str(acc.get("token", "")).strip()
        if not url or not token:
            errors.append(f"{alias}: ***** kosong")
            continue

        probe_key = f"z99:smoke:{alias}:{uuid.uuid4().hex[:8]}"
        t0 = time.perf_counter()
        try:
            client: Any = Redis(url=url, token=token)
            pong = client.ping()
            client.set(probe_key, "z99-ok", ex=30)
            got = client.get(probe_key)
            client.delete(probe_key)
            if str(pong).upper() == "PONG" and got == "z99-ok":
                ok_count += 1
                latencies.append((time.perf_counter() - t0) * 1000.0)
            else:
                errors.append(f"{alias}: SET/GET tidak sepadan")
        except Exception as exc:
            errors.append(f"{alias}: {type(exc).__name__}")

    avg_ms = sum(latencies) / len(latencies) if latencies else 0.0
    note = (
        f"PING + SET/GET/DEL lulus semua (purata {avg_ms:.1f} ms)"
        if ok_count == len(accounts)
        else f"Ralat: {', '.join(errors[:4])}"
    )
    return ok_count, len(accounts), note


def test_all_vector_accounts(accounts: List[Dict[str, Any]]) -> Tuple[int, int, str]:
    """Menguji operasi sebenar INFO + UPSERT (embed) + QUERY + DELETE untuk semua akaun Vector."""
    if not accounts:
        return 0, 0, "Senarai akaun Vector kosong"

    ok_count = 0
    dims_seen: set[str] = set()
    errors: List[str] = []

    for idx, acc in enumerate(accounts, start=1):
        alias = str(acc.get("alias", f"vector-{idx:03d}"))
        url = str(acc.get("url", "")).strip()
        token = str(acc.get("token", "")).strip()
        if not url or not token:
            errors.append(f"{alias}: ***** kosong")
            continue

        probe_id = f"z99-probe-{alias}-{uuid.uuid4().hex[:8]}"
        try:
            index: Any = Index(url=url, token=token)
            info = index.info()
            dim = info.get("dimension") if isinstance(info, dict) else getattr(info, "dimension", "?")
            dims_seen.add(str(dim))

            index.upsert(
                vectors=[
                    {
                        "id": probe_id,
                        "data": "Minimalist commercial studio photography workspace",
                        "metadata": {"test": "z99", "slot": alias},
                    }
                ]
            )
            _ = index.query(data="Minimalist studio workspace", top_k=1)
            index.delete(ids=[probe_id])
            ok_count += 1
        except Exception as exc:
            errors.append(f"{alias}: {type(exc).__name__}")

    dim_label = "/".join(sorted(dims_seen)) if dims_seen else "-"
    note = (
        f"INFO + UPSERT/QUERY/DEL lulus semua (Dim={dim_label})"
        if ok_count == len(accounts)
        else f"Ralat: {', '.join(errors[:4])}"
    )
    return ok_count, len(accounts), note


async def test_full_telegram_stack(tg_bundle: Dict[str, Any]) -> Tuple[bool, str]:
    """
    Menguji semua fungsi kunci TELEGRAM_ALL_KEY_JSON:
    1. Bot API getMe & getChat (storage_01)
    2. Bot API sendMessage -> deleteMessage di Private Channel
    3. Bot API sendDocument -> deleteMessage di Private Channel
    4. Telethon MTProto (api_id + api_hash + bot_token) send_file -> delete_messages
    """
    bot_cfg = cast(Dict[str, Any], tg_bundle.get("bot") or {})
    channels_cfg = cast(Dict[str, Any], tg_bundle.get("channels") or {})
    api_cfg = cast(Dict[str, Any], tg_bundle.get("api_app") or {})
    storage_01 = cast(Dict[str, Any], channels_cfg.get("storage_01") or {})

    bot_token = str(bot_cfg.get("bot_token", "")).strip()
    channel_id_str = str(storage_01.get("chat_id", "")).strip()
    api_id_raw = str(api_cfg.get("api_id", "")).strip()
    api_hash = str(api_cfg.get("api_hash", "")).strip()

    if not (bot_token and channel_id_str and api_id_raw.lstrip("-").isdigit() and api_hash):
        return False, "Medan wajib dalam TELEGRAM_ALL_KEY_JSON tidak lengkap"

    api_id = int(api_id_raw)
    channel_id_int = int(channel_id_str)
    base_url = f"https://api.telegram.org/bot{bot_token}"

    tmp_img = Path(tempfile.gettempdir()) / f"z99_tg_test_{uuid.uuid4().hex[:6]}.png"
    img = Image.new("RGB", (256, 256), color=(24, 48, 88))
    draw = ImageDraw.Draw(img)
    draw.rectangle([40, 40, 216, 216], outline=(255, 200, 50), width=6)
    img.save(tmp_img, format="PNG")

    try:
        # Fasa A: Bot API (getMe, getChat, sendMessage, sendDocument, deleteMessage)
        async with httpx.AsyncClient(timeout=30.0) as client:
            r_me = (await client.get(f"{base_url}/getMe")).json()
            if not r_me.get("ok"):
                return False, "Bot API getMe gagal"
            bot_user = str(r_me["result"].get("username", "unknown"))

            r_chat = (await client.get(f"{base_url}/getChat", params={"chat_id": channel_id_str})).json()
            if not r_chat.get("ok"):
                return False, "Bot API getChat gagal (pastikan bot kekal Admin Channel)"
            ch_title = str(r_chat["result"].get("title", "Private Channel"))

            r_msg = (
                await client.post(
                    f"{base_url}/sendMessage",
                    json={
                        "chat_id": channel_id_str,
                        "text": "🧪 [Z99 SMOKE TEST] Ujian Bot API sendMessage (akan dipadam automatik).",
                        "disable_notification": True,
                    },
                )
            ).json()
            if not r_msg.get("ok"):
                return False, "Bot API sendMessage ke Channel gagal"
            msg_id_1 = int(r_msg["result"]["message_id"])
            await client.post(f"{base_url}/deleteMessage", json={"chat_id": channel_id_str, "message_id": msg_id_1})

            with open(tmp_img, "rb") as fp:
                r_doc = (
                    await client.post(
                        f"{base_url}/sendDocument",
                        data={"chat_id": channel_id_str, "disable_notification": "true"},
                        files={"document": (tmp_img.name, fp, "image/png")},
                    )
                ).json()
            if not r_doc.get("ok"):
                return False, "Bot API sendDocument ke Channel gagal"
            msg_id_2 = int(r_doc["result"]["message_id"])
            await client.post(f"{base_url}/deleteMessage", json={"chat_id": channel_id_str, "message_id": msg_id_2})

        # Fasa B: Telethon MTProto (api_id + api_hash + bot_token)
        tl_client: Any = TelegramClient(MemorySession(), api_id, api_hash)
        try:
            start_res = tl_client.start(bot_token=bot_token)
            if inspect.isawaitable(start_res):
                await start_res

            _ = await tl_client.get_entity(channel_id_int)
            sent_tl = await tl_client.send_file(
                channel_id_int,
                file=str(tmp_img),
                caption="🧪 [Z99 MTPROTO TEST] Ujian Telethon (akan dipadam automatik).",
                force_document=True,
                silent=True,
            )
            await tl_client.delete_messages(channel_id_int, [sent_tl.id])
        finally:
            disc_res = tl_client.disconnect()
            if inspect.isawaitable(disc_res):
                await disc_res

        return (
            True,
            f"@{bot_user} -> '{ch_title}' | Bot API + Telethon MTProto + Auto-Cleanup lulus",
        )
    except Exception as exc:
        return False, f"Ralat Telegram: {type(exc).__name__} ({str(exc)[:60]})"
    finally:
        if tmp_img.exists():
            try:
                tmp_img.unlink()
            except Exception:
                pass


def ensure_qwen35_models_in_hf_cache(hf_token: str) -> Tuple[bool, str, Optional[Path], Optional[Path]]:
    """
    Memastikan Qwen3.5-4B-Q4_K_M.gguf dan mmproj-F16.gguf tersedia dalam ~/.cache/huggingface.
    """
    if not hf_token:
        return False, "SSE_HF_TOKEN kosong", None, None

    try:
        api = HfApi(token=hf_token)
        who = api.whoami()
        hf_user = str(who.get("name", "authenticated-user"))
    except Exception as exc:
        return False, f"Pengesahan SSE_HF_TOKEN gagal ({type(exc).__name__})", None, None

    cached_llm = find_cached_file(LLM_MODEL_FILENAME)
    cached_proj = find_cached_file(VLM_PROJ_FILENAME)

    if cached_llm and cached_proj and verify_gguf_header(cached_llm) and verify_gguf_header(cached_proj):
        console.print(
            f"  [green]✔ HF Cache Hit:[/green] [bold]{LLM_MODEL_FILENAME}[/bold] "
            f"({cached_llm.stat().st_size / (1024**2):.1f} MB) + "
            f"[bold]{VLM_PROJ_FILENAME}[/bold] ({cached_proj.stat().st_size / (1024**2):.1f} MB)"
        )
        return True, f"Akaun HF '{hf_user}' sah | 2/2 model terus dari HF Cache", cached_llm, cached_proj

    candidate_repos = list(HF_GGUF_REPOS)
    try:
        for m in api.list_models(search="Qwen3.5-4B-GGUF", sort="downloads", limit=15):
            if m.id and m.id not in candidate_repos:
                candidate_repos.append(m.id)
    except Exception:
        pass

    matched_repo: Optional[str] = None
    matched_llm_path: Optional[str] = None
    matched_proj_path: Optional[str] = None

    for repo_id in candidate_repos:
        try:
            files = api.list_repo_files(repo_id=repo_id)
        except Exception:
            continue
        f_llm = next((f for f in files if Path(f).name.lower() == LLM_MODEL_FILENAME.lower()), None)
        f_proj = next((f for f in files if Path(f).name.lower() == VLM_PROJ_FILENAME.lower()), None)
        if f_llm and f_proj:
            matched_repo = repo_id
            matched_llm_path = f_llm
            matched_proj_path = f_proj
            break

    if not (matched_repo and matched_llm_path and matched_proj_path):
        return False, "Pasangan Qwen3.5-4B-Q4_K_M.gguf + mmproj-F16.gguf tidak ditemui di HF Hub", None, None

    console.print(
        f"  [yellow]⬇ Mengisi HF Cache Pertama Kali daripada[/yellow] [bold cyan]{matched_repo}[/bold cyan]..."
    )
    if cached_llm is None:
        cached_llm = Path(
            hf_hub_download(
                repo_id=matched_repo,
                filename=matched_llm_path,
                token=hf_token,
                cache_dir=str(HF_CACHE_DIR),
            )
        )
    if cached_proj is None:
        cached_proj = Path(
            hf_hub_download(
                repo_id=matched_repo,
                filename=matched_proj_path,
                token=hf_token,
                cache_dir=str(HF_CACHE_DIR),
            )
        )

    return True, f"Akaun HF '{hf_user}' sah | Disimpan ke HF Cache ({matched_repo})", cached_llm, cached_proj


def build_tiny_test_image_data_uri() -> str:
    img = Image.new("RGB", (128, 128), color=(30, 144, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle([24, 24, 104, 104], fill=(255, 215, 0))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def run_lightweight_model_smoke_test(llm_path: Path, mmproj_path: Path) -> List[Tuple[str, str, str]]:
    from llama_cpp import Llama
    import llama_cpp.llama_chat_format as chat_fmt

    results: List[Tuple[str, str, str]] = []
    n_threads = max(2, min(4, os.cpu_count() or 2))

    # 1. Ujian Teks LLM (Qwen3.5-4B-Q4_K_M.gguf)
    t0 = time.perf_counter()
    llm: Any = Llama(
        model_path=str(llm_path),
        n_ctx=512,
        n_threads=n_threads,
        verbose=False,
    )
    out_txt = cast(
        Dict[str, Any],
        llm.create_chat_completion(
            messages=[
                {"role": "system", "content": "Reply in 3 words only."},
                {"role": "user", "content": "Confirm studio engine ready."},
            ],
            max_tokens=16,
            temperature=0.0,
        ),
    )
    reply_txt = str(out_txt["choices"][0]["message"].get("content") or "").strip().replace("\n", " ")
    elapsed_llm = time.perf_counter() - t0
    del llm
    results.append((
        f"LLM ({llm_path.name})",
        "PASS",
        f"Masa={elapsed_llm:.2f}s | Output='{reply_txt[:48]}'",
    ))

    # 2. Ujian VLM Projector (Qwen3.5-4B-Q4_K_M.gguf + mmproj-F16.gguf)
    t1 = time.perf_counter()
    handler_cls: Any = None
    for candidate_name in (
        "Qwen35VLChatHandler",
        "Qwen3VLChatHandler",
        "Qwen25VLChatHandler",
        "Llava16ChatHandler",
        "Llava15ChatHandler",
    ):
        handler_cls = getattr(chat_fmt, candidate_name, None)
        if handler_cls is not None:
            break

    if handler_cls is None:
        vl_candidates = [name for name in dir(chat_fmt) if "VLChatHandler" in name or "Llava" in name]
        if vl_candidates:
            handler_cls = getattr(chat_fmt, vl_candidates[0])

    if handler_cls is None:
        raise RuntimeError("Tiada kelas Vision ChatHandler ditemui dalam llama_cpp.llama_chat_format")

    vision_handler: Any = handler_cls(clip_model_path=str(mmproj_path), verbose=False)
    vlm: Any = Llama(
        model_path=str(llm_path),
        chat_handler=vision_handler,
        n_ctx=1024,
        n_threads=n_threads,
        verbose=False,
    )
    img_uri = build_tiny_test_image_data_uri()
    out_vlm = cast(
        Dict[str, Any],
        vlm.create_chat_completion(
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": img_uri}},
                        {"type": "text", "text": "Name the two colors in 4 words."},
                    ],
                }
            ],
            max_tokens=16,
            temperature=0.0,
        ),
    )
    reply_vlm = str(out_vlm["choices"][0]["message"].get("content") or "").strip().replace("\n", " ")
    elapsed_vlm = time.perf_counter() - t1
    del vlm
    results.append((
        f"VLM ({mmproj_path.name})",
        "PASS",
        f"Handler={handler_cls.__name__} | Masa={elapsed_vlm:.2f}s | Output='{reply_vlm[:42]}'",
    ))

    return results


async def async_main() -> None:
    console.print(
        Panel.fit(
            "[bold cyan]Z99 :: UJIAN FUNGSI PENUH SECRETS, INFRASTRUKTUR & QWEN 3.5 4B VLM[/bold cyan]\n"
            f"[dim]Cache HF Seragam: {HF_CACHE_DIR}[/dim]",
            border_style="bright_blue",
        )
    )

    local_env: Dict[str, Optional[str]] = dotenv_values(str(ENV_LOCAL_FILE)) if ENV_LOCAL_FILE.exists() else {}

    secret_names = [
        "REDIS_MULTI_ACCOUNTS_JSON",
        "VECTOR_MULTI_ACCOUNTS_JSON",
        "TELEGRAM_ALL_KEY_JSON",
        "SSE_HF_TOKEN",
    ]

    secrets_raw: Dict[str, str] = {}
    tbl_secrets = Table(
        title="1. Audit Kunci GitHub Secrets (Nilai Dilitupi *****)",
        box=box.ROUNDED,
        header_style="bold cyan",
    )
    tbl_secrets.add_column("Nama Kunci Secret", style="bold white")
    tbl_secrets.add_column("Nilai", justify="center", style="yellow")
    tbl_secrets.add_column("Sumber", style="cyan")
    tbl_secrets.add_column("Status", justify="center")

    all_secrets_present = True
    for s_name in secret_names:
        val, source = load_secret_value(s_name, local_env)
        secrets_raw[s_name] = val
        is_ok = bool(val)
        if not is_ok:
            all_secrets_present = False
        tbl_secrets.add_row(
            s_name,
            mask_val(val),
            source,
            "[bold green]PASS[/bold green]" if is_ok else "[bold red]MISSING[/bold red]",
        )

    console.print(tbl_secrets)
    if not all_secrets_present:
        console.print("[bold red]❌ Ralat: Sebahagian kunci GitHub Secrets tiada atau kosong.[/bold red]")
        sys.exit(1)

    try:
        redis_list = cast(List[Dict[str, Any]], json.loads(secrets_raw["REDIS_MULTI_ACCOUNTS_JSON"]))
        vector_list = cast(List[Dict[str, Any]], json.loads(secrets_raw["VECTOR_MULTI_ACCOUNTS_JSON"]))
        telegram_obj = cast(Dict[str, Any], json.loads(secrets_raw["TELEGRAM_ALL_KEY_JSON"]))
    except json.JSONDecodeError as exc:
        console.print(f"[bold red]❌ Ralat format JSON pada GitHub Secret:[/bold red] {exc}")
        sys.exit(1)

    hf_token = secrets_raw["SSE_HF_TOKEN"]

    console.print("\n[bold cyan]▶ Menguji Operasi Baca/Tulis/Padam Redis, Vector, Telegram & HF Cache...[/bold cyan]")
    r_ok, r_tot, r_note = test_all_redis_accounts(redis_list)
    v_ok, v_tot, v_note = test_all_vector_accounts(vector_list)
    tg_ok, tg_note = await test_full_telegram_stack(telegram_obj)
    hf_ok, hf_note, llm_path, mmproj_path = ensure_qwen35_models_in_hf_cache(hf_token)

    cached_models = scan_all_cached_models()
    all_cache_valid = True
    if cached_models:
        tbl_cache = Table(
            title=f"Audit Semua Model dalam Cache HF ({len(cached_models)} Fail)",
            box=box.ROUNDED,
            header_style="bold yellow",
        )
        tbl_cache.add_column("Nama Fail Model", style="bold white")
        tbl_cache.add_column("Saiz (MB)", justify="right", style="cyan")
        tbl_cache.add_column("Integriti Header", justify="center")
        for m_file, m_mb, m_valid in cached_models:
            if not m_valid:
                all_cache_valid = False
            tbl_cache.add_row(
                m_file,
                f"{m_mb:.1f} MB",
                "[bold green]VALID (GGUF)[/bold green]" if m_valid else "[bold red]CORRUPT[/bold red]",
            )
        console.print()
        console.print(tbl_cache)

    infra_ok = (
        (r_ok == r_tot > 0)
        and (v_ok == v_tot > 0)
        and tg_ok
        and hf_ok
        and all_cache_valid
        and llm_path is not None
        and mmproj_path is not None
    )

    model_rows: List[Tuple[str, str, str]] = []
    if hf_ok and llm_path is not None and mmproj_path is not None:
        console.print("\n[bold magenta]▶ Menjalankan Ujian Ringan Inferens Qwen3.5-4B-Q4_K_M + mmproj-F16...[/bold magenta]")
        try:
            model_rows = run_lightweight_model_smoke_test(llm_path, mmproj_path)
        except Exception as exc:
            infra_ok = False
            model_rows.append(("LLM + VLM Smoke Test", "FAIL", f"{type(exc).__name__}: {str(exc)[:90]}"))

    tbl_summary = Table(
        title="2. Ringkasan Kesiapsiagaan Enjin (Z99 Full Smoke Test)",
        box=box.ROUNDED,
        header_style="bold green",
    )
    tbl_summary.add_column("Komponen Sistem", style="bold white")
    tbl_summary.add_column("Status", justify="center")
    tbl_summary.add_column("Butiran Ujian Operasi", style="cyan")

    tbl_summary.add_row(
        f"Upstash Redis ({r_ok}/{r_tot} Akaun)",
        "[bold green]PASS[/bold green]" if r_ok == r_tot > 0 else "[bold red]FAIL[/bold red]",
        r_note,
    )
    tbl_summary.add_row(
        f"Upstash Vector ({v_ok}/{v_tot} Akaun)",
        "[bold green]PASS[/bold green]" if v_ok == v_tot > 0 else "[bold red]FAIL[/bold red]",
        v_note,
    )
    tbl_summary.add_row(
        "Telegram Bot API + MTProto",
        "[bold green]PASS[/bold green]" if tg_ok else "[bold red]FAIL[/bold red]",
        tg_note,
    )
    tbl_summary.add_row(
        "Hugging Face Token & Cache",
        "[bold green]PASS[/bold green]" if (hf_ok and all_cache_valid) else "[bold red]FAIL[/bold red]",
        hf_note,
    )
    for m_name, m_status, m_detail in model_rows:
        tbl_summary.add_row(
            m_name,
            "[bold green]PASS[/bold green]" if m_status == "PASS" else "[bold red]FAIL[/bold red]",
            m_detail,
        )

    console.print()
    console.print(tbl_summary)

    if not infra_ok:
        console.print(
            Panel.fit(
                "[bold red]Z99 GAGAL: Sila semak komponen bertanda FAIL di atas sebelum jalankan enjin utama.[/bold red]",
                border_style="red",
            )
        )
        sys.exit(1)

    console.print(
        Panel.fit(
            "[bold green]✅ SEMUA KUNCI BERFUNGSI PENUH & CACHE MODEL QWEN3.5-4B VLM SEDIA UNTUK ENJIN SETERUSNYA![/bold green]",
            border_style="green",
        )
    )


if __name__ == "__main__":
    asyncio.run(async_main())
