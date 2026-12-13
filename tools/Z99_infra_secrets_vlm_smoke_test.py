#!/usr/bin/env python3
"""
Z99 :: INFRASTRUCTURE, GITHUB SECRETS & QWEN 3.5 4B VLM SMOKE TEST
Lokasi: /home/braderdin/studio-stock-engine/tools/Z99_infra_secrets_vlm_smoke_test.py

Tugas:
1. Mengesahkan 4 kunci GitHub Secrets (REDIS_MULTI_ACCOUNTS_JSON, VECTOR_MULTI_ACCOUNTS_JSON,
   TELEGRAM_ALL_KEY_JSON, SSE_HF_TOKEN) dengan pelitupan penuh '*****' di log terminal.
2. Ujian kesihatan ringan ke atas 10 Redis, 10 Vector, Telegram Bot/Channel & Hugging Face Hub.
3. Mengimbas semua repositori HF milik akaun berdaftar untuk mencari laluan tepat
   'Qwen3.5-4B-Q4_K_M.gguf' dan 'mmproj-F16.gguf', menyemak semua fail dalam cache
   ~/.cache/huggingface, serta menjalankan ujian inferens ringan LLM & VLM.
"""

import base64
import io
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx
from dotenv import dotenv_values
from huggingface_hub import HfApi, hf_hub_download
from PIL import Image, ImageDraw
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from upstash_redis import Redis
from upstash_vector import Index

console = Console(force_terminal=True, width=115)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_LOCAL_FILE = PROJECT_ROOT / ".env.local"
HF_CACHE_DIR = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")).expanduser()

PREFERRED_HF_REPO = os.environ.get("SSE_HF_MODEL_VAULT_REPO", "braderdin007/chibi-models-vault").strip()
LLM_MODEL_FILENAME = os.environ.get("SSE_LLM_MODEL_FILE", "Qwen3.5-4B-Q4_K_M.gguf").strip()
VLM_PROJ_FILENAME = os.environ.get("SSE_VLM_PROJ_FILE", "mmproj-F16.gguf").strip()


def mask_val(value: Optional[str]) -> str:
    if not value or not str(value).strip():
        return "KOSONG (TIADA)"
    return "*****"


def load_secret_value(secret_name: str, local_env: Dict[str, str]) -> Tuple[str, str]:
    env_val = os.environ.get(secret_name, "").strip()
    if env_val:
        return env_val, "GitHub Actions Secret"
    local_val = local_env.get(secret_name, "").strip()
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


def scan_all_cached_models() -> List[Tuple[str, float, str]]:
    """Menyenaraikan semua fail model (> 1 MB) yang wujud di dalam ~/.cache/huggingface."""
    found: List[Tuple[str, float, str]] = []
    if not HF_CACHE_DIR.exists():
        return found
    exts = {".gguf", ".safetensors", ".pth", ".bin", ".onnx"}
    seen_real = set()
    for p in HF_CACHE_DIR.rglob("*"):
        if p.is_file() and p.suffix.lower() in exts and p.stat().st_size > 1024 * 1024:
            real_p = str(p.resolve())
            if real_p in seen_real:
                continue
            seen_real.add(real_p)
            size_mb = p.stat().st_size / (1024 * 1024)
            found.append((p.name, size_mb, str(p)))
    return sorted(found, key=lambda x: x[0].lower())


def test_redis_accounts(accounts: List[Dict[str, Any]]) -> Tuple[int, int, str]:
    if not accounts:
        return 0, 0, "Senarai akaun Redis kosong"
    ok_count = 0
    latencies: List[float] = []
    errors: List[str] = []

    for idx, acc in enumerate(accounts, start=1):
        alias = acc.get("alias", f"redis-{idx:03d}")
        url = str(acc.get("url", "")).strip()
        token = str(acc.get("token", "")).strip()
        if not url or not token:
            errors.append(f"{alias}: ***** kosong")
            continue
        t0 = time.perf_counter()
        try:
            client = Redis(url=url, token=token)
            pong = client.ping()
            if str(pong).upper() == "PONG":
                ok_count += 1
                latencies.append((time.perf_counter() - t0) * 1000.0)
            else:
                errors.append(f"{alias}: respon={pong}")
        except Exception as exc:
            errors.append(f"{alias}: {type(exc).__name__}")

    avg_ms = sum(latencies) / len(latencies) if latencies else 0.0
    note = f"Purata PING {avg_ms:.1f} ms" if ok_count == len(accounts) else f"Ralat: {', '.join(errors[:3])}"
    return ok_count, len(accounts), note


def test_vector_accounts(accounts: List[Dict[str, Any]]) -> Tuple[int, int, str]:
    if not accounts:
        return 0, 0, "Senarai akaun Vector kosong"
    ok_count = 0
    dims_seen = set()
    errors: List[str] = []

    for idx, acc in enumerate(accounts, start=1):
        alias = acc.get("alias", f"vector-{idx:03d}")
        url = str(acc.get("url", "")).strip()
        token = str(acc.get("token", "")).strip()
        if not url or not token:
            errors.append(f"{alias}: ***** kosong")
            continue
        try:
            index = Index(url=url, token=token)
            info = index.info()
            dim = info.get("dimension") if isinstance(info, dict) else getattr(info, "dimension", "?")
            dims_seen.add(str(dim))
            ok_count += 1
        except Exception as exc:
            errors.append(f"{alias}: {type(exc).__name__}")

    dim_label = "/".join(sorted(dims_seen)) if dims_seen else "-"
    note = f"Dimensi={dim_label} (COSINE)" if ok_count == len(accounts) else f"Ralat: {', '.join(errors[:3])}"
    return ok_count, len(accounts), note


def test_telegram_bundle(tg_bundle: Dict[str, Any]) -> Tuple[bool, str]:
    bot_cfg = tg_bundle.get("bot", {})
    channels_cfg = tg_bundle.get("channels", {})
    bot_token = str(bot_cfg.get("bot_token", "")).strip()
    storage_01 = channels_cfg.get("storage_01", {})
    channel_id = str(storage_01.get("chat_id", "")).strip()

    if not bot_token or not channel_id:
        return False, "bot_token atau storage_01.chat_id tiada dalam JSON"

    base_url = f"https://api.telegram.org/bot{bot_token}"
    try:
        with httpx.Client(timeout=20.0) as client:
            r_me = client.get(f"{base_url}/getMe").json()
            if not r_me.get("ok"):
                return False, "getMe gagal (token tidak sah)"
            bot_user = r_me["result"].get("username", "unknown")

            r_chat = client.get(f"{base_url}/getChat", params={"chat_id": channel_id}).json()
            if not r_chat.get("ok"):
                return False, "getChat gagal (pastikan bot kekal Admin Channel)"
            ch_title = r_chat["result"].get("title", "Private Channel")
            return True, f"Bot @{bot_user} -> Channel '{ch_title}' aktif"
    except Exception as exc:
        return False, f"Ralat sambungan Telegram: {type(exc).__name__}"


def locate_model_in_hf_repos(
    api: HfApi, hf_user: str, target_filenames: List[str]
) -> Tuple[Dict[str, Tuple[str, str]], List[str]]:
    """
    Mengimbas repo pilihan dahulu, diikuti semua repo milik akaun hf_user,
    untuk mencari laluan tepat (repo_id, repo_filepath) bagi setiap fail target.
    """
    candidate_repos: List[str] = []
    if PREFERRED_HF_REPO:
        candidate_repos.append(PREFERRED_HF_REPO)

    try:
        for m in api.list_models(author=hf_user):
            if m.id and m.id not in candidate_repos:
                candidate_repos.append(m.id)
    except Exception:
        pass

    located: Dict[str, Tuple[str, str]] = {}
    all_gguf_seen: List[str] = []
    targets_lower = {t.lower(): t for t in target_filenames}

    for repo_id in candidate_repos:
        if len(located) == len(target_filenames):
            break
        try:
            files = api.list_repo_files(repo_id=repo_id)
        except Exception:
            continue

        for fpath in files:
            base = Path(fpath).name
            if base.lower().endswith(".gguf"):
                all_gguf_seen.append(f"{repo_id}/{fpath}")
            if base.lower() in targets_lower:
                orig_target = targets_lower[base.lower()]
                if orig_target not in located:
                    located[orig_target] = (repo_id, fpath)

    return located, all_gguf_seen


def test_hf_token_and_models(hf_token: str) -> Tuple[bool, str, Optional[Path], Optional[Path]]:
    if not hf_token:
        return False, "SSE_HF_TOKEN kosong", None, None

    try:
        api = HfApi(token=hf_token)
        who = api.whoami()
        hf_user = who.get("name", "authenticated-user")
    except Exception as exc:
        return False, f"Pengesahan SSE_HF_TOKEN gagal ({type(exc).__name__})", None, None

    target_files = [LLM_MODEL_FILENAME, VLM_PROJ_FILENAME]
    resolved_paths: Dict[str, Path] = {}
    missing_from_cache: List[str] = []

    for fname in target_files:
        cached = find_cached_file(fname)
        if cached is not None:
            size_mb = cached.stat().st_size / (1024 * 1024)
            console.print(f"  [green]✔ Cache Hit:[/green] [bold]{fname}[/bold] ({size_mb:.1f} MB)")
            resolved_paths[fname] = cached
        else:
            missing_from_cache.append(fname)

    if missing_from_cache:
        console.print(
            f"  [cyan]🔎 Mengimbas repositori Hugging Face milik '{hf_user}' untuk {missing_from_cache}...[/cyan]"
        )
        located_map, all_gguf_seen = locate_model_in_hf_repos(api, hf_user, missing_from_cache)

        for fname in missing_from_cache:
            if fname not in located_map:
                sample_list = ", ".join(all_gguf_seen[:8]) if all_gguf_seen else "Tiada fail .gguf ditemui"
                console.print(
                    f"  [bold red]✘ Fail '{fname}' tidak ditemui dalam mana-mana repo '{hf_user}'.[/bold red]\n"
                    f"  [dim]Fail .gguf yang wujud dalam repo anda: {sample_list}[/dim]"
                )
                return (
                    False,
                    f"Fail '{fname}' tiada dalam repo HF '{hf_user}'",
                    resolved_paths.get(LLM_MODEL_FILENAME),
                    resolved_paths.get(VLM_PROJ_FILENAME),
                )

            repo_id, repo_filepath = located_map[fname]
            console.print(
                f"  [yellow]⬇ Muat Turun:[/yellow] [bold]{repo_filepath}[/bold] daripada [cyan]{repo_id}[/cyan]..."
            )
            downloaded = Path(
                hf_hub_download(
                    repo_id=repo_id,
                    filename=repo_filepath,
                    token=hf_token,
                    cache_dir=str(HF_CACHE_DIR),
                )
            )
            size_mb = downloaded.stat().st_size / (1024 * 1024)
            console.print(f"  [green]✔ Selesai Muat Turun:[/green] [bold]{fname}[/bold] ({size_mb:.1f} MB)")
            resolved_paths[fname] = downloaded

    return (
        True,
        f"Akaun HF '{hf_user}' disahkan | 2/2 fail GGUF sedia",
        resolved_paths.get(LLM_MODEL_FILENAME),
        resolved_paths.get(VLM_PROJ_FILENAME),
    )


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
    llm = Llama(
        model_path=str(llm_path),
        n_ctx=512,
        n_threads=n_threads,
        verbose=False,
    )
    out_txt = llm.create_chat_completion(
        messages=[
            {"role": "system", "content": "Reply in 3 words only."},
            {"role": "user", "content": "Confirm studio engine ready."},
        ],
        max_tokens=12,
        temperature=0.0,
    )
    reply_txt = out_txt["choices"][0]["message"]["content"].strip().replace("\n", " ")
    elapsed_llm = time.perf_counter() - t0
    del llm
    results.append((
        f"LLM ({llm_path.name})",
        "PASS",
        f"Masa={elapsed_llm:.2f}s | Output='{reply_txt[:50]}'",
    ))

    # 2. Ujian VLM Projector (Qwen3.5-4B-Q4_K_M.gguf + mmproj-F16.gguf)
    t1 = time.perf_counter()
    handler_cls = None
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
        raise RuntimeError("Tiada kelas Vision ChatHandler ditemui dalam llama_cpp.llama_chat_format")

    vision_handler = handler_cls(clip_model_path=str(mmproj_path), verbose=False)
    vlm = Llama(
        model_path=str(llm_path),
        chat_handler=vision_handler,
        n_ctx=1024,
        n_threads=n_threads,
        verbose=False,
    )
    img_uri = build_tiny_test_image_data_uri()
    out_vlm = vlm.create_chat_completion(
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": img_uri}},
                    {"type": "text", "text": "Name the main colors in 4 words."},
                ],
            }
        ],
        max_tokens=14,
        temperature=0.0,
    )
    reply_vlm = out_vlm["choices"][0]["message"]["content"].strip().replace("\n", " ")
    elapsed_vlm = time.perf_counter() - t1
    del vlm
    results.append((
        f"VLM ({mmproj_path.name})",
        "PASS",
        f"Handler={handler_cls.__name__} | Masa={elapsed_vlm:.2f}s | Output='{reply_vlm[:45]}'",
    ))

    return results


def main() -> None:
    console.print(
        Panel.fit(
            "[bold cyan]Z99 :: SEMAKAN GITHUB SECRETS, INFRASTRUKTUR & MODEL QWEN 3.5 4B VLM[/bold cyan]\n"
            f"[dim]Cache HF Seragam: {HF_CACHE_DIR}[/dim]",
            border_style="bright_blue",
        )
    )

    local_env = dotenv_values(str(ENV_LOCAL_FILE)) if ENV_LOCAL_FILE.exists() else {}

    secret_names = [
        "REDIS_MULTI_ACCOUNTS_JSON",
        "VECTOR_MULTI_ACCOUNTS_JSON",
        "TELEGRAM_ALL_KEY_JSON",
        "SSE_HF_TOKEN",
    ]

    secrets_raw: Dict[str, str] = {}
    tbl_secrets = Table(title="1. Audit Kunci GitHub Secrets (Nilai Dilitupi *****)", box=box.ROUNDED, header_style="bold cyan")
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
        redis_list = json.loads(secrets_raw["REDIS_MULTI_ACCOUNTS_JSON"])
        vector_list = json.loads(secrets_raw["VECTOR_MULTI_ACCOUNTS_JSON"])
        telegram_obj = json.loads(secrets_raw["TELEGRAM_ALL_KEY_JSON"])
    except json.JSONDecodeError as exc:
        console.print(f"[bold red]❌ Ralat format JSON pada GitHub Secret:[/bold red] {exc}")
        sys.exit(1)

    hf_token = secrets_raw["SSE_HF_TOKEN"]

    console.print("\n[bold cyan]▶ Menguji Sambungan Infrastruktur & Cache Model Hugging Face...[/bold cyan]")
    r_ok, r_tot, r_note = test_redis_accounts(redis_list)
    v_ok, v_tot, v_note = test_vector_accounts(vector_list)
    tg_ok, tg_note = test_telegram_bundle(telegram_obj)
    hf_ok, hf_note, llm_path, mmproj_path = test_hf_token_and_models(hf_token)

    # Audit semua fail model yang kini wujud di dalam ~/.cache/huggingface
    cached_models = scan_all_cached_models()
    if cached_models:
        tbl_cache = Table(
            title=f"Audit Semua Model dalam Cache HF ({len(cached_models)} Fail)",
            box=box.ROUNDED,
            header_style="bold yellow",
        )
        tbl_cache.add_column("Nama Fail Model", style="bold white")
        tbl_cache.add_column("Saiz (MB)", justify="right", style="cyan")
        tbl_cache.add_column("Status", justify="center")
        for m_file, m_mb, _ in cached_models:
            tbl_cache.add_row(m_file, f"{m_mb:.1f} MB", "[bold green]CACHED[/bold green]")
        console.print()
        console.print(tbl_cache)

    infra_ok = (r_ok == r_tot > 0) and (v_ok == v_tot > 0) and tg_ok and hf_ok and llm_path and mmproj_path

    model_rows: List[Tuple[str, str, str]] = []
    if hf_ok and llm_path and mmproj_path:
        console.print("\n[bold magenta]▶ Menjalankan Ujian Ringan Inferens Qwen3.5-4B-Q4_K_M + mmproj-F16...[/bold magenta]")
        try:
            model_rows = run_lightweight_model_smoke_test(llm_path, mmproj_path)
        except Exception as exc:
            infra_ok = False
            model_rows.append(("LLM + VLM Smoke Test", "FAIL", f"{type(exc).__name__}: {str(exc)[:80]}"))

    tbl_summary = Table(title="2. Ringkasan Kesiapsiagaan Enjin (Z99 Smoke Test)", box=box.ROUNDED, header_style="bold green")
    tbl_summary.add_column("Komponen Sistem", style="bold white")
    tbl_summary.add_column("Status", justify="center")
    tbl_summary.add_column("Butiran Ujian", style="cyan")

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
        "Telegram Bot & Storage Channel",
        "[bold green]PASS[/bold green]" if tg_ok else "[bold red]FAIL[/bold red]",
        tg_note,
    )
    tbl_summary.add_row(
        "Hugging Face Token & Cache Model",
        "[bold green]PASS[/bold green]" if hf_ok else "[bold red]FAIL[/bold red]",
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
            "[bold green]✅ SEMUA SISTEM, KUNCI GITHUB SECRETS & MODEL QWEN3.5-4B VLM SEDIA UNTUK ENJIN SETERUSNYA![/bold green]",
            border_style="green",
        )
    )


if __name__ == "__main__":
    main()
