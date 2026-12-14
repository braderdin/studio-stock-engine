#!/usr/bin/env python3
"""
C05_shutterstock_portal_submitter.py
Modul khusus Camoufox Stealth untuk automasi portal Shutterstock Contributor:
- Mod paparan terbuka (headless=False) untuk ujian visual dengan ritme manusiawi,
  dan automatik beralih ke latar belakang apabila --headless atau GITHUB_ACTIONS=true.
- Mengisi Category 1, Category 2 & Image Type = Illustration melalui Upload CSV,
  kemudian menekan Select Ready to Submit -> Submit.
"""

from __future__ import annotations

import argparse
import base64
import zlib
import importlib
import json
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

def _get_camoufox() -> Any:
    for mod_name, attr_name in (("camoucat.sync_api", "Camoucat"), ("camoufox.sync_api", "Camoufox")):
        try:
            mod = importlib.import_module(mod_name)
            cls = getattr(mod, attr_name, None)
            if cls is not None:
                return cls
        except Exception:
            continue
    raise RuntimeError("Pakej camoufox / camoucat tidak ditemui dalam venv.")
from dotenv import load_dotenv
from rich.console import Console

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEMP_DIR = PROJECT_ROOT / "temp"
STATE_PATH = PROJECT_ROOT / "data" / "C04" / "C05_shutterstock_state.json"
REDIS_SESSION_KEY = "sse:c04:ss:session_state"
REDIS_SESSION_TTL_SEC = 90 * 86400
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv(PROJECT_ROOT / ".env.local")
console = Console()


def log_c05(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    console.print(f"[dim]{ts}[/dim] [bold yellow]C05-CAMOUFOX[/bold yellow] {msg}")


def human_delay(min_s: float = 1.5, max_s: float = 3.8) -> None:
    time.sleep(random.uniform(min_s, max_s))


def human_type(locator: Any, page: Any, text: str) -> None:
    """Menaip teks satu persatu aksara mengikut ritme manusiawi."""
    locator.scroll_into_view_if_needed()
    locator.click()
    human_delay(0.8, 1.8)
    locator.fill("")
    time.sleep(0.4)
    locator.press_sequentially(text, delay=random.randint(95, 175))
    human_delay(0.9, 2.2)
    if locator.input_value() != text:
        locator.fill(text)
        human_delay(0.8, 1.5)
    try:
        locator.dispatch_event("input")
        locator.dispatch_event("change")
        locator.press("Tab")
    except Exception:
        pass
    human_delay(0.8, 1.8)


def resolve_cloudflare_turnstile(page: Any, max_retries: int = 10) -> None:
    """Pemeriksaan dan klik cabaran Cloudflare Turnstile jika muncul."""
    for _ in range(max_retries):
        try:
            for frame in page.frames:
                if "challenges.cloudflare.com" in frame.url or "turnstile" in frame.url:
                    chk = frame.query_selector("input[type=checkbox], .ctp-checkbox-label, #challenge-stage")
                    if chk:
                        log_c05("Mengklik cabaran Cloudflare Turnstile...")
                        chk.click()
                        page.wait_for_timeout(3000)
            content = page.content().lower()
            if "just a moment" not in content and "attention required" not in content:
                break
        except Exception:
            pass
        page.wait_for_timeout(2000)


def dump_c05_diagnostics(page: Any, tag: str = "c05_error") -> None:
    """Menyimpan tangkap skrin & struktur HTML/DOM ke temp/ jika berlaku ralat."""
    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    try:
        png_file = TEMP_DIR / f"{tag}_{ts}.png"
        page.screenshot(path=str(png_file), full_page=True)
        log_c05(f"Tangkap skrin diagnostik disimpan: {png_file.name}")
    except Exception:
        pass
    try:
        html_file = TEMP_DIR / f"{tag}_{ts}.html"
        html_file.write_text(page.content(), encoding="utf-8")
        elements = page.evaluate(
            """() => Array.from(document.querySelectorAll('input, button, a, [role="button"]')).map(el => ({
                tag: el.tagName.toLowerCase(),
                type: el.getAttribute('type') || null,
                accept: el.getAttribute('accept') || null,
                id: el.getAttribute('id') || null,
                aria: el.getAttribute('aria-label') || null,
                text: (el.innerText || el.value || '').trim().slice(0, 80)
            }))"""
        )
        json_file = TEMP_DIR / f"{tag}_{ts}.json"
        json_file.write_text(
            json.dumps({"url": page.url, "title": page.title(), "elements": elements}, indent=2),
            encoding="utf-8",
        )
        log_c05(f"Diagnostik DOM disimpan: {json_file.name}")
    except Exception:
        pass


def _attach_csv_via_modal_or_chooser(page: Any, csv_path: Path) -> bool:
    """Menangani aliran 2-langkah modal Upload CSV Shutterstock dengan selector tepat data-testid."""
    abs_csv = str(csv_path.resolve())

    # Tutup banner cookie OneTrust jika menghalang skrin
    try:
        cookie_btn = page.locator("#onetrust-accept-btn-handler").first
        if cookie_btn.is_visible(timeout=1500):
            cookie_btn.click()
            human_delay(0.8, 1.5)
    except Exception:
        pass

    # Langkah 1: Klik butang ikon bar alat (data-testid="csv-upload") untuk buka modal
    toolbar_csv_btn = page.locator('button[data-testid="csv-upload"]').first
    if toolbar_csv_btn.count() == 0:
        toolbar_csv_btn = page.locator('button:has-text("Upload CSV"), [data-testid="csv-upload"]').first

    toolbar_csv_btn.scroll_into_view_if_needed()
    human_delay(1.0, 2.0)

    try:
        with page.expect_file_chooser(timeout=3500) as fc_direct:
            toolbar_csv_btn.click()
        fc_direct.value.set_files(abs_csv)
        log_c05("Fail CSV dilampirkan terus melalui bar alat.")
        return True
    except Exception:
        log_c05("Modal 'Upload Metadata from CSV File' dibuka; menekan butang merah 'Upload CSV' dalam dialog...")

    human_delay(1.2, 2.2)

    # Langkah 2: Klik butang merah 'Upload CSV' di dalam modal dialog untuk buka filechooser
    modal_csv_btn = page.locator(
        'div[role="dialog"] button:has-text("Upload CSV"), '
        'div[role="presentation"] button:has-text("Upload CSV")'
    ).first

    if modal_csv_btn.is_visible(timeout=5000):
        try:
            with page.expect_file_chooser(timeout=10000) as fc_modal:
                modal_csv_btn.click()
            fc_modal.value.set_files(abs_csv)
            log_c05("Fail CSV berjaya dipilih melalui butang merah modal!")
            return True
        except Exception as exc:
            log_c05(f"Info klik butang merah modal: {exc}")

    # Sandaran: Semak <input type="file"> tersembunyi selepas modal terbuka
    file_inputs = page.locator('input[type="file"]')
    cnt = file_inputs.count()
    if cnt > 0:
        file_inputs.last.set_input_files(abs_csv)
        log_c05(f"Fail CSV dilampirkan terus ke input[type=file] (jumlah={cnt}).")
        return True

    return False

def _notify_telegram_session_alert(message: str) -> None:
    """Menghantar amaran ke Telegram melalui A03 jika sesi Shutterstock tamat tempoh."""
    try:
        a03 = importlib.import_module("core.A03_telegram_channel_storage")
        tg = a03.get_telegram_storage()
        admin_cid = str(tg.config.get("admin_reference", {}).get("chat_id") or "").strip()
        if admin_cid:
            tg.send_text(text=message, channel_alias="storage_01", chat_id_override=admin_cid)
        else:
            tg.send_text(text=message, channel_alias="storage_01")
    except Exception:
        pass


def save_session_state_to_redis(state_dict: Dict[str, Any]) -> bool:
    """Menyimpan semua kuki + localStorage + metadata pelayar secara kekal ke Upstash Redis & fail lokal."""
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state_dict, indent=2), encoding="utf-8")
    try:
        raw_bytes = json.dumps(state_dict, separators=(",", ":")).encode("utf-8")
        encoded = base64.b64encode(zlib.compress(raw_bytes, level=9)).decode("ascii")
        a01 = importlib.import_module("core.A01_redis_shard_manager")
        r_mgr = a01.get_redis_manager()
        # Simpan kekal (tanpa ex) supaya sesi terus bertahan dalam Redis
        res = r_mgr.set_value(key=REDIS_SESSION_KEY, value=encoded)
        return bool(res.get("ok"))
    except Exception as exc:
        log_c05(f"Amaran simpan sesi ke Redis: {exc}")
        return False


def load_session_state_from_redis() -> Optional[Dict[str, Any]]:
    """Memuat turun storage_state terkini daripada Upstash Redis (atau fallback fail lokal)."""
    try:
        a01 = importlib.import_module("core.A01_redis_shard_manager")
        r_mgr = a01.get_redis_manager()
        res = r_mgr.get_value(key=REDIS_SESSION_KEY)
        encoded = str(res.get("data") or "").strip()
        if encoded:
            raw_json = zlib.decompress(base64.b64decode(encoded)).decode("utf-8")
            parsed = json.loads(raw_json)
            if isinstance(parsed, dict) and parsed.get("cookies"):
                STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
                STATE_PATH.write_text(json.dumps(parsed, indent=2), encoding="utf-8")
                return parsed
    except Exception as exc:
        log_c05(f"Info baca sesi Redis: {exc}")

    if STATE_PATH.exists():
        try:
            parsed_local = json.loads(STATE_PATH.read_text(encoding="utf-8"))
            if isinstance(parsed_local, dict) and parsed_local.get("cookies"):
                return parsed_local
        except Exception:
            pass
    return None


def _get_live_href(page: Any) -> str:
    try:
        href = page.evaluate("() => window.location.href")
        if href:
            return str(href)
    except Exception:
        pass
    return str(getattr(page, "url", "") or "")


def _is_authenticated_dashboard(page: Any, context: Any = None) -> bool:
    """Mengesan log masuk secara pintar & bebas bahasa melalui window.location.href, DOM & kuki."""
    try:
        cur = _get_live_href(page).lower()
        if "accounts.shutterstock.com" in cur or "/login" in cur or "/oauth/" in cur:
            return False
        if "submit.shutterstock.com" in cur and "/portfolio" in cur:
            # Semak elemen struktur papan pemuka yang wujud dalam semua bahasa
            if page.locator('a[href*="/portfolio/"], nav, header').count() > 0:
                return True
        if context is not None:
            cookies = context.cookies("https://submit.shutterstock.com")
            cookie_names = {str(c.get("name") or "") for c in cookies}
            if len(cookies) >= 4 and ("submit.shutterstock.com" in cur) and (
                "_ss_session" in cookie_names or "ssid" in cookie_names or "did" in cookie_names
            ):
                return True
    except Exception:
        pass
    return False


def capture_session_interactive() -> Dict[str, Any]:
    """Mengesan log masuk secara pintar (sama ada sedia log masuk atau baru log masuk)
    dan terus menyimpan semua kuki, localStorage & profil pelayar ke Redis kekal."""
    CamoufoxCls = _get_camoufox()
    log_c05("Membuka tetingkap Camoufox (pengesanan pintar sesi log masuk aktif)...")

    with CamoufoxCls(headless=False, geoip=True, i_know_what_im_doing=True) as browser:
        context = browser.new_context(viewport={"width": 1366, "height": 768}, locale="en-US")
        page = context.new_page()
        try:
            try:
                page.goto(
                    "https://submit.shutterstock.com/portfolio/not_submitted/photo",
                    wait_until="domcontentloaded",
                    timeout=30000,
                )
            except Exception:
                pass

            log_c05("Memantau status log masuk (sila log masuk jika diminta; skrip akan simpan automatik sebaik selesai)...")
            for tick in range(1, 151):
                time.sleep(2)
                active_page = None
                for p in list(context.pages):
                    if _is_authenticated_dashboard(p, context):
                        active_page = p
                        break

                if active_page is not None:
                    log_c05("[bold green]Log masuk berjaya dikesan![/bold green] Mengumpul semua kuki & token sesi...")
                    time.sleep(3)
                    ua_str = ""
                    try:
                        ua_str = str(active_page.evaluate("() => navigator.userAgent") or "")
                    except Exception:
                        pass

                    state_dict = context.storage_state()
                    state_dict["captured_at_utc"] = datetime.now(timezone.utc).isoformat()
                    state_dict["user_agent"] = ua_str

                    ok_redis = save_session_state_to_redis(state_dict)
                    cookies_cnt = len(state_dict.get("cookies") or [])
                    origins_cnt = len(state_dict.get("origins") or [])
                    log_c05(
                        f"[bold green]SESI KEKAL DISIMPAN:[/bold green] {cookies_cnt} kuki & {origins_cnt} origin storage -> Upstash Redis ({ok_redis})"
                    )
                    time.sleep(2)
                    return {
                        "ok": True,
                        "cookies_count": cookies_cnt,
                        "origins_count": origins_cnt,
                        "saved_to_redis": ok_redis,
                        "redis_key": REDIS_SESSION_KEY,
                    }

                if tick % 3 == 0:
                    cur_now = _get_live_href(context.pages[-1]) if context.pages else _get_live_href(page)
                    log_c05(f"  [Pantau {tick * 2}s] Menunggu papan pemuka siap... URL: {cur_now[:75]}")

            return {"ok": False, "error": "Sesi papan pemuka tidak dikesan dalam tempoh 300 saat."}
        finally:
            try:
                for p in list(context.pages):
                    p.close()
                context.close()
            except Exception:
                pass

def auto_submit_shutterstock_portal(
    csv_path: Path,
    expected_count: int = 1,
    headless: Optional[bool] = None,
) -> Dict[str, Any]:
    """Menjalankan automasi Camoufox menggunakan Sliding Session Bridge (Upstash Redis)."""
    if not csv_path.exists():
        return {"ok": False, "error": f"Fail CSV tidak ditemui: {csv_path}"}

    if headless is None:
        env_hl = os.getenv("C05_HEADLESS", "").strip().lower()
        if env_hl in ("1", "true", "yes"):
            headless = True
        elif env_hl in ("0", "false", "no"):
            headless = False
        else:
            headless = os.getenv("GITHUB_ACTIONS") == "true"

    state_dict = load_session_state_from_redis()
    if not state_dict:
        msg = "Sesi kuki Shutterstock tiada dalam Redis. Sila jalankan --capture-session sekali."
        _notify_telegram_session_alert(f"⚠️ C05 Shutterstock: {msg}")
        return {"ok": False, "error": msg}

    log_c05(
        f"Memulakan Camoufox Sliding Session (headless={headless} | kuki={len(state_dict.get('cookies', []))})..."
    )
    CamoufoxCls = _get_camoufox()

    with CamoufoxCls(headless=headless, geoip=True, i_know_what_im_doing=True) as browser:
        context = browser.new_context(
            viewport={"width": 1366, "height": 768},
            locale="en-US",
            storage_state=state_dict,
        )
        page = context.new_page()
        page.set_default_timeout(45000)

        try:
            target_url = "https://submit.shutterstock.com/portfolio/not_submitted/photo"
            log_c05(f"Membuka terus papan pemuka portfolio: {target_url}")
            page.goto(target_url, wait_until="load", timeout=60000)
            human_delay(3.0, 5.0)
            resolve_cloudflare_turnstile(page)

            cur_url = page.url.lower()
            html_low = page.content().lower()
            if (
                "accounts.shutterstock.com" in cur_url
                or "captcha-delivery.com" in html_low
                or "akses disekat" in html_low
                or page.locator('input[type="password"]').count() > 0
            ):
                dump_c05_diagnostics(page, "c05_session_expired")
                err_msg = (
                    "Sesi kuki Shutterstock telah tamat tempoh / perlu disegarkan. "
                    "Fail FTPS + CSV tetap selamat; sila jalankan --capture-session semula."
                )
                _notify_telegram_session_alert(f"⚠️ C05 Shutterstock: {err_msg}")
                return {"ok": False, "error": err_msg}

            log_c05(f"Sesi sah disahkan! Menunggu {expected_count} aset muncul dalam Not submitted...")
            csv_ready = False
            for attempt in range(1, 19):
                has_csv_btn = page.locator('button[data-testid="csv-upload"], :text-is("Upload CSV")').count() > 0
                asset_cards = page.locator('[data-testid="asset-card"]').count()
                if has_csv_btn and asset_cards >= max(1, expected_count):
                    csv_ready = True
                    log_c05(f"  {asset_cards}/{expected_count} aset sedia dalam Not submitted.")
                    break
                log_c05(f"  Menunggu pengindeksan FTPS [{attempt}/18] ({asset_cards}/{expected_count} aset)...")
                time.sleep(5)
                page.reload(wait_until="load", timeout=60000)
            if not csv_ready and page.locator('button[data-testid="csv-upload"]').count() > 0:
                csv_ready = True

            if not csv_ready:
                dump_c05_diagnostics(page, "c05_no_csv_btn")
                return {"ok": False, "error": "Butang Upload CSV tidak muncul selepas 75 saat."}

            attached = _attach_csv_via_modal_or_chooser(page, csv_path)
            if not attached:
                dump_c05_diagnostics(page, "c05_csv_attach_failed")
                return {"ok": False, "error": "Gagal melampirkan fail CSV ke dalam modal Shutterstock."}

            log_c05("Menunggu dialog 'CSV processing complete' selesai diproses...")
            for _ in range(13):
                time.sleep(2)
                close_btn = page.locator('div[role="dialog"] button:has-text("Close")').first
                try:
                    if close_btn.is_visible(timeout=1000):
                        log_c05("Dialog 'CSV processing complete' dikesan; menekan 'Close'...")
                        close_btn.click()
                        human_delay(1.5, 2.5)
                        break
                except Exception:
                    continue

            # Beri ruang 6 saat & pantau sehingga semua expected_count aset memaparkan 'Ready to submit'
            log_c05(f"Menunggu UI mengemas kini status 'Ready to submit' untuk {expected_count} aset...")
            time.sleep(6)
            for wait_tick in range(1, 13):
                ready_now = page.locator('[data-testid="asset-card"]:has-text("Ready to submit")').count()
                if ready_now >= max(1, expected_count):
                    log_c05(f"  Semua {ready_now}/{expected_count} aset disahkan berstatus 'Ready to submit'.")
                    break
                log_c05(f"  Semakan UI [{wait_tick}/12]: {ready_now}/{expected_count} aset sedia...")
                time.sleep(2.5)

            # Gelung sapuan: ulangi Select Ready to Submit -> Submit sehingga baki 'Ready to submit' == 0
            submitted_ok = False
            for pass_num in range(1, 6):
                ready_cards = page.locator('[data-testid="asset-card"]:has-text("Ready to submit")')
                ready_total = ready_cards.count()
                if ready_total == 0:
                    if pass_num > 1:
                        submitted_ok = True
                    break

                log_c05(f"[Pusingan {pass_num}] Menandakan {ready_total} aset berstatus 'Ready to submit'...")
                ready_btn = page.locator('button[data-testid="select_ready_to_submit-button"], button:has-text("Select Ready to Submit")').first
                if ready_btn.is_visible(timeout=3000):
                    ready_btn.click()
                    human_delay(1.8, 2.8)

                # Pastikan setiap kad 'Ready to submit' benar-benar ditandakan checkboxnya
                for idx_c in range(ready_total):
                    cb = ready_cards.nth(idx_c).locator('input[type="checkbox"]').first
                    try:
                        if cb.count() > 0 and not cb.is_checked():
                            cb.check(force=True)
                            time.sleep(0.3)
                    except Exception:
                        pass

                human_delay(1.2, 2.2)
                submit_btn = page.locator('button:has(p:text-is("Submit")), button:text-is("Submit")').last
                if submit_btn.count() == 0:
                    submit_btn = page.locator('button:has-text("Submit"):not([data-testid="select_ready_to_submit-button"])').last

                if submit_btn.is_visible(timeout=4000) and submit_btn.is_enabled():
                    submit_btn.scroll_into_view_if_needed()
                    log_c05(f"[Pusingan {pass_num}] Mengklik butang merah 'Submit' untuk {ready_total} aset...")
                    submit_btn.click()
                    human_delay(3.0, 4.5)

                    for dlg_sel in (
                        'div[role="dialog"] button:has-text("Submit")',
                        'div[role="dialog"] button:has-text("Confirm")',
                        'div[role="dialog"] button:has-text("Yes")',
                    ):
                        confirm_sub = page.locator(dlg_sel).first
                        try:
                            if confirm_sub.is_visible(timeout=1800) and confirm_sub.is_enabled():
                                confirm_sub.click()
                                human_delay(2.5, 4.0)
                                break
                        except Exception:
                            continue

                    # Tunggu sehingga bilangan 'Ready to submit' berkurang selepas pelayan memproses
                    for _ in range(15):
                        time.sleep(2)
                        rem_now = page.locator('[data-testid="asset-card"]:has-text("Ready to submit")').count()
                        if rem_now < ready_total:
                            submitted_ok = True
                            log_c05(f"[Pusingan {pass_num}] Berjaya dihantar! Baki 'Ready to submit': {rem_now}")
                            break
                    time.sleep(3)
                else:
                    log_c05(f"[Pusingan {pass_num}] Butang Submit belum aktif; menunggu 4 saat...")
                    time.sleep(4)

            # SLIDING SESSION: Simpan semula semua kuki & localStorage terkini ke Upstash Redis
            refreshed_state = context.storage_state()
            save_session_state_to_redis(refreshed_state)
            log_c05("Sliding Session: Kuki & token terkini diperbaharui ke Upstash Redis.")

            if submitted_ok:
                if not headless:
                    time.sleep(6)
                return {"ok": True, "submitted_via_portal": True, "csv_used": csv_path.name}

            dump_c05_diagnostics(page, "c05_submit_disabled")
            return {
                "ok": False,
                "error": "Butang Submit belum aktif selepas muat naik CSV (semak diagnostik dalam temp/).",
            }

        except Exception as exc:
            dump_c05_diagnostics(page, "c05_exception")
            return {"ok": False, "error": f"Ralat pelayar C05: {exc}"}
        finally:
            try:
                page.close()
                context.close()
            except Exception:
                pass


def main() -> None:
    parser = argparse.ArgumentParser(description="C05 Camoufox Sliding Session Shutterstock Submitter")
    parser.add_argument(
        "--csv",
        type=str,
        default=str(PROJECT_ROOT / "data" / "C04" / "C04_latest_shutterstock_upload.csv"),
        help="Laluan fail CSV Shutterstock yang hendak dimuat naik.",
    )
    parser.add_argument(
        "--capture-session",
        action="store_true",
        help="Buka Camoufox untuk log masuk manual sekali dan simpan semua kuki/token ke Upstash Redis.",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Jalankan pelayar di latar belakang.",
    )
    args = parser.parse_args()

    if args.capture_session:
        res = capture_session_interactive()
        log_c05(f"Tangkapan Sesi ke Redis: {res}")
        return

    res = auto_submit_shutterstock_portal(
        csv_path=Path(args.csv),
        expected_count=1,
        headless=True if args.headless else False,
    )
    log_c05(f"Keputusan C05: {res}")


if __name__ == "__main__":
    main()
