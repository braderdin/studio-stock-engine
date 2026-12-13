#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE - MODUL TERAS STORAN KEKAL TELEGRAM CHANNEL (A03)
# LOKASI: /home/braderdin/studio-stock-engine/core/A03_telegram_channel_storage.py
#
# RUJUKAN HAD STORAN TELEGRAM CHANNEL PRIVATE (BOT API REST):
# - Kapasiti Storan    : Tanpa had (Unlimited cloud storage dalam channel private)
# - Kadar Mesej Channel: ~20 mesej / minit / channel (elak HTTP 429 FloodWait)
# - Max Saiz Upload    : 50 MB / fail melalui Bot API (`sendDocument` / `sendVideo`)
# - Max Saiz Upload    : 1.9 GB (2,040,109,465 bait) / fail melalui Telethon MTProto
# - Max Saiz Download  : 20 MB / fail (Bot API) | 1.9 GB / fail (Telethon MTProto)
# - Polisi Penghantaran: CHANNEL_ONLY (Disyorkan `upload_document` untuk aset
#                        asal tanpa mampatan EXIF/IPTC/resolusi)
#
# FUNGSI MODUL:
# 1. Membaca `TELEGRAM_ALL_KEY_JSON` daripada ENV (GitHub Actions) atau fallback
#    automatik ke `.env.local` (15 kunci `SSE_TG_*` termasuk kunci RSA berbilang
#    baris & sokongan multi-channel `storage_01..10`).
# 2. Stateless sepenuhnya tanpa sebarang fail `.db` atau `.session`.
# 3. Memulangkan metadata lengkap (`message_id`, `chat_id`, `channel_alias`,
#    `file_id`, `file_unique_id`, `sha256_hash`, `md5_hash`, `file_size`,
#    `message_link`) untuk disimpan ke dalam `.db` engine pemanggil.
# 4. Menyokong muat turun semula (`download_by_file_id`) beserta pengesahan hash
#    SHA-256 bagi memastikan integriti fail yang ditarik kembali.
# ==============================================================================

import hashlib
import json
import mimetypes
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx
from dotenv import dotenv_values

PROJECT_ROOT = Path("/home/braderdin/studio-stock-engine")
DEFAULT_ENV_LOCAL = PROJECT_ROOT / ".env.local"
BOT_API_BASE = "https://api.telegram.org"
BOT_API_SAFE_UPLOAD_BYTES = 45 * 1024 * 1024         # 45 MB (auto-alih ke MTProto di atas had ini)
BOT_API_SAFE_DOWNLOAD_BYTES = 19 * 1024 * 1024       # 19 MB (auto-alih ke MTProto di atas had ini)
MTPROTO_MAX_UPLOAD_BYTES = int(1.9 * 1024 * 1024 * 1024)  # 1.9 GB (2,040,109,465 bait)


class TelegramChannelStorage:
    """Pengurus storan kekal tanpa .db untuk Telegram Private Channel."""

    def __init__(
        self,
        env_var_name: str = "TELEGRAM_ALL_KEY_JSON",
        env_local_path: Path = DEFAULT_ENV_LOCAL,
        timeout: float = 60.0,
    ) -> None:
        self.env_var_name = env_var_name
        self.env_local_path = env_local_path
        self.timeout = timeout
        self.config: Dict[str, Any] = self._load_config()

    def _parse_env_local(self) -> Dict[str, str]:
        """Membaca .env.local menggunakan python-dotenv bagi mengekalkan kunci RSA berbilang baris."""
        if not self.env_local_path.exists():
            return {}
        raw_dict = dotenv_values(self.env_local_path)
        cleaned: Dict[str, str] = {}
        for k, v in raw_dict.items():
            if k and v is not None:
                cleaned[k.strip()] = str(v).strip()
        return cleaned

    def _extract_channels_from_env(self, env_data: Dict[str, str]) -> Dict[str, Dict[str, str]]:
        """Menyusun channel simpanan utama (storage_01) dan channel tambahan daripada .env.local."""
        channels: Dict[str, Dict[str, str]] = {}

        main_ch_id = (
            env_data.get("SSE_TG_01_CHANNEL_ID", "").strip()
            or env_data.get("SSE_TG_CHANNEL_ID", "").strip()
        )
        main_ch_url = (
            env_data.get("SSE_TG_01_CHANNEL_URL", "").strip()
            or env_data.get("SSE_TG_CHANNEL_URL", "").strip()
        )
        if main_ch_id:
            channels["storage_01"] = {
                "name": env_data.get("SSE_TG_01_CHANNEL_NAME", "Pixel Studio Storage [01]").strip(),
                "chat_id": main_ch_id,
                "invite_url": main_ch_url,
            }

        extra_json_raw = env_data.get("SSE_TG_EXTRA_CHANNELS_JSON", "").strip()
        if extra_json_raw:
            try:
                parsed_extra = json.loads(extra_json_raw)
                if isinstance(parsed_extra, dict):
                    for alias, val in parsed_extra.items():
                        alias_clean = re.sub(r"[^a-zA-Z0-9_-]", "", str(alias)).lower()
                        if not alias_clean:
                            continue
                        if isinstance(val, dict):
                            cid = str(val.get("chat_id") or val.get("id") or "").strip()
                            if cid:
                                channels[alias_clean] = {
                                    "name": str(val.get("name") or alias_clean.upper()),
                                    "chat_id": cid,
                                    "invite_url": str(val.get("invite_url") or val.get("url") or "").strip(),
                                }
                        else:
                            cid = str(val).strip()
                            if cid:
                                channels[alias_clean] = {
                                    "name": alias_clean.upper(),
                                    "chat_id": cid,
                                    "invite_url": "",
                                }
            except Exception:
                pass

        for idx in range(2, 11):
            for fmt in (f"{idx:02d}", f"{idx}", f"{idx:03d}"):
                cid = (
                    env_data.get(f"SSE_TG_{fmt}_CHANNEL_ID", "").strip()
                    or env_data.get(f"SSE_TG_CHANNEL_{fmt}_ID", "").strip()
                )
                if cid:
                    alias = env_data.get(f"SSE_TG_{fmt}_CHANNEL_ALIAS", f"storage_{idx:02d}").strip().lower()
                    cname = env_data.get(f"SSE_TG_{fmt}_CHANNEL_NAME", f"Pixel Studio Storage [{idx:02d}]").strip()
                    curl = (
                        env_data.get(f"SSE_TG_{fmt}_CHANNEL_URL", "").strip()
                        or env_data.get(f"SSE_TG_CHANNEL_{fmt}_URL", "").strip()
                    )
                    channels[alias] = {
                        "name": cname,
                        "chat_id": cid,
                        "invite_url": curl,
                    }
                    break

        return channels

    def _load_config(self) -> Dict[str, Any]:
        """Memuatkan konfigurasi lengkap 15 kunci dari ENV JSON (utama) atau .env.local (lokal)."""
        raw_json = os.environ.get(self.env_var_name, "").strip()
        if raw_json:
            try:
                parsed = json.loads(raw_json)
                if isinstance(parsed, dict) and parsed.get("bot", {}).get("bot_token"):
                    return parsed
            except json.JSONDecodeError:
                pass

        env_data = self._parse_env_local()
        api_id_raw = env_data.get("SSE_TG_APP_API_ID", "").strip()
        api_id_val: Any = int(api_id_raw) if api_id_raw.isdigit() else api_id_raw

        return {
            "schema_version": "1.0",
            "project": "studio-stock-engine",
            "delivery_policy": "CHANNEL_ONLY",
            "bot": {
                "bot_username": env_data.get("SSE_TG_BOT_USERNAME", "").strip(),
                "bot_id": env_data.get("SSE_TG_BOT_ID", "").strip(),
                "bot_token": env_data.get("SSE_TG_BOT_TOKEN", "").strip(),
                "bot_link": env_data.get("SSE_TG_BOT_LINK", "").strip(),
            },
            "admin_reference": {
                "chat_id": env_data.get("SSE_TG_CHAT_ID", "").strip(),
            },
            "channels": self._extract_channels_from_env(env_data),
            "api_app": {
                "api_id": api_id_val,
                "api_hash": env_data.get("SSE_TG_APP_API_HASH", "").strip(),
                "app_title": env_data.get("SSE_TG_APP_TITLE", "").strip(),
                "short_name": env_data.get("SSE_TG_SHORT_NAME", "").strip(),
            },
            "mtproto_servers": {
                "test_configuration": env_data.get("SSE_TG_TEST_CONFIGURATION", "").strip(),
                "test_public_key": env_data.get("SSE_TG_TEST_PUBLIC_KEY", "").strip(),
                "production_configuration": env_data.get("SSE_TG_PRODUCTION_CONFIGURATION", "").strip(),
                "production_public_keys": env_data.get("SSE_TG_PRODUCTION_PUBLIC_KEYS", "").strip(),
            },
        }

    @property
    def bot_token(self) -> str:
        token = str(self.config.get("bot", {}).get("bot_token", "")).strip()
        if not token:
            raise RuntimeError("SSE_TG_BOT_TOKEN tidak ditemui dalam ENV atau .env.local.")
        return token

    @property
    def bot_username(self) -> str:
        return str(self.config.get("bot", {}).get("bot_username", "")).strip()

    @property
    def channels(self) -> Dict[str, Dict[str, str]]:
        return self.config.get("channels", {})

    @property
    def total_channels(self) -> int:
        return len(self.channels)

    def get_mtproto_credentials(self) -> Dict[str, Any]:
        """Memulangkan kredensial MTProto (api_id, api_hash, RSA keys) jika engine memerlukannya."""
        return {
            "api_app": self.config.get("api_app", {}),
            "mtproto_servers": self.config.get("mtproto_servers", {}),
        }

    def resolve_channel(
        self,
        channel_alias: str = "storage_01",
        chat_id_override: Optional[str] = None,
    ) -> Dict[str, str]:
        """Menentukan maklumat sasaran channel berdasarkan alias atau chat_id terus."""
        if chat_id_override:
            cid = str(chat_id_override).strip()
            for alias, info in self.channels.items():
                if str(info.get("chat_id", "")).strip() == cid:
                    return {
                        "alias": alias,
                        "name": info.get("name", alias),
                        "chat_id": cid,
                        "invite_url": info.get("invite_url", ""),
                    }
            return {
                "alias": channel_alias or "custom",
                "name": "Custom Channel",
                "chat_id": cid,
                "invite_url": "",
            }

        if channel_alias not in self.channels:
            available = ", ".join(self.channels.keys()) or "tiada"
            raise ValueError(f"Channel alias '{channel_alias}' tidak ditemui. Tersedia: {available}")

        info = self.channels[channel_alias]
        return {
            "alias": channel_alias,
            "name": str(info.get("name", channel_alias)),
            "chat_id": str(info.get("chat_id", "")).strip(),
            "invite_url": str(info.get("invite_url", "")).strip(),
        }

    @staticmethod
    def compute_file_hashes(filepath: Path) -> Tuple[str, str, int]:
        """Mengira SHA-256, MD5, dan saiz bait bagi fail lokal."""
        sha256_h = hashlib.sha256()
        md5_h = hashlib.md5()
        total_bytes = 0
        with open(filepath, "rb") as f:
            while True:
                chunk = f.read(65536)
                if not chunk:
                    break
                sha256_h.update(chunk)
                md5_h.update(chunk)
                total_bytes += len(chunk)
        return sha256_h.hexdigest(), md5_h.hexdigest(), total_bytes

    @staticmethod
    def build_private_message_link(chat_id: str, message_id: Optional[int]) -> Optional[str]:
        """Membina pautan dalaman Telegram (`https://t.me/c/<internal_id>/<message_id>`)."""
        if not message_id:
            return None
        cid_str = str(chat_id).strip()
        if cid_str.startswith("-100") and len(cid_str) > 4:
            internal_id = cid_str[4:]
            return f"https://t.me/c/{internal_id}/{message_id}"
        return None

    def _extract_media_details(self, msg_obj: Dict[str, Any]) -> Dict[str, Any]:
        """Mengekstrak `file_id`, `file_unique_id`, dan jenis media daripada objek Message Telegram."""
        if "document" in msg_obj and isinstance(msg_obj["document"], dict):
            doc = msg_obj["document"]
            return {
                "media_type": "document",
                "file_id": doc.get("file_id"),
                "file_unique_id": doc.get("file_unique_id"),
                "tg_file_name": doc.get("file_name"),
                "tg_file_size": doc.get("file_size"),
                "mime_type": doc.get("mime_type"),
            }
        if "video" in msg_obj and isinstance(msg_obj["video"], dict):
            vid = msg_obj["video"]
            return {
                "media_type": "video",
                "file_id": vid.get("file_id"),
                "file_unique_id": vid.get("file_unique_id"),
                "tg_file_name": vid.get("file_name"),
                "tg_file_size": vid.get("file_size"),
                "mime_type": vid.get("mime_type"),
            }
        if "photo" in msg_obj and isinstance(msg_obj["photo"], list) and msg_obj["photo"]:
            largest = msg_obj["photo"][-1]
            return {
                "media_type": "photo",
                "file_id": largest.get("file_id"),
                "file_unique_id": largest.get("file_unique_id"),
                "tg_file_name": None,
                "tg_file_size": largest.get("file_size"),
                "mime_type": "image/jpeg",
            }
        if "audio" in msg_obj and isinstance(msg_obj["audio"], dict):
            aud = msg_obj["audio"]
            return {
                "media_type": "audio",
                "file_id": aud.get("file_id"),
                "file_unique_id": aud.get("file_unique_id"),
                "tg_file_name": aud.get("file_name"),
                "tg_file_size": aud.get("file_size"),
                "mime_type": aud.get("mime_type"),
            }
        return {
            "media_type": "text",
            "file_id": None,
            "file_unique_id": None,
            "tg_file_name": None,
            "tg_file_size": None,
            "mime_type": None,
        }

    def _call_bot_api(
        self,
        method: str,
        data: Optional[Dict[str, Any]] = None,
        files: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Menghantar permintaan HTTP ke Telegram Bot API."""
        url = f"{BOT_API_BASE}/bot{self.bot_token}/{method}"
        try:
            with httpx.Client(timeout=self.timeout) as client:
                if files:
                    resp = client.post(url, data=data or {}, files=files)
                else:
                    resp = client.post(url, json=data or {})
                payload = resp.json()
                if not payload.get("ok"):
                    return {
                        "ok": False,
                        "result": None,
                        "error": f"TG API Error ({payload.get('error_code')}): {payload.get('description')}",
                    }
                return {
                    "ok": True,
                    "result": payload.get("result"),
                    "error": None,
                }
        except Exception as exc:
            return {
                "ok": False,
                "result": None,
                "error": str(exc),
            }

    def _upload_media(
        self,
        api_method: str,
        field_name: str,
        file_path: str | Path,
        caption: Optional[str] = None,
        parse_mode: Optional[str] = "HTML",
        channel_alias: str = "storage_01",
        chat_id_override: Optional[str] = None,
        disable_notification: bool = True,
        extra_params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Enjin dalaman muat naik fail beserta pengiraan hash dan metadata penuh."""
        target = self.resolve_channel(channel_alias=channel_alias, chat_id_override=chat_id_override)
        fpath = Path(file_path)
        if not fpath.exists() or not fpath.is_file():
            return {
                "ok": False,
                "channel_alias": target["alias"],
                "channel_name": target["name"],
                "chat_id": target["chat_id"],
                "message_id": None,
                "error": f"Fail tidak ditemui: {fpath}",
            }

        sha256_hex, md5_hex, file_size = self.compute_file_hashes(fpath)
        if file_size > MTPROTO_MAX_UPLOAD_BYTES:
            return {
                "ok": False,
                "channel_alias": target["alias"],
                "channel_name": target["name"],
                "chat_id": target["chat_id"],
                "message_id": None,
                "local_file_name": fpath.name,
                "file_size": file_size,
                "sha256_hash": sha256_hex,
                "md5_hash": md5_hex,
                "error": f"Saiz fail ({file_size} B) melebihi had maksimum 1.9 GB ({MTPROTO_MAX_UPLOAD_BYTES} B).",
            }

        if file_size > BOT_API_SAFE_UPLOAD_BYTES:
            return self.upload_via_mtproto(
                file_path=fpath,
                caption=caption,
                parse_mode=parse_mode,
                channel_alias=channel_alias,
                chat_id_override=chat_id_override,
                disable_notification=disable_notification,
                force_document=(api_method == "sendDocument"),
                precomputed_hashes=(sha256_hex, md5_hex, file_size),
            )

        guessed_mime = mimetypes.guess_type(fpath.name)[0] or "application/octet-stream"

        form_data: Dict[str, Any] = {
            "chat_id": target["chat_id"],
            "disable_notification": str(disable_notification).lower(),
        }
        if caption:
            form_data["caption"] = caption[:1024]
            if parse_mode:
                form_data["parse_mode"] = parse_mode
        if extra_params:
            for k, v in extra_params.items():
                if v is not None:
                    form_data[k] = v

        with open(fpath, "rb") as fh:
            files_payload = {
                field_name: (fpath.name, fh, guessed_mime),
            }
            api_res = self._call_bot_api(api_method, data=form_data, files=files_payload)

        if not api_res["ok"] or not isinstance(api_res["result"], dict):
            return {
                "ok": False,
                "channel_alias": target["alias"],
                "channel_name": target["name"],
                "chat_id": target["chat_id"],
                "message_id": None,
                "local_file_name": fpath.name,
                "file_size": file_size,
                "sha256_hash": sha256_hex,
                "md5_hash": md5_hex,
                "error": api_res.get("error"),
            }

        msg = api_res["result"]
        msg_id = msg.get("message_id")
        media_info = self._extract_media_details(msg)

        return {
            "ok": True,
            "channel_alias": target["alias"],
            "channel_name": target["name"],
            "chat_id": target["chat_id"],
            "message_id": msg_id,
            "message_link": self.build_private_message_link(target["chat_id"], msg_id),
            "date_unix": msg.get("date"),
            "media_type": media_info["media_type"],
            "file_id": media_info["file_id"],
            "file_unique_id": media_info["file_unique_id"],
            "local_file_name": fpath.name,
            "tg_file_name": media_info["tg_file_name"] or fpath.name,
            "file_size": media_info["tg_file_size"] or file_size,
            "mime_type": media_info["mime_type"] or guessed_mime,
            "sha256_hash": sha256_hex,
            "md5_hash": md5_hex,
            "caption": msg.get("caption"),
            "error": None,
        }

    def upload_document(
        self,
        file_path: str | Path,
        caption: Optional[str] = None,
        parse_mode: Optional[str] = "HTML",
        channel_alias: str = "storage_01",
        chat_id_override: Optional[str] = None,
        disable_notification: bool = True,
    ) -> Dict[str, Any]:
        """Menyimpan fail asal tanpa mampatan ke channel (disyorkan untuk aset stok)."""
        return self._upload_media(
            api_method="sendDocument",
            field_name="document",
            file_path=file_path,
            caption=caption,
            parse_mode=parse_mode,
            channel_alias=channel_alias,
            chat_id_override=chat_id_override,
            disable_notification=disable_notification,
            extra_params={"disable_content_type_detection": "true"},
        )

    def upload_photo(
        self,
        file_path: str | Path,
        caption: Optional[str] = None,
        parse_mode: Optional[str] = "HTML",
        channel_alias: str = "storage_01",
        chat_id_override: Optional[str] = None,
        disable_notification: bool = True,
    ) -> Dict[str, Any]:
        """Menghantar pratonton imej (dimampatkan oleh Telegram)."""
        return self._upload_media(
            api_method="sendPhoto",
            field_name="photo",
            file_path=file_path,
            caption=caption,
            parse_mode=parse_mode,
            channel_alias=channel_alias,
            chat_id_override=chat_id_override,
            disable_notification=disable_notification,
        )

    def upload_video(
        self,
        file_path: str | Path,
        caption: Optional[str] = None,
        parse_mode: Optional[str] = "HTML",
        channel_alias: str = "storage_01",
        chat_id_override: Optional[str] = None,
        disable_notification: bool = True,
    ) -> Dict[str, Any]:
        """Menghantar video ke channel (menyokong penstriman dalam Telegram)."""
        return self._upload_media(
            api_method="sendVideo",
            field_name="video",
            file_path=file_path,
            caption=caption,
            parse_mode=parse_mode,
            channel_alias=channel_alias,
            chat_id_override=chat_id_override,
            disable_notification=disable_notification,
            extra_params={"supports_streaming": "true"},
        )

    def send_text(
        self,
        text: str,
        parse_mode: Optional[str] = "HTML",
        channel_alias: str = "storage_01",
        chat_id_override: Optional[str] = None,
        disable_notification: bool = True,
        disable_web_page_preview: bool = True,
    ) -> Dict[str, Any]:
        """Menghantar log teks atau indeks metadata ke channel."""
        target = self.resolve_channel(channel_alias=channel_alias, chat_id_override=chat_id_override)
        payload: Dict[str, Any] = {
            "chat_id": target["chat_id"],
            "text": text[:4096],
            "disable_notification": disable_notification,
            "disable_web_page_preview": disable_web_page_preview,
        }
        if parse_mode:
            payload["parse_mode"] = parse_mode

        api_res = self._call_bot_api("sendMessage", data=payload)
        if not api_res["ok"] or not isinstance(api_res["result"], dict):
            return {
                "ok": False,
                "channel_alias": target["alias"],
                "channel_name": target["name"],
                "chat_id": target["chat_id"],
                "message_id": None,
                "error": api_res.get("error"),
            }

        msg = api_res["result"]
        msg_id = msg.get("message_id")
        return {
            "ok": True,
            "channel_alias": target["alias"],
            "channel_name": target["name"],
            "chat_id": target["chat_id"],
            "message_id": msg_id,
            "message_link": self.build_private_message_link(target["chat_id"], msg_id),
            "date_unix": msg.get("date"),
            "media_type": "text",
            "error": None,
        }

    def get_file_info(self, file_id: str) -> Dict[str, Any]:
        """Mendapatkan `file_path` pelayan Telegram dan saiz terkini daripada `file_id`."""
        api_res = self._call_bot_api("getFile", data={"file_id": file_id})
        if not api_res["ok"] or not isinstance(api_res["result"], dict):
            return {
                "ok": False,
                "file_id": file_id,
                "file_unique_id": None,
                "file_size": None,
                "tg_file_path": None,
                "download_url": None,
                "error": api_res.get("error"),
            }

        res = api_res["result"]
        tg_path = res.get("file_path")
        dl_url = f"{BOT_API_BASE}/file/bot{self.bot_token}/{tg_path}" if tg_path else None
        return {
            "ok": True,
            "file_id": res.get("file_id", file_id),
            "file_unique_id": res.get("file_unique_id"),
            "file_size": res.get("file_size"),
            "tg_file_path": tg_path,
            "download_url": dl_url,
            "error": None,
        }

    def download_by_file_id(
        self,
        file_id: str,
        dest_path: str | Path,
        expected_sha256: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Menarik semula fail dari Telegram menggunakan `file_id` dan mengesahkan hash SHA-256."""
        info = self.get_file_info(file_id)
        if not info["ok"] or not info.get("download_url"):
            return {
                "ok": False,
                "file_id": file_id,
                "dest_path": str(dest_path),
                "error": info.get("error") or "Gagal mendapatkan download_url daripada Telegram.",
            }

        out_path = Path(dest_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            with httpx.Client(timeout=self.timeout) as client:
                with client.stream("GET", info["download_url"]) as resp:
                    resp.raise_for_status()
                    with open(out_path, "wb") as f:
                        for chunk in resp.iter_bytes(chunk_size=65536):
                            f.write(chunk)
        except Exception as exc:
            return {
                "ok": False,
                "file_id": file_id,
                "dest_path": str(out_path),
                "error": str(exc),
            }

        sha256_hex, md5_hex, downloaded_size = self.compute_file_hashes(out_path)
        hash_verified: Optional[bool] = None
        if expected_sha256:
            hash_verified = sha256_hex.lower() == expected_sha256.strip().lower()
            if not hash_verified:
                return {
                    "ok": False,
                    "file_id": file_id,
                    "file_unique_id": info.get("file_unique_id"),
                    "dest_path": str(out_path),
                    "file_size": downloaded_size,
                    "sha256_hash": sha256_hex,
                    "md5_hash": md5_hex,
                    "hash_verified": False,
                    "error": f"SHA-256 tidak sepadan! Jangkaan={expected_sha256}, Sebenar={sha256_hex}",
                }

        return {
            "ok": True,
            "file_id": file_id,
            "file_unique_id": info.get("file_unique_id"),
            "dest_path": str(out_path),
            "file_size": downloaded_size,
            "sha256_hash": sha256_hex,
            "md5_hash": md5_hex,
            "hash_verified": hash_verified,
            "error": None,
        }

    def edit_message_caption(
        self,
        message_id: int,
        caption: str,
        parse_mode: Optional[str] = "HTML",
        channel_alias: str = "storage_01",
        chat_id_override: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Mengemaskini kapsyen/status mesej aset sedia ada dalam channel."""
        target = self.resolve_channel(channel_alias=channel_alias, chat_id_override=chat_id_override)
        payload: Dict[str, Any] = {
            "chat_id": target["chat_id"],
            "message_id": int(message_id),
            "caption": caption[:1024],
        }
        if parse_mode:
            payload["parse_mode"] = parse_mode

        api_res = self._call_bot_api("editMessageCaption", data=payload)
        return {
            "ok": api_res["ok"],
            "channel_alias": target["alias"],
            "chat_id": target["chat_id"],
            "message_id": int(message_id),
            "error": api_res.get("error"),
        }

    def delete_message(
        self,
        message_id: int,
        channel_alias: str = "storage_01",
        chat_id_override: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Memadam mesej daripada channel jika aset dibatalkan."""
        target = self.resolve_channel(channel_alias=channel_alias, chat_id_override=chat_id_override)
        api_res = self._call_bot_api(
            "deleteMessage",
            data={"chat_id": target["chat_id"], "message_id": int(message_id)},
        )
        return {
            "ok": api_res["ok"],
            "channel_alias": target["alias"],
            "chat_id": target["chat_id"],
            "message_id": int(message_id),
            "error": api_res.get("error"),
        }

    def upload_via_mtproto(
        self,
        file_path: str | Path,
        caption: Optional[str] = None,
        parse_mode: Optional[str] = "HTML",
        channel_alias: str = "storage_01",
        chat_id_override: Optional[str] = None,
        disable_notification: bool = True,
        force_document: bool = True,
        precomputed_hashes: Optional[Tuple[str, str, int]] = None,
    ) -> Dict[str, Any]:
        """Memuat naik fail besar sehingga 1.9 GB menggunakan Telethon MTProto (MemorySession, tanpa .db)."""
        import asyncio
        from telethon import TelegramClient
        from telethon.sessions import MemorySession

        target = self.resolve_channel(channel_alias=channel_alias, chat_id_override=chat_id_override)
        fpath = Path(file_path)
        if not fpath.exists() or not fpath.is_file():
            return {
                "ok": False,
                "channel_alias": target["alias"],
                "channel_name": target["name"],
                "chat_id": target["chat_id"],
                "message_id": None,
                "error": f"Fail tidak ditemui: {fpath}",
            }

        sha256_hex, md5_hex, file_size = (
            precomputed_hashes if precomputed_hashes else self.compute_file_hashes(fpath)
        )
        if file_size > MTPROTO_MAX_UPLOAD_BYTES:
            return {
                "ok": False,
                "channel_alias": target["alias"],
                "channel_name": target["name"],
                "chat_id": target["chat_id"],
                "message_id": None,
                "local_file_name": fpath.name,
                "file_size": file_size,
                "sha256_hash": sha256_hex,
                "md5_hash": md5_hex,
                "error": f"Saiz fail ({file_size} B) melebihi had 1.9 GB ({MTPROTO_MAX_UPLOAD_BYTES} B).",
            }

        api_app = self.config.get("api_app", {})
        api_id = int(api_app.get("api_id") or 0)
        api_hash = str(api_app.get("api_hash") or "").strip()
        if not api_id or not api_hash:
            return {
                "ok": False,
                "channel_alias": target["alias"],
                "chat_id": target["chat_id"],
                "message_id": None,
                "error": "SSE_TG_APP_API_ID atau SSE_TG_APP_API_HASH tidak lengkap.",
            }

        guessed_mime = mimetypes.guess_type(fpath.name)[0] or "application/octet-stream"
        telethon_parse = parse_mode.lower() if parse_mode and parse_mode.lower() in ("html", "md", "markdown") else None
        raw_cid = target["chat_id"]
        peer_id: Any = int(raw_cid) if str(raw_cid).lstrip("-").isdigit() else raw_cid

        async def _run_mtproto_send() -> Dict[str, Any]:
            client: Any = TelegramClient(MemorySession(), api_id, api_hash)
            await client.start(bot_token=self.bot_token)
            try:
                entity = await client.get_input_entity(peer_id)
                sent_msg: Any = await client.send_file(
                    entity=entity,
                    file=str(fpath),
                    caption=(caption[:1024] if caption else ""),
                    parse_mode=telethon_parse,
                    force_document=force_document,
                    silent=disable_notification,
                    part_size_kb=512,
                )
                msg_id = getattr(sent_msg, "id", None)
                msg_date = getattr(sent_msg, "date", None)
                doc_obj = getattr(sent_msg, "document", None)
                doc_id = getattr(doc_obj, "id", None)
                return {
                    "ok": True,
                    "transport": "telethon_mtproto",
                    "channel_alias": target["alias"],
                    "channel_name": target["name"],
                    "chat_id": target["chat_id"],
                    "message_id": msg_id,
                    "message_link": self.build_private_message_link(target["chat_id"], msg_id),
                    "date_unix": int(msg_date.timestamp()) if msg_date is not None else None,
                    "media_type": "document" if force_document else "media",
                    "file_id": f"mtproto:{target['chat_id']}:{msg_id}" if msg_id else None,
                    "file_unique_id": str(doc_id) if doc_id is not None else None,
                    "local_file_name": fpath.name,
                    "tg_file_name": fpath.name,
                    "file_size": file_size,
                    "mime_type": guessed_mime,
                    "sha256_hash": sha256_hex,
                    "md5_hash": md5_hex,
                    "caption": caption,
                    "error": None,
                }
            finally:
                await client.disconnect()

        try:
            return asyncio.run(_run_mtproto_send())
        except Exception as exc:
            return {
                "ok": False,
                "transport": "telethon_mtproto",
                "channel_alias": target["alias"],
                "channel_name": target["name"],
                "chat_id": target["chat_id"],
                "message_id": None,
                "local_file_name": fpath.name,
                "file_size": file_size,
                "sha256_hash": sha256_hex,
                "md5_hash": md5_hex,
                "error": str(exc),
            }

    def download_by_message_id(
        self,
        message_id: int,
        dest_path: str | Path,
        channel_alias: str = "storage_01",
        chat_id_override: Optional[str] = None,
        expected_sha256: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Menarik semula fail sehingga 1.9 GB dari channel melalui message_id (Telethon MTProto)."""
        import asyncio
        from telethon import TelegramClient
        from telethon.sessions import MemorySession

        target = self.resolve_channel(channel_alias=channel_alias, chat_id_override=chat_id_override)
        out_path = Path(dest_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        api_app = self.config.get("api_app", {})
        api_id = int(api_app.get("api_id") or 0)
        api_hash = str(api_app.get("api_hash") or "").strip()
        raw_cid = target["chat_id"]
        peer_id: Any = int(raw_cid) if str(raw_cid).lstrip("-").isdigit() else raw_cid

        async def _run_mtproto_dl() -> Optional[str]:
            client: Any = TelegramClient(MemorySession(), api_id, api_hash)
            await client.start(bot_token=self.bot_token)
            try:
                entity = await client.get_input_entity(peer_id)
                msg: Any = await client.get_messages(entity, ids=int(message_id))
                if not msg or not getattr(msg, "media", None):
                    return None
                saved = await client.download_media(msg, file=str(out_path))
                return str(saved) if saved else None
            finally:
                await client.disconnect()

        try:
            saved_file = asyncio.run(_run_mtproto_dl())
        except Exception as exc:
            return {
                "ok": False,
                "channel_alias": target["alias"],
                "chat_id": target["chat_id"],
                "message_id": int(message_id),
                "dest_path": str(out_path),
                "error": str(exc),
            }

        if not saved_file or not out_path.exists():
            return {
                "ok": False,
                "channel_alias": target["alias"],
                "chat_id": target["chat_id"],
                "message_id": int(message_id),
                "dest_path": str(out_path),
                "error": f"Mesej {message_id} tiada media atau gagal dimuat turun.",
            }

        sha256_hex, md5_hex, downloaded_size = self.compute_file_hashes(out_path)
        hash_verified: Optional[bool] = None
        if expected_sha256:
            hash_verified = sha256_hex.lower() == expected_sha256.strip().lower()
            if not hash_verified:
                return {
                    "ok": False,
                    "channel_alias": target["alias"],
                    "chat_id": target["chat_id"],
                    "message_id": int(message_id),
                    "dest_path": str(out_path),
                    "file_size": downloaded_size,
                    "sha256_hash": sha256_hex,
                    "md5_hash": md5_hex,
                    "hash_verified": False,
                    "error": f"SHA-256 tidak sepadan! Jangkaan={expected_sha256}, Sebenar={sha256_hex}",
                }

        return {
            "ok": True,
            "transport": "telethon_mtproto",
            "channel_alias": target["alias"],
            "chat_id": target["chat_id"],
            "message_id": int(message_id),
            "dest_path": str(out_path),
            "file_size": downloaded_size,
            "sha256_hash": sha256_hex,
            "md5_hash": md5_hex,
            "hash_verified": hash_verified,
            "error": None,
        }

    def health_check(self) -> Dict[str, Any]:
        """Menyemak sambungan Bot API (`getMe`) dan akses setiap channel berdaftar."""
        me_res = self._call_bot_api("getMe")
        channel_statuses: Dict[str, Any] = {}
        for alias, info in self.channels.items():
            cid = info.get("chat_id", "")
            chat_res = self._call_bot_api("getChat", data={"chat_id": cid})
            channel_statuses[alias] = {
                "ok": chat_res["ok"],
                "chat_id": cid,
                "title": chat_res["result"].get("title") if chat_res["ok"] and isinstance(chat_res["result"], dict) else info.get("name"),
                "error": chat_res.get("error"),
            }
        return {
            "ok": me_res["ok"] and all(v["ok"] for v in channel_statuses.values()),
            "bot": me_res["result"] if me_res["ok"] else None,
            "channels": channel_statuses,
            "error": me_res.get("error"),
        }


_DEFAULT_TG_STORAGE: Optional[TelegramChannelStorage] = None


def get_telegram_storage() -> TelegramChannelStorage:
    """Memulangkan instance singleton TelegramChannelStorage untuk import pantas."""
    global _DEFAULT_TG_STORAGE
    if _DEFAULT_TG_STORAGE is None:
        _DEFAULT_TG_STORAGE = TelegramChannelStorage()
    return _DEFAULT_TG_STORAGE


def tg_upload_document(
    file_path: str | Path,
    caption: Optional[str] = None,
    channel_alias: str = "storage_01",
    chat_id_override: Optional[str] = None,
) -> Dict[str, Any]:
    return get_telegram_storage().upload_document(
        file_path=file_path,
        caption=caption,
        channel_alias=channel_alias,
        chat_id_override=chat_id_override,
    )


def tg_upload_photo(
    file_path: str | Path,
    caption: Optional[str] = None,
    channel_alias: str = "storage_01",
    chat_id_override: Optional[str] = None,
) -> Dict[str, Any]:
    return get_telegram_storage().upload_photo(
        file_path=file_path,
        caption=caption,
        channel_alias=channel_alias,
        chat_id_override=chat_id_override,
    )


def tg_upload_video(
    file_path: str | Path,
    caption: Optional[str] = None,
    channel_alias: str = "storage_01",
    chat_id_override: Optional[str] = None,
) -> Dict[str, Any]:
    return get_telegram_storage().upload_video(
        file_path=file_path,
        caption=caption,
        channel_alias=channel_alias,
        chat_id_override=chat_id_override,
    )


def tg_download_file(
    file_id: str,
    dest_path: str | Path,
    expected_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    return get_telegram_storage().download_by_file_id(
        file_id=file_id,
        dest_path=dest_path,
        expected_sha256=expected_sha256,
    )


def tg_delete_message(
    message_id: int,
    channel_alias: str = "storage_01",
    chat_id_override: Optional[str] = None,
) -> Dict[str, Any]:
    return get_telegram_storage().delete_message(
        message_id=message_id,
        channel_alias=channel_alias,
        chat_id_override=chat_id_override,
    )


def tg_upload_large_mtproto(
    file_path: str | Path,
    caption: Optional[str] = None,
    channel_alias: str = "storage_01",
    chat_id_override: Optional[str] = None,
    force_document: bool = True,
) -> Dict[str, Any]:
    return get_telegram_storage().upload_via_mtproto(
        file_path=file_path,
        caption=caption,
        channel_alias=channel_alias,
        chat_id_override=chat_id_override,
        force_document=force_document,
    )


def tg_download_by_message_id(
    message_id: int,
    dest_path: str | Path,
    channel_alias: str = "storage_01",
    chat_id_override: Optional[str] = None,
    expected_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    return get_telegram_storage().download_by_message_id(
        message_id=message_id,
        dest_path=dest_path,
        channel_alias=channel_alias,
        chat_id_override=chat_id_override,
        expected_sha256=expected_sha256,
    )
