#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE - MODUL TERAS SHARDING UPSTASH REDIS (A01)
# LOKASI: /home/braderdin/studio-stock-engine/core/A01_redis_shard_manager.py
#
# RUJUKAN HAD AKAUN UPSTASH REDIS (FREE TIER - SETIAP AKAUN):
# - Commands Limit     : 500,000 commands / bulan (5,000,000 jumlah 10 akaun)
# - Throughput Limit   : 10,000 commands / saat
# - Max Storage Size   : 250 MB / akaun (2.5 GB jumlah 10 akaun)
# - Max Request Size   : 10 MB / request
# - Max Record Size    : 100 MB / record
# - Monthly Bandwidth  : 10 GB / bulan / akaun (100 GB jumlah 10 akaun)
#
# FUNGSI MODUL:
# 1. Membaca kunci dari ENV (`REDIS_MULTI_ACCOUNTS_JSON`) untuk GitHub Actions /
#    Cloud atau fallback automatik ke `.env.local` (`UPSTASH_REDIS_001..010`).
# 2. Mengagihkan operasi secara sekata merentasi 10 akaun menggunakan
#    Deterministic SHA-256 Hash Sharding (tanpa memerlukan .db dalam modul).
# 3. Memulangkan `account_index` (1..10) & `account_alias` (`redis-001..010`)
#    pada setiap operasi supaya engine pemanggil boleh merekod ke .db lokal.
# ==============================================================================

import hashlib
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

PROJECT_ROOT = Path("/home/braderdin/studio-stock-engine")
DEFAULT_ENV_LOCAL = PROJECT_ROOT / ".env.local"


class RedisShardManager:
    """Pengurus sharding stateless merentasi 10 akaun Upstash Redis REST."""

    def __init__(
        self,
        env_var_name: str = "REDIS_MULTI_ACCOUNTS_JSON",
        env_local_path: Path = DEFAULT_ENV_LOCAL,
        timeout: float = 10.0,
    ) -> None:
        self.env_var_name = env_var_name
        self.env_local_path = env_local_path
        self.timeout = timeout
        self.accounts: List[Dict[str, Any]] = self._load_accounts()

    def _parse_env_local(self) -> Dict[str, str]:
        """Membaca pasangan kunci-nilai daripada fail .env.local."""
        env_vars: Dict[str, str] = {}
        if not self.env_local_path.exists():
            return env_vars

        with open(self.env_local_path, "r", encoding="utf-8", errors="ignore") as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                if line.startswith("export "):
                    line = line[7:].strip()
                key, val = line.split("=", 1)
                k_clean = key.strip()
                v_clean = val.strip()
                if len(v_clean) >= 2 and (
                    (v_clean.startswith('"') and v_clean.endswith('"'))
                    or (v_clean.startswith("'") and v_clean.endswith("'"))
                ):
                    v_clean = v_clean[1:-1]
                if k_clean:
                    env_vars[k_clean] = v_clean
        return env_vars

    def _load_accounts(self) -> List[Dict[str, Any]]:
        """Memuatkan senarai akaun dari ENV JSON (utama) atau .env.local (lokal)."""
        raw_json = os.environ.get(self.env_var_name, "").strip()
        if raw_json:
            try:
                parsed = json.loads(raw_json)
                if isinstance(parsed, list):
                    valid_accounts: List[Dict[str, Any]] = []
                    for pos, item in enumerate(parsed, start=1):
                        if isinstance(item, dict) and item.get("url") and item.get("token"):
                            idx = int(item.get("index", pos))
                            alias = str(item.get("alias", f"redis-{idx:03d}"))
                            clean_url = str(item["url"]).rstrip("/")
                            host = urllib.parse.urlparse(clean_url).netloc
                            valid_accounts.append({
                                "index": idx,
                                "alias": alias,
                                "host": host,
                                "shard_label": f"{alias} ({host})" if host else alias,
                                "url": clean_url,
                                "token": str(item["token"]),
                            })
                    if valid_accounts:
                        return valid_accounts
            except json.JSONDecodeError:
                pass

        env_data = self._parse_env_local()
        accounts: List[Dict[str, Any]] = []
        for idx in range(1, 11):
            for fmt in (f"{idx:03d}", f"{idx:02d}", f"{idx}"):
                url = env_data.get(f"UPSTASH_REDIS_{fmt}_REST_URL", "").strip()
                token = env_data.get(f"UPSTASH_REDIS_{fmt}_REST_TOKEN", "").strip()
                if url and token:
                    alias = f"redis-{idx:03d}"
                    clean_url = url.rstrip("/")
                    host = urllib.parse.urlparse(clean_url).netloc
                    accounts.append({
                        "index": len(accounts) + 1,
                        "alias": alias,
                        "host": host,
                        "shard_label": f"{alias} ({host})" if host else alias,
                        "url": clean_url,
                        "token": token,
                    })
                    break
        return accounts

    @property
    def total_accounts(self) -> int:
        return len(self.accounts)

    def get_shard_account(
        self,
        shard_key: str,
        force_index: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Memilih akaun Redis secara deterministik (SHA-256) atau melalui force_index."""
        if not self.accounts:
            raise RuntimeError("Tiada akaun Upstash Redis ditemui dalam ENV atau .env.local.")

        if force_index is not None:
            for acc in self.accounts:
                if acc["index"] == force_index:
                    return acc
            raise ValueError(f"Akaun Redis dengan index={force_index} tidak ditemui.")

        digest = hashlib.sha256(shard_key.encode("utf-8")).hexdigest()
        slot = int(digest, 16) % len(self.accounts)
        return self.accounts[slot]

    def execute_command(
        self,
        command_parts: Sequence[Any],
        shard_key: str,
        force_index: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Menghantar arahan Redis REST API ke shard terpilih dan memulangkan metadata akaun."""
        account = self.get_shard_account(shard_key=shard_key, force_index=force_index)
        payload = json.dumps(list(command_parts), ensure_ascii=False).encode("utf-8")

        req = urllib.request.Request(
            url=account["url"],
            data=payload,
            headers={
                "Authorization": f"Bearer {account['token']}",
                "Content-Type": "application/json",
            },
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw_body = resp.read().decode("utf-8")
                parsed_body = json.loads(raw_body) if raw_body else {}
                if isinstance(parsed_body, dict) and "error" in parsed_body:
                    return {
                        "ok": False,
                        "account_index": account["index"],
                        "account_alias": account["alias"],
                        "account_host": account.get("host", ""),
                        "shard_label": account.get("shard_label", account["alias"]),
                        "data": None,
                        "error": str(parsed_body["error"]),
                    }
                result_val = parsed_body.get("result") if isinstance(parsed_body, dict) else parsed_body
                return {
                    "ok": True,
                    "account_index": account["index"],
                    "account_alias": account["alias"],
                    "account_host": account.get("host", ""),
                    "shard_label": account.get("shard_label", account["alias"]),
                    "data": result_val,
                    "error": None,
                }
        except urllib.error.HTTPError as e:
            err_detail = e.read().decode("utf-8", errors="ignore")
            return {
                "ok": False,
                "account_index": account["index"],
                "account_alias": account["alias"],
                "account_host": account.get("host", ""),
                "shard_label": account.get("shard_label", account["alias"]),
                "data": None,
                "error": f"HTTP {e.code}: {err_detail}",
            }
        except Exception as e:
            return {
                "ok": False,
                "account_index": account["index"],
                "account_alias": account["alias"],
                "account_host": account.get("host", ""),
                "shard_label": account.get("shard_label", account["alias"]),
                "data": None,
                "error": str(e),
            }

    def set_value(
        self,
        key: str,
        value: Any,
        ttl_seconds: Optional[int] = None,
        shard_key: Optional[str] = None,
        force_index: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Menyimpan nilai (auto-JSON jika dict/list) dengan pilihan TTL."""
        s_key = shard_key if shard_key is not None else key
        serialized = json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else str(value)
        cmd: List[Any] = ["SET", key, serialized]
        if ttl_seconds is not None and ttl_seconds > 0:
            cmd.extend(["EX", int(ttl_seconds)])
        return self.execute_command(cmd, shard_key=s_key, force_index=force_index)

    def get_value(
        self,
        key: str,
        parse_json: bool = False,
        shard_key: Optional[str] = None,
        force_index: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Membaca nilai kunci daripada shard berkaitan."""
        s_key = shard_key if shard_key is not None else key
        res = self.execute_command(["GET", key], shard_key=s_key, force_index=force_index)
        if res["ok"] and parse_json and isinstance(res["data"], str):
            try:
                res["data"] = json.loads(res["data"])
            except json.JSONDecodeError:
                pass
        return res

    def delete_key(
        self,
        key: str,
        shard_key: Optional[str] = None,
        force_index: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Memadam kunci daripada shard berkaitan."""
        s_key = shard_key if shard_key is not None else key
        return self.execute_command(["DEL", key], shard_key=s_key, force_index=force_index)

    def exists_key(
        self,
        key: str,
        shard_key: Optional[str] = None,
        force_index: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Menyemak kewujudan kunci (1 = wujud, 0 = tiada)."""
        s_key = shard_key if shard_key is not None else key
        return self.execute_command(["EXISTS", key], shard_key=s_key, force_index=force_index)

    def incr_key(
        self,
        key: str,
        shard_key: Optional[str] = None,
        force_index: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Menaikkan pembilang (counter) secara atomik."""
        s_key = shard_key if shard_key is not None else key
        return self.execute_command(["INCR", key], shard_key=s_key, force_index=force_index)

    def ping_all(self) -> List[Dict[str, Any]]:
        """Menyemak status sambungan kesemua akaun Redis yang dimuatkan."""
        results: List[Dict[str, Any]] = []
        for acc in self.accounts:
            results.append(
                self.execute_command(["PING"], shard_key=acc["alias"], force_index=acc["index"])
            )
        return results


_DEFAULT_MANAGER: Optional[RedisShardManager] = None


def get_redis_manager() -> RedisShardManager:
    """Memulangkan instance singleton RedisShardManager untuk import pantas."""
    global _DEFAULT_MANAGER
    if _DEFAULT_MANAGER is None:
        _DEFAULT_MANAGER = RedisShardManager()
    return _DEFAULT_MANAGER


def redis_set(
    key: str,
    value: Any,
    ttl_seconds: Optional[int] = None,
    shard_key: Optional[str] = None,
    force_index: Optional[int] = None,
) -> Dict[str, Any]:
    return get_redis_manager().set_value(key, value, ttl_seconds, shard_key, force_index)


def redis_get(
    key: str,
    parse_json: bool = False,
    shard_key: Optional[str] = None,
    force_index: Optional[int] = None,
) -> Dict[str, Any]:
    return get_redis_manager().get_value(key, parse_json, shard_key, force_index)


def redis_delete(
    key: str,
    shard_key: Optional[str] = None,
    force_index: Optional[int] = None,
) -> Dict[str, Any]:
    return get_redis_manager().delete_key(key, shard_key, force_index)


def redis_exists(
    key: str,
    shard_key: Optional[str] = None,
    force_index: Optional[int] = None,
) -> Dict[str, Any]:
    return get_redis_manager().exists_key(key, shard_key, force_index)
