# -*- coding: utf-8 -*-
"""
Cohere Multi-Key Round-Robin Router + Upstash Redis (REST).
Zero third-party dependencies (pure Python stdlib).
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from .config import COHERE_CONFIG

REDIS_RR_KEY = "cohere:router:rr_idx"
REDIS_COOLDOWN_PREFIX = "cohere:router:cooldown:"
REDIS_SESSION_PREFIX = "cohere:session:"


# [PENANDA FUNGSI: DATACLASS_KEY_LEASE]
@dataclass(frozen=True)
class KeyLease:
    index: int
    api_key: str
    source: str
    rr_counter: int
    wait_applied_s: float


def _trailing_int(name: str) -> int:
    m = re.search(r"(\d+)$", str(name))
    return int(m.group(1)) if m else 999999


# [PENANDA FUNGSI: EXTRACT_AND_LOAD_KEYS]
def _extract_cohere_keys(payload: Any) -> List[str]:
    found: List[str] = []
    if isinstance(payload, list):
        for item in payload:
            if isinstance(item, str) and item.strip():
                found.append(item.strip())
            elif isinstance(item, dict):
                for field in ("key", "api_key", "token", "value"):
                    val = item.get(field)
                    if isinstance(val, str) and val.strip():
                        found.append(val.strip())
                        break
    elif isinstance(payload, dict):
        if "keys" in payload and isinstance(payload["keys"], list):
            found.extend(_extract_cohere_keys(payload["keys"]))
        else:
            for k in sorted(payload.keys(), key=_trailing_int):
                v = payload[k]
                if isinstance(v, str) and v.strip():
                    found.append(v.strip())
                elif isinstance(v, dict):
                    for field in ("key", "api_key", "token", "value"):
                        fv = v.get(field)
                        if isinstance(fv, str) and fv.strip():
                            found.append(fv.strip())
                            break
    return found


def _dedupe_keys(keys: List[str]) -> List[str]:
    seen = set()
    out: List[str] = []
    for k in keys:
        if k and k not in seen:
            seen.add(k)
            out.append(k)
    return out


def load_cohere_keys() -> Tuple[List[str], str]:
    keys: List[str] = []
    sources: List[str] = []
    env_vars = [k for k in os.environ.keys() if re.match(r"^COHERE_KEY_JSON_V\d+$", k)]
    env_vars.sort(key=_trailing_int)
    for name in env_vars:
        raw = os.environ.get(name, "").strip()
        if not raw:
            continue
        try:
            keys.extend(_extract_cohere_keys(json.loads(raw)))
            sources.append(f"env:{name}")
        except json.JSONDecodeError:
            continue

    if not keys:
        single_key = os.environ.get("COHERE_API_KEY", "").strip()
        if single_key:
            keys.append(single_key)
            sources.append("env:COHERE_API_KEY")

    unique = _dedupe_keys(keys)
    return unique, ", ".join(sources) if sources else "missing"


def _extract_redis_creds(payload: Any) -> Tuple[str, str]:
    if not isinstance(payload, dict):
        return "", ""
    lower = {str(k).lower(): v for k, v in payload.items()}
    url = (
        lower.get("redis_rest_url")
        or lower.get("upstash_redis_rest_url")
        or lower.get("rest_url")
        or lower.get("url")
        or ""
    )
    token = (
        lower.get("redis_rest_token")
        or lower.get("upstash_redis_rest_token")
        or lower.get("rest_token")
        or lower.get("token")
        or ""
    )
    if isinstance(url, str) and isinstance(token, str):
        return url.strip().rstrip("/"), token.strip()
    return "", ""


def load_redis_creds() -> Tuple[str, str, str]:
    raw_secret = os.environ.get("REDIS_COHERE_KEY_JSON", "").strip()
    if raw_secret:
        try:
            url, token = _extract_redis_creds(json.loads(raw_secret))
            if url and token:
                return url, token, "env:REDIS_COHERE_KEY_JSON"
        except json.JSONDecodeError:
            pass
    direct_url = os.environ.get("REDIS_REST_URL", "").strip().rstrip("/")
    direct_tok = os.environ.get("REDIS_REST_TOKEN", "").strip()
    if direct_url and direct_tok:
        return direct_url, direct_tok, "env:REDIS_REST_URL"
    return "", "", "disabled"


# [PENANDA FUNGSI: UPSTASH_REDIS_REST]
class UpstashRedisRest:
    def __init__(self, rest_url: str, rest_token: str, timeout_sec: float = 8.0) -> None:
        self.rest_url = rest_url.rstrip("/")
        self.rest_token = rest_token
        self.timeout_sec = timeout_sec
        self.enabled = bool(self.rest_url and self.rest_token)

    def command(self, *args: Any) -> Any:
        if not self.enabled:
            raise RuntimeError("Upstash Redis tidak dikonfigurasi.")
        body = json.dumps(list(args)).encode("utf-8")
        req = urllib.request.Request(
            self.rest_url,
            data=body,
            method="POST",
            headers={
                "Authorization": f"Bearer {self.rest_token}",
                "Content-Type": "application/json",
            },
        )
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if isinstance(data, dict) and data.get("error"):
            raise RuntimeError(f"Redis error: {data['error']}")
        return data.get("result") if isinstance(data, dict) else None

    def ping(self) -> bool:
        try:
            return str(self.command("PING")).upper() == "PONG"
        except Exception:
            return False


# [PENANDA FUNGSI: COHERE_REDIS_ROUTER]
class CohereRedisRouter:
    def __init__(self) -> None:
        self.keys, self.keys_source = load_cohere_keys()
        url, tok, src = load_redis_creds()
        self.redis = UpstashRedisRest(url, tok)
        self.redis_source = src

        self.min_delay_sec = COHERE_CONFIG.min_delay_sec
        self.cooldown_transient_sec = COHERE_CONFIG.cooldown_transient_sec
        self.cooldown_invalid_sec = COHERE_CONFIG.cooldown_invalid_sec
        self.session_ttl_sec = COHERE_CONFIG.session_ttl_sec

        self._lock = threading.Lock()
        self._local_rr_idx = 0
        self._last_call_monotonic = 0.0
        self._local_cooldowns: Dict[int, float] = {}

    @property
    def total_keys(self) -> int:
        return len(self.keys)

    def _apply_pacing_delay(self) -> float:
        if self.min_delay_sec <= 0.0:
            return 0.0
        with self._lock:
            now = time.monotonic()
            wait_s = max(0.0, self.min_delay_sec - (now - self._last_call_monotonic)) if self._last_call_monotonic > 0.0 else 0.0
            if wait_s > 0.0:
                time.sleep(wait_s)
            self._last_call_monotonic = time.monotonic()
            return round(wait_s, 3)

    def _next_rr_counter(self) -> int:
        if self.redis.enabled:
            try:
                val = self.redis.command("INCR", REDIS_RR_KEY)
                if isinstance(val, int) and val > 0:
                    return val
            except Exception:
                pass
        with self._lock:
            self._local_rr_idx += 1
            return self._local_rr_idx

    def get_active_cooldowns(self) -> Dict[int, str]:
        active: Dict[int, str] = {}
        now_ts = time.time()
        with self._lock:
            expired = [idx for idx, exp in self._local_cooldowns.items() if exp <= now_ts]
            for idx in expired:
                self._local_cooldowns.pop(idx, None)
            for idx in self._local_cooldowns:
                active[idx] = "local_cooldown"
        if self.redis.enabled and self.total_keys > 0:
            rkeys = [f"{REDIS_COOLDOWN_PREFIX}{i}" for i in range(1, self.total_keys + 1)]
            try:
                vals = self.redis.command("MGET", *rkeys)
                if isinstance(vals, list):
                    for idx, val in enumerate(vals, start=1):
                        if val is not None:
                            active[idx] = str(val)
            except Exception:
                pass
        return active

    def acquire_key(self, exclude_indices: Optional[set[int]] = None, apply_delay: bool = True) -> KeyLease:
        if not self.keys:
            raise RuntimeError("Tiada kunci Cohere ditemui dalam HF Secrets (COHERE_KEY_JSON_V1).")
        excluded = set(exclude_indices or set())
        cooldowns = self.get_active_cooldowns()
        total = self.total_keys
        chosen_idx: Optional[int] = None
        last_counter = 0

        for _ in range(total):
            counter = self._next_rr_counter()
            last_counter = counter
            cand = ((counter - 1) % total) + 1
            if cand not in excluded and cand not in cooldowns:
                chosen_idx = cand
                break
        if chosen_idx is None:
            for i in range(1, total + 1):
                if i not in excluded:
                    chosen_idx = i
                    break
        if chosen_idx is None:
            raise RuntimeError("Semua kunci Cohere telah dicuba dalam permintaan ini.")

        wait_s = self._apply_pacing_delay() if apply_delay else 0.0
        return KeyLease(chosen_idx, self.keys[chosen_idx - 1], self.keys_source, last_counter, wait_s)

    def mark_cooldown(self, key_index: int, status_code: int, reason: str = "") -> int:
        ttl = self.cooldown_invalid_sec if status_code in (401, 403) else self.cooldown_transient_sec
        payload = f"http_{status_code}:{reason[:80]}" if reason else f"http_{status_code}"
        with self._lock:
            self._local_cooldowns[key_index] = time.time() + ttl
        if self.redis.enabled:
            try:
                self.redis.command("SET", f"{REDIS_COOLDOWN_PREFIX}{key_index}", payload, "EX", ttl)
            except Exception:
                pass
        return ttl

    def save_session_messages(self, session_id: str, messages: List[Dict[str, Any]], ttl_sec: Optional[int] = None) -> bool:
        if not self.redis.enabled or not session_id:
            return False
        ttl = int(ttl_sec if ttl_sec is not None else self.session_ttl_sec)
        try:
            res = self.redis.command("SET", f"{REDIS_SESSION_PREFIX}{session_id}", json.dumps(messages, ensure_ascii=False), "EX", ttl)
            return str(res).upper() == "OK"
        except Exception:
            return False

    def load_session_messages(self, session_id: str) -> List[Dict[str, Any]]:
        if not self.redis.enabled or not session_id:
            return []
        try:
            raw = self.redis.command("GET", f"{REDIS_SESSION_PREFIX}{session_id}")
            data = json.loads(raw) if raw else []
            return data if isinstance(data, list) else []
        except Exception:
            return []

    def status_summary(self) -> Dict[str, Any]:
        return {
            "total_keys": self.total_keys,
            "keys_source": self.keys_source,
            "redis_enabled": self.redis.enabled,
            "redis_ping_ok": self.redis.ping() if self.redis.enabled else False,
            "redis_source": self.redis_source,
            "active_cooldown_indices": sorted(self.get_active_cooldowns().keys()),
            "config": COHERE_CONFIG.to_public_dict(),
        }
