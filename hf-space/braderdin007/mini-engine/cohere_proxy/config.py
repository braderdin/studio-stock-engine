# -*- coding: utf-8 -*-
"""
FAIL KONFIGURASI TERASING (Ubah di VS Code sahaja tanpa sentuh app.py).
Nilai default dikekalkan pada spesifikasi maksimum north-mini-code-1.0.
HF Space Variables (jika ditetapkan) boleh override nilai ini secara dinamik.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, asdict
from typing import Any, Dict, Optional


# [PENANDA FUNGSI: ENV_PARSE_HELPERS]
def _env_float(name: str, default: Optional[float]) -> Optional[float]:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name, "").strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    return default


# [PENANDA FUNGSI: COHERE_PROXY_CONFIG]
@dataclass(frozen=True)
class CohereProxyConfig:
    # Model & had spesifikasi asal (max default)
    default_model: str = os.getenv("COHERE_DEFAULT_MODEL", "north-mini-code-1.0").strip() or "north-mini-code-1.0"
    context_window_tokens: int = 262144   # 256K
    max_output_tokens: int = 64000        # 64K
    default_max_tokens: int = _env_int("COHERE_MAX_TOKENS", 64000)

    # Kawalan sampling (boleh ubah terus di sini)
    default_temperature: Optional[float] = _env_float("COHERE_DEFAULT_TEMP", 0.2)
    default_top_p: Optional[float] = _env_float("COHERE_TOP_P", None)       # Cohere v2 parameter: p (0.01 - 0.99)
    default_top_k: Optional[int] = (
        int(raw_k) if (raw_k := os.getenv("COHERE_TOP_K", "").strip()).isdigit() else None
    )  # Cohere v2 parameter: k (0 - 500)

    # Reasoning / Thinking default
    default_thinking_enabled: bool = _env_bool("COHERE_THINKING_ENABLED", True)
    default_thinking_budget: int = _env_int("COHERE_THINKING_BUDGET", 4096)

    # Round-robin, jeda & cooldown Redis
    min_delay_sec: float = float(_env_float("COHERE_MIN_DELAY_SEC", 1.0) or 1.0)
    cooldown_transient_sec: int = _env_int("COHERE_COOLDOWN_SEC", 150)      # 429/500/503/504 (120-180s)
    cooldown_invalid_sec: int = _env_int("COHERE_INVALID_COOLDOWN_SEC", 86400)  # 401/403 (24 jam)

    # Timeout & sesi Redis
    request_timeout_sec: int = _env_int("COHERE_TIMEOUT_SEC", 300)          # Max 5 minit
    ideal_max_sec: int = _env_int("COHERE_IDEAL_MAX_SEC", 180)              # Sasaran cantik 1-3 minit
    session_ttl_sec: int = _env_int("COHERE_SESSION_TTL_SEC", 7 * 24 * 60 * 60)  # 7 hari

    # Auto-Compaction pintar sesi Redis (ala Cline Agentic)
    auto_compact_enabled: bool = _env_bool("COHERE_AUTO_COMPACT_ENABLED", True)
    auto_compact_keep_recent: int = _env_int("COHERE_AUTO_COMPACT_KEEP_RECENT", 14)
    auto_compact_max_tokens: int = _env_int("COHERE_AUTO_COMPACT_MAX_TOKENS", 8000)
    auto_compact_thinking_budget: int = _env_int("COHERE_AUTO_COMPACT_THINKING_BUDGET", 4096)
    auto_compact_temperature: float = float(_env_float("COHERE_AUTO_COMPACT_TEMP", 0.1) or 0.1)

    # Had keselamatan & nama klien
    client_name: str = os.getenv("COHERE_CLIENT_NAME", "mini-engine-hf-proxy").strip() or "mini-engine-hf-proxy"
    default_safety_mode: Optional[str] = os.getenv("COHERE_SAFETY_MODE", "").strip().upper() or None  # CONTEXTUAL / STRICT

    def to_public_dict(self) -> Dict[str, Any]:
        return asdict(self)


COHERE_CONFIG = CohereProxyConfig()
