# ==============================================================================
# PEMBERITAHUAN (RUJUKAN PROJEK MASA HADAPAN)
# ==============================================================================
# Modul       : F31_hf_cohere_command_a_plus_client.py
# Model       : command-a-plus-05-2026 (Cohere Command A+ — 218B MoE)
# Mod         : Teks + Vision (Imej) + Reasoning (thinking) + Tool Use + JSON
# Spesifikasi :
#   - Context Window   : 128,000 token
#   - Max Output       : 64,000 token
#   - Bahasa           : 48 bahasa (multilingual; English paling tepat)
#   - Knowledge Cutoff : 1 April 2025
# Had Imej Rasmi Cohere :
#   - Maksimum 20 imej setiap permintaan ATAU 20 MB jumlah keseluruhan.
#   - Format disokong  : .png, .jpg, .jpeg, .webp, .gif (non-animated).
#   - Pilihan detail   : "low" (256 tok), "high" (tile 512px), "auto" (default).
# Sumber Kredensial :
#   - os.environ (GitHub Secrets) -> COHERE_HF_BASE_URL & COHERE_HF_TOKEN
#   - Fallback: /home/braderdin/studio-stock-engine/.env.local
# Nota Penting :
#   - Jangan cetak nilai token/kunci mentah ke log atau terminal.
#   - `thinking.token_budget` akan di-auto-clamp <= `max_tokens`.
# Memori Sesi (`session_id`) & Auto-Compaction (Redis, Endpoint `/cohere/chat`):
#   - Hantar `session_id` (dan 1 mesej baharu sahaja) untuk sambung sejarah sehingga
#     7 hari / 200 mesej terakhir merentas semua 41 kunci Cohere (tahan restart).
#   - Auto-Compaction aktif automatik pada `/cohere/chat` apabila anggaran konteks
#     mencecah ~85,000 token (66% daripada 128K): mesej lama dirumuskan ke Markdown
#     7 tajuk (`thinking=enabled`, `max_tokens=8000`, `budget=4096`, `temp=0.1`)
#     termasuk `Failed Attempts (DO NOT REPEAT)`, sambil kekalkan 14 mesej terkini
#     sebiji-sebiji + fallback sliding window lokal jika mampatan gagal.
#   - Override pilihan per permintaan: `auto_compact`, `compact_threshold_tokens`,
#     `compact_keep_recent` (hanya `/cohere/chat`; `/v1/chat/completions` diuruskan Cline/Chatbox).
# ==============================================================================

from __future__ import annotations

import base64
import json
import mimetypes
import os
import struct
import urllib.error
import urllib.request
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

DEFAULT_MODEL = "command-a-plus-05-2026"
CONTEXT_WINDOW = 128_000
MAX_OUTPUT_CEILING = 64_000
MAX_IMAGES_PER_REQ = 20
MAX_TOTAL_IMAGE_BYTES = 20 * 1024 * 1024
ALLOWED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif"}
DEFAULT_ENV_FILE = Path("/home/braderdin/studio-stock-engine/.env.local")


# [PENANDA FUNGSI: Pembaca Kredensial .env.local / GitHub Secrets]
def _load_env_file(path: Path) -> Dict[str, str]:
    vals: Dict[str, str] = {}
    if not path.exists():
        return vals
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        vals[k.strip()] = v.strip().strip('"').strip("'")
    return vals


def resolve_credentials(env_file: Path = DEFAULT_ENV_FILE) -> Tuple[str, str, str]:
    env_vals = _load_env_file(env_file)
    base_url = os.environ.get("COHERE_HF_BASE_URL") or env_vals.get("COHERE_HF_BASE_URL", "")
    token = os.environ.get("COHERE_HF_TOKEN") or env_vals.get("COHERE_HF_TOKEN", "")
    source = "os.environ" if os.environ.get("COHERE_HF_TOKEN") else f"file:{env_file.name}"
    if not base_url or not token:
        raise RuntimeError(
            "COHERE_HF_BASE_URL atau COHERE_HF_TOKEN tidak ditemui dalam os.environ atau .env.local."
        )
    root = base_url.rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3]
    return root, token.strip(), source


# [PENANDA FUNGSI: Penukar Imej ke Format Cohere image_url]
def _image_to_content_block(image: Union[str, Path], detail: str = "auto") -> Tuple[Dict[str, Any], int]:
    detail_val = detail if detail in ("low", "high", "auto") else "auto"

    if isinstance(image, Path) or (
        isinstance(image, str) and not image.startswith(("http://", "https://", "data:"))
    ):
        p = Path(image)
        if not p.exists():
            raise FileNotFoundError(f"Fail imej tidak dijumpai: {p}")
        ext = p.suffix.lower()
        if ext not in ALLOWED_IMAGE_EXTS:
            raise ValueError(f"Format imej tidak disokong ({ext}). Guna: {sorted(ALLOWED_IMAGE_EXTS)}")
        raw = p.read_bytes()
        mime = mimetypes.guess_type(str(p))[0] or "image/png"
        data_url = f"data:{mime};base64," + base64.b64encode(raw).decode("ascii")
        return {"type": "image_url", "image_url": {"url": data_url, "detail": detail_val}}, len(raw)

    url_str = str(image).strip()
    approx_bytes = 0
    if url_str.startswith("data:") and "," in url_str:
        b64_part = url_str.split(",", 1)[1]
        approx_bytes = int(len(b64_part) * 3 / 4)
    return {"type": "image_url", "image_url": {"url": url_str, "detail": detail_val}}, approx_bytes


def _build_image_blocks(
    images: Optional[List[Union[str, Path]]], detail: str = "auto"
) -> List[Dict[str, Any]]:
    if not images:
        return []
    if len(images) > MAX_IMAGES_PER_REQ:
        raise ValueError(f"Maksimum {MAX_IMAGES_PER_REQ} imej per permintaan (diterima: {len(images)}).")
    blocks: List[Dict[str, Any]] = []
    total_bytes = 0
    for img in images:
        blk, sz = _image_to_content_block(img, detail=detail)
        total_bytes += sz
        if total_bytes > MAX_TOTAL_IMAGE_BYTES:
            raise ValueError("Jumlah saiz imej melebihi had rasmi 20 MB Cohere.")
        blocks.append(blk)
    return blocks


# [PENANDA FUNGSI: Konfigurasi Boleh Laras Per-Permintaan]
@dataclass
class CommandAPlusConfig:
    model: str = DEFAULT_MODEL
    system_prompt: Optional[str] = None
    max_tokens: int = 4096
    temperature: float = 0.2
    p: Optional[float] = None
    k: Optional[int] = None
    frequency_penalty: Optional[float] = None
    presence_penalty: Optional[float] = None
    seed: Optional[int] = None
    stop_sequences: List[str] = field(default_factory=list)
    # Kawalan reasoning / thinking
    thinking_enabled: bool = True
    thinking_budget: int = 2048
    # Kawalan imej
    image_detail: str = "auto"  # "low" | "high" | "auto"
    # Lanjutan
    safety_mode: Optional[str] = None
    session_id: Optional[str] = None
    timeout_sec: int = 90


# [PENANDA FUNGSI: Klien Utama Command A+]
class CommandAPlusClient:
    def __init__(
        self,
        base_url: Optional[str] = None,
        token: Optional[str] = None,
        env_file: Path = DEFAULT_ENV_FILE,
        default_config: Optional[CommandAPlusConfig] = None,
    ) -> None:
        if base_url and token:
            root = base_url.rstrip("/")
            if root.endswith("/v1"):
                root = root[:-3]
            self.root_url, self.token, self.cred_source = root, token.strip(), "explicit"
        else:
            self.root_url, self.token, self.cred_source = resolve_credentials(env_file)
        self.default_config = default_config or CommandAPlusConfig()

    def _headers(self) -> Dict[str, str]:
        return {
            "Authorization": f"Bearer {self.token}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "studio-stock-engine-F31/1.0",
        }

    def _post_json(self, path: str, payload: Dict[str, Any], timeout_sec: int) -> Dict[str, Any]:
        req = urllib.request.Request(
            f"{self.root_url}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers=self._headers(),
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                return json.loads(resp.read().decode("utf-8", errors="replace"))
        except urllib.error.HTTPError as e:
            raw = e.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HF Proxy HTTP {e.code}: {raw[:400]}") from e

    def chat(
        self,
        prompt: str,
        images: Optional[List[Union[str, Path]]] = None,
        config: Optional[CommandAPlusConfig] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        response_format: Optional[Dict[str, Any]] = None,
        documents: Optional[List[Dict[str, Any]]] = None,
        strict_tools: Optional[bool] = None,
    ) -> Dict[str, Any]:
        cfg = config or self.default_config
        max_tok = max(1, min(int(cfg.max_tokens), MAX_OUTPUT_CEILING))

        messages: List[Dict[str, Any]] = []
        if cfg.system_prompt:
            messages.append({"role": "system", "content": cfg.system_prompt})

        img_blocks = _build_image_blocks(images, detail=cfg.image_detail)
        if img_blocks:
            user_content: Any = [{"type": "text", "text": prompt}, *img_blocks]
        else:
            user_content = prompt
        messages.append({"role": "user", "content": user_content})

        payload: Dict[str, Any] = {
            "model": cfg.model,
            "messages": messages,
            "max_tokens": max_tok,
            "temperature": float(cfg.temperature),
        }

        if cfg.p is not None:
            payload["p"] = float(cfg.p)
        if cfg.k is not None:
            payload["k"] = int(cfg.k)
        if cfg.frequency_penalty is not None:
            payload["frequency_penalty"] = float(cfg.frequency_penalty)
        if cfg.presence_penalty is not None:
            payload["presence_penalty"] = float(cfg.presence_penalty)
        if cfg.seed is not None:
            payload["seed"] = int(cfg.seed)
        if cfg.stop_sequences:
            payload["stop_sequences"] = list(cfg.stop_sequences)
        if cfg.safety_mode:
            payload["safety_mode"] = cfg.safety_mode
        if cfg.session_id:
            payload["session_id"] = cfg.session_id
        if tools:
            payload["tools"] = tools
            if strict_tools is not None:
                payload["strict_tools"] = bool(strict_tools)
        if response_format and not tools and not documents:
            payload["response_format"] = response_format
        if documents:
            payload["documents"] = documents

        # command-a-plus-05-2026 mewajibkan thinking=enabled (tidak terima disabled)
        budget = max(1, min(int(cfg.thinking_budget), max_tok))
        payload["thinking"] = {"type": "enabled", "token_budget": budget}

        return self._post_json("/cohere/chat", payload, timeout_sec=cfg.timeout_sec)

    def generate_text(
        self,
        prompt: str,
        images: Optional[List[Union[str, Path]]] = None,
        config: Optional[CommandAPlusConfig] = None,
    ) -> str:
        data = self.chat(prompt=prompt, images=images, config=config)
        if isinstance(data.get("text"), str) and data["text"].strip():
            return data["text"].strip()
        msg_content = (data.get("message") or {}).get("content", [])
        if isinstance(msg_content, list):
            parts = [
                str(b.get("text", ""))
                for b in msg_content
                if isinstance(b, dict) and b.get("type") == "text"
            ]
            return "".join(parts).strip()
        return str(msg_content or "").strip()

    def generate_json(
        self,
        prompt: str,
        images: Optional[List[Union[str, Path]]] = None,
        schema: Optional[Dict[str, Any]] = None,
        config: Optional[CommandAPlusConfig] = None,
    ) -> Any:
        rf: Dict[str, Any] = {"type": "json_object"}
        if schema:
            rf["json_schema"] = schema
        data = self.chat(prompt=prompt, images=images, config=config, response_format=rf)
        text = str(data.get("text") or "").strip()
        if not text:
            msg_content = (data.get("message") or {}).get("content", [])
            if isinstance(msg_content, list):
                text = "".join(
                    str(b.get("text", ""))
                    for b in msg_content
                    if isinstance(b, dict) and b.get("type") == "text"
                ).strip()
        return json.loads(text)

    def get_status(self) -> Dict[str, Any]:
        req = urllib.request.Request(f"{self.root_url}/cohere/status", headers=self._headers(), method="GET")
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace"))


# [PENANDA FUNGSI: Helper Import Pantas]
def get_command_a_plus_client(default_config: Optional[CommandAPlusConfig] = None) -> CommandAPlusClient:
    return CommandAPlusClient(default_config=default_config)


def _make_demo_red_png() -> str:
    w, h = 64, 64
    raw = b"".join(b"\x00" + bytes((220, 30, 30)) * w for _ in range(h))

    def chunk(ct: bytes, d: bytes) -> bytes:
        return struct.pack(">I", len(d)) + ct + d + struct.pack(">I", zlib.crc32(ct + d) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


if __name__ == "__main__":
    client = get_command_a_plus_client()
    st = client.get_status()
    print(f"[F31] Sumber kredensial : {client.cred_source}")
    print(f"[F31] Status HF Proxy   : {st.get('total_keys')} kunci | Redis OK: {st.get('redis_ping_ok')}")

    cfg_txt = CommandAPlusConfig(max_tokens=1024, temperature=0.0, thinking_enabled=True, thinking_budget=256)
    ans_txt = client.generate_text("Reply with exactly: F31_READY", config=cfg_txt)
    print(f"[F31] Ujian teks        : {ans_txt}")

    cfg_vis = CommandAPlusConfig(max_tokens=1024, temperature=0.0, thinking_enabled=True, thinking_budget=256, image_detail="low")
    ans_vis = client.generate_text(
        "What single main color is this image? Reply in 1 word.",
        images=[_make_demo_red_png()],
        config=cfg_vis,
    )
    print(f"[F31] Ujian vision      : {ans_vis}")
