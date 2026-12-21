# ==============================================================================
# PEMBERITAHUAN (RUJUKAN PROJEK MASA HADAPAN)
# ==============================================================================
# Modul       : F33_hf_cohere_embed_v5_client.py
# Model       : Cohere Embed v5
#   - embed-v5.0-pro  : Kualiti carian tertinggi (~2.4B), sesuai untuk indexing
#   - embed-v5.0-fast : Paling laju (~1B), sesuai untuk carian/query harian
#   * Pro & Fast berkongsi ruang vektor yang sama (boleh index Pro, query Fast).
# Spesifikasi Rasmi Cohere Embed API v2 :
#   - Context Length   : 128,000 token
#   - Dimensi Output   : [256, 512, 768, 1024, 1536, 2048 (default)]
#   - Format Vektor    : float, int8, uint8, binary, ubinary, base64
#   - Input Disokong   : teks (max 96/call), imej (max 20 MB jumlah), campuran
#   - Bahasa           : 100+ bahasa termasuk Malay (ms), Indonesian (id), EN
#   - Endpoint Proxy   : POST /cohere/embed (pusingan 41 kunci di HF Space)
# Sumber Kredensial :
#   - os.environ (GitHub Secrets) -> COHERE_HF_BASE_URL & COHERE_HF_TOKEN
#   - Fallback: /home/braderdin/studio-stock-engine/.env.local
# Nota Penting :
#   - JANGAN campur vektor model ini dengan Qwen3-Embedding-0.6B dalam satu
#     indeks vektor yang sama.
#   - Jangan cetak nilai token/kunci mentah ke log atau terminal.
# ==============================================================================

from __future__ import annotations

import base64
import json
import math
import mimetypes
import os
import struct
import urllib.error
import urllib.request
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

MODEL_PRO = "embed-v5.0-pro"
MODEL_FAST = "embed-v5.0-fast"
ALLOWED_DIMS = (256, 512, 768, 1024, 1536, 2048)
ALLOWED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif"}
MAX_TEXTS_PER_CALL = 96
MAX_TOTAL_IMAGE_BYTES = 20 * 1024 * 1024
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


# [PENANDA FUNGSI: Penukar Imej ke Base64 Data URI]
def _to_image_data_uri(image: Union[str, Path]) -> Tuple[str, int]:
    if isinstance(image, str) and image.startswith("data:"):
        b64 = image.split(",", 1)[1] if "," in image else ""
        return image, int(len(b64) * 3 / 4)
    p = Path(image)
    if not p.exists():
        raise FileNotFoundError(f"Fail imej tidak dijumpai: {p}")
    ext = p.suffix.lower()
    if ext not in ALLOWED_IMAGE_EXTS:
        raise ValueError(f"Format imej tidak disokong ({ext}). Guna: {sorted(ALLOWED_IMAGE_EXTS)}")
    raw = p.read_bytes()
    mime = mimetypes.guess_type(str(p))[0] or "image/png"
    return f"data:{mime};base64," + base64.b64encode(raw).decode("ascii"), len(raw)


# [PENANDA FUNGSI: Konfigurasi Boleh Laras Per-Permintaan]
@dataclass
class EmbedV5Config:
    model: str = MODEL_FAST  # "embed-v5.0-pro" | "embed-v5.0-fast"
    output_dimension: int = 1024  # 256 | 512 | 768 | 1024 | 1536 | 2048
    embedding_types: List[str] = field(default_factory=lambda: ["float"])
    truncate: str = "END"  # "NONE" | "START" | "END"
    max_tokens: Optional[int] = None
    priority: int = 0
    timeout_sec: int = 60


# [PENANDA FUNGSI: Klien Utama Cohere Embed v5]
class CohereEmbedV5Client:
    def __init__(
        self,
        base_url: Optional[str] = None,
        token: Optional[str] = None,
        env_file: Path = DEFAULT_ENV_FILE,
        default_config: Optional[EmbedV5Config] = None,
    ) -> None:
        if base_url and token:
            root = base_url.rstrip("/")
            if root.endswith("/v1"):
                root = root[:-3]
            self.root_url, self.token, self.cred_source = root, token.strip(), "explicit"
        else:
            self.root_url, self.token, self.cred_source = resolve_credentials(env_file)
        self.default_config = default_config or EmbedV5Config()

    def _headers(self) -> Dict[str, str]:
        return {
            "Authorization": f"Bearer {self.token}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "studio-stock-engine-F33/1.0",
        }

    def _post_json(self, path: str, payload: Dict[str, Any], timeout_sec: int) -> Dict[str, Any]:
        req = urllib.request.Request(
            f"{self.root_url}{path}",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=self._headers(),
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                return json.loads(resp.read().decode("utf-8", errors="replace"))
        except urllib.error.HTTPError as e:
            raw = e.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HF Proxy HTTP {e.code}: {raw[:400]}") from e

    def embed_texts(
        self,
        texts: List[str],
        input_type: str = "search_document",
        config: Optional[EmbedV5Config] = None,
    ) -> Dict[str, Any]:
        if not texts:
            raise ValueError("Senarai `texts` tidak boleh kosong.")
        if len(texts) > MAX_TEXTS_PER_CALL:
            raise ValueError(f"Maksimum {MAX_TEXTS_PER_CALL} teks setiap panggilan.")
        cfg = config or self.default_config
        dim = cfg.output_dimension if cfg.output_dimension in ALLOWED_DIMS else 1024
        payload: Dict[str, Any] = {
            "model": cfg.model,
            "input_type": input_type,
            "texts": texts,
            "output_dimension": dim,
            "embedding_types": list(cfg.embedding_types),
            "truncate": cfg.truncate,
            "priority": cfg.priority,
        }
        if cfg.max_tokens is not None:
            payload["max_tokens"] = int(cfg.max_tokens)
        return self._post_json("/cohere/embed", payload, timeout_sec=cfg.timeout_sec)

    def embed_images(
        self,
        images: List[Union[str, Path]],
        input_type: str = "image",
        config: Optional[EmbedV5Config] = None,
    ) -> Dict[str, Any]:
        if not images:
            raise ValueError("Senarai `images` tidak boleh kosong.")
        data_uris: List[str] = []
        total_bytes = 0
        for img in images:
            uri, sz = _to_image_data_uri(img)
            total_bytes += sz
            if total_bytes > MAX_TOTAL_IMAGE_BYTES:
                raise ValueError("Jumlah saiz imej melebihi had rasmi 20 MB Cohere.")
            data_uris.append(uri)

        cfg = config or self.default_config
        dim = cfg.output_dimension if cfg.output_dimension in ALLOWED_DIMS else 1024
        payload: Dict[str, Any] = {
            "model": cfg.model,
            "input_type": input_type,
            "images": data_uris,
            "output_dimension": dim,
            "embedding_types": list(cfg.embedding_types),
            "priority": cfg.priority,
        }
        return self._post_json("/cohere/embed", payload, timeout_sec=cfg.timeout_sec)

    def embed_mixed(
        self,
        inputs: List[Dict[str, Any]],
        input_type: str = "search_document",
        config: Optional[EmbedV5Config] = None,
    ) -> Dict[str, Any]:
        if not inputs or len(inputs) > MAX_TEXTS_PER_CALL:
            raise ValueError(f"`inputs` mesti antara 1 hingga {MAX_TEXTS_PER_CALL}.")
        cfg = config or self.default_config
        dim = cfg.output_dimension if cfg.output_dimension in ALLOWED_DIMS else 1024
        payload: Dict[str, Any] = {
            "model": cfg.model,
            "input_type": input_type,
            "inputs": inputs,
            "output_dimension": dim,
            "embedding_types": list(cfg.embedding_types),
            "truncate": cfg.truncate,
            "priority": cfg.priority,
        }
        return self._post_json("/cohere/embed", payload, timeout_sec=cfg.timeout_sec)

    def get_status(self) -> Dict[str, Any]:
        req = urllib.request.Request(f"{self.root_url}/cohere/status", headers=self._headers(), method="GET")
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace"))


# [PENANDA FUNGSI: Utiliti Cosine Similarity & Helper Import]
def cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
    dot = sum(x * y for x, y in zip(vec_a, vec_b))
    na = math.sqrt(sum(x * x for x in vec_a))
    nb = math.sqrt(sum(y * y for y in vec_b))
    return (dot / (na * nb)) if (na and nb) else 0.0


def get_embed_v5_client(default_config: Optional[EmbedV5Config] = None) -> CohereEmbedV5Client:
    return CohereEmbedV5Client(default_config=default_config)


def _make_demo_red_png() -> str:
    w, h = 64, 64
    raw = b"".join(b"\x00" + bytes((220, 30, 30)) * w for _ in range(h))

    def chunk(ct: bytes, d: bytes) -> bytes:
        return struct.pack(">I", len(d)) + ct + d + struct.pack(">I", zlib.crc32(ct + d) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


if __name__ == "__main__":
    client = get_embed_v5_client()
    st = client.get_status()
    print(f"[F33] Sumber kredensial : {client.cred_source}")
    print(f"[F33] Status HF Proxy   : {st.get('total_keys')} kunci | Redis OK: {st.get('redis_ping_ok')}")

    cfg_pro = EmbedV5Config(model=MODEL_PRO, output_dimension=512)
    res_t = client.embed_texts(["red apple fruit", "buah epal merah"], config=cfg_pro)
    vecs = (res_t.get("embeddings") or {}).get("float") or []
    sim = cosine_similarity(vecs[0], vecs[1]) if len(vecs) >= 2 else 0.0
    print(f"[F33] Pro TEKS          : {len(vecs)}x{len(vecs[0])} | sim(EN,BM)={sim:.4f} | key #{res_t.get('key_index')}")

    cfg_fast = EmbedV5Config(model=MODEL_FAST, output_dimension=512)
    res_i = client.embed_images([_make_demo_red_png()], config=cfg_fast)
    ivecs = (res_i.get("embeddings") or {}).get("float") or []
    print(f"[F33] Fast IMEJ         : {len(ivecs)}x{len(ivecs[0])} | key #{res_i.get('key_index')}")
