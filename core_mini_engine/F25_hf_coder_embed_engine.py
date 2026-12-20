#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE - ENJIN EMBEDDING DENSE VECTOR (F25)
# LOKASI: /home/braderdin/studio-stock-engine/core_mini_engine/F25_hf_coder_embed_engine.py
# MODEL : Qwen3-Embedding-0.6B-Q8_0.gguf (1024 dim) & nomic-embed-text-v1.5.Q8_0.gguf (768 dim)
# API   : /embed_text (Maksimum 2 panggilan serentak pada braderdin007/mini-engine)
#
# CIRI UTAMA:
# 1. Menyokong kedua-dua model embedding Apache-2.0 secara berasingan tanpa
#    mencampur dimensi vektor.
# 2. Menyokong mod `task_type="document"` atau `"query"` (auto-prefix diurus
#    secara automatik oleh pelayan untuk Nomic v1.5).
# 3. Menyediakan utiliti `cosine_similarity()` dan `rank_top_k()` tulen Python
#    untuk carian pantas bersama SQLite `.db` tanpa pelayan Redis/luaran.
# ==============================================================================

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core_mini_engine.F01_hf_mini_space_guard import get_mini_space_guard

# [PENANDA FUNGSI: F25_01_TETAPAN_LALAI_DAN_PROFIL_EMBEDDING]
CODER_MODEL_REPO = "braderdin007/qwen2.5-coder-engine-gguf"
EMBED_API_ENDPOINT = "/embed_text"
DEFAULT_EMBED_MODEL = "qwen3_embed"
DEFAULT_EMBED_N_CTX = 8192

EMBED_MODELS: Dict[str, Dict[str, Any]] = {
    "qwen3_embed": {
        "filename": "Qwen3-Embedding-0.6B-Q8_0.gguf",
        "dimensions": 1024,
        "max_ctx": 32768,
        "notes": "Terbaik untuk carian campuran kod + dokumentasi + Bahasa Melayu/Inggeris.",
    },
    "nomic": {
        "filename": "nomic-embed-text-v1.5.Q8_0.gguf",
        "dimensions": 768,
        "max_ctx": 8192,
        "notes": "Sangat ringan & laju di CPU (auto-prefix search_query/search_document di server).",
    },
}


# [PENANDA FUNGSI: F25_02_UTILITI_COSINE_DAN_ALIAS_MODEL]
def _normalize_embed_alias(model_alias: str) -> str:
    key = (model_alias or DEFAULT_EMBED_MODEL).strip().lower()
    mapping = {
        "qwen3_embed": "qwen3_embed",
        "qwen3_0.6b": "qwen3_embed",
        "nomic": "nomic",
        "nomic_v1.5": "nomic",
    }
    if key in mapping:
        return mapping[key]
    for k, spec in EMBED_MODELS.items():
        if key == str(spec["filename"]).lower():
            return k
    raise ValueError(
        f"Alias model embedding tidak sah: '{model_alias}'. Pilihan: {list(EMBED_MODELS.keys())}"
    )


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Mengira persamaan kosinus antara dua vektor dense dengan dimensi sama."""
    if len(vec_a) != len(vec_b) or not vec_a:
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def rank_top_k(
    query_vec: Sequence[float],
    candidates: Sequence[Tuple[str, Sequence[float]]],
    top_k: int = 5,
) -> List[Tuple[str, float]]:
    """Menyusun calon `(id, vektor)` mengikut skor kosinus tertinggi."""
    scored = [(cid, cosine_similarity(query_vec, cvec)) for cid, cvec in candidates]
    scored.sort(key=lambda item: item[1], reverse=True)
    return scored[: max(1, int(top_k))]


# [PENANDA FUNGSI: F25_03_KELAS_ENJIN_EMBEDDING_MINI]
class MiniCoderEmbedEngine:
    """Enjin embedding dense vector melalui endpoint /embed_text pada mini-engine."""

    def __init__(self) -> None:
        self.guard = get_mini_space_guard()
        self.space_id = self.guard.space_id

    def embed_texts(
        self,
        *,
        texts: List[str],
        model: str = DEFAULT_EMBED_MODEL,
        task_type: str = "document",
        n_ctx: int = DEFAULT_EMBED_N_CTX,
        task_tag: str = "EMBED_BATCH",
    ) -> Dict[str, Any]:
        """Menghasilkan senarai dense vector daripada senarai teks."""
        clean_texts = [str(t).strip() for t in texts if str(t).strip()]
        if not clean_texts:
            raise ValueError("Senarai `texts` tidak boleh kosong.")

        eff_model = _normalize_embed_alias(model)
        eff_task = "query" if str(task_type).strip().lower() == "query" else "document"
        max_allowed = int(EMBED_MODELS[eff_model]["max_ctx"])
        eff_n_ctx = max(512, min(max_allowed, int(n_ctx)))

        payload: Dict[str, Any] = {
            "model": eff_model,
            "texts": clean_texts,
            "task_type": eff_task,
            "n_ctx": eff_n_ctx,
        }

        t0 = time.perf_counter()
        raw_res = self.guard.predict_json_endpoint(
            api_name=EMBED_API_ENDPOINT,
            payload=payload,
            max_retries=2,
        )
        elapsed_sec = round(time.perf_counter() - t0, 2)

        if not raw_res.get("ok"):
            return {
                "ok": False,
                "task_tag": task_tag,
                "space_id": self.space_id,
                "model_alias": eff_model,
                "model": EMBED_MODELS[eff_model]["filename"],
                "task_type": eff_task,
                "count": 0,
                "dimensions": 0,
                "embeddings": [],
                "elapsed_sec": elapsed_sec,
                "space_metrics": {},
                "error": raw_res.get("error") or "Ralat panggilan /embed_text.",
            }

        vectors = raw_res.get("embeddings") or []
        dims = int(raw_res.get("dimensions") or (len(vectors[0]) if vectors else 0))
        return {
            "ok": True,
            "task_tag": task_tag,
            "space_id": self.space_id,
            "model_alias": eff_model,
            "model": str(raw_res.get("model") or EMBED_MODELS[eff_model]["filename"]),
            "task_type": eff_task,
            "count": len(vectors),
            "dimensions": dims,
            "embeddings": vectors,
            "elapsed_sec": elapsed_sec,
            "space_metrics": raw_res.get("metrics") if isinstance(raw_res.get("metrics"), dict) else {},
            "error": None,
        }

    def embed_single(
        self,
        *,
        text: str,
        model: str = DEFAULT_EMBED_MODEL,
        task_type: str = "query",
        n_ctx: int = DEFAULT_EMBED_N_CTX,
    ) -> Dict[str, Any]:
        """Helper ringkas untuk menukar 1 teks tunggal kepada 1 vektor."""
        res = self.embed_texts(texts=[text], model=model, task_type=task_type, n_ctx=n_ctx, task_tag="EMBED_SINGLE")
        if not res.get("ok"):
            return {**res, "vector": []}
        vecs = res.get("embeddings") or []
        return {**res, "vector": vecs[0] if vecs else []}

    def get_settings_summary(self) -> Dict[str, Any]:
        return {
            "module": "F25_hf_coder_embed_engine",
            "space_id": self.space_id,
            "coder_model_repo": CODER_MODEL_REPO,
            "api_endpoint": EMBED_API_ENDPOINT,
            "default_model": DEFAULT_EMBED_MODEL,
            "default_n_ctx": DEFAULT_EMBED_N_CTX,
            "hf_token_configured": bool(self.guard.hf_token),
            "available_models": EMBED_MODELS,
        }


# [PENANDA FUNGSI: F25_04_SINGLETON_DAN_HELPER_IMPORT]
_DEFAULT_MINI_EMBED: Optional[MiniCoderEmbedEngine] = None


def get_mini_embed_engine() -> MiniCoderEmbedEngine:
    global _DEFAULT_MINI_EMBED
    if _DEFAULT_MINI_EMBED is None:
        _DEFAULT_MINI_EMBED = MiniCoderEmbedEngine()
    return _DEFAULT_MINI_EMBED


def embed_qwen3(texts: List[str], task_type: str = "document") -> Dict[str, Any]:
    return get_mini_embed_engine().embed_texts(texts=texts, model="qwen3_embed", task_type=task_type)


def embed_nomic(texts: List[str], task_type: str = "document") -> Dict[str, Any]:
    return get_mini_embed_engine().embed_texts(texts=texts, model="nomic", task_type=task_type)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="F25: Enjin Embedding Dense Vector (Qwen3 / Nomic)")
    parser.add_argument("--dry-run", action="store_true", help="Papar ringkasan konfigurasi modul F25.")
    args = parser.parse_args()
    print(json.dumps(get_mini_embed_engine().get_settings_summary(), indent=2, ensure_ascii=False))
