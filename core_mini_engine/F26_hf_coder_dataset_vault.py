#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE - GUDANG DATASET QWEN2.5-CODER (F26)
# LOKASI: /home/braderdin/studio-stock-engine/core_mini_engine/F26_hf_coder_dataset_vault.py
# REPO  : braderdin007/qwen2.5-coder-engine-dataset (Private HF Dataset)
#
# CIRI UTAMA:
# 1. Menyimpan & menarik rekod pengalaman coding dalam format JSONL bersih:
#    - `error_fix_log.jsonl` : pasangan (bahasa, ralat, punca, kod_lulus, tag).
#    - `code_snippets.jsonl` : koleksi templat/boilerplate Python, HTML, CSS, JS.
# 2. Menyimpan salinan tempatan secara ringan dalam `tmp_coder_dataset/` dan
#    hanya menyegerak ke HF Dataset apabila diminta (tanpa Redis/server luar).
# 3. Menggunakan `SSE_HF_TOKEN` sedia ada daripada `F01_hf_mini_space_guard`.
# ==============================================================================

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from huggingface_hub import HfApi, hf_hub_download

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core_mini_engine.F01_hf_mini_space_guard import get_mini_space_guard

# [PENANDA FUNGSI: F26_01_TETAPAN_REPO_DATASET_DAN_FAIL]
DEFAULT_CODER_DATASET_REPO = "braderdin007/qwen2.5-coder-engine-dataset"
DEFAULT_LOCAL_VAULT_DIR = PROJECT_ROOT / "tmp_coder_dataset"

DATASET_FILES: Dict[str, str] = {
    "error_fix": "error_fix_log.jsonl",
    "snippets": "code_snippets.jsonl",
}


# [PENANDA FUNGSI: F26_02_UTILITI_JSONL_TEMPATAN]
def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _append_jsonl(path: Path, record: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    items: List[Dict[str, Any]] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                items.append(obj)
        except Exception:
            continue
    return items


# [PENANDA FUNGSI: F26_03_KELAS_GUDANG_DATASET_CODER]
class MiniCoderDatasetVault:
    """Pengurus baca/tulis & segerak ke HF Dataset private braderdin007/qwen2.5-coder-engine-dataset."""

    def __init__(
        self,
        dataset_repo: str = DEFAULT_CODER_DATASET_REPO,
        local_dir: Path = DEFAULT_LOCAL_VAULT_DIR,
    ) -> None:
        self.guard = get_mini_space_guard()
        self.dataset_repo = dataset_repo
        self.local_dir = Path(local_dir)

    def _local_file(self, kind: str) -> Path:
        if kind not in DATASET_FILES:
            raise ValueError(f"Jenis dataset tidak sah: '{kind}'. Pilihan: {list(DATASET_FILES.keys())}")
        return self.local_dir / DATASET_FILES[kind]

    def record_error_fix(
        self,
        *,
        language: str,
        error_text: str,
        root_cause: str,
        fixed_code: str,
        project_tag: str = "general",
        source_url: str = "",
        push_now: bool = False,
    ) -> Dict[str, Any]:
        """Menyimpan 1 rekod ralat yang sudah berjaya dibaiki (lulus semakan/ujian)."""
        rec: Dict[str, Any] = {
            "timestamp_utc": _utc_now_iso(),
            "language": str(language or "").strip().lower(),
            "project_tag": str(project_tag or "general").strip(),
            "error_text": str(error_text or "").strip(),
            "root_cause": str(root_cause or "").strip(),
            "fixed_code": str(fixed_code or "").strip(),
            "source_url": str(source_url or "").strip(),
        }
        fp = self._local_file("error_fix")
        _append_jsonl(fp, rec)
        sync_res = self.push_file("error_fix") if push_now else None
        return {"ok": True, "saved_to": str(fp), "pushed": bool(sync_res and sync_res.get("ok")), "sync": sync_res}

    def record_snippet(
        self,
        *,
        language: str,
        title: str,
        code: str,
        tags: Optional[List[str]] = None,
        notes: str = "",
        push_now: bool = False,
    ) -> Dict[str, Any]:
        """Menyimpan 1 templat/snippet kod emas untuk rujukan RAG masa depan."""
        rec: Dict[str, Any] = {
            "timestamp_utc": _utc_now_iso(),
            "language": str(language or "").strip().lower(),
            "title": str(title or "").strip(),
            "code": str(code or "").strip(),
            "tags": [str(t).strip() for t in (tags or []) if str(t).strip()],
            "notes": str(notes or "").strip(),
        }
        fp = self._local_file("snippets")
        _append_jsonl(fp, rec)
        sync_res = self.push_file("snippets") if push_now else None
        return {"ok": True, "saved_to": str(fp), "pushed": bool(sync_res and sync_res.get("ok")), "sync": sync_res}

    def load_records(self, kind: str = "error_fix") -> List[Dict[str, Any]]:
        """Membaca semua rekod JSONL tempatan mengikut jenis (`error_fix` atau `snippets`)."""
        return _read_jsonl(self._local_file(kind))

    def pull_file(self, kind: str = "error_fix") -> Dict[str, Any]:
        """Memuat turun fail JSONL terkini daripada HF Dataset private ke folder tempatan."""
        token = self.guard.hf_token
        if not token:
            return {"ok": False, "error": "SSE_HF_TOKEN tidak ditemui untuk akses dataset private."}
        fname = DATASET_FILES[kind]
        t0 = time.perf_counter()
        try:
            self.local_dir.mkdir(parents=True, exist_ok=True)
            dl_path = Path(
                hf_hub_download(
                    repo_id=self.dataset_repo,
                    filename=fname,
                    repo_type="dataset",
                    token=token,
                    local_dir=str(self.local_dir),
                )
            )
            recs = _read_jsonl(dl_path)
            return {
                "ok": True,
                "dataset_repo": self.dataset_repo,
                "file": fname,
                "local_path": str(dl_path),
                "record_count": len(recs),
                "elapsed_sec": round(time.perf_counter() - t0, 2),
                "error": None,
            }
        except Exception as exc:
            return {
                "ok": False,
                "dataset_repo": self.dataset_repo,
                "file": fname,
                "error": str(exc),
            }

    def push_file(self, kind: str = "error_fix") -> Dict[str, Any]:
        """Memuat naik fail JSONL tempatan ke HF Dataset private."""
        token = self.guard.hf_token
        if not token:
            return {"ok": False, "error": "SSE_HF_TOKEN tidak ditemui untuk memuat naik ke dataset private."}
        fp = self._local_file(kind)
        if not fp.exists():
            return {"ok": False, "error": f"Fail tempatan belum wujud: {fp}"}
        fname = DATASET_FILES[kind]
        t0 = time.perf_counter()
        try:
            api = HfApi(token=token)
            api.upload_file(
                path_or_fileobj=str(fp),
                path_in_repo=fname,
                repo_id=self.dataset_repo,
                repo_type="dataset",
                commit_message=f"Update {fname} via F26_hf_coder_dataset_vault",
            )
            return {
                "ok": True,
                "dataset_repo": self.dataset_repo,
                "file": fname,
                "record_count": len(_read_jsonl(fp)),
                "elapsed_sec": round(time.perf_counter() - t0, 2),
                "error": None,
            }
        except Exception as exc:
            return {
                "ok": False,
                "dataset_repo": self.dataset_repo,
                "file": fname,
                "error": str(exc),
            }

    def get_settings_summary(self) -> Dict[str, Any]:
        return {
            "module": "F26_hf_coder_dataset_vault",
            "dataset_repo": self.dataset_repo,
            "local_dir": str(self.local_dir),
            "files": DATASET_FILES,
            "local_counts": {k: len(self.load_records(k)) for k in DATASET_FILES},
            "hf_token_configured": bool(self.guard.hf_token),
        }


# [PENANDA FUNGSI: F26_04_SINGLETON_DAN_HELPER_IMPORT]
_DEFAULT_CODER_VAULT: Optional[MiniCoderDatasetVault] = None


def get_coder_dataset_vault() -> MiniCoderDatasetVault:
    global _DEFAULT_CODER_VAULT
    if _DEFAULT_CODER_VAULT is None:
        _DEFAULT_CODER_VAULT = MiniCoderDatasetVault()
    return _DEFAULT_CODER_VAULT


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="F26: Gudang Dataset Private Qwen2.5-Coder")
    parser.add_argument("--dry-run", action="store_true", help="Papar ringkasan konfigurasi modul F26.")
    args = parser.parse_args()
    print(json.dumps(get_coder_dataset_vault().get_settings_summary(), indent=2, ensure_ascii=False))
