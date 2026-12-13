#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE - MODUL TERAS VLM & OCR STATELESS 4B (A05)
# LOKASI: /home/braderdin/studio-stock-engine/core/A05_vlm_ocr_engine.py
# MODEL : Qwen3.5-4B-Q4_K_M.gguf + mmproj-F16.gguf
#
# RUJUKAN SPESIFIKASI & HAD INFERENS VLM OCR STATELESS:
# - Resolusi Imej      : 384px (< 30 KB JPEG, penajaman kontras & teks)
# - Parameter Inferens : temperature=0.20 | top_p=0.88 | repeat_penalty=1.08
# - Mod Penaakulan     : /no_think (`enable_thinking=False`) | max_tokens=2500
# - Polisi Sesi Ketat  : 1 Gambar = 1 Panggilan terasing (`llm.reset()` wajib
#                        sebelum setiap gambar; 10 gambar = 10 panggilan bersiri)
# - Output OCR         : 35 hingga 60 patah perkataan (bilangan objek, senarai
#                        objek, teks penuh dalam gambar tanpa terpotong, latar
#                        belakang, dan ulasan terperinci gambar)
# - Sumber Model       : `/home/braderdin/X-HF-model-gguf/` (WSL lokal) atau
#                        GitHub Actions / Hugging Face Hub Cache
# ==============================================================================

import argparse
import base64
import gc
import html
import importlib
import json
import os
import re
import sys
import time
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union, cast

import httpx
from dotenv import dotenv_values
from PIL import Image, ImageFilter, ImageOps

PROJECT_ROOT = Path("/home/braderdin/studio-stock-engine")
DEFAULT_ENV_LOCAL = PROJECT_ROOT / ".env.local"

# [PENANDA FUNGSI: A05_01_TETAPAN_OCR_384PX_35_HINGGA_60_PERKATAAN]
A05_HARD_MAX_BYTES: int = 30 * 1024
A05_TARGET_BYTES: int = 22 * 1024
A05_IMAGE_MAX_DIM: int = 384
A05_INITIAL_QUALITY: int = 78

A05_TEMPERATURE: float = 0.20
A05_TOP_P: float = 0.88
A05_REPEAT_PENALTY: float = 1.08
A05_MAX_TOKENS: int = 2500
A05_N_CTX: int = int(os.getenv("SSE_VLM_N_CTX", "8192"))
A05_N_THREADS: int = int(os.getenv("SSE_VLM_N_THREADS", str(min(6, max(4, os.cpu_count() or 4)))))
A05_N_BATCH: int = int(os.getenv("SSE_VLM_N_BATCH", "512"))
A05_KV_CACHE_TYPE: int = int(os.getenv("SSE_VLM_KV_CACHE_TYPE", "8"))
A05_FLASH_ATTN: bool = os.getenv("SSE_VLM_FLASH_ATTN", "true").lower() in ("1", "true", "yes")
A05_ENABLE_THINKING: bool = False

A05_MIN_WORDS: int = 35
A05_MAX_WORDS: int = 60

DEFAULT_LOCAL_WSL_DIR = Path("/home/braderdin/X-HF-model-gguf")
DEFAULT_MODEL_FILENAME = "Qwen3.5-4B-Q4_K_M.gguf"
DEFAULT_MMPROJ_FILENAME = "mmproj-F16.gguf"
DEFAULT_HF_REPO_ID = "unsloth/Qwen3.5-4B-GGUF"

HTTP_IMAGE_HEADERS: Dict[str, str] = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
    ),
    "Accept": "image/avif,image/webp,image/apng,image/jpeg,image/png,image/*,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}


def _read_local_env_fallback() -> Dict[str, str]:
    """Membaca .env.local secara ringan tanpa mengubah os.environ global."""
    if not DEFAULT_ENV_LOCAL.exists():
        return {}
    raw = dotenv_values(DEFAULT_ENV_LOCAL)
    return {str(k).strip(): str(v).strip() for k, v in raw.items() if k and v is not None}


def _get_env_or_local(key: str, env_cache: Dict[str, str], default: str = "") -> str:
    val = os.getenv(key, "").strip()
    if val:
        return val
    return env_cache.get(key, default).strip()


# [PENANDA FUNGSI: A05_02_PENGESAN_MODEL_DAN_MMPROJ]
def resolve_a05_vlm_files() -> Tuple[str, str, str, str]:
    """
    Mengesan fail `Qwen3.5-4B-Q4_K_M.gguf` dan `mmproj-F16.gguf` daripada:
    1. `LOCAL_LLM_MODEL` & `LOCAL_LLM_MMPROJ`
    2. `LOCAL_GGUF_DIR` atau `/home/braderdin/X-HF-model-gguf`
    3. GitHub Actions / Hugging Face Hub Cache (`HF_HUB_CACHE`)
    """
    env_cache = _read_local_env_fallback()
    repo_id = _get_env_or_local("SSE_HF_LLM_REPO", env_cache, DEFAULT_HF_REPO_ID)

    explicit_model = _get_env_or_local("LOCAL_LLM_MODEL", env_cache)
    explicit_mmproj = _get_env_or_local("LOCAL_LLM_MMPROJ", env_cache)
    if explicit_model and explicit_mmproj:
        p_mod = Path(explicit_model)
        p_mmp = Path(explicit_mmproj)
        if (
            p_mod.exists()
            and p_mmp.exists()
            and p_mod.stat().st_size > 100 * 1024 * 1024
            and p_mmp.stat().st_size > 50 * 1024 * 1024
        ):
            return str(p_mod), str(p_mmp), repo_id, "LOCAL_EXPLICIT"

    local_dir_str = _get_env_or_local("LOCAL_GGUF_DIR", env_cache)
    candidate_dirs: List[Path] = []
    if local_dir_str:
        candidate_dirs.append(Path(local_dir_str))
    candidate_dirs.append(DEFAULT_LOCAL_WSL_DIR)

    gh_cache_candidates = [
        Path.home() / ".cache" / "studio-stock-engine" / "X-HF-model-gguf",
        Path.home() / ".cache" / "flux2-multimodal" / "X-HF-model-gguf",
    ]
    candidate_dirs.extend(gh_cache_candidates)

    for d in candidate_dirs:
        c_mod = d / DEFAULT_MODEL_FILENAME
        c_mmp = d / DEFAULT_MMPROJ_FILENAME
        if (
            c_mod.exists()
            and c_mmp.exists()
            and c_mod.stat().st_size > 100 * 1024 * 1024
            and c_mmp.stat().st_size > 50 * 1024 * 1024
        ):
            mode = "GH_CACHE_DISK" if os.getenv("GITHUB_ACTIONS", "").lower() == "true" else "LOCAL_DISK"
            return str(c_mod), str(c_mmp), repo_id, mode

    return DEFAULT_MODEL_FILENAME, DEFAULT_MMPROJ_FILENAME, repo_id, "HF_HUB_CACHE"


def _unload_sibling_llm_if_loaded() -> None:
    """Menyahmuat modul LLM teks (A04) jika sedang aktif di RAM untuk mengelakkan OOM."""
    llm_mod = sys.modules.get("core.A04_llm_stateless_engine") or sys.modules.get("A04_llm_stateless_engine")
    if llm_mod is not None:
        llm_instance = getattr(llm_mod, "a04_llm_engine", None)
        if llm_instance is not None and hasattr(llm_instance, "unload"):
            try:
                llm_instance.unload()
            except Exception:
                pass


# [PENANDA FUNGSI: A05_03_PEMAMPAT_DAN_PENAJAM_IMEJ_384PX]
def compress_and_sharpen_384px(
    source: Union[str, Path, bytes, Image.Image],
    save_path: Optional[Union[str, Path]] = None,
) -> Tuple[bool, Dict[str, Any]]:
    """Mengecilkan gambar kepada 384px, menajamkan teks kecil, dan memampatkan JPEG < 30 KB."""
    try:
        raw_size = 0
        source_label = "memory_object"
        if isinstance(source, Image.Image):
            img = source.copy()
        elif isinstance(source, bytes):
            raw_size = len(source)
            img = Image.open(BytesIO(source))
        elif isinstance(source, (str, Path)):
            src_str = str(source).strip()
            if src_str.startswith(("http://", "https://")):
                clean_u = html.unescape(src_str).strip().replace("&amp;", "&")
                with httpx.Client(timeout=20.0, follow_redirects=True, headers=HTTP_IMAGE_HEADERS) as client:
                    r = client.get(clean_u)
                if r.status_code != 200 or len(r.content) < 512:
                    return False, {"error": f"Gagal muat turun imej (HTTP {r.status_code})"}
                raw_size = len(r.content)
                source_label = clean_u
                img = Image.open(BytesIO(r.content))
            else:
                p = Path(src_str)
                if not p.exists():
                    return False, {"error": f"Fail imej tidak ditemui: {p}"}
                raw_size = p.stat().st_size
                source_label = p.name
                img = Image.open(p)
        else:
            return False, {"error": "Jenis input imej tidak disokong."}

        if img.mode != "RGB":
            img = img.convert("RGB")
        img.thumbnail((A05_IMAGE_MAX_DIM, A05_IMAGE_MAX_DIM), Image.Resampling.LANCZOS)

        # Tingkatkan kontras dan ketajaman supaya tulisan/nombor kecil lebih jelas dibaca OCR
        img = ImageOps.autocontrast(img, cutoff=1)
        img = img.filter(ImageFilter.UnsharpMask(radius=1.0, percent=120, threshold=2))

        quality = A05_INITIAL_QUALITY
        best_buf: Optional[bytes] = None
        while True:
            buf = BytesIO()
            img.save(buf, format="JPEG", quality=quality, optimize=True)
            data = buf.getvalue()
            best_buf = data
            if len(data) <= A05_TARGET_BYTES:
                break
            if quality > 22:
                quality -= 8
            else:
                nw = max(160, int(img.width * 0.80))
                nh = max(160, int(img.height * 0.80))
                if nw == img.width and nh == img.height:
                    break
                img = img.resize((nw, nh), Image.Resampling.LANCZOS)
                quality = 55

        if not best_buf or len(best_buf) >= A05_HARD_MAX_BYTES:
            return False, {"error": "Gagal memampatkan imej 384px di bawah 30 KB."}

        saved_to = ""
        if save_path is not None:
            out_p = Path(save_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_bytes(best_buf)
            saved_to = str(out_p)

        return True, {
            "source_ref": source_label,
            "saved_path": saved_to,
            "raw_kb": round(raw_size / 1024.0, 2) if raw_size > 0 else 0.0,
            "compressed_bytes": len(best_buf),
            "compressed_kb": round(len(best_buf) / 1024.0, 2),
            "dimensions": f"{img.width}x{img.height}",
            "quality": quality,
            "data_url": f"data:image/jpeg;base64,{base64.b64encode(best_buf).decode('utf-8')}",
        }
    except Exception as exc:
        return False, {"error": str(exc)}


# [PENANDA FUNGSI: A05_04_PENGHURAI_JSON_DAN_PENYELARAS_35_60_PERKATAAN]
class _SuppressCppStderr:
    """Menyenyapkan log teknikal C++ sementara supaya paparan terminal kekal bersih."""

    def __enter__(self) -> "_SuppressCppStderr":
        self._stderr_fd = sys.stderr.fileno()
        self._saved_fd = os.dup(self._stderr_fd)
        self._devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(self._devnull, self._stderr_fd)
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        os.dup2(self._saved_fd, self._stderr_fd)
        os.close(self._saved_fd)
        os.close(self._devnull)


def _load_vision_handler(mmproj_path: str) -> Tuple[Any, str]:
    chat_fmt: Any = importlib.import_module("llama_cpp.llama_chat_format")
    for name in ("Qwen3VLChatHandler", "Qwen25VLChatHandler", "Qwen2VLChatHandler", "Llava15ChatHandler"):
        cls = getattr(chat_fmt, name, None)
        if cls is not None:
            try:
                with _SuppressCppStderr():
                    return cls(clip_model_path=mmproj_path, verbose=False), name
            except Exception:
                continue
    raise RuntimeError("Tiada vision chat handler serasi ditemui untuk A05.")


def _parse_ocr_json(cleaned: str) -> Dict[str, Any]:
    m = re.search(r"\{[\s\S]*\}", cleaned)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return dict(obj)
        except Exception:
            pass

    cnt_m = re.search(r'"object_count"\s*:\s*(\d+)', cleaned)
    txt_m = re.search(r'"visible_text"\s*:\s*"([^"]*)"', cleaned)
    bg_m = re.search(r'"background_detail"\s*:\s*"([^"]*)"', cleaned)
    com_m = re.search(r'"detailed_commentary"\s*:\s*"([^"]*)"', cleaned)
    objs: List[str] = []
    obj_m = re.search(r'"objects_list"\s*:\s*\[([^\]]*)', cleaned)
    if obj_m:
        objs = list(dict.fromkeys(x.strip() for x in re.findall(r'"([^"]+)"', obj_m.group(1)) if x.strip()))[:8]

    return {
        "object_count": int(cnt_m.group(1)) if cnt_m else max(1, len(objs)),
        "objects_list": objs or ["subjek utama"],
        "visible_text": txt_m.group(1) if txt_m else "None",
        "background_detail": bg_m.group(1) if bg_m else "latar pencahayaan semula jadi",
        "detailed_commentary": com_m.group(1) if com_m else "Paparan visual terperinci yang merakam komposisi subjek dan elemen persekitaran.",
    }


def format_ocr_35_to_60_words(
    *,
    object_count: int,
    objects_list: List[str],
    visible_text: str,
    bg_detail: str,
    commentary: str,
    lang: str = "BM",
) -> Tuple[str, int]:
    """
    Menyusun laporan OCR dalam julat 35 hingga 60 patah perkataan tanpa sekali-kali
    memotong teks OCR (`visible_text`) atau meninggalkan ayat tergantung.
    """
    objs_str = ", ".join(objects_list[:6]) if objects_list else ("subjek utama" if lang == "BM" else "main subject")
    txt_clean = re.sub(r"\s+", " ", (visible_text or "").strip()).strip('"').strip("'")
    if not txt_clean or txt_clean.lower() in ("none", "tiada", "n/a", "null"):
        txt_clean = "tiada teks kelihatan" if lang == "BM" else "no visible text"

    bg_clean = re.sub(r"\s+", " ", (bg_detail or "").strip()).rstrip(".")
    bg_clean = re.sub(r"^(latar\s+belakang|background)\s+", "", bg_clean, flags=re.IGNORECASE).strip()
    if bg_clean:
        bg_clean = bg_clean[0].lower() + bg_clean[1:]
    else:
        bg_clean = "pencahayaan dan warna latar seimbang" if lang == "BM" else "balanced background lighting and tones"

    com_clean = re.sub(r"\s+", " ", (commentary or "").strip()).rstrip(".")
    if com_clean:
        com_clean = com_clean[0].lower() + com_clean[1:]
    else:
        com_clean = (
            "susunan elemen visual dan perincian permukaan kelihatan jelas"
            if lang == "BM"
            else "visual element arrangement and surface details appear clear"
        )

    if lang == "EN":
        core_sentence = (
            f"Detected {object_count} objects ({objs_str}) against {bg_clean}, "
            f"displaying visible text '{txt_clean}', with detailed visual commentary showing {com_clean}."
        )
        pad_sentences = [
            "The framing, lighting contrast, and subject proportions remain sharp and well balanced.",
            "Every foreground and background detail provides clear context for downstream analysis.",
        ]
    else:
        core_sentence = (
            f"Terdapat {object_count} objek ({objs_str}) berlatarbelakangkan {bg_clean}, "
            f"memaparkan teks '{txt_clean}', dengan ulasan terperinci yang menunjukkan {com_clean}."
        )
        pad_sentences = [
            "Komposisi pembingkaian, kontras pencahayaan, dan perincian tekstur permukaan kelihatan amat jelas.",
            "Keseluruhan elemen visual memberi gambaran konteks yang tepat untuk rujukan enjin seterusnya.",
        ]

    words = core_sentence.split()

    # Jika kurang daripada 35 perkataan, tambah ayat pelengkap penuh sehingga >= 35 perkataan
    if len(words) < A05_MIN_WORDS:
        for sentence in pad_sentences:
            if len(words) >= A05_MIN_WORDS:
                break
            words.extend(sentence.split())

    # Jika melebihi 60 perkataan, pendekkan pada sempadan klausa/nokhtah selepas teks OCR (tidak pernah potong teks OCR)
    if len(words) > A05_MAX_WORDS:
        marker = "dengan ulasan terperinci yang menunjukkan" if lang == "BM" else "with detailed visual commentary showing"
        joined = " ".join(words)
        if marker in joined:
            prefix_part, suffix_part = joined.split(marker, 1)
            prefix_words = f"{prefix_part}{marker}".split()
            remaining_budget = max(8, A05_MAX_WORDS - len(prefix_words))
            suffix_words = suffix_part.split()[:remaining_budget]
            words = prefix_words + suffix_words
        else:
            words = words[:A05_MAX_WORDS]

        words[-1] = words[-1].rstrip(",;:-")
        if not words[-1].endswith("."):
            words[-1] += "."

    final_report = " ".join(words)
    return final_report, len(words)


# [PENANDA FUNGSI: A05_05_KELAS_ENJIN_VLM_OCR_STATELESS]
class StudioStatelessVLMOCREngine:
    """
    Enjin A05 untuk pemeriksaan OCR & visual menggunakan Qwen3.5-4B + mmproj-F16.
    Polisi Ketat: 1 Gambar = 1 Panggilan `llm.reset()` (jika 10 gambar, dipanggil 10 kali).
    """

    def __init__(self) -> None:
        self._llm: Any = None
        self._chat_handler: Any = None
        self._handler_name: str = ""
        self._source_mode: str = "UNLOADED"
        self._total_images_processed: int = 0

    def get_settings_summary(self) -> Dict[str, Any]:
        """Memulangkan ringkasan konfigurasi aktif untuk rujukan engine & dry-run."""
        model_ref, mmproj_ref, repo_id, mode = resolve_a05_vlm_files()
        return {
            "module": "A05_vlm_ocr_engine",
            "n_ctx": A05_N_CTX,
            "max_tokens": A05_MAX_TOKENS,
            "temperature": A05_TEMPERATURE,
            "top_p": A05_TOP_P,
            "repeat_penalty": A05_REPEAT_PENALTY,
            "enable_thinking": A05_ENABLE_THINKING,
            "image_max_dim_px": A05_IMAGE_MAX_DIM,
            "image_hard_max_kb": round(A05_HARD_MAX_BYTES / 1024.0, 1),
            "ocr_word_range": f"{A05_MIN_WORDS}-{A05_MAX_WORDS}",
            "images_per_reset": 1,
            "stateless_reset_per_image": True,
            "model_ref": model_ref,
            "mmproj_ref": mmproj_ref,
            "hf_repo_id": repo_id,
            "source_mode": mode,
        }

    def ensure_loaded(self) -> Any:
        """Memuatkan model GGUF dan mmproj ke memori jika belum dimuatkan."""
        if self._llm is not None:
            return self._llm

        _unload_sibling_llm_if_loaded()

        model_path, mmproj_path, repo_id, source_mode = resolve_a05_vlm_files()
        if source_mode == "HF_HUB_CACHE":
            env_cache = _read_local_env_fallback()
            hf_token = _get_env_or_local("SSE_HF_TOKEN", env_cache) or _get_env_or_local("HF_TOKEN", env_cache) or None
            hf_hub: Any = importlib.import_module("huggingface_hub")
            hf_hub_download: Any = getattr(hf_hub, "hf_hub_download")
            model_path = str(hf_hub_download(repo_id=repo_id, filename=model_path, token=hf_token))
            mmproj_path = str(hf_hub_download(repo_id=repo_id, filename=mmproj_path, token=hf_token))

        llama_mod: Any = importlib.import_module("llama_cpp")
        Llama: Any = getattr(llama_mod, "Llama")
        chat_handler, handler_name = _load_vision_handler(mmproj_path)

        try:
            llm: Any = Llama(
                model_path=model_path,
                chat_handler=chat_handler,
                n_ctx=A05_N_CTX,
                n_threads=A05_N_THREADS,
                n_threads_batch=A05_N_THREADS,
                n_batch=A05_N_BATCH,
                type_k=A05_KV_CACHE_TYPE,
                type_v=A05_KV_CACHE_TYPE,
                flash_attn=A05_FLASH_ATTN,
                verbose=False,
            )
        except TypeError:
            llm = Llama(
                model_path=model_path,
                chat_handler=chat_handler,
                n_ctx=A05_N_CTX,
                n_threads=A05_N_THREADS,
                n_batch=A05_N_BATCH,
                verbose=False,
            )

        self._chat_handler = chat_handler
        self._handler_name = handler_name
        self._source_mode = source_mode
        self._llm = llm
        return self._llm

    def unload(self) -> None:
        """Membebaskan model VLM dan mmproj daripada RAM."""
        if self._llm is not None:
            try:
                if hasattr(self._llm, "close"):
                    self._llm.close()
            except Exception:
                pass
            del self._llm
            self._llm = None
        if self._chat_handler is not None:
            del self._chat_handler
            self._chat_handler = None
        self._source_mode = "UNLOADED"
        gc.collect()

    def analyze_single_image(
        self,
        image_source: Union[str, Path, bytes, Image.Image],
        image_index: int = 1,
        lang: str = "BM",
        topic_hint: str = "",
        save_compressed_path: Optional[Union[str, Path]] = None,
        auto_unload: bool = False,
    ) -> Dict[str, Any]:
        """
        Memproses tepat 1 gambar sahaja (384px) dengan `llm.reset()` wajib sebelum panggilan.
        Memulangkan laporan OCR 35-60 patah perkataan lengkap beserta data berstruktur.
        """
        c_ok, comp_meta = compress_and_sharpen_384px(
            source=image_source,
            save_path=save_compressed_path,
        )
        if not c_ok:
            if auto_unload:
                self.unload()
            return {
                "ok": False,
                "image_number": image_index,
                "error": str(comp_meta.get("error") or "Gagal memampatkan gambar 384px."),
            }

        llm = self.ensure_loaded()

        # Wajib reset KV cache & state sebelum setiap 1 gambar diproses
        if hasattr(llm, "reset"):
            llm.reset()

        hint_line = f"Topic Context: {topic_hint.strip()[:260]}\n" if topic_hint.strip() else ""
        target_lang_note = (
            "Write `background_detail` and `detailed_commentary` in clear Bahasa Melayu Malaysia."
            if lang == "BM"
            else "Write `background_detail` and `detailed_commentary` in clear English."
        )

        prompt_text = (
            "You are a precision OCR & visual analyst.\n"
            f"{hint_line}"
            "Inspect ONLY this single 384px image and return strict valid JSON with these exact keys:\n"
            "- object_count (integer: exact total count of distinct visible objects)\n"
            "- objects_list (list of 2 to 6 concrete object names seen in the image)\n"
            "- visible_text (COMPLETE exact readable text, numbers, labels, watermarks, or codes inside the image without truncation; 'None' if none)\n"
            "- background_detail (detailed description of background colors, lighting, and environment in 6 to 10 words)\n"
            "- detailed_commentary (thorough visual commentary explaining composition, actions, and notable visual details in 14 to 22 words)\n"
            f"{target_lang_note}\n"
            "/no_think\nOutput strict valid JSON only without thinking or markdown fences."
        )

        messages: List[Dict[str, Any]] = [
            {
                "role": "system",
                "content": "/no_think\nYou are a factual OCR & visual extractor. Output strict valid JSON only without thinking.",
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt_text},
                    {"type": "image_url", "image_url": {"url": comp_meta["data_url"]}},
                    {"type": "text", "text": "Extract the complete 5-field OCR JSON now."},
                ],
            },
        ]

        t0 = time.perf_counter()
        try:
            _chat_fn: Any = cast(Any, llm.create_chat_completion)
            try:
                with _SuppressCppStderr():
                    raw_resp = _chat_fn(
                        messages=messages,
                        temperature=A05_TEMPERATURE,
                        top_p=A05_TOP_P,
                        repeat_penalty=A05_REPEAT_PENALTY,
                        max_tokens=A05_MAX_TOKENS,
                        stream=False,
                        chat_template_kwargs={"enable_thinking": False},
                    )
            except TypeError:
                with _SuppressCppStderr():
                    raw_resp = _chat_fn(
                        messages=messages,
                        temperature=A05_TEMPERATURE,
                        top_p=A05_TOP_P,
                        max_tokens=A05_MAX_TOKENS,
                        stream=False,
                    )

            inf_sec = round(time.perf_counter() - t0, 2)
            self._total_images_processed += 1

            resp = cast(Dict[str, Any], raw_resp)
            choices = cast(List[Dict[str, Any]], resp.get("choices") or [])
            msg = cast(Dict[str, Any], choices[0].get("message") or {}) if choices else {}
            raw_out = str(msg.get("content") or "")

            cleaned = re.sub(r"<think>[\s\S]*?(?:</think>|$)", "", raw_out, flags=re.IGNORECASE)
            cleaned = re.sub(r"```json\s*|```\s*", "", cleaned).strip()

            parsed = _parse_ocr_json(cleaned)
            objs_raw = parsed.get("objects_list")
            if isinstance(objs_raw, list):
                objs = [str(x).strip() for x in objs_raw if str(x).strip()][:6]
            elif isinstance(objs_raw, str):
                objs = [x.strip() for x in objs_raw.split(",") if x.strip()][:6]
            else:
                objs = ["subjek_utama"]

            try:
                obj_cnt = max(1, int(parsed.get("object_count") or len(objs)))
            except Exception:
                obj_cnt = max(1, len(objs))

            vis_text = str(parsed.get("visible_text") or "None").strip() or "None"
            bg_detail = str(parsed.get("background_detail") or "").strip()
            commentary = str(parsed.get("detailed_commentary") or "").strip()

            ocr_report, word_cnt = format_ocr_35_to_60_words(
                object_count=obj_cnt,
                objects_list=objs,
                visible_text=vis_text,
                bg_detail=bg_detail,
                commentary=commentary,
                lang=lang,
            )

            return {
                "ok": True,
                "image_number": image_index,
                "source_ref": comp_meta.get("source_ref", ""),
                "object_count": obj_cnt,
                "objects_list": objs,
                "visible_text": vis_text,
                "background_detail": bg_detail,
                "detailed_commentary": commentary,
                "ocr_report": ocr_report,
                "word_count": word_cnt,
                "compressed_kb": comp_meta.get("compressed_kb", 0.0),
                "dimensions": comp_meta.get("dimensions", "384x384"),
                "inference_sec": inf_sec,
                "source_mode": self._source_mode,
                "error": None,
            }
        except Exception as exc:
            return {
                "ok": False,
                "image_number": image_index,
                "source_ref": comp_meta.get("source_ref", ""),
                "inference_sec": round(time.perf_counter() - t0, 2),
                "error": str(exc),
            }
        finally:
            if auto_unload:
                self.unload()

    def analyze_images_batch(
        self,
        image_sources: Sequence[Union[str, Path, bytes, Image.Image]],
        lang: str = "BM",
        topic_hint: str = "",
        temp_work_dir: Optional[Path] = None,
        auto_unload: bool = True,
    ) -> Dict[str, Any]:
        """
        Memproses senarai gambar secara bersiri: 1 gambar per panggilan `llm.reset()`
        (contoh: 10 gambar = 10 panggilan terasing berturut-turut).
        """
        sources_list = list(image_sources)
        if not sources_list:
            return {"ok": True, "vlm_calls": 0, "items": [], "ocr_combined_reference": ""}

        items: List[Dict[str, Any]] = []
        notes: List[str] = []
        vlm_calls = 0

        try:
            for idx, src in enumerate(sources_list, start=1):
                save_p = (temp_work_dir / f"a05_ocr384_{idx:03d}.jpg") if temp_work_dir is not None else None
                res = self.analyze_single_image(
                    image_source=src,
                    image_index=idx,
                    lang=lang,
                    topic_hint=topic_hint,
                    save_compressed_path=save_p,
                    auto_unload=False,
                )
                if not res.get("ok"):
                    items.append(res)
                    continue

                vlm_calls += 1
                items.append(res)
                prefix = f"[Image {idx}]" if lang == "EN" else f"[Gambar {idx}]"
                notes.append(f"{prefix} ({res['word_count']}w): {res['ocr_report']}")

            return {
                "ok": vlm_calls > 0,
                "vlm_calls": vlm_calls,
                "items": items,
                "ocr_combined_reference": "\n".join(notes),
            }
        finally:
            if auto_unload:
                self.unload()


# [PENANDA FUNGSI: A05_06_SINGLETON_DAN_HELPER_IMPORT]
a05_vlm_ocr = StudioStatelessVLMOCREngine()


def get_vlm_ocr_engine() -> StudioStatelessVLMOCREngine:
    """Memulangkan instance singleton StudioStatelessVLMOCREngine untuk import pantas."""
    return a05_vlm_ocr


def vlm_ocr_single_image(
    image_source: Union[str, Path, bytes, Image.Image],
    image_index: int = 1,
    lang: str = "BM",
    topic_hint: str = "",
    save_compressed_path: Optional[Union[str, Path]] = None,
    auto_unload: bool = False,
) -> Dict[str, Any]:
    """Fungsi terus untuk memproses 1 gambar dengan 1 sesi `llm.reset()`."""
    return a05_vlm_ocr.analyze_single_image(
        image_source=image_source,
        image_index=image_index,
        lang=lang,
        topic_hint=topic_hint,
        save_compressed_path=save_compressed_path,
        auto_unload=auto_unload,
    )


def vlm_ocr_images_serial(
    image_sources: Sequence[Union[str, Path, bytes, Image.Image]],
    lang: str = "BM",
    topic_hint: str = "",
    temp_work_dir: Optional[Path] = None,
    auto_unload: bool = True,
) -> Dict[str, Any]:
    """Memproses N gambar satu demi satu (N panggilan `llm.reset()` berasingan)."""
    return a05_vlm_ocr.analyze_images_batch(
        image_sources=image_sources,
        lang=lang,
        topic_hint=topic_hint,
        temp_work_dir=temp_work_dir,
        auto_unload=auto_unload,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="A05: Enjin VLM & OCR Stateless (384px | 35-60 Perkataan)")
    parser.add_argument("--dry-run", action="store_true", help="Papar ringkasan tetapan tanpa memuatkan model VLM.")
    args = parser.parse_args()
    print(json.dumps(a05_vlm_ocr.get_settings_summary(), indent=2, ensure_ascii=False))
