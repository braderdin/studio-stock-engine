#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE - MODUL PENGIMPORT UTAMA VLM & OCR HF SPACE (A14)
# LOKASI: /home/braderdin/studio-stock-engine/core/A14_hf_qwen35_vlm_ocr_engine.py
# SPACE : braderdin007/mini-engine (16 vCPU + 98 GB RAM | 10x Concurrent CPU)
# MODEL : Qwen3.5-4B-UD-Q4_K_XL.gguf + mmproj-F16.gguf (Stateless VLM OCR)
#
# RUJUKAN SPESIFIKASI & POLISI INFERENS VLM OCR:
# - Resolusi Imej      : 384px (lalai) atau sehingga maksimum 512px (boleh dipilih
#                        oleh fail pengimport), dengan penajaman kontras & teks
# - Parameter Inferens : temperature=0.20 | top_p=0.88 | repeat_penalty=1.08
# - Konteks & Token    : n_ctx = 16,384 (16K) | max_tokens = 2,500 (boleh dilaras)
# - Mod Penaakulan     : `/no_think` wajib (`enable_thinking=False`)
# - Polisi Sesi Ketat  : 1 Gambar = 1 Panggilan terasing (jika 4 gambar, dipanggil
#                        4 kali berasingan tanpa sejarah imej terdahulu)
# - Output OCR         : Sasaran 40 patah perkataan (julat 38-42 perkataan) merangkumi
#                        bilangan objek, senarai objek, teks penuh dalam gambar,
#                        dan warna latar belakang terperinci
# - Pengesahan Token   : Membaca `SSE_HF_TOKEN` dari `.env.local` (lokal WSL)
#                        atau GitHub Secrets (`os.environ`) di GitHub Actions
# ==============================================================================

import argparse
import base64
import html
import importlib
import inspect
import json
import os
import re
import time
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union, cast

import httpx
from dotenv import dotenv_values
from PIL import Image, ImageFilter, ImageOps

PROJECT_ROOT = Path("/home/braderdin/studio-stock-engine")
DEFAULT_ENV_LOCAL = PROJECT_ROOT / ".env.local"

# [PENANDA FUNGSI: A14_01_TETAPAN_TERAS_HF_VLM_OCR]
DEFAULT_MINI_ENGINE_SPACE_ID: str = "braderdin007/mini-engine"
DEFAULT_MINI_ENGINE_MODEL_REPO: str = "braderdin007/qwen3.5-4b-vlm-gguf"
DEFAULT_MINI_ENGINE_VLM_MODEL: str = "Qwen3.5-4B-UD-Q4_K_XL.gguf"
DEFAULT_MINI_ENGINE_MMPROJ: str = "mmproj-F16.gguf"

A14_DEFAULT_IMAGE_DIM: int = 384
A14_MAX_ALLOWED_IMAGE_DIM: int = 512
A14_MIN_ALLOWED_IMAGE_DIM: int = 256

A14_TEMPERATURE: float = 0.20
A14_TOP_P: float = 0.88
A14_TOP_K: int = 25
A14_REPEAT_PENALTY: float = 1.08
A14_DEFAULT_N_CTX: int = int(os.getenv("SSE_HF_VLM_N_CTX", "16384"))
A14_DEFAULT_MAX_TOKENS: int = int(os.getenv("SSE_HF_VLM_MAX_TOKENS", "2500"))
A14_ENABLE_THINKING: bool = False

A14_TARGET_WORDS: int = 40
A14_MIN_WORDS: int = 38
A14_MAX_WORDS: int = 42

A14_MAX_RETRIES: int = 2
A14_RETRY_BACKOFF_SEC: float = 2.0
A14_QUEUE_WAIT_TIMEOUT_SEC: float = float(os.getenv("SSE_HF_QUEUE_TIMEOUT_SEC", "900.0"))

HTTP_IMAGE_HEADERS: Dict[str, str] = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
    ),
    "Accept": "image/avif,image/webp,image/apng,image/jpeg,image/png,image/*,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}


def _now_ts() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _log_step(tag: str, message: str) -> None:
    print(f"[{_now_ts()}] [{tag}] {message}", flush=True)


def _read_local_env_fallback(env_path: Path = DEFAULT_ENV_LOCAL) -> Dict[str, str]:
    """Membaca .env.local secara ringan tanpa mengubah os.environ global."""
    if not env_path.exists():
        return {}
    raw = dotenv_values(env_path)
    return {str(k).strip(): str(v).strip() for k, v in raw.items() if k and v is not None}


def _get_env_or_local(key: str, env_cache: Dict[str, str], default: str = "") -> str:
    val = os.getenv(key, "").strip()
    if val:
        return val
    return env_cache.get(key, default).strip()


def resolve_hf_space_credentials(env_path: Path = DEFAULT_ENV_LOCAL) -> Tuple[str, str, str]:
    """
    Mengesan `space_id`, `hf_token`, dan sumber token (`GITHUB_SECRET` vs `ENV_LOCAL`).
    """
    env_cache = _read_local_env_fallback(env_path)
    space_id = _get_env_or_local("SSE_MINI_ENGINE_SPACE_ID", env_cache, DEFAULT_MINI_ENGINE_SPACE_ID)

    is_gh = os.getenv("GITHUB_ACTIONS", "").lower() == "true"
    for key_name in ("SSE_HF_TOKEN", "HF_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        env_val = os.getenv(key_name, "").strip()
        if env_val:
            src_label = f"GITHUB_SECRET:{key_name}" if is_gh else f"OS_ENV:{key_name}"
            return space_id, env_val, src_label

    for key_name in ("SSE_HF_TOKEN", "HF_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        local_val = env_cache.get(key_name, "").strip()
        if local_val:
            return space_id, local_val, f"ENV_LOCAL:{key_name}"

    return space_id, "", "MISSING_TOKEN"


# [PENANDA FUNGSI: A14_02_PEMAMPAT_DAN_PENAJAM_IMEJ_384_512PX]
def normalize_and_sharpen_image(
    source: Union[str, Path, bytes, Image.Image],
    image_max_dim: int = A14_DEFAULT_IMAGE_DIM,
    save_path: Optional[Union[str, Path]] = None,
) -> Tuple[bool, Dict[str, Any]]:
    """
    Mengecilkan gambar kepada `384px` (lalai) atau sehingga maksimum `512px`,
    menajamkan kontras & teks kecil, dan memampatkan JPEG ringan untuk VLM OCR.
    """
    try:
        eff_dim = min(A14_MAX_ALLOWED_IMAGE_DIM, max(A14_MIN_ALLOWED_IMAGE_DIM, int(image_max_dim)))
        target_bytes = 24 * 1024 if eff_dim <= 384 else 48 * 1024
        hard_max_bytes = 36 * 1024 if eff_dim <= 384 else 72 * 1024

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
        img.thumbnail((eff_dim, eff_dim), Image.Resampling.LANCZOS)

        # Tingkatkan kontras dan ketajaman supaya tulisan/nombor kecil jelas dibaca OCR
        img = ImageOps.autocontrast(img, cutoff=1)
        img = img.filter(ImageFilter.UnsharpMask(radius=1.0, percent=120, threshold=2))

        quality = 80
        best_buf: Optional[bytes] = None
        while True:
            buf = BytesIO()
            img.save(buf, format="JPEG", quality=quality, optimize=True)
            data = buf.getvalue()
            best_buf = data
            if len(data) <= target_bytes:
                break
            if quality > 26:
                quality -= 8
            else:
                nw = max(160, int(img.width * 0.85))
                nh = max(160, int(img.height * 0.85))
                if nw == img.width and nh == img.height:
                    break
                img = img.resize((nw, nh), Image.Resampling.LANCZOS)
                quality = 60

        if not best_buf or len(best_buf) >= hard_max_bytes:
            return False, {"error": f"Gagal memampatkan imej {eff_dim}px di bawah had saiz selamat."}

        saved_to = ""
        if save_path is not None:
            out_p = Path(save_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_bytes(best_buf)
            saved_to = str(out_p)

        b64_raw = base64.b64encode(best_buf).decode("ascii")
        return True, {
            "source_ref": source_label,
            "saved_path": saved_to,
            "requested_max_dim": eff_dim,
            "raw_kb": round(raw_size / 1024.0, 2) if raw_size > 0 else 0.0,
            "compressed_bytes": len(best_buf),
            "compressed_kb": round(len(best_buf) / 1024.0, 2),
            "dimensions": f"{img.width}x{img.height}",
            "quality": quality,
            "image_b64": b64_raw,
            "data_url": f"data:image/jpeg;base64,{b64_raw}",
        }
    except Exception as exc:
        return False, {"error": str(exc)}


# [PENANDA FUNGSI: A14_03_PENGHURAI_JSON_DAN_PENYELARAS_40_PERKATAAN]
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
    bg_m = re.search(r'"background_color_detail"\s*:\s*"([^"]*)"', cleaned)
    objs: List[str] = []
    obj_m = re.search(r'"objects_list"\s*:\s*\[([^\]]*)', cleaned)
    if obj_m:
        objs = list(dict.fromkeys(x.strip() for x in re.findall(r'"([^"]+)"', obj_m.group(1)) if x.strip()))[:10]

    return {
        "object_count": int(cnt_m.group(1)) if cnt_m else max(1, len(objs)),
        "objects_list": objs or ["main subject"],
        "visible_text": txt_m.group(1) if txt_m else "no visible text",
        "background_color_detail": bg_m.group(1) if bg_m else "soft natural neutral tones with balanced lighting",
    }


def format_ocr_40_words(
    *,
    object_count: int,
    objects_list: List[str],
    visible_text: str,
    background_color_detail: str,
    lang: str = "EN",
) -> Tuple[str, int]:
    """
    Menyusun laporan OCR Bahasa Inggeris sasaran 40 patah perkataan yang mengekalkan
    keempat-empat elemen wajib secara penuh tanpa memotong teks atau warna latar belakang.
    """
    objs_str = ", ".join(objects_list[:8]) if objects_list else "main subject"

    txt_clean = re.sub(r"\s+", " ", (visible_text or "").strip()).strip('"').strip("'")
    if not txt_clean or txt_clean.lower() in ("none", "tiada", "tiada teks", "n/a", "null"):
        txt_clean = "no visible text"

    bg_clean = re.sub(r"\s+", " ", (background_color_detail or "").strip()).rstrip(".")
    bg_clean = re.sub(
        r"^(the\s+background\s+(?:features|has|shows|is)|background\s+color|background)\s+",
        "",
        bg_clean,
        flags=re.IGNORECASE,
    ).strip()
    if bg_clean:
        bg_clean = bg_clean[0].lower() + bg_clean[1:]
    else:
        bg_clean = "soft natural neutral tones with balanced lighting"

    base_report = (
        f"Detected {object_count} objects ({objs_str}) inside the frame, "
        f"featuring visible text '{txt_clean}', set against a detailed background of {bg_clean}."
    )
    fillers = [
        "Subject", "positions,", "surface", "textures,", "edge",
        "contrast,", "and", "ambient", "color", "gradients",
        "appear", "distinct,", "sharp,", "and", "visually",
        "balanced", "across", "the", "entire", "scene.",
    ]

    words = base_report.split()
    if len(words) < A14_TARGET_WORDS:
        needed = A14_TARGET_WORDS - len(words)
        added = fillers[:needed]
        if added:
            added[-1] = added[-1].rstrip(",;:-")
            if not added[-1].endswith("."):
                added[-1] += "."
            words.extend(added)

    final_report = " ".join(words)
    return final_report, len(words)


# [PENANDA FUNGSI: A14_04_KELAS_ENJIN_HF_VLM_OCR_STATELESS]
class StudioHFQwen35VLMOCREngine:
    """
    Enjin pengimport utama A14 untuk pemeriksaan VLM & OCR menggunakan
    Qwen3.5-4B-UD-Q4_K_XL + mmproj-F16 di atas `braderdin007/mini-engine`.
    Polisi Ketat: 1 Gambar = 1 Panggilan terasing (jika 4 gambar, dipanggil 4 kali).
    """

    def __init__(self, env_local_path: Path = DEFAULT_ENV_LOCAL) -> None:
        self.env_local_path = env_local_path
        space_id, hf_token, token_source = resolve_hf_space_credentials(env_local_path)
        self.space_id: str = space_id
        self.hf_token: str = hf_token
        self.token_source: str = token_source
        self._total_images_processed: int = 0

    def get_settings_summary(self) -> Dict[str, Any]:
        """Memulangkan ringkasan konfigurasi aktif untuk rujukan enjin & dry-run."""
        return {
            "module": "A14_hf_qwen35_vlm_ocr_engine",
            "space_id": self.space_id,
            "model_repo": DEFAULT_MINI_ENGINE_MODEL_REPO,
            "vlm_model_file": DEFAULT_MINI_ENGINE_VLM_MODEL,
            "mmproj_file": DEFAULT_MINI_ENGINE_MMPROJ,
            "api_endpoint": "/vlm_chat",
            "default_n_ctx": A14_DEFAULT_N_CTX,
            "default_max_tokens": A14_DEFAULT_MAX_TOKENS,
            "temperature": A14_TEMPERATURE,
            "top_p": A14_TOP_P,
            "repeat_penalty": A14_REPEAT_PENALTY,
            "enable_thinking": A14_ENABLE_THINKING,
            "default_image_dim_px": A14_DEFAULT_IMAGE_DIM,
            "max_image_dim_px": A14_MAX_ALLOWED_IMAGE_DIM,
            "ocr_target_words": A14_TARGET_WORDS,
            "ocr_word_range": f"{A14_MIN_WORDS}-{A14_MAX_WORDS}",
            "images_per_process": 1,
            "hf_token_configured": bool(self.hf_token),
            "hf_token_source": self.token_source,
        }

    def create_space_client(self) -> Any:
        """Membina klien Gradio yang disahkan menggunakan `SSE_HF_TOKEN`."""
        if not self.hf_token:
            raise RuntimeError(
                "SSE_HF_TOKEN tidak ditemui dalam .env.local atau GitHub Secrets. "
                "Sila pastikan SSE_HF_TOKEN dikonfigurasikan sebelum memanggil braderdin007/mini-engine."
            )
        gc_mod: Any = importlib.import_module("gradio_client")
        Client: Any = getattr(gc_mod, "Client")
        sig = inspect.signature(Client.__init__).parameters
        kw: Dict[str, Any] = {}
        if "httpx_kwargs" in sig:
            kw["httpx_kwargs"] = {"timeout": A14_QUEUE_WAIT_TIMEOUT_SEC}
        if "token" in sig:
            return Client(self.space_id, token=self.hf_token, **kw)
        if "hf_token" in sig:
            return Client(self.space_id, hf_token=self.hf_token, **kw)
        return Client(self.space_id, **kw)

    def check_space_health(self) -> Dict[str, Any]:
        """Menyemak kesihatan nod HF Space `braderdin007/mini-engine`."""
        t0 = time.perf_counter()
        _log_step("A14-HEALTH", f"Menyemak status HF Space {self.space_id}...")
        try:
            client = self.create_space_client()
            raw = client.predict(api_name="/health")
            if isinstance(raw, str):
                try:
                    raw = json.loads(raw)
                except Exception:
                    pass
            elapsed = round(time.perf_counter() - t0, 2)
            _log_step("A14-HEALTH", f"Selesai semakan kesihatan ({elapsed:.2f}s)")
            return {"ok": True, "space_id": self.space_id, "elapsed_sec": elapsed, "telemetry": raw, "error": None}
        except Exception as exc:
            elapsed = round(time.perf_counter() - t0, 2)
            return {"ok": False, "space_id": self.space_id, "elapsed_sec": elapsed, "telemetry": None, "error": str(exc)}

    def unload_remote_ram(self) -> Dict[str, Any]:
        """Menghantar arahan nyahmuat pekerja melahu dari RAM Space (cache disk kekal)."""
        t0 = time.perf_counter()
        _log_step("A14-UNLOAD", f"Menghantar arahan nyahmuat RAM melahu ke {self.space_id}...")
        try:
            client = self.create_space_client()
            raw = client.predict(api_name="/unload")
            if isinstance(raw, str):
                try:
                    raw = json.loads(raw)
                except Exception:
                    pass
            elapsed = round(time.perf_counter() - t0, 2)
            _log_step("A14-UNLOAD", f"Selesai nyahmuat RAM ({elapsed:.2f}s)")
            return {"ok": True, "space_id": self.space_id, "elapsed_sec": elapsed, "telemetry": raw, "error": None}
        except Exception as exc:
            elapsed = round(time.perf_counter() - t0, 2)
            return {"ok": False, "space_id": self.space_id, "elapsed_sec": elapsed, "telemetry": None, "error": str(exc)}

    def analyze_single_image(
        self,
        image_source: Union[str, Path, bytes, Image.Image],
        image_index: int = 1,
        total_images: int = 1,
        image_max_dim: int = A14_DEFAULT_IMAGE_DIM,
        lang: str = "EN",
        topic_hint: str = "",
        custom_prompt: Optional[str] = None,
        custom_system_prompt: Optional[str] = None,
        n_ctx: int = A14_DEFAULT_N_CTX,
        max_tokens: int = A14_DEFAULT_MAX_TOKENS,
        save_compressed_path: Optional[Union[str, Path]] = None,
    ) -> Dict[str, Any]:
        """
        Memproses tepat 1 gambar sahaja (384px atau sehingga 512px) dalam 1 panggilan
        terasing ke `/vlm_chat` pada `braderdin007/mini-engine`.
        """
        t_total = time.perf_counter()
        step_prefix = f"A14-OCR[{image_index}/{total_images}]"

        # Langkah 1: Penskalaan & penajaman imej (384px atau maks 512px)
        t_s1 = time.perf_counter()
        _log_step(step_prefix, f"Langkah 1/3 :: Memproses & menajamkan imej (sasaran <= {min(512, max(256, int(image_max_dim)))}px)...")

        c_ok, comp_meta = normalize_and_sharpen_image(
            source=image_source,
            image_max_dim=image_max_dim,
            save_path=save_compressed_path,
        )
        s1_sec = round(time.perf_counter() - t_s1, 3)
        if not c_ok:
            total_fail_sec = round(time.perf_counter() - t_total, 2)
            _log_step(step_prefix, f"Langkah 1/3 GAGAL ({s1_sec:.3f}s): {comp_meta.get('error')}")
            return {
                "ok": False,
                "image_number": image_index,
                "elapsed_sec": total_fail_sec,
                "error": str(comp_meta.get("error") or "Gagal memampatkan gambar."),
            }

        _log_step(
            step_prefix,
            f"Langkah 1/3 siap ({s1_sec:.3f}s) | Dimensi={comp_meta['dimensions']} | "
            f"Saiz={comp_meta['compressed_kb']} KB",
        )

        # Langkah 2: Panggilan terasing VLM OCR ke /vlm_chat (/no_think)
        t_s2 = time.perf_counter()
        eff_n_ctx = max(1024, int(n_ctx))
        eff_max_tokens = max(256, int(max_tokens))
        has_custom_prompt = bool(custom_prompt and custom_prompt.strip())

        _log_step(
            step_prefix,
            f"Langkah 2/3 :: Menghantar 1 gambar terasing ke {self.space_id} (/vlm_chat | "
            f"temp={A14_TEMPERATURE} | top_p={A14_TOP_P} | rep={A14_REPEAT_PENALTY} | /no_think | custom={has_custom_prompt})...",
        )

        if has_custom_prompt:
            prompt_text = str(custom_prompt).strip()
            if "/no_think" not in prompt_text.lower():
                prompt_text = f"{prompt_text}\n/no_think"
            sys_text = (custom_system_prompt or "").strip()
            if sys_text and "/no_think" not in sys_text.lower():
                sys_text = f"/no_think\n{sys_text}"
        else:
            hint_line = f"Topic Context: {topic_hint.strip()[:240]}\n" if topic_hint.strip() else ""
            prompt_text = (
                "You are a precision OCR and visual object inspector.\n"
                f"{hint_line}"
                "Inspect ONLY this single image and return strict valid JSON in English with these exact 4 keys:\n"
                "- object_count (integer: exact total count of distinct visible objects in the image)\n"
                "- objects_list (list of 2 to 8 concrete object names in English visible in the image)\n"
                "- visible_text (COMPLETE exact readable text, numbers, labels, signs, or watermarks inside the image without truncation; 'no visible text' if none)\n"
                "- background_color_detail (detailed description in English of background colors, color gradients, and lighting in 8 to 14 words)\n"
                "/no_think\nOutput strict valid JSON only without thinking or markdown fences."
            )
            sys_text = (
                (custom_system_prompt or "").strip()
                or "/no_think\nYou are a factual English OCR & visual extractor. Output strict valid JSON only without thinking."
            )

        payload_dict: Dict[str, Any] = {
            "mode": "VLM",
            "system_prompt": sys_text,
            "prompt": prompt_text,
            "image_b64": comp_meta["data_url"],
            "temperature": A14_TEMPERATURE,
            "top_p": A14_TOP_P,
            "top_k": A14_TOP_K,
            "repeat_penalty": A14_REPEAT_PENALTY,
            "n_ctx": eff_n_ctx,
            "max_tokens": eff_max_tokens,
            "enable_thinking": False,
            "strip_think": True,
            "json_mode": not has_custom_prompt,
        }
        payload_json = json.dumps(payload_dict, ensure_ascii=False)

        last_err: Optional[str] = None
        raw_result: Any = None
        for attempt in range(1, A14_MAX_RETRIES + 2):
            try:
                client = self.create_space_client()
                raw_result = client.predict(payload_json, api_name="/vlm_chat")
                if isinstance(raw_result, str):
                    try:
                        raw_result = json.loads(raw_result)
                    except Exception:
                        pass
                if isinstance(raw_result, dict) and raw_result.get("ok") is True:
                    last_err = None
                    break
                last_err = (
                    str(raw_result.get("error"))
                    if isinstance(raw_result, dict)
                    else f"Respons VLM tidak sah daripada Space: {str(raw_result)[:300]}"
                )
            except Exception as exc:
                last_err = str(exc)

            if attempt <= A14_MAX_RETRIES:
                _log_step(step_prefix, f"Percubaan {attempt} gagal ({last_err}); mencuba semula dalam {A14_RETRY_BACKOFF_SEC}s...")
                time.sleep(A14_RETRY_BACKOFF_SEC * attempt)

        s2_sec = round(time.perf_counter() - t_s2, 2)
        if last_err is not None or not isinstance(raw_result, dict):
            total_fail_sec = round(time.perf_counter() - t_total, 2)
            _log_step(step_prefix, f"Langkah 2/3 GAGAL ({s2_sec:.2f}s | jumlah {total_fail_sec:.2f}s): {last_err}")
            return {
                "ok": False,
                "image_number": image_index,
                "source_ref": comp_meta.get("source_ref", ""),
                "elapsed_sec": total_fail_sec,
                "space_id": self.space_id,
                "error": last_err or "Ralat tidak diketahui semasa inferens HF Space VLM OCR.",
            }

        space_metrics = cast(Dict[str, Any], raw_result.get("metrics") or {})
        _log_step(
            step_prefix,
            f"Langkah 2/3 siap ({s2_sec:.2f}s) | Space slot={space_metrics.get('slot_id')} | "
            f"queue_wait={space_metrics.get('queue_wait_sec', 0.0)}s | infer={space_metrics.get('infer_sec', 0.0)}s",
        )

        # Langkah 3: Menghurai JSON & menyusun laporan OCR English 40 patah perkataan
        t_s3 = time.perf_counter()
        _log_step(step_prefix, "Langkah 3/3 :: Menyusun laporan OCR English 40 patah perkataan...")

        raw_out = str(raw_result.get("text") or "")
        cleaned = re.sub(r"<think>[\s\S]*?(?:</think>|$)", "", raw_out, flags=re.IGNORECASE)
        cleaned = re.sub(r"```json\s*|```\s*", "", cleaned).strip()

        parsed = _parse_ocr_json(cleaned)
        objs_raw = parsed.get("objects_list")
        if isinstance(objs_raw, list):
            objs = [str(x).strip() for x in objs_raw if str(x).strip()][:8]
        elif isinstance(objs_raw, str):
            objs = [x.strip() for x in objs_raw.split(",") if x.strip()][:8]
        else:
            objs = ["main subject"]

        try:
            obj_cnt = max(1, int(parsed.get("object_count") or len(objs)))
        except Exception:
            obj_cnt = max(1, len(objs))

        vis_text = str(parsed.get("visible_text") or "no visible text").strip() or "no visible text"
        bg_color_detail = str(parsed.get("background_color_detail") or "").strip()

        if has_custom_prompt:
            ocr_report = cleaned
            word_cnt = len(cleaned.split())
        else:
            ocr_report, word_cnt = format_ocr_40_words(
                object_count=obj_cnt,
                objects_list=objs,
                visible_text=vis_text,
                background_color_detail=bg_color_detail,
                lang="EN",
            )

        self._total_images_processed += 1
        s3_sec = round(time.perf_counter() - t_s3, 3)
        total_sec = round(time.perf_counter() - t_total, 2)

        _log_step(
            step_prefix,
            f"Langkah 3/3 siap ({s3_sec:.3f}s) | Selesai keseluruhan dalam {total_sec:.2f}s | "
            f"Objek={obj_cnt} | Perkataan={word_cnt}w",
        )

        return {
            "ok": True,
            "image_number": image_index,
            "source_ref": comp_meta.get("source_ref", ""),
            "object_count": obj_cnt,
            "objects_list": objs,
            "visible_text": vis_text,
            "background_color_detail": bg_color_detail,
            "text": cleaned,
            "raw_text": raw_out,
            "ocr_report": ocr_report,
            "word_count": word_cnt,
            "compressed_kb": comp_meta.get("compressed_kb", 0.0),
            "dimensions": comp_meta.get("dimensions", f"{comp_meta['requested_max_dim']}x{comp_meta['requested_max_dim']}"),
            "step_timings_sec": {
                "step1_image_prep": s1_sec,
                "step2_hf_space_vlm": s2_sec,
                "step3_format_ocr": s3_sec,
                "total": total_sec,
            },
            "inference_sec": s2_sec,
            "elapsed_sec": total_sec,
            "space_id": self.space_id,
            "space_metrics": space_metrics,
            "error": None,
        }

    def analyze_images_batch(
        self,
        image_sources: Sequence[Union[str, Path, bytes, Image.Image]],
        image_max_dim: int = A14_DEFAULT_IMAGE_DIM,
        lang: str = "EN",
        topic_hint: str = "",
        custom_prompt: Optional[str] = None,
        custom_system_prompt: Optional[str] = None,
        n_ctx: int = A14_DEFAULT_N_CTX,
        max_tokens: int = A14_DEFAULT_MAX_TOKENS,
        temp_work_dir: Optional[Path] = None,
    ) -> Dict[str, Any]:
        """
        Memproses senarai gambar secara terasing 1 gambar per panggilan:
        jika terdapat 4 gambar, fungsi ini membuat 4 panggilan terasing berturut-turut.
        """
        sources_list = list(image_sources)
        total_imgs = len(sources_list)
        if total_imgs == 0:
            return {"ok": True, "vlm_calls": 0, "items": [], "ocr_combined_reference": "", "total_elapsed_sec": 0.0}

        t_batch = time.perf_counter()
        _log_step("A14-BATCH", f"Memulakan pemprosesan OCR untuk {total_imgs} gambar (1 gambar per panggilan terasing)...")

        items: List[Dict[str, Any]] = []
        notes: List[str] = []
        vlm_calls = 0

        for idx, src in enumerate(sources_list, start=1):
            save_p = (temp_work_dir / f"a14_ocr_{idx:03d}.jpg") if temp_work_dir is not None else None
            res = self.analyze_single_image(
                image_source=src,
                image_index=idx,
                total_images=total_imgs,
                image_max_dim=image_max_dim,
                lang="EN",
                topic_hint=topic_hint,
                custom_prompt=custom_prompt,
                custom_system_prompt=custom_system_prompt,
                n_ctx=n_ctx,
                max_tokens=max_tokens,
                save_compressed_path=save_p,
            )
            items.append(res)
            if res.get("ok"):
                vlm_calls += 1
                notes.append(f"[Image {idx}] ({res['word_count']}w): {res['ocr_report']}")

        batch_sec = round(time.perf_counter() - t_batch, 2)
        _log_step("A14-BATCH", f"Selesai kelompok {vlm_calls}/{total_imgs} gambar dalam {batch_sec:.2f}s.")

        return {
            "ok": vlm_calls > 0,
            "vlm_calls": vlm_calls,
            "total_images": total_imgs,
            "items": items,
            "ocr_combined_reference": "\n".join(notes),
            "total_elapsed_sec": batch_sec,
        }


# [PENANDA FUNGSI: A14_05_SINGLETON_DAN_HELPER_IMPORT]
a14_hf_vlm_ocr = StudioHFQwen35VLMOCREngine()


def get_hf_vlm_ocr_engine() -> StudioHFQwen35VLMOCREngine:
    """Memulangkan instance singleton StudioHFQwen35VLMOCREngine untuk import utama."""
    return a14_hf_vlm_ocr


def get_vlm_ocr_engine() -> StudioHFQwen35VLMOCREngine:
    """Alias serasi A05 untuk memudahkan pertukaran terus pada fail enjin pengimport."""
    return a14_hf_vlm_ocr


def hf_vlm_ocr_single_image(
    image_source: Union[str, Path, bytes, Image.Image],
    image_index: int = 1,
    total_images: int = 1,
    image_max_dim: int = A14_DEFAULT_IMAGE_DIM,
    lang: str = "EN",
    topic_hint: str = "",
    custom_prompt: Optional[str] = None,
    custom_system_prompt: Optional[str] = None,
    n_ctx: int = A14_DEFAULT_N_CTX,
    max_tokens: int = A14_DEFAULT_MAX_TOKENS,
    save_compressed_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Fungsi terus untuk memproses 1 gambar sahaja dalam 1 panggilan terasing."""
    return a14_hf_vlm_ocr.analyze_single_image(
        image_source=image_source,
        image_index=image_index,
        total_images=total_images,
        image_max_dim=image_max_dim,
        lang=lang,
        topic_hint=topic_hint,
        custom_prompt=custom_prompt,
        custom_system_prompt=custom_system_prompt,
        n_ctx=n_ctx,
        max_tokens=max_tokens,
        save_compressed_path=save_compressed_path,
    )


def hf_vlm_ocr_images_serial(
    image_sources: Sequence[Union[str, Path, bytes, Image.Image]],
    image_max_dim: int = A14_DEFAULT_IMAGE_DIM,
    lang: str = "EN",
    topic_hint: str = "",
    custom_prompt: Optional[str] = None,
    custom_system_prompt: Optional[str] = None,
    n_ctx: int = A14_DEFAULT_N_CTX,
    max_tokens: int = A14_DEFAULT_MAX_TOKENS,
    temp_work_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Memproses N gambar satu demi satu (N panggilan terasing berasingan)."""
    return a14_hf_vlm_ocr.analyze_images_batch(
        image_sources=image_sources,
        image_max_dim=image_max_dim,
        lang=lang,
        topic_hint=topic_hint,
        custom_prompt=custom_prompt,
        custom_system_prompt=custom_system_prompt,
        n_ctx=n_ctx,
        max_tokens=max_tokens,
        temp_work_dir=temp_work_dir,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="A14: Enjin Pengimport Utama VLM & OCR HF Space (384/512px | 40 Perkataan)")
    parser.add_argument("--dry-run", action="store_true", help="Papar ringkasan tetapan & pengesahan token tanpa memanggil API.")
    parser.add_argument("--health", action="store_true", help="Semak status sambungan langsung ke braderdin007/mini-engine.")
    args = parser.parse_args()
    if args.health:
        print(json.dumps(a14_hf_vlm_ocr.check_space_health(), indent=2, ensure_ascii=False))
    else:
        print(json.dumps(a14_hf_vlm_ocr.get_settings_summary(), indent=2, ensure_ascii=False))
