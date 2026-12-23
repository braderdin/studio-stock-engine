#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE - ENJIN VLM OCR & AUDIT KUALITI IMEJ (F03)
# LOKASI: /home/braderdin/studio-stock-engine/core_mini_engine/F03_hf_qwen35_vlm_auditor.py
# MODEL : Qwen3.5-4B-UD-Q4_K_XL.gguf + Projektor mmproj-F16.gguf (braderdin007/mini-engine)
# API   : /vlm_chat (Maksimum 15 panggilan serentak + Auto-Queue & Auto-Unload)
#
# NOTA PENTING RUJUKAN README RASMI QWEN3.5-4B-GGUF & PROJEKTOR F16 (2026-12-23):
# [1] PROJEKTOR VISUAL (mmproj-F16.gguf): Pengekod imej F16 ketepatan penuh (unified
#     early-fusion VLM) untuk OCR tajam, kiraan objek & pemahaman susun atur.
# [2] FORMAT IMEJ LOSSLESS: Guna PNG/WEBP (BUKAN JPEG) pada 384px (lalai pantas) atau
#     512px (OCR jelas). Ujian live 512px PNG: 5/5 OK, RAM 16.11-16.13 GiB (3.6x ringan
#     daripada D16), warna semula jadi sangat tepat & 4/5 OCR tepat 100%.
# [3] SAMPLING OCR OPTIMUM: repeat_penalty=1.0 (benar teks berulang seperti 'Ho Ho Ho!'),
#     presence_penalty=0.0 (sifar language mixing), top_k=20, top_p=0.80.
# [4] PENGGUNAAN TERBAIK: Audit pantas stok gambar, warna latar semula jadi & OCR ringan.
#     Untuk grid objek padat / teks halus kritikal sifar halusinasi -> guna D16 (Qwen4).
#
# FUNGSI TERAS:
# 1. `analyze_single_image()`     : Laporan OCR & latar belakang atau `custom_prompt`.
# 2. `audit_stock_image_quality()`: Audit komersial stok (artifak, anatomi, tera air).
# 3. Pulangkan blok `usage` & `meta` seragam gaya F30/F31 tanpa menulis ke `.db`.
# ==============================================================================

from __future__ import annotations

import argparse
import base64
import io
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from PIL import Image, ImageFilter, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core_mini_engine.F01_hf_mini_space_guard import get_mini_space_guard
from core_mini_engine.F02_hf_qwen35_llm_engine import build_f30_usage_meta_q35

# [PENANDA FUNGSI: F03_01_TETAPAN_LALAI_VLM_QWEN35]
VLM_MODEL_FILENAME = "Qwen3.5-4B-UD-Q4_K_XL.gguf"
VLM_MMPROJ_FILENAME = "mmproj-F16.gguf"
VLM_API_ENDPOINT = "/vlm_chat"

DEFAULT_N_CTX: int = 8192
DEFAULT_MAX_TOKENS: int = 2500
DEFAULT_IMAGE_DIM_PX: int = 384
MAX_IMAGE_DIM_PX: int = 512

_THINK_BLOCK_RE = re.compile(r"<think>[\s\S]*?(?:</think>|$)", flags=re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", flags=re.IGNORECASE | re.MULTILINE)


# [PENANDA FUNGSI: F03_02_PEMPROSESAN_IMEJ_DAN_PEMBERSIH_TEKS]
def _prepare_vlm_image_b64(
    image_source: Union[str, Path, bytes, Image.Image],
    max_dim_px: int = DEFAULT_IMAGE_DIM_PX,
    image_format: str = "PNG",
    webp_quality: int = 95,
) -> Dict[str, Any]:
    """Menyelaras dimensi imej (384px/512px), menajamkan teks halus & menukar ke data URI PNG/WEBP lossless."""
    cap_dim = max(128, min(MAX_IMAGE_DIM_PX, int(max_dim_px)))

    if isinstance(image_source, Image.Image):
        im_orig = image_source.copy()
    elif isinstance(image_source, bytes):
        im_orig = Image.open(io.BytesIO(image_source))
    else:
        src_str = str(image_source).strip()
        if src_str.startswith("data:image/") and "," in src_str[:80]:
            raw = base64.b64decode(src_str.split(",", 1)[1])
            im_orig = Image.open(io.BytesIO(raw))
        else:
            p = Path(src_str)
            if not p.exists() or not p.is_file():
                raise FileNotFoundError(f"Fail imej VLM tidak ditemui: {p}")
            im_orig = Image.open(p)

    with im_orig:
        rgb = im_orig.convert("RGB")
        orig_w, orig_h = rgb.size
        if max(orig_w, orig_h) > cap_dim:
            rgb.thumbnail((cap_dim, cap_dim), Image.Resampling.LANCZOS)
        # Tingkatkan kontras dan ketajaman (corak A05) supaya tulisan/watermark kecil jelas dibaca OCR
        rgb = ImageOps.autocontrast(rgb, cutoff=1)
        rgb = rgb.filter(ImageFilter.UnsharpMask(radius=1.0, percent=120, threshold=2))
        new_w, new_h = rgb.size
        buf = io.BytesIO()
        fmt = "WEBP" if str(image_format).upper() == "WEBP" else "PNG"
        if fmt == "WEBP":
            rgb.save(buf, format="WEBP", quality=int(webp_quality), lossless=True, method=4)
            mime = "image/webp"
        else:
            rgb.save(buf, format="PNG", optimize=True)
            mime = "image/png"
        raw_bytes_out = buf.getvalue()

    b64_str = base64.b64encode(raw_bytes_out).decode("ascii")
    return {
        "image_b64": f"data:{mime};base64,{b64_str}",
        "image_format": fmt,
        "orig_dimensions": f"{orig_w}x{orig_h}",
        "dimensions": f"{new_w}x{new_h}",
        "compressed_kb": round(len(raw_bytes_out) / 1024.0, 2),
    }


def _strip_think_and_fences(raw_text: str) -> str:
    txt = _THINK_BLOCK_RE.sub("", str(raw_text or "")).strip()
    return _CODE_FENCE_RE.sub("", txt).strip()


def _parse_json_safe(raw_text: str) -> Optional[Dict[str, Any]]:
    cleaned = _strip_think_and_fences(raw_text)
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass

    i0 = cleaned.find("{")
    i1 = cleaned.rfind("}")
    if i0 != -1 and i1 > i0:
        try:
            obj = json.loads(cleaned[i0 : i1 + 1])
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return None


# [PENANDA FUNGSI: F03_03_KELAS_ENJIN_VLM_AUDITOR_MINI]
class MiniQwen35VLMAuditor:
    """Enjin VLM OCR & Audit Kualiti Stok berasaskan Qwen3.5-4B + mmproj-F16."""

    def __init__(self) -> None:
        self.guard = get_mini_space_guard()
        self.space_id = self.guard.space_id

    def analyze_single_image(
        self,
        *,
        image_source: Union[str, Path, bytes, Image.Image],
        image_index: int = 1,
        total_images: int = 1,
        image_max_dim: int = DEFAULT_IMAGE_DIM_PX,
        image_format: str = "PNG",
        topic_hint: str = "",
        custom_prompt: str = "",
        custom_system_prompt: str = "",
        temperature: float = 0.20,
        max_tokens: int = DEFAULT_MAX_TOKENS,
    ) -> Dict[str, Any]:
        """
        Menganalisis 1 imej secara terasing melalui `/vlm_chat` pada `mini-engine`.
        - Jika `custom_prompt` dibekalkan, memulangkan jawapan terus dalam `text`.
        - Jika kosong, menjana laporan OCR & deskripsi visual English (~38-45 patah perkataan)
          dengan perincian latar belakang penuh tanpa pemotongan.
        """
        t0 = time.perf_counter()
        prep = _prepare_vlm_image_b64(image_source, max_dim_px=image_max_dim, image_format=image_format)
        is_custom = bool(str(custom_prompt or "").strip())

        if is_custom:
            sys_p = str(custom_system_prompt or "").strip()
            usr_p = str(custom_prompt).strip()
        else:
            sys_p = (
                "You are a precise English visual OCR and scene inspector. "
                "Output valid JSON only with keys: "
                "\"object_count\" (int), \"main_objects\" (list of short English strings), "
                "\"visible_text\" (exact English/alphanumeric text seen or \"NONE\"), "
                "\"background_detail\" (full description of background colors, lighting, and setting)."
            )
            hint_line = f" Context hint: {topic_hint.strip()}." if topic_hint.strip() else ""
            usr_p = (
                f"Inspect image [{image_index}/{total_images}].{hint_line} "
                "Extract all visible text accurately, list main objects, and describe the full background without truncating."
            )

        payload: Dict[str, Any] = {
            "prompt": usr_p,
            "system_prompt": sys_p,
            "image_b64": prep["image_b64"],
            "temperature": float(temperature),
            "top_p": 0.80,
            "top_k": 20,
            "presence_penalty": 0.0,
            "repeat_penalty": 1.0,
            "n_ctx": DEFAULT_N_CTX,
            "max_tokens": int(max_tokens),
            "enable_thinking": False,
            "strip_think": False,
            "json_mode": not is_custom,
        }

        raw_res = self.guard.predict_json_endpoint(
            api_name=VLM_API_ENDPOINT,
            payload=payload,
            max_retries=2,
        )
        elapsed_sec = round(time.perf_counter() - t0, 2)

        if not raw_res.get("ok"):
            return {
                "ok": False,
                "space_id": self.space_id,
                "model": f"{VLM_MODEL_FILENAME} + {VLM_MMPROJ_FILENAME}",
                "dimensions": prep["dimensions"],
                "compressed_kb": prep["compressed_kb"],
                "text": "",
                "ocr_report": "",
                "elapsed_sec": elapsed_sec,
                "space_metrics": {},
                "error": raw_res.get("error") or "Ralat panggilan /vlm_chat.",
            }

        raw_srv_txt = str(raw_res.get("text") or "")
        clean_txt = _strip_think_and_fences(raw_srv_txt)
        s_metrics = raw_res.get("metrics") if isinstance(raw_res.get("metrics"), dict) else {}

        if is_custom:
            return {
                "ok": True,
                "space_id": self.space_id,
                "model": f"{VLM_MODEL_FILENAME} + {VLM_MMPROJ_FILENAME}",
                "image_index": image_index,
                "total_images": total_images,
                "dimensions": prep["dimensions"],
                "compressed_kb": prep["compressed_kb"],
                "text": clean_txt,
                "raw_text": raw_srv_txt if not clean_txt else clean_txt,
                "word_count": len(clean_txt.split()),
                "elapsed_sec": elapsed_sec,
                "space_metrics": s_metrics,
                "error": None,
            }

        parsed = _parse_json_safe(clean_txt) or {}
        obj_count = int(parsed.get("object_count") or 0)
        raw_objs = parsed.get("main_objects")
        objs: List[Any] = raw_objs if isinstance(raw_objs, list) else []
        raw_vis = parsed.get("visible_text")
        if isinstance(raw_vis, list):
            vis_items = [str(x).strip() for x in raw_vis if str(x).strip()]
            vis_txt = ", ".join(vis_items) if vis_items else "NONE"
        else:
            vis_txt = str(raw_vis or "NONE").strip()

        bg_detail = str(parsed.get("background_detail") or "").strip()
        bg_clean = re.sub(r"^(?:the\s+)?background(?:\s+is|\s+features)?\s+", "", bg_detail, flags=re.IGNORECASE).strip()

        if objs and bg_detail:
            obj_str = ", ".join(str(x).strip() for x in objs[:6] if str(x).strip())
            cnt = obj_count if obj_count > 0 else len(objs)
            report = (
                f"Detected {cnt} objects ({obj_str}) inside the frame, "
                f"featuring visible text '{vis_txt}', set against {bg_clean.rstrip('.')}."
            )
        else:
            report = clean_txt

        return {
            "ok": True,
            "space_id": self.space_id,
            "model": f"{VLM_MODEL_FILENAME} + {VLM_MMPROJ_FILENAME}",
            "image_index": image_index,
            "total_images": total_images,
            "dimensions": prep["dimensions"],
            "compressed_kb": prep["compressed_kb"],
            "object_count": obj_count if obj_count > 0 else len(objs),
            "main_objects": objs,
            "visible_text": vis_txt,
            "background_color_detail": bg_detail,
            "ocr_report": report,
            "text": report,
            "raw_text": clean_txt,
            "word_count": len(report.split()),
            **build_f30_usage_meta_q35(
                usage=raw_res.get("usage") if isinstance(raw_res.get("usage"), dict) else {},
                metrics=s_metrics,
                elapsed_sec=elapsed_sec,
                model_name=f"{VLM_MODEL_FILENAME} + {VLM_MMPROJ_FILENAME}",
                endpoint=VLM_API_ENDPOINT,
                preset_code="Q35_VLM_OCR",
            ),
            "elapsed_sec": elapsed_sec,
            "space_metrics": s_metrics,
            "error": None,
        }

    def audit_stock_image_quality(
        self,
        *,
        image_source: Union[str, Path, bytes, Image.Image],
        expected_subject: str = "",
        forbid_people: bool = False,
        forbid_text_watermark: bool = True,
        image_max_dim: int = 512,
    ) -> Dict[str, Any]:
        """
        Audit kualiti komersial stok sebelum upscale/terbit:
        Mengesan kecacatan anatomi/artifak, teks/tera air, serta kehadiran manusia jika dilarang.
        """
        subj_note = f"Expected subject: '{expected_subject.strip()}'. " if expected_subject.strip() else ""
        sys_p = (
            "You are a strict commercial stock photography quality auditor (Adobe Stock / Shutterstock standards). "
            "Respond ONLY with valid JSON containing keys: "
            "\"passed\" (bool), \"quality_score\" (int 1-100), \"has_people\" (bool), "
            "\"has_text_or_watermark\" (bool), \"has_artifacts_or_deformity\" (bool), "
            "\"issues\" (list of short English strings), \"summary_en\" (1 concise English sentence)."
        )
        usr_p = (
            f"{subj_note}Inspect this image carefully for commercial stock submission. "
            "Check for distorted anatomy/extra limbs, blurry/muddy regions, unwanted text/watermarks, "
            "and whether any human figure/face appears."
        )

        res = self.analyze_single_image(
            image_source=image_source,
            image_max_dim=image_max_dim,
            custom_prompt=usr_p,
            custom_system_prompt=sys_p,
            temperature=0.15,
            max_tokens=1024,
        )
        if not res.get("ok"):
            return {
                "ok": False,
                "passed": False,
                "error": res.get("error"),
            }

        audit_json = _parse_json_safe(res["text"]) or {}
        has_people = bool(audit_json.get("has_people", False))
        has_txt = bool(audit_json.get("has_text_or_watermark", False))
        has_art = bool(audit_json.get("has_artifacts_or_deformity", False))
        score = int(audit_json.get("quality_score") or 75)
        issues: List[str] = [str(x) for x in (audit_json.get("issues") or []) if str(x).strip()]

        if forbid_people and has_people:
            issues.append("Unexpected human presence detected")
        if forbid_text_watermark and has_txt:
            issues.append("Unwanted text or watermark detected")
        if has_art:
            issues.append("Visual artifacts or structural deformity detected")

        final_passed = bool(audit_json.get("passed", True)) and (score >= 70) and (len(issues) == 0)
        return {
            "ok": True,
            "passed": final_passed,
            "quality_score": score,
            "has_people": has_people,
            "has_text_or_watermark": has_txt,
            "has_artifacts_or_deformity": has_art,
            "issues": issues,
            "summary_en": str(audit_json.get("summary_en") or res["text"]),
            "dimensions": res["dimensions"],
            "elapsed_sec": res["elapsed_sec"],
            "space_metrics": res["space_metrics"],
            "error": None,
        }

    def get_settings_summary(self) -> Dict[str, Any]:
        """Memulangkan ringkasan konfigurasi modul F03."""
        return {
            "module": "F03_hf_qwen35_vlm_auditor",
            "space_id": self.space_id,
            "model_repo": self.guard.vault_repo,
            "vlm_model_file": VLM_MODEL_FILENAME,
            "mmproj_file": VLM_MMPROJ_FILENAME,
            "api_endpoint": VLM_API_ENDPOINT,
            "max_concurrent_server_slots": 15,
            "default_n_ctx": DEFAULT_N_CTX,
            "default_max_tokens": DEFAULT_MAX_TOKENS,
            "default_image_dim_px": DEFAULT_IMAGE_DIM_PX,
            "max_image_dim_px": MAX_IMAGE_DIM_PX,
            "hf_token_configured": bool(self.guard.hf_token),
        }


# [PENANDA FUNGSI: F03_04_SINGLETON_DAN_HELPER_IMPORT]
_DEFAULT_MINI_VLM: Optional[MiniQwen35VLMAuditor] = None


def get_mini_vlm_auditor() -> MiniQwen35VLMAuditor:
    global _DEFAULT_MINI_VLM
    if _DEFAULT_MINI_VLM is None:
        _DEFAULT_MINI_VLM = MiniQwen35VLMAuditor()
    return _DEFAULT_MINI_VLM


def mini_vlm_audit_image(
    image_source: Union[str, Path, bytes, Image.Image],
    expected_subject: str = "",
    forbid_people: bool = False,
    forbid_text_watermark: bool = True,
) -> Dict[str, Any]:
    return get_mini_vlm_auditor().audit_stock_image_quality(
        image_source=image_source,
        expected_subject=expected_subject,
        forbid_people=forbid_people,
        forbid_text_watermark=forbid_text_watermark,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="F03: Enjin VLM OCR & Audit Kualiti Qwen3.5-4B (mini-engine)")
    parser.add_argument("--dry-run", action="store_true", help="Papar ringkasan konfigurasi modul F03.")
    args = parser.parse_args()
    print(json.dumps(get_mini_vlm_auditor().get_settings_summary(), indent=2, ensure_ascii=False))
