#!/usr/bin/env python3
# ==============================================================================
# PROJEK: STUDIO-STOCK-ENGINE - ENJIN VLM OCR & AUDIT KUALITI IMEJ QWEN4 (D16)
# LOKASI: /home/braderdin/studio-stock-engine/core_qwen_turbo/D16_qwen4_35b_a3b_vlm_auditor.py
# MODEL : Qwen4-35B-A3B-UD-Q4_K_M + mmproj-BF16 + Engram Q8_0 + Standalone MTP Q8_0 (-md)
# SPACE : braderdin007/qwen-turbo-engine (16 vCPU, 96.86 GiB RAM, ZeroGPU disabled)
# API   : /vlm_chat (10 slot selari, 262K total ctx / ~26K per slot, PNG/WEBP lossless)
#
# NOTA PENTING RUJUKAN 3 README RASMI & BENCHMARK LIVE (2026-12-23):
# [1] PRESET SAMPLING: Diimport terus dari D15 (presence_penalty telah dilaras rendah
#     0.0 - 0.5 mengikut amaran README rasmi bagi elak language mixing & halusinasi).
# [2] RESOLUSI LOSSLESS: Gunakan PNG/WEBP (elak JPEG) untuk OCR tajam:
#     - FAST_384 (384px)     : Imbasan pantas tanpa teks.
#     - BALANCED_512 (512px) : Audit pukal 10x serentak (disahkan 10/10 OCR tepat!).
#     - OCR_768 (768px)      : Lalai untuk teks kecil & kiraan objek padat (24/24 tepat).
#     - ULTRA_1280 (1280px)  : Teks sangat halus / dokumen / jadual padat.
# [3] WARNA SEMULA JADI: Tetapkan enhance_ocr=False bila menilai tona latar/warna asal
#     (autocontrast boleh mencerahkan latar krim/ivory ke putih terang).
# [4] MTP Q8_0 (-md) + draft-n-max 3: Aktif di pelayan untuk pecutan OCR/JSON berpola tinggi.
# ==============================================================================

from __future__ import annotations

import argparse
import base64
import io
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from PIL import Image, ImageFilter, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core_qwen_turbo.D15_qwen4_35b_a3b_llm_engine import (
    DEFAULT_N_CTX,
    DEFAULT_SPACE_ID,
    MAX_CONCURRENT_SERVER_SLOTS,
    SAMPLING_PRESETS,
    QwenTurboSpaceClient,
    build_usage_and_meta,
    extract_thinking_and_clean_text,
    get_qwen_turbo_client,
    parse_clean_json_payload,
    resolve_sampling_config,
    summarize_timings,
)

# [PENANDA FUNGSI: D16_01_TETAPAN_LALAI_VLM_QWEN4]
VLM_MODEL_FILENAME = "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
VLM_MMPROJ_FILENAME = "UD-Q4_K_M/mmproj-BF16.gguf"
VLM_API_ENDPOINT = "/vlm_chat"

DEFAULT_MAX_TOKENS: int = 4096
DEFAULT_IMAGE_DIM_PX: int = 768
MAX_IMAGE_DIM_PX: int = 1280

IMAGE_DIM_PRESETS: Dict[str, int] = {
    "FAST_384": 384,       # Tanpa teks / imbasan pantas
    "BALANCED_512": 512,   # Audit umum & objek sederhana
    "OCR_768": 768,        # Bacaan teks jelas & objek terperinci (lalai)
    "ULTRA_1280": 1280,    # Teks sangat halus / grafik padat
}


# [PENANDA FUNGSI: D16_02_PEMPROSESAN_IMEJ_VLM_PINTAR]
def _prepare_vlm_image_b64(
    image_source: Union[str, Path, bytes, Image.Image],
    *,
    max_dim_px: int = DEFAULT_IMAGE_DIM_PX,
    image_format: str = "PNG",
    webp_quality: int = 95,
    enhance_ocr: bool = True,
) -> Dict[str, Any]:
    """Menyelaras dimensi imej, penajaman OCR pilihan, dan tukar ke data URI PNG/WEBP lossless."""
    cap_dim = max(256, min(MAX_IMAGE_DIM_PX, int(max_dim_px)))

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
        if enhance_ocr:
            rgb = ImageOps.autocontrast(rgb, cutoff=1)
            rgb = rgb.filter(ImageFilter.UnsharpMask(radius=1.0, percent=115, threshold=2))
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
        "enhance_ocr": bool(enhance_ocr),
    }


# [PENANDA FUNGSI: D16_03_KELAS_ENJIN_VLM_AUDITOR_QWEN4]
class Qwen4VLMAuditor:
    """Enjin VLM OCR & Audit Kualiti Stok berasaskan Qwen4-35B-A3B + mmproj-BF16."""

    def __init__(self, space_id: str = DEFAULT_SPACE_ID) -> None:
        self.client = get_qwen_turbo_client() if space_id == DEFAULT_SPACE_ID else QwenTurboSpaceClient(space_id)
        self.space_id = self.client.space_id

    def analyze_single_image(
        self,
        *,
        image_source: Union[str, Path, bytes, Image.Image],
        image_index: int = 1,
        total_images: int = 1,
        image_max_dim: Optional[int] = None,
        dim_preset: str = "OCR_768",
        image_format: str = "PNG",
        enhance_ocr: bool = True,
        topic_hint: str = "",
        custom_prompt: str = "",
        custom_system_prompt: str = "",
        preset_code: str = "Q4_LOW_020_ANALISIS",
        temperature: Optional[float] = None,
        enable_thinking: Optional[bool] = None,
        reasoning_effort: Optional[str] = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        max_retries: int = 2,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        eff_dim = int(image_max_dim) if image_max_dim is not None else IMAGE_DIM_PRESETS.get(
            str(dim_preset or "OCR_768").strip().upper(),
            DEFAULT_IMAGE_DIM_PX,
        )
        prep = _prepare_vlm_image_b64(
            image_source,
            max_dim_px=eff_dim,
            image_format=image_format,
            enhance_ocr=enhance_ocr,
        )
        is_custom = bool(str(custom_prompt or "").strip())

        if is_custom:
            sys_p = str(custom_system_prompt or "").strip()
            usr_p = str(custom_prompt).strip()
        else:
            sys_p = (
                "You are a precise English visual OCR and scene inspector. "
                "Output valid JSON only with keys: "
                "\"object_count\" (int), \"main_objects\" (list of short English strings), "
                "\"visible_text\" (exact visible text or \"NONE\"), "
                "\"background_detail\" (full description of background colors, lighting, and setting)."
            )
            hint_line = f" Context hint: {topic_hint.strip()}." if topic_hint.strip() else ""
            usr_p = (
                f"Inspect image [{image_index}/{total_images}].{hint_line} "
                "Extract all visible text accurately, list main objects, and describe the full background without truncating."
            )

        cfg = resolve_sampling_config(
            preset_code=preset_code,
            temperature=temperature,
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
        )

        payload: Dict[str, Any] = {
            "prompt": usr_p,
            "system_prompt": sys_p,
            "image_b64": prep["image_b64"],
            "temperature": cfg["temperature"],
            "top_p": cfg["top_p"],
            "top_k": cfg["top_k"],
            "min_p": cfg["min_p"],
            "presence_penalty": cfg["presence_penalty"],
            "repeat_penalty": cfg["repeat_penalty"],
            "n_ctx": DEFAULT_N_CTX,
            "max_tokens": int(max_tokens),
            "enable_thinking": cfg["enable_thinking"],
            "reasoning_effort": cfg["reasoning_effort"],
            "preserve_thinking": False,
            "strip_think": False,
            "json_mode": not is_custom,
        }

        raw_res = self.client.call_json_endpoint(
            api_name=VLM_API_ENDPOINT,
            payload=payload,
            max_retries=max_retries,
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
                "speed_summary": {},
                "space_metrics": {},
                "error": raw_res.get("error") or "Ralat panggilan /vlm_chat.",
            }

        split_out = extract_thinking_and_clean_text(
            raw_res.get("text") or "",
            server_reasoning=raw_res.get("reasoning_content") or "",
        )
        clean_txt = split_out["clean_text"]
        raw_timings = raw_res.get("timings")
        timings: Dict[str, Any] = raw_timings if isinstance(raw_timings, dict) else {}
        raw_metrics = raw_res.get("metrics")
        s_metrics: Dict[str, Any] = raw_metrics if isinstance(raw_metrics, dict) else {}
        speed = summarize_timings(timings)

        if is_custom:
            return {
                "ok": True,
                "space_id": self.space_id,
                "model": f"{VLM_MODEL_FILENAME} + {VLM_MMPROJ_FILENAME}",
                "preset_code": cfg["preset_code"],
                "temperature_used": cfg["temperature"],
                "reasoning_effort": raw_res.get("reasoning_effort", cfg["reasoning_effort"]),
                "image_index": image_index,
                "total_images": total_images,
                "dimensions": prep["dimensions"],
                "compressed_kb": prep["compressed_kb"],
                "text": clean_txt,
                "thinking_text": split_out["thinking_text"],
                "word_count": len(clean_txt.split()),
                "elapsed_sec": elapsed_sec,
                "speed_summary": speed,
                "space_metrics": s_metrics,
                "error": None,
            }

        parsed: Dict[str, Any] = {}
        try:
            obj = parse_clean_json_payload(clean_txt)
            if isinstance(obj, dict):
                parsed = obj
        except Exception:
            pass

        obj_count = int(parsed.get("object_count") or 0)
        raw_objs = parsed.get("main_objects")
        objs: List[Any] = raw_objs if isinstance(raw_objs, list) else []
        vis_txt = str(parsed.get("visible_text") or "NONE").strip()
        bg_detail = str(parsed.get("background_detail") or "").strip()

        if objs and bg_detail:
            obj_str = ", ".join(str(x).strip() for x in objs[:8] if str(x).strip())
            cnt = obj_count if obj_count > 0 else len(objs)
            report = (
                f"Detected {cnt} objects ({obj_str}) inside the frame, "
                f"featuring visible text '{vis_txt}', set against a detailed background of {bg_detail.rstrip('.')}."
            )
        else:
            report = clean_txt

        raw_usage = raw_res.get("usage")
        usage_dict: Dict[str, Any] = raw_usage if isinstance(raw_usage, dict) else {}
        f30_block = build_usage_and_meta(
            usage=usage_dict,
            speed=speed,
            metrics=s_metrics,
            elapsed_sec=elapsed_sec,
            model_name=f"{VLM_MODEL_FILENAME} + {VLM_MMPROJ_FILENAME}",
            endpoint=VLM_API_ENDPOINT,
            preset_code=cfg["preset_code"],
        )

        return {
            "ok": True,
            "space_id": self.space_id,
            "model": f"{VLM_MODEL_FILENAME} + {VLM_MMPROJ_FILENAME}",
            "preset_code": cfg["preset_code"],
            "temperature_used": cfg["temperature"],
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
            "usage": f30_block["usage"],
            "meta": f30_block["meta"],
            "elapsed_s": f30_block["elapsed_s"],
            "endpoint": f30_block["endpoint"],
            "elapsed_sec": elapsed_sec,
            "speed_summary": speed,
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
        image_max_dim: int = 768,
        enhance_ocr: bool = False,
        preset_code: str = "Q4_LOW_010_STRICT_JSON",
        enable_thinking: bool = False,
    ) -> Dict[str, Any]:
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
            "color banding, and whether any human figure/face appears."
        )

        res = self.analyze_single_image(
            image_source=image_source,
            image_max_dim=image_max_dim,
            enhance_ocr=enhance_ocr,
            custom_prompt=usr_p,
            custom_system_prompt=sys_p,
            preset_code=preset_code,
            enable_thinking=enable_thinking,
            max_tokens=1536,
        )
        if not res.get("ok"):
            return {"ok": False, "passed": False, "error": res.get("error")}

        audit_json: Dict[str, Any] = {}
        try:
            obj = parse_clean_json_payload(res["text"])
            if isinstance(obj, dict):
                audit_json = obj
        except Exception:
            pass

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
            "speed_summary": res["speed_summary"],
            "space_metrics": res["space_metrics"],
            "error": None,
        }

    def get_settings_summary(self) -> Dict[str, Any]:
        return {
            "module": "D16_qwen4_35b_a3b_vlm_auditor",
            "space_id": self.space_id,
            "vlm_model_file": VLM_MODEL_FILENAME,
            "mmproj_file": VLM_MMPROJ_FILENAME,
            "api_endpoint": VLM_API_ENDPOINT,
            "max_concurrent_server_slots": MAX_CONCURRENT_SERVER_SLOTS,
            "default_n_ctx": DEFAULT_N_CTX,
            "default_max_tokens": DEFAULT_MAX_TOKENS,
            "default_image_dim_px": DEFAULT_IMAGE_DIM_PX,
            "max_image_dim_px": MAX_IMAGE_DIM_PX,
            "image_dim_presets": IMAGE_DIM_PRESETS,
            "hf_token_configured": bool(self.client.hf_token),
            "sampling_presets": [{"code": k, **v} for k, v in SAMPLING_PRESETS.items()],
        }


# [PENANDA FUNGSI: D16_04_SINGLETON_DAN_HELPER_IMPORT]
_DEFAULT_QWEN4_VLM: Optional[Qwen4VLMAuditor] = None


def get_qwen4_vlm_auditor() -> Qwen4VLMAuditor:
    global _DEFAULT_QWEN4_VLM
    if _DEFAULT_QWEN4_VLM is None:
        _DEFAULT_QWEN4_VLM = Qwen4VLMAuditor()
    return _DEFAULT_QWEN4_VLM


def qwen4_vlm_audit_image(
    image_source: Union[str, Path, bytes, Image.Image],
    expected_subject: str = "",
    forbid_people: bool = False,
    forbid_text_watermark: bool = True,
) -> Dict[str, Any]:
    return get_qwen4_vlm_auditor().audit_stock_image_quality(
        image_source=image_source,
        expected_subject=expected_subject,
        forbid_people=forbid_people,
        forbid_text_watermark=forbid_text_watermark,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="D16: Enjin VLM OCR & Audit Kualiti Qwen4-35B-A3B")
    parser.add_argument("--dry-run", action="store_true", help="Papar ringkasan konfigurasi modul D16.")
    parser.add_argument("--image", type=str, default="", help="Laluan imej untuk ujian OCR pantas.")
    args = parser.parse_args()
    aud = get_qwen4_vlm_auditor()
    if args.image:
        print(json.dumps(aud.analyze_single_image(image_source=args.image), indent=2, ensure_ascii=False))
    else:
        print(json.dumps(aud.get_settings_summary(), indent=2, ensure_ascii=False))
