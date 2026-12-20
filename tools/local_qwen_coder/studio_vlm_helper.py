# [PENANDA FUNGSI: STUDIO_VLM_HELPER]
"""Web Studio VLM Helper adapted from core_mini_engine/F03_hf_qwen35_vlm_auditor.py.

Compresses any uploaded/pasted image to max 512px and sends it to `/vlm_chat`
on `braderdin007/mini-engine` (Qwen3.5-4B + mmproj-F16) with a detailed English
visual inspection prompt combined with the user's accompanying message.
"""
from __future__ import annotations

import base64
import io
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Union

from PIL import Image, ImageFilter, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core_mini_engine.F01_hf_mini_space_guard import get_mini_space_guard

VLM_MODEL_FILENAME = "Qwen3.5-4B-UD-Q4_K_XL.gguf"
VLM_MMPROJ_FILENAME = "mmproj-F16.gguf"
VLM_API_ENDPOINT = "/vlm_chat"

DEFAULT_N_CTX: int = 8192
DEFAULT_MAX_TOKENS: int = 2048
STUDIO_VLM_DIM_PX: int = 512

_THINK_BLOCK_RE = re.compile(r"<think>[\s\S]*?(?:</think>|$)", flags=re.IGNORECASE)

STUDIO_VLM_SYSTEM_PROMPT = (
    "You are an expert visual analyst, OCR reader, and UI/UX design reviewer. "
    "Examine the attached image carefully and thoroughly without hallucinating any detail that is not clearly visible. "
    "Always provide a clear, well-structured, detailed analysis covering:\n"
    "1. Overall scene / page / subject description (purpose, composition, and mood).\n"
    "2. Visual hierarchy, layout structure, alignment, spacing, and any visible defects "
    "(clipping, overlapping text, broken contrast, empty gaps, or awkward sizing).\n"
    "3. Color palette, typography, lighting, and styling details.\n"
    "4. Accurate transcription (OCR) of important visible text, labels, buttons, or numbers.\n"
    "5. Actionable, specific suggestions for improvement if the image is a webpage, UI, banner, or design.\n"
    "If the user includes a specific message or question, address it directly and thoroughly first "
    "(matching the user's language if they write in Malay, otherwise responding in clear English)."
)


def prepare_studio_vlm_image_b64(
    image_source: Union[str, Path, bytes, Image.Image],
    max_dim_px: int = STUDIO_VLM_DIM_PX,
    jpeg_quality: int = 88,
) -> Dict[str, Any]:
    """Resize image cleanly to max 512px, sharpen text slightly, encode JPEG base64."""
    cap_dim = max(128, min(512, int(max_dim_px or STUDIO_VLM_DIM_PX)))

    if isinstance(image_source, Image.Image):
        im_orig = image_source.copy()
    elif isinstance(image_source, bytes):
        im_orig = Image.open(io.BytesIO(image_source))
    else:
        src_str = str(image_source).strip()
        if src_str.startswith("data:image/") and "," in src_str[:120]:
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
        rgb = ImageOps.autocontrast(rgb, cutoff=1)
        rgb = rgb.filter(ImageFilter.UnsharpMask(radius=1.0, percent=120, threshold=2))
        new_w, new_h = rgb.size
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=jpeg_quality, optimize=True)
        raw_jpg = buf.getvalue()

    return {
        "image_b64": base64.b64encode(raw_jpg).decode("ascii"),
        "orig_dimensions": f"{orig_w}x{orig_h}",
        "dimensions": f"{new_w}x{new_h}",
        "compressed_kb": round(len(raw_jpg) / 1024.0, 2),
    }


def _strip_think(raw_text: str) -> str:
    return _THINK_BLOCK_RE.sub("", str(raw_text or "")).strip()


class StudioVLMHelper:
    """Detailed image + optional user text analyzer for Local Web Studio."""

    def __init__(self) -> None:
        self.guard = get_mini_space_guard()
        self.space_id = self.guard.space_id

    def analyze_image(
        self,
        *,
        image_source: Union[str, Path, bytes, Image.Image],
        user_prompt: str = "",
        max_dim_px: int = STUDIO_VLM_DIM_PX,
        temperature: float = 0.25,
        max_tokens: int = DEFAULT_MAX_TOKENS,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        prep = prepare_studio_vlm_image_b64(image_source, max_dim_px=max_dim_px)

        note = str(user_prompt or "").strip()
        if note:
            full_prompt = (
                f"User message / question: {note}\n\n"
                "Please answer the user's message directly based on what you actually see in the image, "
                "and also include a detailed breakdown of the image (overall description, layout/visual issues, "
                "colors/typography, visible text OCR, and concrete improvement ideas if relevant)."
            )
        else:
            full_prompt = (
                "Provide a thorough, detailed visual explanation of this image covering its overall subject/purpose, "
                "layout and alignment (noting any defects or overlaps), color palette and typography, "
                "accurate visible text transcription (OCR), and actionable suggestions if it is a UI or design."
            )

        payload: Dict[str, Any] = {
            "prompt": full_prompt,
            "system_prompt": STUDIO_VLM_SYSTEM_PROMPT,
            "image_b64": prep["image_b64"],
            "temperature": float(temperature),
            "top_p": 0.90,
            "top_k": 35,
            "repeat_penalty": 1.08,
            "n_ctx": DEFAULT_N_CTX,
            "max_tokens": int(max_tokens),
            "enable_thinking": False,
            "strip_think": False,
            "json_mode": False,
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
                "orig_dimensions": prep["orig_dimensions"],
                "dimensions": prep["dimensions"],
                "compressed_kb": prep["compressed_kb"],
                "text": "",
                "elapsed_sec": elapsed_sec,
                "space_metrics": {},
                "error": raw_res.get("error") or "Ralat panggilan /vlm_chat.",
            }

        clean_txt = _strip_think(str(raw_res.get("text") or ""))
        s_metrics = raw_res.get("metrics") if isinstance(raw_res.get("metrics"), dict) else {}
        return {
            "ok": True,
            "space_id": self.space_id,
            "model": f"{VLM_MODEL_FILENAME} + {VLM_MMPROJ_FILENAME}",
            "orig_dimensions": prep["orig_dimensions"],
            "dimensions": prep["dimensions"],
            "compressed_kb": prep["compressed_kb"],
            "text": clean_txt,
            "word_count": len(clean_txt.split()),
            "elapsed_sec": elapsed_sec,
            "space_metrics": s_metrics,
            "error": None,
        }


_DEFAULT_STUDIO_VLM: Optional[StudioVLMHelper] = None


def get_studio_vlm_helper() -> StudioVLMHelper:
    global _DEFAULT_STUDIO_VLM
    if _DEFAULT_STUDIO_VLM is None:
        _DEFAULT_STUDIO_VLM = StudioVLMHelper()
    return _DEFAULT_STUDIO_VLM
