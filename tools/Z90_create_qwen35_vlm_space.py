#!/usr/bin/env python3
"""
Z90 - Cipta Hugging Face Gradio Space (braderdin001/qwen3.5-4b-vlm-gguf)
Membaca HF_TOKEN_PIXEL_001 daripada .env.local dan menetapkan templat Gradio Blank.
"""

import os
import sys
from pathlib import Path
from huggingface_hub import HfApi

ENV_LOCAL_PATH = Path("/home/braderdin/studio-stock-engine/.env.local")
SPACE_REPO_ID = "braderdin007/qwen3.5-4b-vlm-gguf"
SHORT_DESC = "Qwen3.5-4B VLM & LLM GGUF Inference Engine"

README_CONTENT = f"""---
title: Qwen3.5-4B VLM GGUF
emoji: ⚡
colorFrom: blue
colorTo: indigo
sdk: gradio
app_file: app.py
pinned: false
license: apache-2.0
short_description: {SHORT_DESC}
---

# Qwen3.5-4B VLM & LLM GGUF Inference Engine
Gradio Space rasmi bagi model `braderdin001/qwen3.5-4b-vlm-gguf`.
"""

REQUIREMENTS_CONTENT = """gradio
huggingface-hub>=0.28.0
"""

APP_PY_CONTENT = """import gradio as gr


def ping(text: str) -> str:
    return f"Qwen3.5-4B VLM Space Sedia: {text}"


with gr.Blocks(title="Qwen3.5-4B VLM & LLM GGUF") as demo:
    gr.Markdown("## Qwen3.5-4B VLM & LLM GGUF Inference Engine")
    inp = gr.Textbox(label="Ujian Status", value="OK")
    out = gr.Textbox(label="Respons")
    btn = gr.Button("Semak Status")
    btn.click(fn=ping, inputs=inp, outputs=out)

if __name__ == "__main__":
    demo.launch()
"""


# ==============================================================================
# 1. PEMUAT TOKEN SSE_HF_TOKEN (.ENV.LOCAL)
# ==============================================================================
def load_sse_hf_token() -> str:
    token = os.environ.get("SSE_HF_TOKEN", "").strip()
    if token:
        return token

    if ENV_LOCAL_PATH.exists():
        for raw_line in ENV_LOCAL_PATH.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            if key.strip() == "SSE_HF_TOKEN":
                cleaned = val.strip().strip('"').strip("'")
                if cleaned:
                    return cleaned

    raise RuntimeError("SSE_HF_TOKEN tidak ditemui dalam .env.local atau os.environ.")


# ==============================================================================
# 2. PENCIPTAAN SPACE & MUAT NAIK TEMPLAT GRADIO BLANK
# ==============================================================================
def create_gradio_space() -> int:
    token = load_sse_hf_token()
    api = HfApi(token=token)

    who = api.whoami()
    print(f"[AUTH] Log masuk sah sebagai: {who.get('name', 'unknown')}", flush=True)

    # Cuba Private dahulu, fallback ke Public jika perlu
    visibility_used = "private"
    try:
        api.create_repo(
            repo_id=SPACE_REPO_ID,
            repo_type="space",
            space_sdk="gradio",
            private=True,
            exist_ok=True,
        )
    except Exception as exc_priv:
        print(f"[INFO] Private tidak dibenarkan ({exc_priv}), beralih ke Public...", flush=True)
        visibility_used = "public"
        api.create_repo(
            repo_id=SPACE_REPO_ID,
            repo_type="space",
            space_sdk="gradio",
            private=False,
            exist_ok=True,
        )

    print(f"[SPACE SEDIA] https://huggingface.co/spaces/{SPACE_REPO_ID} ({visibility_used})", flush=True)

    # Cuba ZeroGPU dahulu, fallback ke cpu-basic jika had slot dicapai
    hardware_used = "zero-a10g"
    try:
        api.request_space_hardware(repo_id=SPACE_REPO_ID, hardware="zero-a10g")
    except Exception as exc_hw:
        print(f"[INFO] ZeroGPU tidak tersedia ({exc_hw}), beralih ke cpu-basic...", flush=True)
        hardware_used = "cpu-basic"
        api.request_space_hardware(repo_id=SPACE_REPO_ID, hardware="cpu-basic")

    print(f"[PERKAKASAN] Ditetapkan kepada: {hardware_used}", flush=True)

    # Muat naik fail asas templat Gradio Blank
    starter_files = {
        "README.md": README_CONTENT.encode("utf-8"),
        "requirements.txt": REQUIREMENTS_CONTENT.encode("utf-8"),
        "app.py": APP_PY_CONTENT.encode("utf-8"),
    }

    for fname, raw_bytes in starter_files.items():
        api.upload_file(
            path_or_fileobj=raw_bytes,
            path_in_repo=fname,
            repo_id=SPACE_REPO_ID,
            repo_type="space",
            commit_message=f"Inisialisasi templat Gradio blank ({fname})",
        )
        print(f"[MUAT NAIK] {fname} -> {SPACE_REPO_ID}", flush=True)

    print("[SELESAI] Space Gradio baharu siap dan sedang dibina di Hugging Face!", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(create_gradio_space())
    except Exception as exc:
        print(f"[RALAT Z90] {exc}", file=sys.stderr, flush=True)
        sys.exit(1)
