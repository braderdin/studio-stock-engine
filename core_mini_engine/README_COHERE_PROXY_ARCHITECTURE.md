# Seni Bina Cohere API v2 Zero-CPU Proxy (`braderdin007/mini-engine`)

Dokumen rujukan padat suite penuh **F30–F36** (disahkan live Disember 2026). Hantar fail ini pada sesi chat baru bersama semakan baris kod (`nl -ba`) sebelum membuat tampalan atau integrasi.

## 1. Infrastruktur, Kunci & Laluan Proksi (Disahkan Live)
- **HF Space:** `braderdin007/mini-engine` (CPU container: 16 vCPU, ~104 GB RAM limit, `ssr_mode=False`, ~19/104 GB RAM terpakai). Inferens Cohere guna **0% CPU & 0 GPU**.
- **Guard wajib Space:** `@spaces.GPU(duration=10)` dan `gpu_probe_slot()` dalam `app.py` **jangan disentuh**.
- **Fail proksi HF Space:** `hf-space/braderdin007/mini-engine/cohere_proxy/` (`config.py`, `router.py`, `client.py`, `compactor.py`, `proxy_routes.py`, `help_docs.py`).
- **Laluan Endpoint:**
  - OpenAI-compat: `https://braderdin007-mini-engine.hf.space/v1` (`/v1/chat/completions`, `/v1/models`).
  - Native Cohere (di **akar Space**, bukan `/v1`): `https://braderdin007-mini-engine.hf.space/cohere/status`, `/cohere/chat`, `/cohere/embed`, `/cohere/rerank`, `/cohere/parse`, `/cohere/transcribe`, `/help`.
- **Auth & Kredensial:** `Authorization: Bearer <COHERE_HF_TOKEN / SSE_HF_TOKEN / HF_TOKEN>` dimuatkan automatik daripada `.env.local` atau *environment variable*. **Jangan cetak kunci mentah ke log atau chat.**
- **Kumpulan Kunci & Redis:** **41 kunci Cohere API** (dikesan dinamik oleh regex `COHERE_KEY_JSON_V\d+$` + modulo round-robin `% total_keys`) disokong Upstash Redis (`REDIS_COHERE_KEY_JSON`, TTL sesi 7 hari, delay `1.0s`, cooldown `150s` / `86400s`).
- **Commit penting HF Space:** `bcb269bd67b8b0e96904c11a6958c1c9a593f0c4` (langkau `thinking` untuk model vision bukan penaakulan), `d39373e333bc9af1799284d02876822c99c20e58` (tambah `/cohere/rerank`).
- **Memori Sesi `session_id` & Auto-Compaction (`compactor.py`, disahkan live):**
  - Aktif automatik pada **`POST /cohere/chat`** sahaja apabila `session_id` dihantar (1 mesej baharu per pusingan; TTL 7 hari, maks 200 mesej, merentas semua 41 kunci). `/v1/chat/completions` dibiarkan kerana apps seperti Cline/Chatbox sudah ada *compaction* sendiri.
  - Ambang mampatan: `F30` (`north-mini-code-1.0`) & `command-a-reasoning` = **`175K`**, `F31` (`command-a-plus-05-2026`) = **`85K`**, `F32` (`c4ai-aya-vision-32b`) = **`10K`** (auto-langkau `thinking`).
  - Strategi: rumusan Markdown 7 tajuk (`thinking=enabled`, `max_tokens=8000`, `token_budget=4096`, `temp=0.1`, termasuk `Failed Attempts (DO NOT REPEAT)`), kekalkan **`14` mesej terkini** *verbatim*, serta *fallback sliding window* lokal jika mampatan gagal. Override ujian: `auto_compact`, `compact_threshold_tokens`, `compact_keep_recent`.
  - Medan status Redis sebenar pada `/cohere/status` ialah **`redis_ping_ok`** (diselaraskan merentas `F34`–`F36`).

## 2. Pembahagian Bahasa (Standard Muktamad)
- **Backend 100% Bahasa Inggeris (`F30`–`F36`):** Semua pemprosesan kod, penaakulan, bacaan imej (menggantikan beban `mmproj-F16` lokal), embedding, rerank, parse dokumen, dan transkripsi audio.
- **Frontend Bahasa Melayu sahaja (`Qwen 3.5 4B` lokal):** Terjemahan akhir kepada Bahasa Melayu (digandingkan dengan normalizer slanga Indonesia offline seperti `indo-normalizer` / `colloquial-indonesian-lexicon.csv` jika perlu).
- **Larangan:** Jangan guna model Cohere untuk menjana/menyemak teks Bahasa Melayu, dan jangan guna `F36` (Transcribe 2) untuk audio/lagu Bahasa Melayu atau Indonesia.

## 3. Jadual Model, Had & Keputusan Ujian Live

| Fail | Model ID | Spesifikasi Utama | Parameter `thinking` | Bukti Ujian Live | Peranan Disyorkan |
| --- | --- | --- | --- | --- | --- |
| `F30` | `north-mini-code-1.0` | `256K` ctx / `64000` max out | Boleh togol (`True`/`False`) | `F30_READY` | Penjanaan kod, debug, patch EN, *tool-calling* (`tool_choice` tak disokong) |
| `F31` | `command-a-plus-05-2026` | 218B MoE, Teks + Vision, `128K` / `64000` | **Wajib `enabled`** | `41 kunci`, `F31_READY`, Vision `Red` | Penaakulan berat, analisis dokumen kompleks, vision berketepatan tinggi |
| `F32` | `c4ai-aya-vision-32b` | 32B, Teks + Vision, `16K` / `4096` | **Dilarang hantar** | `41 kunci`, Vision `Red.` | Bacaan imej pantas (`0.61s` terus v2), kapsyen, VQA visual |
| `F33` | `embed-v5.0-pro` / `embed-v5.0-fast` | `128K` ctx, dims `256..2048` (default `2048`), teks/imej/mixed, 100+ bahasa (`en`/`ms`/`id`) | Tiada | Pro TEKS `2x512 \| sim(EN,BM)=0.9242 \| key #20`; Fast IMEJ `1x512 \| key #21` | Indeks semantik multimodal (teks & imej dalam ruang vektor sama) |
| `F34` | `rerank-v5.0-pro` / `rerank-v5.0-fast` | `32,768` ctx (default `max_tokens_per_doc=4096`), `relevant_spans` Context Focus | Tiada | Pro `top_idx=1 \| score=0.7556 \| spans=1 \| key #22`; Fast `top_idx=1 \| score=0.6497 \| spans=1 \| key #23` | Penyusunan semula hasil carian (RAG), penapisan dokumen & petikan tepat |
| `F35` | `parse-v5.1` | 2.3B, `8192` ctx, imej sahaja (maks `20 MB` / `50 MP`), 80 bahasa (`en`/`ms`/`id`), `markdown` / `blocks` | Tiada | Live: `markdown` `table_html=True \| key #27`, `blocks` `['table', 'text'] \| key #28` | Ekstrak jadual HTML, borang, resit, urutan bacaan & *bounding box* |
| `F36` | `cohere-transcribe-2.0` / `cohere-transcribe-2.0-nano` | 2B / 450M, audio maks `25 MB` (`flac/mp3/mpeg/mpga/ogg/wav`), 14 bahasa (**tiada BM/ID**), *word timestamps* | Tiada | Terus v2: Pro `0.56s`, Nano `0.46s` (`words=0`, sifar halusinasi senyap) | ASR audio EN, LRC/cap masa perkataan & QA lirik `mini-suno` |

*Model tambahan sedia guna atas proksi/kunci sama:* `command-a-reasoning-08-2025` (TEKS `3.74s` melalui HF Proxy) dan `command-a-vision-07-2025` (Vision `0.76s` terus Cohere v2).

## 4. Peraturan Emas & Gotcha Penting
1. **Akhiran `/v1` pada `COHERE_HF_BASE_URL`:** Fail `.env.local` mengandungi `COHERE_HF_BASE_URL=https://braderdin007-mini-engine.hf.space/v1`. Semua klien native (`F34`–`F36`) wajib tanggalkan akhiran `/v1` sebelum memanggil `/cohere/*`.
2. **Jangan campur ruang vektor:** Vektor `F33` (`embed-v5.0-*`) **tidak serasi** dengan indeks `Qwen3-Embedding-0.6B` lokal. Kekalkan indeks berasingan.
3. **Had `max_tokens`:** Siling output ialah `64000` (`65536` akan mencetuskan `TOO_MANY_TOKENS`).
4. **Sifat `thinking` berbeza ikut model:** `F30` (`north-mini-code`) boleh dihidup/matikan; `F31` (`command-a-plus`) wajib `{"type": "enabled", "token_budget": ...}`; `F32` (`c4ai-aya-vision-32b`) dan `command-a-vision*` gagal HTTP 400 jika `thinking` dihantar.
5. **Had Vision, Parse & Transcribe:** Vision maks `20` imej / `20 MB`. Parse (`F35`) menyokong **imej sahaja** (`20 MB` / `50 MP`). Transcribe (`F36`) hantar JSON `audio_base64` ke proksi HF (elak keperluan `python-multipart` pada FastAPI) dan proksi tukarkannya kepada `multipart/form-data` ke Cohere; had fail `25 MB`.
6. **Kod `cohere_proxy/client.py`:** Semua kaedah (`chat`, `embed`, `rerank`, `parse`, `transcribe`) menggunakan nama pembolehubah `tried: set = set()` untuk `exclude_indices=tried`. Kekalkan corak ini semasa menyunting.
7. **Upload HF Space:** Jangan guna `git push`; sentiasa guna `huggingface_hub` `HfApi.create_commit` dengan `CommitOperationAdd`.

## 5. Peta Modul `core_mini_engine/` (`F30`–`F36`)

### `F30_hf_cohere_north_mini_code_client.py`
- **Fungsi & kegunaan:** Klien utama pengekodan (`north-mini-code-1.0`) untuk penulisan kod, debug, dan patch EN. Menyokong `thinking_enabled` (`True`/`False`) dan `thinking_budget`.
- **Ujian kendiri:** `python3 core_mini_engine/F30_hf_cohere_north_mini_code_client.py`

### `F31_hf_cohere_command_a_plus_client.py`
- **Fungsi & kegunaan:** Klien penaakulan & vision premium (`command-a-plus-05-2026`, 218B MoE). Sentiasa mengaktifkan `thinking={"type": "enabled", "token_budget": budget}`.
- **Ujian kendiri:** `python3 core_mini_engine/F31_hf_cohere_command_a_plus_client.py`

### `F32_hf_cohere_aya_vision_32b_client.py`
- **Fungsi & kegunaan:** Klien vision ringan & pantas (`c4ai-aya-vision-32b`) tanpa parameter `thinking` untuk kapsyen & VQA rutin.
- **Ujian kendiri:** `python3 core_mini_engine/F32_hf_cohere_aya_vision_32b_client.py`

### `F33_hf_cohere_embed_v5_client.py`
- **Fungsi & kegunaan:** Klien `/cohere/embed` untuk `embed-v5.0-pro` & `embed-v5.0-fast` (ruang vektor multimodal bersama, dims `256..2048`, teks maks 96, imej maks 20 MB).
- **Ujian kendiri:** `python3 core_mini_engine/F33_hf_cohere_embed_v5_client.py`

### `F34_hf_cohere_rerank_v5_client.py`
- **Fungsi & kegunaan:** Klien `/cohere/rerank` untuk `rerank-v5.0-pro` & `rerank-v5.0-fast`. Fungsi utama `rerank_documents(...)` menyokong *Context Focus* (`relevant_spans`) dan pembantu `format_yaml_document(data)`.
- **Ujian kendiri:** `python3 core_mini_engine/F34_hf_cohere_rerank_v5_client.py`

### `F35_hf_cohere_parse_v5_client.py`
- **Fungsi & kegunaan:** Klien `/cohere/parse` untuk `parse-v5.1`. Fungsi utama `parse_document(image_source, output_format="markdown"|"blocks")` (terima URL, data URI, atau path fail lokal) bagi ekstrak jadual HTML & *bounding box*.
- **Ujian kendiri:** `python3 core_mini_engine/F35_hf_cohere_parse_v5_client.py`

### `F36_hf_cohere_transcribe_v2_client.py`
- **Fungsi & kegunaan:** Klien `/cohere/transcribe` untuk `cohere-transcribe-2.0` (2B) & `cohere-transcribe-2.0-nano` (450M). Fungsi utama: `transcribe_audio(audio_source, model=..., language="auto", response_format="verbose_json", word_timestamps=True, transcript_mode="clean")` — terima `bytes` atau path fail audio lokal (maks 25 MB). Sesuai untuk LRC/cap masa perkataan, input suara → prompt, dan QA lirik `mini-suno` (14 bahasa, **bukan BM/ID**).
- **Ujian kendiri:** `python3 core_mini_engine/F36_hf_cohere_transcribe_v2_client.py`

## 6. Aliran Kerja Disyorkan (Pipeline)
1. **Dokumen / Jadual / Resit:** `F35` (`parse-v5.1`) → `markdown` / `blocks`.
2. **Visual / Foto Kreatif Umum:** `F32` (pantas) atau `F31` (terperinci) dalam 100% EN.
3. **Carian & Penapisan (RAG):** `F33` (embed) → `F34` (rerank + `relevant_spans`).
4. **Audio EN / Lirik `mini-suno`:** `F36` (transkripsi + *word timestamps*).
5. **Kod / Debug / Logik:** `F30` (utama) atau `F31` (penaakulan kompleks) dalam 100% EN.
6. **Paparan Pengguna Akhir:** Hantar output EN akhir ke `Qwen 3.5 4B` lokal untuk terjemahan Bahasa Melayu.

## 7. Arahan Pantas Semakan Baris Kod (Untuk Chat Baru)
~~~bash
cd /home/braderdin/studio-stock-engine && source venv/bin/activate
nl -ba core_mini_engine/F30_hf_cohere_north_mini_code_client.py | sed -n '1,120p'
nl -ba core_mini_engine/F31_hf_cohere_command_a_plus_client.py | sed -n '1,120p'
nl -ba core_mini_engine/F32_hf_cohere_aya_vision_32b_client.py | sed -n '1,120p'
nl -ba core_mini_engine/F33_hf_cohere_embed_v5_client.py | sed -n '1,120p'
nl -ba core_mini_engine/F34_hf_cohere_rerank_v5_client.py | sed -n '1,120p'
nl -ba core_mini_engine/F35_hf_cohere_parse_v5_client.py | sed -n '1,120p'
nl -ba core_mini_engine/F36_hf_cohere_transcribe_v2_client.py | sed -n '1,120p'
~~~
