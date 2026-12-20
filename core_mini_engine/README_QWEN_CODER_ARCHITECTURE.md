# Seni Bina Qwen2.5-Coder Engine (`braderdin007/mini-engine`)

Dokumen rujukan padat hasil penanda aras **EXP01** & **EXP02** (2026-12-20). Gunakan sebagai panduan terus untuk sesi pembangunan baru atau semakan modul MCP/Tools.

## 1. Infrastruktur & Pengurusan RAM (Disahkan Live)
- **HF Space:** `braderdin007/mini-engine` (CPU container: 16 vCPU, ~96.86 GB RAM limit, ZeroGPU tidak digunakan).
- **Guard wajib Space:** `@spaces.GPU(duration=10)` dan `gpu_probe_slot()` dalam `app.py` **jangan disentuh**.
- **Jumlah model disk cache:** **32 model** (26 utama + 6 coder/embedding di `braderdin007/qwen2.5-coder-engine-gguf`, Apache-2.0). Auto-hydrate ketika restart/push.
- **Dataset repo peribadi:** `braderdin007/qwen2.5-coder-engine-dataset` (`error_fix_log.jsonl`, push/pull ~1.30s).
- **Lazy load & CPU:** Hanya model yang dipanggil dimuatkan ke RAM. Worker melahu (`in_use=False`) guna **0% CPU**.
- **Auto-unload:** `IDLE_UNLOAD_SECONDS = 1800.0` (30 minit), LRU eviction (`_evict_idle_locked` + `_force_linux_malloc_trim`) pada had `max_total_workers = 4` (2 coder + 2 embed), serta semakan keselamatan RAM (`POOL_MANAGER.ensure_safe_ram_before_load`, baki selamat `10.0 GB`).
- **Baki RAM pasca-load (EXP02):** **51.55 GB** kekal bebas selepas 4 worker coder/embed dimuatkan.
- **Client-reuse (F01):** `MiniEngineSpaceGuard.get_client()` berkongsi satu `gradio_client.Client` dengan *auto-reconnect* semasa ralat. Masa `qwen3_embed` turun daripada **6.51s (cold)** kepada **1.84s–1.85s (reused)**.

## 2. Standard Model, `n_ctx` Tetap & Keputusan Benchmark
**Wajib guna 1 nilai `n_ctx` tetap per model** supaya `acquire_worker()` tidak memuatkan model yang sama dua kali dalam RAM (contoh `7b_q4` pernah termuat pada `n_ctx=8192` dan `n_ctx=16384` serentak dalam EXP02).

| Alias | `n_ctx` Tetap | Data EXP01 / EXP02 | Peranan Disyorkan | Larangan / Nota |
| --- | --- | --- | --- | --- |
| `7b_q4` | `16384` | Tool-call JSON `tries=1`, infer `10.01s`; KV hit `6s` vs prefill `391s` | **Otak MCP utama**, tool-calling, debug harian | Sentiasa kekalkan `session_id` & elak fail penuh >2K token |
| `7b_q8` | `16384` | Tool-call JSON `tries=1`, infer `14.82s`; UI HTML/CSS/JS `69.25s` (821 tok) | Refactor besar, UI web kompleks, kod akhir | 32% lebih perlahan untuk gelung tool-calling |
| `3b_q8` | `8192` | Infer `~21.2 tok/s` | Ringkasan log / ekstrak baris ralat pantas | **Jangan** guna untuk cadangan *exact fix* (pernah terbalikkan logik threshold dalam EXP01 & jawab 2/3 modul stdlib dalam EXP02) |
| `1.5b_q8` | `8192` | JSON routing `tries=1`, infer `2.10s` | Klasifikasi / routing tugasan super pantas | Jangan guna untuk tulis kod atau debug |
| `qwen3_embed` | `8192` | 1024-dim, infer `0.124s–0.136s`, margin `+0.3961` | **Standard tunggal** carian kod/dokumen (BM + EN + kod) | Utamakan ini; `nomic` (768-dim, margin `+0.0807`) simpan sebagai sandaran sahaja |

## 3. Peraturan Emas Reka Bentuk Tools & MCP
1. **Jangan suap fail penuh mentah:** Prefill ~4K+ token pada CPU makan **~6.5 minit**, sedangkan KV cache hit sesi sama cuma **~6 saat (~65× lebih laju)**. Guna `search_code_index` (`qwen3_embed`) + `read_file(start_line, end_line)` maksimum 200 baris.
2. **AST lulus ≠ Logik lulus:** Dalam EXP01, `7b_q4` menulis `calc_avg` tanpa penapis `None`, tetapi menulis ujian `pytest` yang menjangkakan `None` ditapis. Setiap patch MCP wajib disahkan dengan `check_python_syntax` + `run_pytest`.
3. **Kawalan output JSON:** Untuk gelung MCP, arahkan `7b_q4` keluarkan JSON ketat sahaja (`generate_json_strict`) tanpa penerangan luar blok untuk menjimatkan masa CPU.

## 4. Peta Modul `core_mini_engine/`
- `F01_hf_mini_space_guard.py` — Pengawal kesihatan 32 model, shared `gradio_client` (`get_client`/`reset_client`), token HF & keepalive.
- `F24_hf_qwen_coder_engine.py` — Wrapper `/coder_chat` (`7b_q4`, `7b_q8`, `3b_q8`, `1.5b_q8`), `generate_json_strict()`, `session_id`/`reset_kv`.
- `F25_hf_coder_embed_engine.py` — Wrapper `/embed_text` (`qwen3_embed` utama, `nomic` sandaran), `cosine_similarity`, `rank_top_k`.
- `F26_hf_coder_dataset_vault.py` — Log & sync JSONL (`error_fix_log.jsonl`, `code_snippets.jsonl`) ke HF dataset repo peribadi.
- `F27_hf_coder_tools_registry.py` — Alat sandboxed (`read_file`, `apply_patch`, `check_python_syntax`, `run_pytest`, `search_code_index`, `finish`) + jadual `STANDARD_MODEL_N_CTX`.
- `F28_hf_coder_mcp_agent.py` *(Sesi 2)* — Gelung *Think → Tool Call (`7b_q4`) → Execute (`F27`) → Verify → Auto-Log (`F26`)*.
- `F29_hf_coder_codebase_index.py` *(Sesi 3)* — Indeks semantik SQLite lokal menggunakan `qwen3_embed` sahaja.
