import base64
import ctypes
import gc
import io
import json
import os
import re
import shutil
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import gradio as gr
import psutil
from huggingface_hub import hf_hub_download
from llama_cpp import Llama, llama_chat_format
from PIL import Image

try:
    import spaces
except ImportError:
    class _FallbackSpaces:
        @staticmethod
        def GPU(fn=None, **kwargs):
            return fn if fn is not None else (lambda f: f)
    spaces = _FallbackSpaces()

MODEL_REPO = os.getenv("HF_MODEL_REPO", "braderdin007/qwen3.5-4b-vlm-gguf")
DISK_CACHE_DIR = Path("/tmp/mini_engine_cache")
DISK_CACHE_DIR.mkdir(parents=True, exist_ok=True)

LLM_FILE = "Qwen3.5-4B-UD-Q4_K_XL.gguf"
MMPROJ_FILE = "mmproj-F16.gguf"

MODEL_SPECS: List[Tuple[str, float]] = [
    (LLM_FILE, 2700.0),
    (MMPROJ_FILE, 600.0),
]

MAX_LLM_CONCURRENT = 15
MAX_VLM_CONCURRENT = 15
MAX_TOTAL_WORKERS = MAX_LLM_CONCURRENT + MAX_VLM_CONCURRENT
DEFAULT_N_CTX = 16384
DEFAULT_MAX_TOKENS = 12288
CONTAINER_RAM_CAP_GB = 100.0
SOFT_RAM_UNLOAD_GB = 94.0
IDLE_UNLOAD_SECONDS = 60.0

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)


# ==============================================================================
# 1. TELEMETRI PERKAKASAN KONTENA (16 vCPU + ~98 GB RAM — TANPA ZEROGPU)
# ==============================================================================
def get_container_ram_stats() -> Dict[str, float]:
    limit_bytes = int(CONTAINER_RAM_CAP_GB * (1024 ** 3))
    used_bytes = psutil.virtual_memory().used
    cg2_max = Path("/sys/fs/cgroup/memory.max")
    cg2_cur = Path("/sys/fs/cgroup/memory.current")
    try:
        if cg2_max.exists() and cg2_cur.exists():
            raw_max = cg2_max.read_text().strip()
            if raw_max.isdigit() and int(raw_max) < (1 << 50):
                limit_bytes = int(raw_max)
            used_bytes = int(cg2_cur.read_text().strip())
    except Exception:
        pass

    limit_gb = round(limit_bytes / (1024 ** 3), 2)
    used_gb = round(used_bytes / (1024 ** 3), 2)
    free_gb = round(max(0.0, limit_gb - used_gb), 2)
    pct = round((used_gb / max(0.1, limit_gb)) * 100.0, 1)
    return {
        "ram_used_gb": used_gb,
        "ram_limit_gb": limit_gb,
        "ram_free_gb": free_gb,
        "ram_percent": pct,
    }


def get_container_cpu_stats() -> Dict[str, Any]:
    logical_cpus = os.cpu_count() or 16
    quota_vcpus: Optional[float] = None
    raw_cpu_max = "unknown"
    try:
        cg2_cpu = Path("/sys/fs/cgroup/cpu.max")
        if cg2_cpu.exists():
            raw_cpu_max = cg2_cpu.read_text().strip()
            parts = raw_cpu_max.split()
            if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                quota_vcpus = round(int(parts[0]) / int(parts[1]), 2)
    except Exception:
        pass

    total_vcpus = max(2, min(16, int(round(quota_vcpus)))) if quota_vcpus is not None else max(4, min(16, logical_cpus))
    return {
        "logical_vcpus_host": logical_cpus,
        "cgroup_cpu_max": raw_cpu_max,
        "cgroup_vcpu_quota": quota_vcpus if quota_vcpus is not None else float(total_vcpus),
        "total_usable_vcpus": total_vcpus,
    }


def _force_linux_malloc_trim() -> None:
    gc.collect()
    try:
        libc = ctypes.CDLL("libc.so.6")
        libc.malloc_trim(0)
    except Exception:
        pass


# ==============================================================================
# 2. PENGURUS CACHE DISK KEKAL (2 MODEL GGUF)
# ==============================================================================
CACHE_STATUS: Dict[str, Any] = {
    "ok": False,
    "hardware_mode": "CPU Container Only (16 vCPU + 98 GB RAM — ZeroGPU Disabled)",
    "model_repo": MODEL_REPO,
    "disk_cache_dir": str(DISK_CACHE_DIR),
    "files_cached": [],
    "last_error": "",
    "hydrated_at_utc": "",
}
_CACHE_LOCK = threading.Lock()


def _resolve_hf_token() -> Optional[str]:
    for env_key in ("SSE_HF_TOKEN", "HF_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        val = os.getenv(env_key, "").strip()
        if val:
            return val
    return None


def hydrate_disk_cache(force: bool = False) -> Dict[str, Any]:
    with _CACHE_LOCK:
        try:
            DISK_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            token = _resolve_hf_token()
            cached_list: List[Dict[str, Any]] = []

            for fname, min_mb in MODEL_SPECS:
                target = DISK_CACHE_DIR / fname
                min_bytes = int(min_mb * 1024 * 1024)
                if force or not (target.exists() and target.stat().st_size >= min_bytes):
                    print(f"[DISK CACHE] Memuat turun {fname} dari {MODEL_REPO}...", flush=True)
                    dl_path = hf_hub_download(repo_id=MODEL_REPO, filename=fname, token=token)
                    tmp_path = DISK_CACHE_DIR / f".tmp_{fname}"
                    shutil.copy2(dl_path, tmp_path)
                    tmp_path.replace(target)
                cached_list.append({
                    "file": fname,
                    "size_mb": round(target.stat().st_size / (1024 ** 2), 2),
                    "cache_location": str(target),
                })

            CACHE_STATUS.update({
                "ok": len(cached_list) == len(MODEL_SPECS),
                "files_cached": cached_list,
                "last_error": "",
                "hydrated_at_utc": datetime.now(timezone.utc).isoformat(),
            })
        except Exception as exc:
            CACHE_STATUS["ok"] = False
            CACHE_STATUS["last_error"] = str(exc)
            print(f"[RALAT CACHE] {exc}", flush=True)
    return get_health_status()


def _ensure_disk_models_ready() -> Tuple[Path, Path]:
    if not CACHE_STATUS["ok"]:
        hydrate_disk_cache(force=False)
    if not CACHE_STATUS["ok"]:
        raise RuntimeError(f"Model GGUF belum sedia dalam cache disk: {CACHE_STATUS.get('last_error')}")
    return DISK_CACHE_DIR / LLM_FILE, DISK_CACHE_DIR / MMPROJ_FILE


# ==============================================================================
# 3. KOLAM KONKURENSI 10 PANGGILAN SERENTAK + QUEUE 11+ + AUTO-UNLOAD RAM
# ==============================================================================
def _build_vlm_chat_handler(mmproj_path: str) -> Any:
    for cls_name in (
        "Qwen35VLChatHandler",
        "Qwen25VLChatHandler",
        "Llava16ChatHandler",
        "Llava15ChatHandler",
    ):
        handler_cls = getattr(llama_chat_format, cls_name, None)
        if handler_cls is not None:
            try:
                return handler_cls(clip_model_path=mmproj_path, verbose=False)
            except TypeError:
                return handler_cls(clip_model_path=mmproj_path)
    raise RuntimeError("Tiada handler multimodal VLM serasi ditemui dalam llama_cpp.")


class ModelWorkerSlot:
    def __init__(self, slot_id: int, kind: str, threads: int, n_ctx: int) -> None:
        self.slot_id = slot_id
        self.kind = kind  # "LLM" atau "VLM"
        self.threads = threads
        self.n_ctx = n_ctx
        self.in_use = True
        self.last_used = time.time()

        llm_path, mmproj_path = _ensure_disk_models_ready()
        if kind == "VLM":
            chat_handler = _build_vlm_chat_handler(str(mmproj_path))
            self.chat_handler = chat_handler
            self.model = Llama(
                model_path=str(llm_path),
                chat_handler=chat_handler,
                n_ctx=n_ctx,
                n_threads=threads,
                n_threads_batch=threads,
                n_batch=512,
                use_mmap=True,
                verbose=False,
            )
        else:
            self.chat_handler = None
            self.model = Llama(
                model_path=str(llm_path),
                n_ctx=n_ctx,
                n_threads=threads,
                n_threads_batch=threads,
                n_batch=512,
                use_mmap=True,
                verbose=False,
            )

    def close(self) -> None:
        try:
            if getattr(self, "chat_handler", None) is not None:
                del self.chat_handler
        except Exception:
            pass
        try:
            if getattr(self, "model", None) is not None:
                del self.model
        except Exception:
            pass
        self.chat_handler = None
        self.model = None


class ConcurrentModelPoolManager:
    def __init__(
        self,
        max_llm_concurrent: int = MAX_LLM_CONCURRENT,
        max_vlm_concurrent: int = MAX_VLM_CONCURRENT,
    ) -> None:
        self.max_llm_concurrent = max_llm_concurrent
        self.max_vlm_concurrent = max_vlm_concurrent
        self.max_concurrent = max_llm_concurrent + max_vlm_concurrent
        self._sems: Dict[str, threading.BoundedSemaphore] = {
            "LLM": threading.BoundedSemaphore(max_llm_concurrent),
            "VLM": threading.BoundedSemaphore(max_vlm_concurrent),
        }
        self._pool_lock = threading.Lock()
        self._workers: List[ModelWorkerSlot] = []
        self._active_by_kind: Dict[str, int] = {"LLM": 0, "VLM": 0}
        self._queued_by_kind: Dict[str, int] = {"LLM": 0, "VLM": 0}
        self._active_calls = 0
        self._queued_waiting = 0
        self._total_queued_events = 0
        self._total_unloads = 0
        self._next_slot_id = 1
        self._last_idle_ts = time.time()

    def _compute_optimal_threads(self, concurrent_count: int) -> int:
        total_vcpus = get_container_cpu_stats()["total_usable_vcpus"]
        return max(1, min(16, total_vcpus // max(1, concurrent_count)))

    def acquire_worker(self, kind: str, n_ctx: int = DEFAULT_N_CTX) -> ModelWorkerSlot:
        norm_kind = "VLM" if str(kind).upper() == "VLM" else "LLM"
        sem = self._sems[norm_kind]
        kind_limit = self.max_vlm_concurrent if norm_kind == "VLM" else self.max_llm_concurrent
        with self._pool_lock:
            self._queued_waiting += 1
            self._queued_by_kind[norm_kind] += 1
            if self._active_by_kind[norm_kind] >= kind_limit:
                self._total_queued_events += 1

        sem.acquire()
        try:
            with self._pool_lock:
                self._queued_waiting = max(0, self._queued_waiting - 1)
                self._queued_by_kind[norm_kind] = max(0, self._queued_by_kind[norm_kind] - 1)
                self._active_calls += 1
                self._active_by_kind[norm_kind] += 1
                active_now = self._active_calls

                # 1. Cuba guna semula worker sedia ada yang melahu bagi jenis sama
                for w in self._workers:
                    if not w.in_use and w.kind == norm_kind and w.n_ctx == n_ctx:
                        w.in_use = True
                        w.last_used = time.time()
                        return w

                # 2. Jika RAM menghampiri had lembut, kosongkan worker melahu dahulu
                ram = get_container_ram_stats()
                if ram["ram_used_gb"] >= SOFT_RAM_UNLOAD_GB:
                    self._evict_idle_workers_locked()

                # 3. Pastikan jumlah keseluruhan worker RAM tidak melebihi had maksimum
                while len(self._workers) >= self.max_concurrent:
                    if not self._evict_oldest_idle_worker_locked():
                        break

                slot_id = self._next_slot_id
                self._next_slot_id += 1
                threads = self._compute_optimal_threads(active_now)

            # Cipta worker di luar kunci supaya tidak menyekat panggilan serentak lain
            new_worker = ModelWorkerSlot(slot_id=slot_id, kind=norm_kind, threads=threads, n_ctx=n_ctx)
            with self._pool_lock:
                self._workers.append(new_worker)
            return new_worker
        except Exception:
            with self._pool_lock:
                self._active_calls = max(0, self._active_calls - 1)
                self._active_by_kind[norm_kind] = max(0, self._active_by_kind[norm_kind] - 1)
                if self._active_calls == 0:
                    self._last_idle_ts = time.time()
            sem.release()
            raise

    def release_worker(self, worker: Optional[ModelWorkerSlot], kind: str = "LLM") -> None:
        norm_kind = "VLM" if (worker.kind if worker is not None else str(kind).upper()) == "VLM" else "LLM"
        with self._pool_lock:
            if worker is not None:
                worker.in_use = False
                worker.last_used = time.time()
            self._active_calls = max(0, self._active_calls - 1)
            self._active_by_kind[norm_kind] = max(0, self._active_by_kind[norm_kind] - 1)
            if self._active_calls == 0:
                self._last_idle_ts = time.time()
        self._sems[norm_kind].release()

    def _evict_oldest_idle_worker_locked(self) -> bool:
        idle_list = [w for w in self._workers if not w.in_use]
        if not idle_list:
            return False
        idle_list.sort(key=lambda item: item.last_used)
        victim = idle_list[0]
        self._workers.remove(victim)
        victim.close()
        _force_linux_malloc_trim()
        return True

    def _evict_idle_workers_locked(self) -> int:
        idle_list = [w for w in self._workers if not w.in_use]
        if not idle_list:
            return 0
        for w in idle_list:
            self._workers.remove(w)
            w.close()
        self._total_unloads += 1
        _force_linux_malloc_trim()
        return len(idle_list)

    def unload_idle_or_all(self, force: bool = False) -> Dict[str, Any]:
        with self._pool_lock:
            if self._active_calls > 0 and not force:
                return self.snapshot_locked()
            evicted = self._evict_idle_workers_locked()
            if evicted > 0:
                print(f"[RAM UNLOAD] {evicted} pekerja model dinyahmuat dari RAM (cache disk dikekalkan).", flush=True)
            return self.snapshot_locked()

    def watchdog_tick(self) -> None:
        with self._pool_lock:
            if self._active_calls == 0 and self._workers:
                if (time.time() - self._last_idle_ts) >= IDLE_UNLOAD_SECONDS:
                    evicted = self._evict_idle_workers_locked()
                    if evicted > 0:
                        print(f"[WATCHDOG] Melahu >{IDLE_UNLOAD_SECONDS}s — {evicted} worker dinyahmuat dari RAM.", flush=True)

    def snapshot_locked(self) -> Dict[str, Any]:
        ram = get_container_ram_stats()
        llm_loaded = sum(1 for w in self._workers if w.kind == "LLM")
        vlm_loaded = sum(1 for w in self._workers if w.kind == "VLM")
        return {
            **ram,
            "max_llm_concurrent": self.max_llm_concurrent,
            "max_vlm_concurrent": self.max_vlm_concurrent,
            "max_concurrent_limit": self.max_concurrent,
            "active_calls_now": self._active_calls,
            "active_llm_calls": self._active_by_kind["LLM"],
            "active_vlm_calls": self._active_by_kind["VLM"],
            "queued_calls_waiting": self._queued_waiting,
            "queued_llm_waiting": self._queued_by_kind["LLM"],
            "queued_vlm_waiting": self._queued_by_kind["VLM"],
            "total_queued_events": self._total_queued_events,
            "workers_in_ram_total": len(self._workers),
            "llm_workers_in_ram": llm_loaded,
            "vlm_workers_in_ram": vlm_loaded,
            "total_ram_unloads": self._total_unloads,
            "disk_cache_retained": True,
        }

    def snapshot(self) -> Dict[str, Any]:
        with self._pool_lock:
            return self.snapshot_locked()


POOL_MANAGER = ConcurrentModelPoolManager(
    max_llm_concurrent=MAX_LLM_CONCURRENT,
    max_vlm_concurrent=MAX_VLM_CONCURRENT,
)


# ==============================================================================
# 4. FUNGSI INFERENS LLM & VLM + PEMBERSIHAN OUTPUT
# ==============================================================================
def _clean_output_text(raw_text: str, strip_think: bool = True) -> str:
    txt = raw_text or ""
    if strip_think:
        txt = _THINK_BLOCK_RE.sub("", txt)
    return txt.strip()


def _normalize_image_to_data_uri(image_input: str) -> str:
    val = (image_input or "").strip()
    if not val:
        raise ValueError("Data imej VLM kosong.")
    if val.startswith("http://") or val.startswith("https://") or val.startswith("data:image/"):
        return val
    raw_bytes = base64.b64decode(val)
    with Image.open(io.BytesIO(raw_bytes)) as im:
        rgb = im.convert("RGB")
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=92)
        b64_clean = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{b64_clean}"


def run_llm_inference(payload_json: str) -> Dict[str, Any]:
    """Inferens teks tulen menggunakan Qwen3.5-4B-UD-Q4_K_XL.gguf (maksimum 10 panggilan serentak)."""
    t_wait = time.perf_counter()
    worker: Optional[ModelWorkerSlot] = None
    try:
        req = json.loads(payload_json) if isinstance(payload_json, str) else payload_json
        prompt = str(req.get("prompt") or req.get("user_prompt") or "").strip()
        messages = req.get("messages")
        if not prompt and not messages:
            raise ValueError("Parameter `prompt` atau `messages` diperlukan.")

        system_prompt = str(req.get("system_prompt") or "").strip()
        temperature = float(req.get("temperature", 0.25))
        top_p = float(req.get("top_p", 0.85))
        top_k = int(req.get("top_k", 30))
        repeat_penalty = float(req.get("repeat_penalty", 1.12))
        max_tokens = int(req.get("max_tokens", DEFAULT_MAX_TOKENS))
        n_ctx = int(req.get("n_ctx", DEFAULT_N_CTX))
        strip_think = bool(req.get("strip_think", True))
        json_mode = bool(req.get("json_mode", False))
        enable_thinking = req.get("enable_thinking", None)

        worker = POOL_MANAGER.acquire_worker(kind="LLM", n_ctx=n_ctx)
        queue_wait_sec = round(time.perf_counter() - t_wait, 3)

        chat_msgs: List[Dict[str, Any]]
        if isinstance(messages, list) and messages:
            chat_msgs = messages
        elif system_prompt:
            chat_msgs = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ]
        else:
            chat_msgs = [{"role": "user", "content": prompt}]

        kwargs: Dict[str, Any] = {
            "messages": chat_msgs,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "repeat_penalty": repeat_penalty,
            "max_tokens": max_tokens,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        t_inf = time.perf_counter()
        if enable_thinking is not None:
            try:
                result = worker.model.create_chat_completion(
                    **kwargs,
                    chat_template_kwargs={"enable_thinking": bool(enable_thinking)},
                )
            except TypeError:
                result = worker.model.create_chat_completion(**kwargs)
        else:
            result = worker.model.create_chat_completion(**kwargs)
        infer_sec = round(time.perf_counter() - t_inf, 3)

        raw_content = result["choices"][0]["message"]["content"] or ""
        clean_content = _clean_output_text(raw_content, strip_think=strip_think)

        return {
            "ok": True,
            "mode": "LLM",
            "model": LLM_FILE,
            "text": clean_content,
            "usage": result.get("usage", {}),
            "metrics": {
                "slot_id": worker.slot_id,
                "threads_allocated": worker.threads,
                "queue_wait_sec": queue_wait_sec,
                "infer_sec": infer_sec,
                "pool_snapshot": POOL_MANAGER.snapshot(),
            },
        }
    except Exception as exc:
        return {"ok": False, "mode": "LLM", "error": str(exc)}
    finally:
        POOL_MANAGER.release_worker(worker, kind="LLM")


def run_vlm_inference(payload_json: str) -> Dict[str, Any]:
    """Inferens penglihatan-bahasa menggunakan Qwen3.5-4B-UD-Q4_K_XL.gguf + mmproj-F16.gguf."""
    t_wait = time.perf_counter()
    worker: Optional[ModelWorkerSlot] = None
    try:
        req = json.loads(payload_json) if isinstance(payload_json, str) else payload_json
        prompt = str(req.get("prompt") or req.get("user_prompt") or "").strip()
        if not prompt:
            raise ValueError("Parameter `prompt` diperlukan untuk VLM.")
        image_raw = str(req.get("image_b64") or req.get("image_url") or req.get("image") or "").strip()
        if not image_raw:
            raise ValueError("Parameter `image_b64` atau `image_url` diperlukan untuk VLM.")

        data_uri = _normalize_image_to_data_uri(image_raw)
        system_prompt = str(req.get("system_prompt") or "").strip()
        temperature = float(req.get("temperature", 0.2))
        top_p = float(req.get("top_p", 0.85))
        top_k = int(req.get("top_k", 30))
        repeat_penalty = float(req.get("repeat_penalty", 1.12))
        max_tokens = int(req.get("max_tokens", DEFAULT_MAX_TOKENS))
        n_ctx = int(req.get("n_ctx", DEFAULT_N_CTX))
        strip_think = bool(req.get("strip_think", True))
        json_mode = bool(req.get("json_mode", False))
        enable_thinking = req.get("enable_thinking", None)

        worker = POOL_MANAGER.acquire_worker(kind="VLM", n_ctx=n_ctx)
        queue_wait_sec = round(time.perf_counter() - t_wait, 3)

        user_msg = {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": data_uri}},
                {"type": "text", "text": prompt},
            ],
        }
        chat_msgs = [{"role": "system", "content": system_prompt}, user_msg] if system_prompt else [user_msg]

        kwargs: Dict[str, Any] = {
            "messages": chat_msgs,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "repeat_penalty": repeat_penalty,
            "max_tokens": max_tokens,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        t_inf = time.perf_counter()
        if enable_thinking is not None:
            try:
                result = worker.model.create_chat_completion(
                    **kwargs,
                    chat_template_kwargs={"enable_thinking": bool(enable_thinking)},
                )
            except TypeError:
                result = worker.model.create_chat_completion(**kwargs)
        else:
            result = worker.model.create_chat_completion(**kwargs)
        infer_sec = round(time.perf_counter() - t_inf, 3)

        raw_content = result["choices"][0]["message"]["content"] or ""
        clean_content = _clean_output_text(raw_content, strip_think=strip_think)

        return {
            "ok": True,
            "mode": "VLM",
            "model": f"{LLM_FILE} + {MMPROJ_FILE}",
            "text": clean_content,
            "usage": result.get("usage", {}),
            "metrics": {
                "slot_id": worker.slot_id,
                "threads_allocated": worker.threads,
                "queue_wait_sec": queue_wait_sec,
                "infer_sec": infer_sec,
                "pool_snapshot": POOL_MANAGER.snapshot(),
            },
        }
    except Exception as exc:
        return {"ok": False, "mode": "VLM", "error": str(exc)}
    finally:
        POOL_MANAGER.release_worker(worker, kind="VLM")


def run_unified_inference(payload_json: str) -> Dict[str, Any]:
    req = json.loads(payload_json) if isinstance(payload_json, str) else payload_json
    has_img = bool(str(req.get("image_b64") or req.get("image_url") or req.get("image") or "").strip())
    mode = str(req.get("mode") or ("VLM" if has_img else "LLM")).upper().strip()
    if mode == "VLM" or has_img:
        return run_vlm_inference(json.dumps(req))
    return run_llm_inference(json.dumps(req))


@spaces.GPU(duration=10)
def gpu_probe_slot() -> Dict[str, Any]:
    """Penanda syarat startup platform; tidak dipanggil dalam aliran CPU utama."""
    return {"ok": True, "mode": "zero-probe-idle", "checked_at_utc": datetime.now(timezone.utc).isoformat()}


def force_unload_ram() -> Dict[str, Any]:
    POOL_MANAGER.unload_idle_or_all(force=False)
    return get_health_status()


def get_health_status() -> Dict[str, Any]:
    try:
        DISK_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        disk = shutil.disk_usage(DISK_CACHE_DIR)
        disk_free_gb = round(disk.free / (1024 ** 3), 2)
    except Exception:
        disk_free_gb = 0.0
    return {
        **CACHE_STATUS,
        "disk_free_gb": disk_free_gb,
        "cpu_guard": get_container_cpu_stats(),
        "concurrency_and_ram": POOL_MANAGER.snapshot(),
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def _background_supervisor() -> None:
    hydrate_disk_cache(force=False)
    while True:
        time.sleep(15)
        POOL_MANAGER.watchdog_tick()


threading.Thread(target=_background_supervisor, daemon=True).start()

with gr.Blocks(title="Mini-Engine Primary — Qwen3.5-4B LLM & VLM (10x Concurrent CPU)") as demo:
    gr.Markdown(
        "## Mini-Engine Primary — `Qwen3.5-4B-UD-Q4_K_XL` + `mmproj-F16` (16 vCPU + 98 GB RAM)\n"
        "Menyokong maksimum **10 panggilan serentak** dengan **Auto-Queue** untuk panggilan ke-11+ serta **Auto-Unload RAM** semasa melahu (cache disk kekal)."
    )
    status_box = gr.JSON(value=get_health_status, label="Status Cache Disk 2 Model, Konkurensi 10x & Telemetri RAM")
    api_in = gr.Textbox(
        label="API Payload JSON (LLM / VLM)",
        value='{"mode": "LLM", "prompt": "List 3 concise photography composition tips.", "temperature": 0.2, "max_tokens": 256}',
        lines=3,
    )
    api_out = gr.JSON(label="API Response JSON")

    with gr.Row():
        health_btn = gr.Button("Semak & Segerak Cache Disk", variant="primary")
        llm_btn = gr.Button("Jalankan LLM (Teks)", variant="secondary")
        vlm_btn = gr.Button("Jalankan VLM (Imej + Teks)", variant="secondary")
        unified_btn = gr.Button("Jalankan Unified (Auto)", variant="secondary")
        unload_btn = gr.Button("Unload RAM (Kekal Cache Disk)", variant="secondary")
        probe_btn = gr.Button("GPU Probe (Optional)", variant="secondary")

    health_btn.click(fn=hydrate_disk_cache, outputs=status_box, api_name="health")
    llm_btn.click(fn=run_llm_inference, inputs=api_in, outputs=api_out, api_name="llm_chat")
    vlm_btn.click(fn=run_vlm_inference, inputs=api_in, outputs=api_out, api_name="vlm_chat")
    unified_btn.click(fn=run_unified_inference, inputs=api_in, outputs=api_out, api_name="generate")
    unload_btn.click(fn=force_unload_ram, outputs=status_box, api_name="unload")
    probe_btn.click(fn=gpu_probe_slot, outputs=api_out, api_name="gpu_probe")

demo.queue(default_concurrency_limit=MAX_TOTAL_WORKERS, max_size=128)
demo.launch(server_name="0.0.0.0", server_port=7860)
