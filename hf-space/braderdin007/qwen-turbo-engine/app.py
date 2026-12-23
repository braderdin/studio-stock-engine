import base64
import ctypes
import gc
import io
import json
import os
import re
import shutil
import signal
import stat
import subprocess
import tempfile
import threading
import time
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")

import gradio as gr
import httpx
import psutil
from huggingface_hub import hf_hub_download
from PIL import Image

try:
    import spaces
except ImportError:
    class _FallbackSpaces:
        @staticmethod
        def GPU(fn=None, **kwargs):
            return fn if fn is not None else (lambda f: f)
    spaces = _FallbackSpaces()

# ==============================================================================
# [PENANDA FUNGSI: KONFIGURASI_UTAMA_QWEN_TURBO_ENGINE]
# ==============================================================================
MODEL_REPO = os.getenv("HF_MODEL_REPO", "braderdin007/qwen4-35b-a3b-engram-q8-gguf")
LLAMA_CPP_LATEST_API = "https://api.github.com/repos/ggml-org/llama.cpp/releases/latest"
LLAMA_CPP_GIT_URL = "https://github.com/ggml-org/llama.cpp.git"

DISK_CACHE_DIR = Path(os.getenv("QWEN_TURBO_CACHE_DIR", "/tmp/qwen_turbo_cache"))
DISK_CACHE_DIR.mkdir(parents=True, exist_ok=True)
LLAMA_BIN_DIR = DISK_CACHE_DIR / "llama_cpp_bin"

DEFAULT_ENGINE_ID = "qwen4_35b_a3b_ud_q4_k_m"
ENGINE_REGISTRY: Dict[str, Dict[str, Any]] = {
    "qwen4_35b_a3b_ud_q4_k_m": {
        "repo_id": MODEL_REPO,
        "model_rel": "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
        "model_min_mb": 22000.0,
        "mmproj_rel": "UD-Q4_K_M/mmproj-BF16.gguf",
        "mmproj_min_mb": 850.0,
        "engram_rel": "engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file",
        "engram_min_mb": 20000.0,
        "mtp_rel": "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf",
        "mtp_min_mb": 1900.0,
        "port": int(os.getenv("LLAMA_SERVER_PORT", "8081")),
        "estimated_ram_gib": 32.0,
        "supports_vision": True,
        "mtp_draft_n_max": int(os.getenv("MTP_DRAFT_N_MAX", "3")),
        "kv_type_k": os.getenv("KV_CACHE_TYPE_K", "q8_0"),
        "kv_type_v": os.getenv("KV_CACHE_TYPE_V", "q8_0"),
    }
}

# Konkurensi & Konteks (Pilihan A: 128K total dibahagi merata kepada slot selari)
MAX_LLM_CONCURRENT = int(os.getenv("MAX_LLM_CONCURRENT", "10"))
MAX_VLM_CONCURRENT = int(os.getenv("MAX_VLM_CONCURRENT", "10"))
MAX_TOTAL_WORKERS = MAX_LLM_CONCURRENT + MAX_VLM_CONCURRENT
PARALLEL_SLOTS = int(os.getenv("PARALLEL_SLOTS", str(MAX_LLM_CONCURRENT)))

DEFAULT_N_CTX = int(os.getenv("DEFAULT_N_CTX", "262144"))
DEFAULT_MAX_TOKENS = int(os.getenv("DEFAULT_MAX_TOKENS", "8192"))

# Pengurusan Memori & Auto-Unload (1 jam)
CONTAINER_RAM_CAP_GB = 104.0
SAFE_MIN_FREE_RAM_GB = 10.0
IDLE_UNLOAD_SECONDS = float(os.getenv("IDLE_UNLOAD_SECONDS", "3600.0"))

# Preset sampling rasmi Qwen4
QWEN4_THINKING_SAMPLING: Dict[str, Any] = {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "min_p": 0.0,
    "presence_penalty": 0.0,
    "repeat_penalty": 1.0,
}
QWEN4_NON_THINKING_SAMPLING: Dict[str, Any] = {
    "temperature": 0.7,
    "top_p": 0.80,
    "top_k": 20,
    "min_p": 0.0,
    "presence_penalty": 1.5,
    "repeat_penalty": 1.0,
}

_THINK_BLOCK_RE = re.compile(r"<think>[\s\S]*?(?:</think>|$)", flags=re.IGNORECASE)
_BOOTED_AT_UTC = datetime.now(timezone.utc).isoformat()
_LLAMA_BIN_CACHE: Dict[str, Any] = {"bin": None, "env": None, "help": "", "source": ""}


# ==============================================================================
# [PENANDA FUNGSI: TELEMETRI_PERKAKASAN_CGROUP]
# ==============================================================================
def get_container_ram_stats() -> Dict[str, float]:
    si_to_gib = (1000.0 ** 3) / (1024.0 ** 3)
    limit_bytes = int(CONTAINER_RAM_CAP_GB * (1000 ** 3))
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

    limit_gib = round(limit_bytes / (1024 ** 3), 2)
    used_gib = round(used_bytes / (1024 ** 3), 2)
    free_gib = round(max(0.0, limit_gib - used_gib), 2)
    limit_gb_si = round(limit_bytes / (1000 ** 3), 2)
    used_gb_si = round(used_bytes / (1000 ** 3), 2)
    pct = round((used_gib / max(0.1, limit_gib)) * 100.0, 1)
    return {
        "ram_used_gib": used_gib,
        "ram_limit_gib": limit_gib,
        "ram_free_gib": free_gib,
        "ram_used_gb_si": used_gb_si,
        "ram_limit_gb_si": limit_gb_si,
        "ram_percent": pct,
        "safe_min_free_ram_gib": round(SAFE_MIN_FREE_RAM_GB * si_to_gib, 2),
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

    total_vcpus = (
        max(2, min(32, int(round(quota_vcpus))))
        if quota_vcpus is not None
        else max(4, min(16, logical_cpus))
    )
    return {
        "logical_vcpus_host": logical_cpus,
        "cgroup_cpu_max": raw_cpu_max,
        "cgroup_vcpu_quota": quota_vcpus if quota_vcpus is not None else float(total_vcpus),
        "effective_threads": total_vcpus,
    }


def _force_linux_malloc_trim() -> None:
    gc.collect()
    try:
        libc = ctypes.CDLL("libc.so.6")
        libc.malloc_trim(0)
    except Exception:
        pass


def _resolve_hf_token() -> Optional[str]:
    for env_key in ("SSE_HF_TOKEN", "HF_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        val = os.getenv(env_key, "").strip()
        if val:
            return val
    return None


# ==============================================================================
# [PENANDA FUNGSI: PENGURUS_BINARI_LLAMA_SERVER]
# ==============================================================================
def _probe_llama_server(binary: Path) -> Optional[Tuple[Dict[str, str], str]]:
    if not binary.exists() or not binary.is_file():
        return None
    try:
        binary.chmod(binary.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        env_chk = os.environ.copy()
        prev_ld = env_chk.get("LD_LIBRARY_PATH", "")
        env_chk["LD_LIBRARY_PATH"] = f"{binary.parent}:{prev_ld}" if prev_ld else str(binary.parent)
        proc = subprocess.run([str(binary), "--help"], env=env_chk, capture_output=True, text=True, timeout=15)
        help_txt = f"{proc.stdout}\n{proc.stderr}"
        if proc.returncode in (0, 1) and "--model" in help_txt and "--ctx-size" in help_txt:
            return env_chk, help_txt
    except Exception:
        pass
    return None


def _ensure_llama_server_binary(force_rebuild: bool = False) -> Tuple[Path, Dict[str, str], str]:
    if (
        not force_rebuild
        and _LLAMA_BIN_CACHE["bin"] is not None
        and Path(_LLAMA_BIN_CACHE["bin"]).exists()
    ):
        return Path(_LLAMA_BIN_CACHE["bin"]), _LLAMA_BIN_CACHE["env"], _LLAMA_BIN_CACHE["help"]

    LLAMA_BIN_DIR.mkdir(parents=True, exist_ok=True)
    local_bin = LLAMA_BIN_DIR / "llama-server"

    if not force_rebuild:
        probed = _probe_llama_server(local_bin)
        if probed is not None:
            env_ready, help_txt = probed
            _LLAMA_BIN_CACHE.update({
                "bin": str(local_bin),
                "env": env_ready,
                "help": help_txt,
                "source": "disk-cache",
            })
            return local_bin, env_ready, help_txt

    # 1. Cuba muat turun release CPU rasmi Linux x64 daripada ggml-org/llama.cpp
    try:
        req = urllib.request.Request(
            LLAMA_CPP_LATEST_API,
            headers={"Accept": "application/vnd.github+json", "User-Agent": "QwenTurboEngine-HF/1.0"},
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            rel_data = json.loads(resp.read().decode("utf-8"))

        tag_name = str(rel_data.get("tag_name") or "latest")
        assets = rel_data.get("assets", [])
        chosen = next(
            (
                a for a in assets
                if "ubuntu" in a.get("name", "").lower()
                and "x64" in a.get("name", "").lower()
                and a.get("name", "").lower().endswith(".tar.gz")
                and not any(
                    g in a.get("name", "").lower()
                    for g in ("cuda", "rocm", "vulkan", "sycl", "opencl", "hip", "kompute")
                )
            ),
            None,
        )
        if chosen is None:
            chosen = next(
                (
                    a for a in assets
                    if "ubuntu" in a.get("name", "").lower()
                    and "x64" in a.get("name", "").lower()
                    and a.get("name", "").lower().endswith(".zip")
                    and not any(
                        g in a.get("name", "").lower()
                        for g in ("cuda", "rocm", "vulkan", "sycl", "opencl", "hip", "kompute")
                    )
                ),
                None,
            )

        if chosen is not None:
            asset_name = str(chosen.get("name") or "")
            print(f"[LLAMA-SERVER] Memuat turun release CPU {tag_name}: {asset_name}...", flush=True)
            tmp_dir = Path(tempfile.mkdtemp(prefix="llama_cpp_dl_"))
            try:
                archive_path = tmp_dir / asset_name
                with urllib.request.urlopen(chosen["browser_download_url"], timeout=300) as dl, open(archive_path, "wb") as out_f:
                    shutil.copyfileobj(dl, out_f)
                extract_dir = tmp_dir / "extracted"
                extract_dir.mkdir(parents=True, exist_ok=True)
                if asset_name.lower().endswith(".zip"):
                    with zipfile.ZipFile(archive_path, "r") as zf:
                        zf.extractall(extract_dir)
                else:
                    shutil.unpack_archive(str(archive_path), str(extract_dir))

                found_srv = next((p for p in extract_dir.rglob("llama-server") if p.is_file()), None)
                if found_srv is not None:
                    shutil.copy2(found_srv, local_bin)
                    for so_file in found_srv.parent.rglob("*.so*"):
                        if so_file.is_file():
                            shutil.copy2(so_file, LLAMA_BIN_DIR / so_file.name)
                    probed = _probe_llama_server(local_bin)
                    if probed is not None:
                        env_ready, help_txt = probed
                        _LLAMA_BIN_CACHE.update({
                            "bin": str(local_bin),
                            "env": env_ready,
                            "help": help_txt,
                            "source": f"github-release:{tag_name}:{asset_name}",
                        })
                        return local_bin, env_ready, help_txt
            finally:
                shutil.rmtree(tmp_dir, ignore_errors=True)
    except Exception as exc:
        print(f"[LLAMA-SERVER] Muat turun release gagal ({exc}), cuba bina dari sumber...", flush=True)

    # 2. Fallback: bina dari master ggml-org/llama.cpp (-DGGML_CUDA=OFF)
    src_dir = DISK_CACHE_DIR / "llama_cpp_src"
    build_dir = src_dir / "build"
    if not src_dir.exists():
        subprocess.run(["git", "clone", "--depth", "1", LLAMA_CPP_GIT_URL, str(src_dir)], check=True, timeout=300)
    nproc = str(get_container_cpu_stats()["effective_threads"])
    subprocess.run(
        [
            "cmake", str(src_dir), "-B", str(build_dir),
            "-DBUILD_SHARED_LIBS=OFF", "-DGGML_CUDA=OFF", "-DCMAKE_BUILD_TYPE=Release",
        ],
        check=True,
        timeout=300,
    )
    subprocess.run(
        [
            "cmake", "--build", str(build_dir), "--config", "Release",
            "-j", nproc, "--target", "llama-server",
        ],
        check=True,
        timeout=900,
    )
    built_bin = build_dir / "bin" / "llama-server"
    shutil.copy2(built_bin, local_bin)
    probed = _probe_llama_server(local_bin)
    if probed is None:
        raise RuntimeError("Binari llama-server gagal disahkan selepas dibina dari sumber.")
    env_ready, help_txt = probed
    _LLAMA_BIN_CACHE.update({
        "bin": str(local_bin),
        "env": env_ready,
        "help": help_txt,
        "source": "cmake-source-build",
    })
    return local_bin, env_ready, help_txt


# ==============================================================================
# [PENANDA FUNGSI: PENGURUS_CACHE_DISK_MODEL]
# ==============================================================================
CACHE_STATUS: Dict[str, Any] = {
    "ok": False,
    "hardware_mode": "CPU Container Only (16 vCPU + 104 GB SI / 96.86 GiB RAM — ZeroGPU Disabled)",
    "model_repo": MODEL_REPO,
    "cache_dir": str(DISK_CACHE_DIR),
    "models_ready": [],
    "llama_server_ready": False,
    "llama_server_source": "",
    "llama_flags_detected": {},
    "last_error": "",
    "booted_at_utc": _BOOTED_AT_UTC,
    "hydrated_at_utc": "",
}
_CACHE_LOCK = threading.Lock()


def _detect_qwen4_flags(help_txt: str) -> Dict[str, bool]:
    return {
        "ple_engram": "--ple" in help_txt,
        "load_mode_mmap": "--load-mode" in help_txt,
        "lazy_mode": "--lazy-mode" in help_txt,
        "override_tensor": "-ot" in help_txt or "--override-tensor" in help_txt,
        "spec_draft_mtp": "--spec-type" in help_txt and "--spec-draft-n-max" in help_txt,
        "model_draft_flag": "-md" in help_txt or "--model-draft" in help_txt,
        "kv_quant_ctk_ctv": "-ctk" in help_txt and "-ctv" in help_txt,
        "flash_attn": "--flash-attn" in help_txt or "-fa" in help_txt,
        "parallel_slots": "-np" in help_txt or "--parallel" in help_txt,
        "reasoning_flag": "--reasoning" in help_txt,
        "mmproj_flag": "--mmproj" in help_txt,
    }


def _ensure_repo_file(repo_id: str, rel_path: str, min_mb: float, force: bool = False) -> Path:
    target = DISK_CACHE_DIR / rel_path
    min_bytes = int(min_mb * 1024 * 1024)
    if not force and target.exists() and target.stat().st_size >= min_bytes:
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    token = _resolve_hf_token()
    print(f"[DISK CACHE] Memuat turun {rel_path} dari {repo_id}...", flush=True)
    dl_path = hf_hub_download(repo_id=repo_id, filename=rel_path, token=token)
    tmp_path = target.parent / f".tmp_{target.name}"
    shutil.copy2(dl_path, tmp_path)
    tmp_path.replace(target)
    try:
        Path(dl_path).unlink(missing_ok=True)
    except Exception:
        pass
    hf_hub_cache = Path.home() / ".cache" / "huggingface" / "hub"
    if hf_hub_cache.exists():
        shutil.rmtree(hf_hub_cache, ignore_errors=True)
    _force_linux_malloc_trim()
    return target


def hydrate_disk_cache(force: bool = False, engine_id: str = DEFAULT_ENGINE_ID) -> Dict[str, Any]:
    with _CACHE_LOCK:
        try:
            spec = ENGINE_REGISTRY[engine_id]
            _bin_path, _env, help_txt = _ensure_llama_server_binary(force_rebuild=False)
            flags_map = _detect_qwen4_flags(help_txt)

            ready_files: List[Dict[str, Any]] = []
            for path_key, min_key in (
                ("model_rel", "model_min_mb"),
                ("mmproj_rel", "mmproj_min_mb"),
                ("engram_rel", "engram_min_mb"),
                ("mtp_rel", "mtp_min_mb"),
            ):
                rel = spec.get(path_key)
                if not rel:
                    continue
                fp = _ensure_repo_file(
                    repo_id=spec["repo_id"],
                    rel_path=str(rel),
                    min_mb=float(spec.get(min_key, 1.0)),
                    force=force,
                )
                ready_files.append({
                    "file": str(rel),
                    "size_mb": round(fp.stat().st_size / (1024 ** 2), 2),
                })

            CACHE_STATUS.update({
                "ok": True,
                "models_ready": ready_files,
                "models_cached_count": len(ready_files),
                "llama_server_ready": True,
                "llama_server_source": _LLAMA_BIN_CACHE.get("source", ""),
                "llama_flags_detected": flags_map,
                "last_error": "",
                "hydrated_at_utc": datetime.now(timezone.utc).isoformat(),
            })
        except Exception as exc:
            CACHE_STATUS["ok"] = False
            CACHE_STATUS["last_error"] = str(exc)
            print(f"[RALAT CACHE] {exc}", flush=True)
    return get_health_status()


# ==============================================================================
# [PENANDA FUNGSI: PENGURUS_PROSES_LRU_LLAMA_SERVER]
# ==============================================================================
class ManagedServerProcess:
    def __init__(self, engine_id: str, spec: Dict[str, Any], n_ctx: int, parallel: int) -> None:
        self.engine_id = engine_id
        self.spec = spec
        self.port = int(spec["port"])
        self.n_ctx = int(n_ctx)
        self.parallel = int(parallel)
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.proc: Optional[subprocess.Popen] = None
        self.last_used = time.time()
        self.active_requests = 0
        self.started_at_utc = ""
        self.launch_cmd: List[str] = []

    def is_alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def start(self) -> None:
        if self.is_alive():
            return

        bin_path, env_ready, help_txt = _ensure_llama_server_binary(force_rebuild=False)
        flags = _detect_qwen4_flags(help_txt)
        threads = get_container_cpu_stats()["effective_threads"]

        model_path = DISK_CACHE_DIR / self.spec["model_rel"]
        mmproj_path = DISK_CACHE_DIR / self.spec["mmproj_rel"] if self.spec.get("mmproj_rel") else None
        engram_path = DISK_CACHE_DIR / self.spec["engram_rel"] if self.spec.get("engram_rel") else None
        mtp_path = DISK_CACHE_DIR / self.spec["mtp_rel"] if self.spec.get("mtp_rel") else None

        cmd: List[str] = [
            str(bin_path),
            "--model", str(model_path),
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "-c", str(self.n_ctx),
            "-t", str(threads),
            "-tb", str(threads),
        ]

        if flags["parallel_slots"]:
            cmd.extend(["-np", str(self.parallel)])
        if mmproj_path and mmproj_path.exists() and flags["mmproj_flag"]:
            cmd.extend(["--mmproj", str(mmproj_path)])
        if engram_path and engram_path.exists() and flags["ple_engram"]:
            cmd.extend(["--ple", str(engram_path)])
        if flags["load_mode_mmap"]:
            cmd.extend(["--load-mode", "mmap"])
        if flags["lazy_mode"]:
            cmd.extend(["--lazy-mode", "on"])
        if flags["override_tensor"]:
            cmd.extend(["-ot", "per_layer_token_embd=CPU"])
        if flags["spec_draft_mtp"] and int(self.spec.get("mtp_draft_n_max", 0)) > 0:
            if mtp_path and mtp_path.exists() and flags.get("model_draft_flag"):
                cmd.extend(["-md", str(mtp_path)])
            cmd.extend(["--spec-type", "draft-mtp", "--spec-draft-n-max", str(self.spec["mtp_draft_n_max"])])
        if flags["kv_quant_ctk_ctv"]:
            cmd.extend(["-ctk", str(self.spec.get("kv_type_k", "q8_0")), "-ctv", str(self.spec.get("kv_type_v", "q8_0"))])
        if flags["flash_attn"]:
            cmd.extend(["--flash-attn", "on"])

        self.launch_cmd = cmd
        print(f"[LLAMA-SERVER] Melancarkan {self.engine_id}: {' '.join(cmd)}", flush=True)
        self.proc = subprocess.Popen(
            cmd,
            env=env_ready,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            preexec_fn=os.setsid,
        )

        # Tunggu endpoint /health sedia (cold load 23.7 GB + mmap engram 21.8 GB)
        deadline = time.time() + 420.0
        with httpx.Client(timeout=5.0) as client:
            while time.time() < deadline:
                if not self.is_alive():
                    out_tail = ""
                    try:
                        if self.proc and self.proc.stdout:
                            out_tail = self.proc.stdout.read()[-1200:]
                    except Exception:
                        pass
                    raise RuntimeError(f"llama-server terhenti awal (rc={self.proc.returncode if self.proc else 'none'}): {out_tail}")
                try:
                    r = client.get(f"{self.base_url}/health")
                    if r.status_code == 200:
                        self.last_used = time.time()
                        self.started_at_utc = datetime.now(timezone.utc).isoformat()
                        print(f"[LLAMA-SERVER] {self.engine_id} sedia di {self.base_url}!", flush=True)
                        return
                except Exception:
                    pass
                time.sleep(2.0)

        self.stop()
        raise TimeoutError(f"llama-server {self.engine_id} gagal sedia dalam 420s.")

    def stop(self) -> None:
        if self.proc is None:
            return
        try:
            if self.proc.poll() is None:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
                try:
                    self.proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
                    self.proc.wait(timeout=5)
        except Exception:
            pass
        self.proc = None
        self.started_at_utc = ""
        _force_linux_malloc_trim()


class LlamaServerPoolManager:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sems: Dict[str, threading.BoundedSemaphore] = {
            "LLM": threading.BoundedSemaphore(MAX_LLM_CONCURRENT),
            "VLM": threading.BoundedSemaphore(MAX_VLM_CONCURRENT),
        }
        self._servers: Dict[str, ManagedServerProcess] = {}
        self._active_by_kind: Dict[str, int] = {"LLM": 0, "VLM": 0}
        self._queued_by_kind: Dict[str, int] = {"LLM": 0, "VLM": 0}
        self._total_queued_events = 0
        self._total_auto_unloads = 0
        self._last_idle_ts = time.time()

    def _evict_lru_idle_locked(self, exclude_id: Optional[str] = None) -> int:
        candidates = [
            srv for eid, srv in self._servers.items()
            if eid != exclude_id and srv.active_requests == 0 and srv.is_alive()
        ]
        if not candidates:
            return 0
        candidates.sort(key=lambda s: s.last_used)
        victim = candidates[0]
        victim.stop()
        self._servers.pop(victim.engine_id, None)
        self._total_auto_unloads += 1
        print(f"[LRU UNLOAD] Model {victim.engine_id} dinyahmuat dari RAM (cache disk kekal).", flush=True)
        return 1

    def acquire(
        self,
        kind: str,
        engine_id: str = DEFAULT_ENGINE_ID,
        n_ctx: int = DEFAULT_N_CTX,
    ) -> ManagedServerProcess:
        norm_kind = "VLM" if str(kind).upper() == "VLM" else "LLM"
        if engine_id not in ENGINE_REGISTRY:
            raise ValueError(f"Engine tidak dikenali: '{engine_id}'.")
        if not CACHE_STATUS["ok"]:
            hydrate_disk_cache(force=False, engine_id=engine_id)
        if not CACHE_STATUS["ok"]:
            raise RuntimeError(f"Cache disk belum sedia: {CACHE_STATUS.get('last_error')}")

        limit = MAX_VLM_CONCURRENT if norm_kind == "VLM" else MAX_LLM_CONCURRENT
        with self._lock:
            self._queued_by_kind[norm_kind] += 1
            if self._active_by_kind[norm_kind] >= limit:
                self._total_queued_events += 1

        sem = self._sems[norm_kind]
        sem.acquire()
        try:
            with self._lock:
                self._queued_by_kind[norm_kind] = max(0, self._queued_by_kind[norm_kind] - 1)
                self._active_by_kind[norm_kind] += 1

                srv = self._servers.get(engine_id)
                if srv is None or not srv.is_alive():
                    spec = ENGINE_REGISTRY[engine_id]
                    needed_free_gib = float(spec["estimated_ram_gib"]) + get_container_ram_stats()["safe_min_free_ram_gib"]
                    while get_container_ram_stats()["ram_free_gib"] < needed_free_gib:
                        if self._evict_lru_idle_locked(exclude_id=engine_id) == 0:
                            break
                    srv = ManagedServerProcess(
                        engine_id=engine_id,
                        spec=spec,
                        n_ctx=int(n_ctx),
                        parallel=PARALLEL_SLOTS,
                    )
                    self._servers[engine_id] = srv

                srv.active_requests += 1
                srv.last_used = time.time()

            # Pastikan proses sudah hidup (di luar kunci utama jika perlu tunggu boot)
            if not srv.is_alive():
                srv.start()
            return srv
        except Exception:
            with self._lock:
                self._active_by_kind[norm_kind] = max(0, self._active_by_kind[norm_kind] - 1)
                if engine_id in self._servers:
                    self._servers[engine_id].active_requests = max(0, self._servers[engine_id].active_requests - 1)
                if sum(self._active_by_kind.values()) == 0:
                    self._last_idle_ts = time.time()
            sem.release()
            raise

    def release(self, srv: Optional[ManagedServerProcess], kind: str) -> None:
        norm_kind = "VLM" if str(kind).upper() == "VLM" else "LLM"
        with self._lock:
            if srv is not None:
                srv.active_requests = max(0, srv.active_requests - 1)
                srv.last_used = time.time()
            self._active_by_kind[norm_kind] = max(0, self._active_by_kind[norm_kind] - 1)
            if sum(self._active_by_kind.values()) == 0:
                self._last_idle_ts = time.time()
        self._sems[norm_kind].release()

    def unload_idle(self) -> int:
        removed = 0
        with self._lock:
            for eid in list(self._servers.keys()):
                srv = self._servers[eid]
                if srv.active_requests == 0:
                    srv.stop()
                    self._servers.pop(eid, None)
                    removed += 1
                    self._total_auto_unloads += 1
        if removed > 0:
            print(f"[MANUAL UNLOAD] {removed} proses model dinyahmuat dari RAM (cache disk kekal).", flush=True)
        return removed

    def watchdog_tick(self) -> None:
        now = time.time()
        removed = 0
        with self._lock:
            for eid in list(self._servers.keys()):
                srv = self._servers[eid]
                if srv.active_requests == 0 and (now - srv.last_used) >= IDLE_UNLOAD_SECONDS:
                    srv.stop()
                    self._servers.pop(eid, None)
                    removed += 1
                    self._total_auto_unloads += 1
        if removed > 0:
            print(f"[WATCHDOG] Melahu >{IDLE_UNLOAD_SECONDS}s — {removed} proses model dinyahmuat.", flush=True)

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            ram = get_container_ram_stats()
            loaded = [
                {
                    "engine_id": eid,
                    "alive": srv.is_alive(),
                    "port": srv.port,
                    "n_ctx_total": srv.n_ctx,
                    "parallel_slots": srv.parallel,
                    "ctx_per_slot_approx": srv.n_ctx // max(1, srv.parallel),
                    "active_requests": srv.active_requests,
                    "idle_seconds": round(max(0.0, time.time() - srv.last_used), 1),
                    "started_at_utc": srv.started_at_utc,
                }
                for eid, srv in self._servers.items()
            ]
            return {
                **ram,
                "max_llm_concurrent": MAX_LLM_CONCURRENT,
                "max_vlm_concurrent": MAX_VLM_CONCURRENT,
                "parallel_slots": PARALLEL_SLOTS,
                "default_n_ctx_total": DEFAULT_N_CTX,
                "ctx_per_slot_approx": DEFAULT_N_CTX // max(1, PARALLEL_SLOTS),
                "default_max_tokens": DEFAULT_MAX_TOKENS,
                "idle_unload_seconds": IDLE_UNLOAD_SECONDS,
                "active_llm_calls": self._active_by_kind["LLM"],
                "active_vlm_calls": self._active_by_kind["VLM"],
                "queued_llm_waiting": self._queued_by_kind["LLM"],
                "queued_vlm_waiting": self._queued_by_kind["VLM"],
                "total_queued_events": self._total_queued_events,
                "total_auto_unloads": self._total_auto_unloads,
                "loaded_models": loaded,
                "disk_cache_retained": True,
            }


POOL_MANAGER = LlamaServerPoolManager()


# ==============================================================================
# [PENANDA FUNGSI: INFERENS_LLM_VLM_DAN_PENAPIS_THINK]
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


def _build_sampling_params(req: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    raw_effort = str(req.get("reasoning_effort") or "").strip().lower()
    enable_thinking = req.get("enable_thinking", None)

    if enable_thinking is False or raw_effort == "off":
        is_thinking = False
        effort = "off"
    elif raw_effort in ("xhigh", "high", "low"):
        is_thinking = True
        effort = raw_effort
    else:
        is_thinking = True
        effort = "high"

    preset = QWEN4_THINKING_SAMPLING if is_thinking else QWEN4_NON_THINKING_SAMPLING
    sampling: Dict[str, Any] = {
        "temperature": float(req.get("temperature", preset["temperature"])),
        "top_p": float(req.get("top_p", preset["top_p"])),
        "top_k": int(req.get("top_k", preset["top_k"])),
        "min_p": float(req.get("min_p", preset["min_p"])),
        "presence_penalty": float(req.get("presence_penalty", preset["presence_penalty"])),
        "repeat_penalty": float(req.get("repeat_penalty", preset["repeat_penalty"])),
        "max_tokens": int(req.get("max_tokens", DEFAULT_MAX_TOKENS)),
    }
    chat_template_kwargs: Dict[str, Any] = {
        "enable_thinking": is_thinking,
        "reasoning_effort": effort,
        "preserve_thinking": bool(req.get("preserve_thinking", True)),
    }
    return sampling, chat_template_kwargs


def _call_llama_server_chat(
    *,
    kind: str,
    req: Dict[str, Any],
    chat_msgs: List[Dict[str, Any]],
) -> Dict[str, Any]:
    t_wait = time.perf_counter()
    srv: Optional[ManagedServerProcess] = None
    try:
        engine_id = str(req.get("engine_id") or DEFAULT_ENGINE_ID).strip()
        n_ctx = int(req.get("n_ctx", DEFAULT_N_CTX))
        strip_think = bool(req.get("strip_think", True))
        json_mode = bool(req.get("json_mode", False))

        sampling, template_kwargs = _build_sampling_params(req)
        srv = POOL_MANAGER.acquire(kind=kind, engine_id=engine_id, n_ctx=n_ctx)
        queue_wait_sec = round(time.perf_counter() - t_wait, 3)

        body: Dict[str, Any] = {
            "messages": chat_msgs,
            "stream": False,
            **sampling,
            "chat_template_kwargs": template_kwargs,
        }
        if json_mode:
            body["response_format"] = {"type": "json_object"}

        t_inf = time.perf_counter()
        with httpx.Client(timeout=600.0) as client:
            resp = client.post(f"{srv.base_url}/v1/chat/completions", json=body)
            resp.raise_for_status()
            data = resp.json()
        infer_sec = round(time.perf_counter() - t_inf, 3)

        msg = data["choices"][0]["message"]
        raw_content = msg.get("content") or ""
        reasoning_content = msg.get("reasoning_content") or ""
        clean_content = _clean_output_text(raw_content, strip_think=strip_think)

        result: Dict[str, Any] = {
            "ok": True,
            "mode": kind,
            "engine_id": engine_id,
            "model": ENGINE_REGISTRY[engine_id]["model_rel"],
            "reasoning_effort": template_kwargs["reasoning_effort"],
            "text": clean_content,
            "usage": data.get("usage", {}),
            "timings": data.get("timings", {}),
            "metrics": {
                "queue_wait_sec": queue_wait_sec,
                "infer_sec": infer_sec,
                "n_ctx_total": srv.n_ctx,
                "parallel_slots": srv.parallel,
                "pool_snapshot": POOL_MANAGER.snapshot(),
            },
        }
        if not strip_think and reasoning_content:
            result["reasoning_content"] = reasoning_content
        return result
    except Exception as exc:
        return {"ok": False, "mode": kind, "error": str(exc)}
    finally:
        POOL_MANAGER.release(srv, kind=kind)


def run_llm_inference(payload_json: str) -> Dict[str, Any]:
    req = json.loads(payload_json) if isinstance(payload_json, str) else payload_json
    prompt = str(req.get("prompt") or req.get("user_prompt") or "").strip()
    messages = req.get("messages")
    if not prompt and not messages:
        return {"ok": False, "mode": "LLM", "error": "Parameter `prompt` atau `messages` diperlukan."}

    system_prompt = str(req.get("system_prompt") or "").strip()
    if isinstance(messages, list) and messages:
        chat_msgs = messages
    elif system_prompt:
        chat_msgs = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ]
    else:
        chat_msgs = [{"role": "user", "content": prompt}]
    return _call_llama_server_chat(kind="LLM", req=req, chat_msgs=chat_msgs)


def run_vlm_inference(payload_json: str) -> Dict[str, Any]:
    req = json.loads(payload_json) if isinstance(payload_json, str) else payload_json
    prompt = str(req.get("prompt") or req.get("user_prompt") or "").strip()
    if not prompt:
        return {"ok": False, "mode": "VLM", "error": "Parameter `prompt` diperlukan untuk VLM."}
    image_raw = str(req.get("image_b64") or req.get("image_url") or req.get("image") or "").strip()
    if not image_raw:
        return {"ok": False, "mode": "VLM", "error": "Parameter `image_b64` atau `image_url` diperlukan untuk VLM."}

    data_uri = _normalize_image_to_data_uri(image_raw)
    system_prompt = str(req.get("system_prompt") or "").strip()
    user_msg = {
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": data_uri}},
            {"type": "text", "text": prompt},
        ],
    }
    chat_msgs = [{"role": "system", "content": system_prompt}, user_msg] if system_prompt else [user_msg]
    return _call_llama_server_chat(kind="VLM", req=req, chat_msgs=chat_msgs)


def run_unified_inference(payload_json: str) -> Dict[str, Any]:
    req = json.loads(payload_json) if isinstance(payload_json, str) else payload_json
    has_img = bool(str(req.get("image_b64") or req.get("image_url") or req.get("image") or "").strip())
    mode = str(req.get("mode") or ("VLM" if has_img else "LLM")).upper().strip()
    if mode == "VLM" or has_img:
        return run_vlm_inference(json.dumps(req))
    return run_llm_inference(json.dumps(req))


# ==============================================================================
# [PENANDA FUNGSI: ZEROGPU_STUB_WAJIB_DAN_SUPERVISOR]
# ==============================================================================
@spaces.GPU(duration=10)
def gpu_probe_slot() -> Dict[str, Any]:
    """Penanda syarat startup platform [wajib]; tidak pernah dipanggil dalam aliran CPU utama."""
    return {"ok": True, "mode": "zero-probe-idle", "checked_at_utc": datetime.now(timezone.utc).isoformat()}


def force_unload_ram() -> Dict[str, Any]:
    POOL_MANAGER.unload_idle()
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
        "memory_and_pool": POOL_MANAGER.snapshot(),
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def _background_supervisor() -> None:
    hydrate_disk_cache(force=False, engine_id=DEFAULT_ENGINE_ID)
    while True:
        time.sleep(15)
        POOL_MANAGER.watchdog_tick()


threading.Thread(target=_background_supervisor, daemon=True).start()


# ==============================================================================
# [PENANDA FUNGSI: ANTARAMUKA_GRADIO_API]
# ==============================================================================
with gr.Blocks(title="Qwen-Turbo-Engine — Qwen4-35B-A3B UD-Q4_K_M + Engram Q8_0 + MTP (CPU)") as demo:
    gr.Markdown(
        "## Qwen-Turbo-Engine — Qwen4-35B-A3B (UD-Q4_K_M + Engram Q8_0 mmap + MTP + KV Q8_0)\n"
        f"- **Konteks Total:** `{DEFAULT_N_CTX}` dibahagi `{PARALLEL_SLOTS}` slot selari (~`{DEFAULT_N_CTX // max(1, PARALLEL_SLOTS)}` token/slot).\n"
        f"- **Konkurensi:** LLM maks `{MAX_LLM_CONCURRENT}`, VLM maks `{MAX_VLM_CONCURRENT}` | **Auto-Unload:** `{int(IDLE_UNLOAD_SECONDS // 60)}` minit.\n"
        "- **ZeroGPU:** Dilumpuhkan dalam aliran CPU utama (`@spaces.GPU` kekal sebagai stub wajib)."
    )
    status_box = gr.JSON(value=get_health_status, label="Status Cache Disk, llama-server & Telemetri RAM/CPU")
    api_in = gr.Textbox(
        label="API Payload JSON (LLM / VLM)",
        value='{"mode": "LLM", "prompt": "Terangkan dalam 2 ayat apa kelebihan seni bina MoE.", "reasoning_effort": "off", "max_tokens": 256}',
        lines=3,
    )
    api_out = gr.JSON(label="API Response JSON")

    with gr.Row():
        health_btn = gr.Button("Semak & Segerak Cache Qwen4", variant="primary")
        llm_btn = gr.Button("LLM (Teks)", variant="secondary")
        vlm_btn = gr.Button("VLM (Imej + Teks)", variant="secondary")
        unload_btn = gr.Button("Unload RAM Melahu", variant="secondary")
        probe_btn = gr.Button("GPU Probe (Optional)", variant="secondary")

    health_btn.click(fn=hydrate_disk_cache, outputs=status_box, api_name="health")
    llm_btn.click(fn=run_llm_inference, inputs=api_in, outputs=api_out, api_name="llm_chat")
    vlm_btn.click(fn=run_vlm_inference, inputs=api_in, outputs=api_out, api_name="vlm_chat")
    unified_btn = gr.Button("Unified Auto (LLM/VLM)", visible=False)
    unified_btn.click(fn=run_unified_inference, inputs=api_in, outputs=api_out, api_name="generate")
    unload_btn.click(fn=force_unload_ram, outputs=status_box, api_name="unload")
    probe_btn.click(fn=gpu_probe_slot, outputs=api_out, api_name="gpu_probe")

demo.queue(default_concurrency_limit=MAX_TOTAL_WORKERS, max_size=256)
demo.launch(server_name="0.0.0.0", server_port=7860, ssr_mode=False)
