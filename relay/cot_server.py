"""Managed llama-server runner, GPU/RAM watchdogs, and HTTP helpers for cot_loop_eval."""

from __future__ import annotations
import ctypes
import json
import os
import subprocess
import sys
import threading
import time
from typing import Any
import urllib.request
from cot_config import (
    ARMS,
    DEFAULT_CTX,
    DEFAULT_EXE,
    DEFAULT_HOST,
    DEFAULT_MAX_TOKENS,
    DEFAULT_NP,
    DEFAULT_PORT,
    DEFAULT_UB,
    FALLBACK_EXE,
    GPU_LOCK_PATH,
    LOCK_OWNER,
    LOOP_ENV_PREFIXES,
    MAX_PROBE_FAILURES,
    RAM_FLOOR_MIB,
)

# ---------------------------------------------------------------------------
# Server environment, command line, GPU lock & VRAM monitor
# ---------------------------------------------------------------------------


def resolve_server_exe(exe: str | None = None) -> str:
    if exe:
        return exe
    if os.path.exists(DEFAULT_EXE):
        return DEFAULT_EXE
    if os.path.exists(FALLBACK_EXE):
        return FALLBACK_EXE
    return DEFAULT_EXE


def build_server_env(base_env: dict[str, str], arm: str) -> dict[str, str]:
    if arm not in ARMS:
        raise ValueError(f"Unknown arm: {arm!r}")
    env = {
        k: v
        for k, v in base_env.items()
        if not any(k.startswith(pfx) for pfx in LOOP_ENV_PREFIXES)
    }
    env.update(ARMS[arm])
    return env


def build_server_cmd(
    exe: str,
    model: str,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    ctx_size: int = DEFAULT_CTX,
    np_slots: int = DEFAULT_NP,
    ub: int = DEFAULT_UB,
) -> list[str]:
    """Build llama-server CLI args (keeps default SWA active; never passes --swa-full)."""
    return [
        exe,
        "--model",
        model,
        "--host",
        host,
        "--port",
        str(port),
        "-ngl",
        "99",
        "--ctx-size",
        str(ctx_size),
        "-np",
        str(np_slots),
        "-ub",
        str(ub),
        "-lm",
        "none",
        "--cache-ram",
        "0",
        "--kv-unified",
        "--jinja",
        "--flash-attn",
        "on",
        "--cache-type-k",
        "q8_0",
        "--cache-type-v",
        "q8_0",
        "-lv",
        "4",
    ]


class _MemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_uint32),
        ("dwMemoryLoad", ctypes.c_uint32),
        ("ullTotalPhys", ctypes.c_uint64),
        ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64),
        ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64),
        ("ullAvailVirtual", ctypes.c_uint64),
        ("ullAvailExtendedVirtual", ctypes.c_uint64),
    ]


def avail_ram_mib() -> int:
    if sys.platform != "win32":
        return (
            os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") // (1024 * 1024)
        )
    stat = _MemoryStatusEx()
    stat.dwLength = ctypes.sizeof(_MemoryStatusEx)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
        raise ctypes.WinError()
    return int(stat.ullAvailPhys // (1024 * 1024))


def query_vram_mib() -> int:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    if not out:
        raise ValueError("nvidia-smi returned no memory.used reading")
    return int(out.splitlines()[0].strip())


def llama_server_running() -> bool:
    out = subprocess.run(
        ["tasklist", "/FI", "IMAGENAME eq llama-server.exe", "/FO", "CSV", "/NH"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout
    return "llama-server.exe" in out.lower()


def acquire_gpu_lock(
    lock_path: str = GPU_LOCK_PATH,
    wait_s: int = 1800,
    poll_s: int = 30,
) -> bool:
    t0 = time.time()
    parent = os.path.dirname(lock_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    while True:
        if not os.path.exists(lock_path) and not llama_server_running():
            try:
                with open(lock_path, "x", encoding="utf-8") as fh:
                    fh.write(f"{LOCK_OWNER} {time.strftime('%Y-%m-%dT%H:%M:%S')}\n")
                return True
            except FileExistsError:
                pass
        if time.time() - t0 >= wait_s:
            return False
        time.sleep(poll_s)


def release_gpu_lock(lock_path: str = GPU_LOCK_PATH) -> None:
    try:
        with open(lock_path, encoding="utf-8") as fh:
            owner = fh.read()
        if owner.startswith(LOCK_OWNER):
            os.remove(lock_path)
    except OSError as exc:
        print(f"WARNING: could not release {lock_path}: {exc}", file=sys.stderr)


class VramMonitor(threading.Thread):
    def __init__(
        self,
        cap_mib: int,
        interval_s: float = 2.0,
        proc: subprocess.Popen[Any] | None = None,
    ) -> None:
        super().__init__(daemon=True)
        self.cap_mib = cap_mib
        self.interval_s = interval_s
        self.proc = proc
        self.peak_mib: int | None = None
        self.probe_failures = 0
        self.exceeded = threading.Event()
        self._stopping = threading.Event()

    def run(self) -> None:
        consecutive_failures = 0
        while not self._stopping.is_set():
            unsafe = False
            try:
                used = query_vram_mib()
                if self.peak_mib is None or used > self.peak_mib:
                    self.peak_mib = used
                unsafe = (
                    self.cap_mib > 0 and used > self.cap_mib
                ) or avail_ram_mib() < RAM_FLOOR_MIB
                consecutive_failures = 0
            except (OSError, subprocess.SubprocessError, ValueError):
                self.probe_failures += 1
                consecutive_failures += 1
                # An unreadable probe is not a safe one.
                unsafe = consecutive_failures >= MAX_PROBE_FAILURES
            if unsafe:
                self.exceeded.set()
                if self.proc is not None and self.proc.poll() is None:
                    self.proc.terminate()
            self._stopping.wait(self.interval_s)

    def stop(self) -> None:
        self._stopping.set()
        self.join(timeout=5.0)


class ManagedServer:
    """Context-managed llama-server process for a single arm."""

    def __init__(
        self,
        arm: str,
        *,
        exe: str,
        model: str,
        host: str,
        port: int,
        ctx_size: int,
        np_slots: int,
        ub: int,
        log_dir: str,
        vram_cap_mib: int,
        startup_timeout_s: int = 300,
    ) -> None:
        self.arm = arm
        self.url = f"http://{host}:{port}"
        self.vram_cap_mib = vram_cap_mib
        os.makedirs(log_dir, exist_ok=True)
        self.log_path = os.path.join(log_dir, f"server_{arm}.log")
        self._log_fh = open(self.log_path, "wb")
        env = build_server_env(dict(os.environ), arm)
        env.setdefault("INKLING_FA_REL", "1")
        self.cmd = build_server_cmd(
            exe=exe,
            model=model,
            host=host,
            port=port,
            ctx_size=ctx_size,
            np_slots=np_slots,
            ub=ub,
        )
        self.proc = subprocess.Popen(
            self.cmd,
            env=env,
            stdout=self._log_fh,
            stderr=subprocess.STDOUT,
        )
        self.monitor = VramMonitor(vram_cap_mib, proc=self.proc)
        self._wait_healthy(startup_timeout_s)
        used = query_vram_mib()
        if vram_cap_mib > 0 and used > vram_cap_mib:
            self.stop()
            raise RuntimeError(
                f"[{arm}] VRAM {used} MiB exceeded cap {vram_cap_mib} MiB after load"
            )
        self.monitor.peak_mib = used
        self.monitor.start()

    def _wait_healthy(self, timeout_s: int) -> None:
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            if self.proc.poll() is not None:
                self.stop()
                raise RuntimeError(
                    f"[{self.arm}] server exited early; see {self.log_path}"
                )
            try:
                with urllib.request.urlopen(self.url + "/health", timeout=5) as resp:
                    body = resp.read()
                    if b"ok" in body.lower():
                        return
            except OSError:  # URLError and timeouts: not up yet
                pass
            time.sleep(2.0)
        self.stop()
        raise RuntimeError(
            f"[{self.arm}] server did not become healthy within {timeout_s}s"
        )

    def stop(self) -> None:
        if hasattr(self, "monitor") and self.monitor.is_alive():
            self.monitor.stop()
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=10)
        if not self._log_fh.closed:
            self._log_fh.close()


# ---------------------------------------------------------------------------
# HTTP clients & JSONL persistence
# ---------------------------------------------------------------------------


def _http_post_json(
    url: str, payload: dict[str, Any], timeout: float | None = 600.0
) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def post_chat_completion(
    base_url: str,
    messages: list[dict[str, Any]],
    *,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    temperature: float = 0.0,
    seed: int = 1,
    timeout: float | None = 600.0,
) -> dict[str, Any]:
    payload = {
        "model": "inkling-2-mini",
        "messages": messages,
        "temperature": temperature,
        "seed": seed,
        "max_tokens": max_tokens,
    }
    return _http_post_json(
        base_url.rstrip("/") + "/v1/chat/completions", payload, timeout=timeout
    )


def post_raw_completion(
    base_url: str,
    prompt: str,
    *,
    n_predict: int,
    stop: list[str],
    temperature: float = 0.0,
    seed: int = 1,
    cache_prompt: bool = True,
    timeout: float | None = 600.0,
) -> dict[str, Any]:
    payload = {
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": temperature,
        "seed": seed,
        "stop": stop,
        "cache_prompt": cache_prompt,
    }
    return _http_post_json(
        base_url.rstrip("/") + "/completion", payload, timeout=timeout
    )


def read_jsonl(path: str) -> list[dict[str, Any]]:
    if not os.path.exists(path):
        return []
    rows: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def _dedup_rows_by_id(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_id: dict[str, dict[str, Any]] = {}
    for row in rows:
        by_id[str(row["id"])] = row
    return list(by_id.values())
