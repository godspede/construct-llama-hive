# SPDX-License-Identifier: Apache-2.0
"""Clean GPU file lock and RAM guard for Hive M1 proof runs.

The orchestrator owns GPU work: it holds the configured GPU lock file for
the whole duration of a model run.  This module is modelled on
``relay/fa_bench_lib.py`` but uses an atomic ``O_CREAT | O_EXCL`` create so a
half-written lock cannot be mistaken for a free GPU, and it refuses to start a
run with less than 6 GiB of free physical RAM.

Nothing here touches the GPU: the unit tests exercise the lock and RAM guard
on the CPU only.
"""

from __future__ import annotations

import ctypes
import os
import sys
import time
from contextlib import contextmanager
from typing import Iterator

from pathlib import Path as _Path
from hive import local_config as _lc

LOCK_PATH = str(
    _lc.get_path(
        "gpu_lock_path",
        "HIVE_GPU_LOCK",
        _Path(__file__).resolve().parents[1] / "build" / "gpu.lock",
    )
)
LOCK_OWNER = "hive-gpu-runner"
MIN_RAM_GIB = 6.0
DEFAULT_WAIT_S = 1800.0
DEFAULT_POLL_S = 30.0


class GpuLockError(RuntimeError):
    """The GPU lock could not be taken."""


class RamGuardError(GpuLockError):
    """Free physical RAM is below the guard threshold."""


def _memory_status():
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

    st = _MemoryStatusEx()
    st.dwLength = ctypes.sizeof(_MemoryStatusEx)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
        raise ctypes.WinError()
    return st


def avail_ram_mib() -> int:
    """Free physical RAM in MiB (a large constant on non-Windows)."""
    if sys.platform != "win32":
        return 65536
    st = _memory_status()
    return int(st.ullAvailPhys // (1024 * 1024))


def vram_mib() -> int:
    """Currently used GPU memory in MiB, via nvidia-smi."""
    import subprocess

    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return int(out.strip().splitlines()[0].strip())


def ram_ok(min_gib: float = MIN_RAM_GIB, avail_mib: int | None = None) -> bool:
    have = avail_ram_mib() if avail_mib is None else int(avail_mib)
    return have >= float(min_gib) * 1024.0


def require_ram(min_gib: float = MIN_RAM_GIB) -> int:
    have = avail_ram_mib()
    if have < float(min_gib) * 1024.0:
        raise RamGuardError(
            f"only {have} MiB RAM available; {min_gib:.1f} GiB required"
        )
    return have


def lock_held(path: str = LOCK_PATH) -> bool:
    return os.path.exists(path)


def acquire_lock(
    path: str = LOCK_PATH,
    owner: str = LOCK_OWNER,
    wait_s: float = DEFAULT_WAIT_S,
    poll_s: float = DEFAULT_POLL_S,
    min_ram_gib: float = MIN_RAM_GIB,
) -> bool:
    """Atomically create the GPU lock.

    Returns ``True`` when this process now owns the lock, ``False`` when the
    lock stayed busy for ``wait_s`` seconds.  Raises :class:`RamGuardError`
    when RAM is too low.  ``min_ram_gib <= 0`` skips the RAM guard.
    """
    if min_ram_gib and min_ram_gib > 0:
        require_ram(min_ram_gib)

    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    deadline = time.monotonic() + max(0.0, float(wait_s))
    while True:
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            if time.monotonic() >= deadline:
                return False
            time.sleep(max(0.001, float(poll_s)))
            continue
        try:
            stamp = time.strftime("%Y-%m-%dT%H:%M:%S")
            os.write(fd, f"{owner} {stamp}\n".encode("utf-8"))
        finally:
            os.close(fd)
        return True


def release_lock(path: str = LOCK_PATH, owner: str = LOCK_OWNER) -> bool:
    """Remove the lock only when this owner wrote it."""
    try:
        with open(path, encoding="utf-8") as fh:
            text = fh.read()
    except FileNotFoundError:
        return False
    except OSError as exc:
        print(f"gpu_lock: cannot read {path}: {exc}", file=sys.stderr)
        return False
    if not text.startswith(owner):
        return False
    try:
        os.remove(path)
    except FileNotFoundError:
        return False
    except OSError as exc:
        print(f"gpu_lock: cannot remove {path}: {exc}", file=sys.stderr)
        return False
    return True


@contextmanager
def gpu_lock(
    path: str = LOCK_PATH,
    owner: str = LOCK_OWNER,
    wait_s: float = DEFAULT_WAIT_S,
    poll_s: float = DEFAULT_POLL_S,
    min_ram_gib: float = MIN_RAM_GIB,
) -> Iterator[None]:
    """Context manager around :func:`acquire_lock` / :func:`release_lock`."""
    if not acquire_lock(path, owner, wait_s, poll_s, min_ram_gib):
        raise GpuLockError(f"timed out after {wait_s:.0f}s waiting for {path}")
    try:
        yield
    finally:
        release_lock(path, owner)
