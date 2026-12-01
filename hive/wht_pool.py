# SPDX-License-Identifier: Apache-2.0
"""Two-tier warm context pool for 64-token WHT-KV4 pages.

A page is the exact payload a 64-token window needs on the eight Global-NoPE
passes, K and V, at 66 bytes per 128-vector::

    8 passes x 8 KV heads x 2 streams x 64 tokens x 66 B = 540,672 B

The pool keeps content-addressed pages in a pageable Tier-1 DRAM cache capped by
``ram_cap_bytes`` and spills the overflow to an unbounded Tier-2 NVMe store of
4 KiB-aligned ``.ikv`` cartridges.  Deduplication is by BLAKE2b content hash, so a
shared prefix page is stored once and only its reference count grows.

The C++ / CUDA codecs in ``src/ikv_wht`` produce the same 66-byte WHT-KV4
payload; :func:`hive.ikv_wht.encode_page` is the Python reference used by the
tests.  Each session also reserves a 26.25 MiB Tiered-SWA tail, which is
accounted separately from the warm-page bytes.

No host path is hard-coded: pass ``tier2_dir`` and the pool writes its
cartridges there.
"""

from __future__ import annotations

import ctypes
import hashlib
import mmap
import os
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from hive import ikv_wht

MIB = 1024 * 1024
GIB = 1024 * MIB

PAGE_TOKENS = ikv_wht.WHT_PAGE_TOKENS
PAGE_BYTES = ikv_wht.WHT_PAGE_BYTES
TIERED_SWA_TAIL_BYTES = ikv_wht.SWA_PAYLOAD_BYTES  # 26.25 MiB per session
SECTOR_BYTES = 4096
SLAB_READ_WORKERS = 4
MAX_COALESCED_SLAB_BYTES = 32 * MIB  # largest run of adjacent pages read in one go
MIN_READ_BUFFER_BYTES = 16 * MIB


# ---------------------------------------------------------------------------
# arithmetic used by the proof harness before it allocates anything
# ---------------------------------------------------------------------------
def plan_pool(
    n_tokens: int,
    ram_cap_bytes: int,
    *,
    page_tokens: int = PAGE_TOKENS,
    page_bytes: int = PAGE_BYTES,
) -> dict[str, Any]:
    """Describe how ``n_tokens`` unique warm tokens split across the two tiers."""
    if n_tokens < 0 or ram_cap_bytes < 0:
        raise ValueError("token and byte counts must be non-negative")
    pages = (int(n_tokens) + page_tokens - 1) // page_tokens
    unique_bytes = pages * page_bytes
    tier1_pages = min(pages, int(ram_cap_bytes) // page_bytes)
    tier1_bytes = tier1_pages * page_bytes
    tier2_pages = pages - tier1_pages
    tier2_bytes = tier2_pages * page_bytes
    return {
        "tokens": int(n_tokens),
        "page_tokens": int(page_tokens),
        "page_bytes": int(page_bytes),
        "unique_pages": pages,
        "unique_bytes": unique_bytes,
        "unique_gib": unique_bytes / GIB,
        "ram_cap_bytes": int(ram_cap_bytes),
        "tier1_pages": tier1_pages,
        "tier1_bytes": tier1_bytes,
        "tier2_pages": tier2_pages,
        "tier2_bytes": tier2_bytes,
        "tier2_gib": tier2_bytes / GIB,
    }


def page_digest(page: bytes, digest_bytes: int = 16) -> str:
    """Stable content hash for a full page payload."""
    if len(page) != PAGE_BYTES:
        raise ValueError(f"page must be {PAGE_BYTES} bytes")
    return hashlib.blake2b(page, digest_size=digest_bytes).hexdigest()


def synthetic_page(seq: int, seed: int = 0) -> bytes:
    """Fast deterministic unique page of the right size (storage-layer tests).

    The pool stores opaque WHT-KV4 pages; codec correctness is checked with
    :func:`hive.ikv_wht.encode_page` separately.
    """
    head = hashlib.blake2b(
        int(seq).to_bytes(8, "little") + int(seed).to_bytes(8, "little"),
        digest_size=32,
    ).digest()
    chunk = head * 128  # 4096 B
    return chunk * (PAGE_BYTES // len(chunk))


# ---------------------------------------------------------------------------
# 4 KiB-aligned I/O for Tier-2 cartridges
# ---------------------------------------------------------------------------
class _AlignedBuffer:
    """A page-aligned byte buffer backed by an anonymous mapping."""

    def __init__(self, size: int) -> None:
        self.size = max(int(size), SECTOR_BYTES)
        self._map = mmap.mmap(-1, self.size)
        self._ref = ctypes.c_char.from_buffer(self._map)
        self.addr = ctypes.addressof(self._ref)

    def write(self, data: bytes) -> None:
        self._map[: len(data)] = data

    def read(self, size: int) -> bytes:
        return self._map[:size]

    def view(self, size: int) -> memoryview:
        return memoryview(self._map)[:size]

    def close(self) -> None:
        del self._ref
        self._map.close()


class _WinNoBufferFile:
    """``FILE_FLAG_NO_BUFFERING`` writer with a buffered-file fallback.

    Reads and writes must start on a 4 KiB boundary and have a 4 KiB-multiple
    length, matching the cartridge record layout.  If the kernel refuses the
    no-buffering handle the class silently uses ordinary buffered I/O.
    """

    GENERIC_READ = 0x80000000
    GENERIC_WRITE = 0x40000000
    FILE_SHARE_READ_WRITE = 0x1 | 0x2
    OPEN_ALWAYS = 4
    FILE_ATTRIBUTE_NORMAL = 0x80
    FILE_FLAG_NO_BUFFERING = 0x20000000
    INVALID_HANDLE = ctypes.c_void_p(-1).value

    def __init__(self, path: Path, no_buffering: bool = True) -> None:
        self.path = Path(path)
        self._handle = None
        self._k32: Any = None
        self._fh = None
        self._buffer: _AlignedBuffer | None = None
        self.mode = "buffered"
        self.fallback_reason: str | None = None
        if no_buffering and os.name == "nt":
            try:
                self._open_win()
            except OSError as exc:
                self._handle = None
                self.fallback_reason = str(exc)
        if self._handle is None:
            self._fh = open(self.path, "a+b")
            self._fh.seek(0, os.SEEK_END)

    def _open_win(self) -> None:
        from ctypes import wintypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateFileW.argtypes = (
            wintypes.LPCWSTR,
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.LPVOID,
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.HANDLE,
        )
        k32.CreateFileW.restype = wintypes.HANDLE
        k32.ReadFile.argtypes = (
            wintypes.HANDLE,
            wintypes.LPVOID,
            wintypes.DWORD,
            ctypes.POINTER(wintypes.DWORD),
            wintypes.LPVOID,
        )
        k32.ReadFile.restype = wintypes.BOOL
        k32.WriteFile.argtypes = k32.ReadFile.argtypes
        k32.WriteFile.restype = wintypes.BOOL
        k32.SetFilePointerEx.argtypes = (
            wintypes.HANDLE,
            ctypes.c_longlong,
            ctypes.POINTER(ctypes.c_longlong),
            wintypes.DWORD,
        )
        k32.SetFilePointerEx.restype = wintypes.BOOL
        k32.CloseHandle.argtypes = (wintypes.HANDLE,)
        k32.CloseHandle.restype = wintypes.BOOL

        handle = k32.CreateFileW(
            str(self.path),
            self.GENERIC_READ | self.GENERIC_WRITE,
            self.FILE_SHARE_READ_WRITE,
            None,
            self.OPEN_ALWAYS,
            self.FILE_ATTRIBUTE_NORMAL | self.FILE_FLAG_NO_BUFFERING,
            None,
        )
        if handle in (None, self.INVALID_HANDLE):
            raise OSError(
                ctypes.get_last_error(), "CreateFileW(FILE_FLAG_NO_BUFFERING) failed"
            )
        self._handle = handle
        self._k32 = k32
        self.mode = "no_buffering"

    def _seek(self, offset: int) -> None:
        assert offset % SECTOR_BYTES == 0, offset
        if not self._k32.SetFilePointerEx(
            self._handle, ctypes.c_longlong(offset), None, 0
        ):
            raise OSError(ctypes.get_last_error(), "SetFilePointerEx failed")

    def write_at(self, offset: int, data: bytes) -> None:
        if offset % SECTOR_BYTES or len(data) % SECTOR_BYTES:
            raise ValueError("no-buffering writes must be 4 KiB aligned")
        if self._handle is not None:
            from ctypes import wintypes

            self._ensure_buffer(len(data))
            assert self._buffer is not None
            self._buffer.write(data)
            written = wintypes.DWORD(0)
            self._seek(offset)
            ok = self._k32.WriteFile(
                self._handle,
                ctypes.c_void_p(self._buffer.addr),
                len(data),
                ctypes.byref(written),
                None,
            )
            if not ok or written.value != len(data):
                raise OSError(ctypes.get_last_error(), "WriteFile failed")
            return
        self._fh.seek(offset)
        self._fh.write(data)
        self._fh.flush()

    def read_at(self, offset: int, size: int) -> bytes:
        if offset % SECTOR_BYTES or size % SECTOR_BYTES:
            raise ValueError("no-buffering reads must be 4 KiB aligned")
        if self._handle is not None:
            from ctypes import wintypes

            self._ensure_buffer(size)
            assert self._buffer is not None
            got = wintypes.DWORD(0)
            self._seek(offset)
            ok = self._k32.ReadFile(
                self._handle,
                ctypes.c_void_p(self._buffer.addr),
                size,
                ctypes.byref(got),
                None,
            )
            data = self._buffer.read(int(got.value))
            if not ok:
                raise OSError(ctypes.get_last_error(), "ReadFile failed")
            return data
        self._fh.seek(offset)
        return self._fh.read(size)

    def _ensure_buffer(self, size: int) -> None:
        size = max(int(size), SECTOR_BYTES)
        if self._buffer is not None and self._buffer.size >= size:
            return
        if self._buffer is not None:
            self._buffer.close()
        self._buffer = _AlignedBuffer(max(size, MIN_READ_BUFFER_BYTES))

    def read_at_view(self, offset: int, size: int) -> memoryview | bytes:
        """Read into the reusable aligned buffer without a heap copy."""
        if offset % SECTOR_BYTES or size % SECTOR_BYTES:
            raise ValueError("no-buffering reads must be 4 KiB aligned")
        if self._handle is None:
            self._fh.seek(offset)
            return self._fh.read(size)
        from ctypes import wintypes

        self._ensure_buffer(size)
        assert self._buffer is not None
        got = wintypes.DWORD(0)
        self._seek(offset)
        ok = self._k32.ReadFile(
            self._handle,
            ctypes.c_void_p(self._buffer.addr),
            size,
            ctypes.byref(got),
            None,
        )
        if not ok:
            raise OSError(ctypes.get_last_error(), "ReadFile failed")
        if got.value != size:
            raise OSError(f"short read: {got.value} != {size}")
        return self._buffer.view(size)

    def size(self) -> int:
        if self._handle is not None:
            return int(self.path.stat().st_size)
        self._fh.flush()
        return self._fh.seek(0, os.SEEK_END)

    def close(self) -> None:
        if self._buffer is not None:
            self._buffer.close()
            self._buffer = None
        if self._handle is not None:
            self._k32.CloseHandle(self._handle)
            self._handle = None
        if self._fh is not None:
            self._fh.close()
            self._fh = None


class Tier2NvmeStore:
    """Unbounded content-addressed store of 4 KiB-aligned ``.ikv`` cartridges."""

    def __init__(
        self,
        root: str | Path,
        *,
        page_bytes: int = PAGE_BYTES,
        cartridge_bytes: int = 256 * MIB,
        no_buffering: bool = True,
    ) -> None:
        if page_bytes % SECTOR_BYTES:
            raise ValueError("page_bytes must be a 4 KiB multiple")
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.page_bytes = int(page_bytes)
        self.cartridge_bytes = max(int(cartridge_bytes), self.page_bytes)
        self.no_buffering = bool(no_buffering)
        self._files: dict[int, _WinNoBufferFile] = {}
        self._cart = -1
        self._offset = 0
        self.writes = 0
        self.reads = 0
        self.bytes_written = 0
        self.bytes_read = 0
        self._modes: set[str] = set()

    def _rotate(self) -> None:
        # Keep earlier cartridges open: a swap may read any of them.  The
        # active cartridge is simply the one that receives the next append.
        self._cart += 1
        self._offset = 0
        path = self.root / f"cart_{self._cart:04d}.ikv"
        f = _WinNoBufferFile(path, self.no_buffering)
        self._files[self._cart] = f
        self._modes.add(f.mode)

    def append(self, data: bytes) -> tuple[int, int]:
        if len(data) != self.page_bytes:
            raise ValueError("record size must equal page_bytes")
        if self._cart < 0 or self._offset + self.page_bytes > self.cartridge_bytes:
            self._rotate()
        offset = self._offset
        self._files[self._cart].write_at(offset, data)
        self._offset += self.page_bytes
        self.writes += 1
        self.bytes_written += len(data)
        return self._cart, offset

    def read(self, cart: int, offset: int) -> bytes:
        f = self._files.get(int(cart))
        if f is None:
            raise KeyError(f"cartridge {cart} is not open")
        data = f.read_at(int(offset), self.page_bytes)
        if len(data) != self.page_bytes:
            raise OSError(f"short read: {len(data)} != {self.page_bytes}")
        self.reads += 1
        self.bytes_read += len(data)
        return data

    def read_range(self, cart: int, offset: int, size: int) -> bytes:
        if size <= 0 or size % self.page_bytes or offset % self.page_bytes:
            raise ValueError("range must be page aligned")
        f = self._files.get(int(cart))
        if f is None:
            raise KeyError(f"cartridge {cart} is not open")
        data = f.read_at(int(offset), int(size))
        if len(data) != size:
            raise OSError(f"short read: {len(data)} != {size}")
        self.reads += 1
        self.bytes_read += len(data)
        return data

    def read_slabs(
        self, specs: list[tuple[int, int, int]]
    ) -> list[tuple[memoryview | bytes, _WinNoBufferFile]]:
        """Read slabs concurrently with one private handle and buffer per worker."""

        def read_one(
            spec: tuple[int, int, int],
        ) -> tuple[memoryview | bytes, _WinNoBufferFile]:
            cart, offset, size = spec
            source = self._files[int(cart)]
            worker = _WinNoBufferFile(source.path, self.no_buffering)
            return worker.read_at_view(int(offset), int(size)), worker

        with ThreadPoolExecutor(max_workers=SLAB_READ_WORKERS) as executor:
            result = list(executor.map(read_one, specs))
        self.reads += len(specs)
        self.bytes_read += sum(spec[2] for spec in specs)
        return result

    @property
    def cartridges(self) -> int:
        return len(self._files)

    @property
    def modes(self) -> list[str]:
        return sorted(self._modes)

    def stats(self) -> dict[str, Any]:
        return {
            "cartridges": self.cartridges,
            "cartridge_bytes": self.cartridge_bytes,
            "writes": self.writes,
            "reads": self.reads,
            "bytes_written": self.bytes_written,
            "bytes_read": self.bytes_read,
            "io_modes": self.modes,
            "no_buffering_requested": self.no_buffering,
        }

    def close(self) -> None:
        for f in self._files.values():
            f.close()
        self._files.clear()


# ---------------------------------------------------------------------------
# pool records
# ---------------------------------------------------------------------------
@dataclass
class PageRecord:
    digest: str
    n_tokens: int
    sessions: set[str] = field(default_factory=set)
    refcount: int = 0
    resident: bool = True
    cartridge: int | None = None
    offset: int | None = None


class TwoTierWhtPool:
    """Content-hashed WHT-KV4 warm pool: pageable Tier-1 DRAM + Tier-2 NVMe."""

    def __init__(
        self,
        ram_cap_bytes: int,
        *,
        tier2_dir: str | Path | None = None,
        page_tokens: int = PAGE_TOKENS,
        page_bytes: int = PAGE_BYTES,
        cartridge_bytes: int = 256 * MIB,
        no_buffering: bool = True,
    ) -> None:
        if ram_cap_bytes < 0:
            raise ValueError("ram_cap_bytes must be non-negative")
        self.page_tokens = int(page_tokens)
        self.page_bytes = int(page_bytes)
        self.ram_cap_bytes = int(ram_cap_bytes)
        self._records: dict[str, PageRecord] = {}
        self._tier1: OrderedDict[str, bytes] = OrderedDict()  # LRU first
        self._sessions: dict[str, list[str]] = {}
        self.tier1_bytes = 0
        self.tier2_pages = 0
        self.total_tokens = 0
        self.unique_tokens = 0
        self.dedup_hits = 0
        self.put_calls = 0
        self.tier1_hits = 0
        self.tier2_hits = 0
        self.misses = 0
        self.evictions = 0
        self.promotions = 0
        self.tier2: Tier2NvmeStore | None = None
        if tier2_dir is not None:
            self.tier2 = Tier2NvmeStore(
                tier2_dir,
                page_bytes=self.page_bytes,
                cartridge_bytes=cartridge_bytes,
                no_buffering=no_buffering,
            )

    # -- writes ------------------------------------------------------------
    def _store_tier1(self, digest: str, page: bytes) -> bool:
        if self.page_bytes > self.ram_cap_bytes:
            return False
        while self.tier1_bytes + self.page_bytes > self.ram_cap_bytes and self._tier1:
            self._evict_lru()
        if self.tier1_bytes + self.page_bytes > self.ram_cap_bytes:
            return False
        self._tier1[digest] = bytes(page)
        self.tier1_bytes += self.page_bytes
        return True

    def _spill(self, digest: str, page: bytes) -> None:
        if self.tier2 is None:
            raise RuntimeError("Tier-1 is full and no tier2_dir was configured")
        rec = self._records[digest]
        if rec.cartridge is None:
            rec.cartridge, rec.offset = self.tier2.append(page)
            self.tier2_pages += 1

    def _evict_lru(self) -> str | None:
        if not self._tier1:
            return None
        digest = next(iter(self._tier1))
        page = self._tier1.pop(digest)
        self._spill(digest, page)
        self._records[digest].resident = False
        self.tier1_bytes -= len(page)
        self.evictions += 1
        return digest

    def put_page(
        self,
        page: bytes,
        *,
        session: str = "",
        n_tokens: int | None = None,
    ) -> str:
        if len(page) != self.page_bytes:
            raise ValueError(f"page must be {self.page_bytes} bytes")
        tokens = self.page_tokens if n_tokens is None else int(n_tokens)
        digest = page_digest(page)
        self.put_calls += 1
        self.total_tokens += tokens
        rec = self._records.get(digest)
        if rec is not None:
            rec.refcount += 1
            if digest in self._tier1:
                self._tier1.move_to_end(digest)
            if session:
                rec.sessions.add(session)
                self._sessions.setdefault(session, []).append(digest)
            self.dedup_hits += 1
            return digest
        rec = PageRecord(
            digest=digest,
            n_tokens=tokens,
            sessions={session} if session else set(),
            refcount=1,
        )
        self._records[digest] = rec
        self.unique_tokens += tokens
        if not self._store_tier1(digest, page):
            rec.resident = False
            self._spill(digest, page)
        if session:
            self._sessions.setdefault(session, []).append(digest)
        return digest

    def evict_to_tier2(self, digest: str) -> bool:
        """Force one resident page out of Tier-1 without an LRU victim search."""
        page = self._tier1.pop(digest, None)
        if page is None:
            return False
        self._spill(digest, page)
        self._records[digest].resident = False
        self.tier1_bytes -= len(page)
        self.evictions += 1
        return True

    # -- reads -------------------------------------------------------------
    def get_page(self, digest: str, *, promote: bool = True) -> bytes | None:
        rec = self._records.get(digest)
        if rec is None:
            self.misses += 1
            return None
        if rec.resident:
            self._tier1.move_to_end(digest)
            self.tier1_hits += 1
            return self._tier1[digest]
        if rec.cartridge is None or self.tier2 is None:
            self.misses += 1
            return None
        page = self.tier2.read(rec.cartridge, int(rec.offset))
        self.tier2_hits += 1
        if promote:
            if self._store_tier1(digest, page):
                rec.resident = True
                self.promotions += 1
        return page

    def has_page(self, digest: str) -> bool:
        return digest in self._records

    def reconstruct(self, digest: str) -> tuple[bytes | None, bool]:
        """Return the page and whether its content hash still matches."""
        page = self.get_page(digest, promote=False)
        if page is None:
            return None, False
        return page, page_digest(page) == digest

    # -- session swaps -----------------------------------------------------
    def session_pages(self, session: str) -> list[str]:
        return list(self._sessions.get(session, []))

    def swap_session(
        self,
        session: str,
        token_count: int | None = None,
        *,
        promote: bool = False,
    ) -> dict[str, Any]:
        """Reassemble a session's pages and report the measured swap time."""
        digests = self._sessions.get(session, [])
        if token_count is not None:
            need = (int(token_count) + self.page_tokens - 1) // self.page_tokens
            digests = digests[:need]
        t0 = time.perf_counter()
        n_bytes = 0
        n_pages = 0
        runs: list[tuple[int, int, int, int]] = []
        i = 0
        while i < len(digests):
            digest = digests[i]
            rec = self._records.get(digest)
            if (
                rec is not None
                and not rec.resident
                and rec.cartridge is not None
                and self.tier2 is not None
            ):
                cart = rec.cartridge
                start = int(rec.offset)
                run = 1
                while (
                    i + run < len(digests)
                    and (run + 1) * self.page_bytes <= MAX_COALESCED_SLAB_BYTES
                ):
                    nxt = self._records.get(digests[i + run])
                    if (
                        nxt is None
                        or nxt.resident
                        or nxt.cartridge != cart
                        or int(nxt.offset) != start + run * self.page_bytes
                    ):
                        break
                    run += 1
                runs.append((cart, start, run, i))
                i += run
                continue
            i += 1
        if runs and self.tier2 is not None:
            slabs = self.tier2.read_slabs(
                [(cart, start, run * self.page_bytes) for cart, start, run, _ in runs]
            )
            try:
                for (_, _, run, idx0), (slab, _) in zip(runs, slabs):
                    for j in range(run):
                        d = digests[idx0 + j]
                        item = self._records[d]
                        self.tier2_hits += 1
                        if promote:
                            page = bytes(
                                slab[j * self.page_bytes : (j + 1) * self.page_bytes]
                            )
                            if self._store_tier1(d, page):
                                item.resident = True
                                self.promotions += 1
                        n_bytes += self.page_bytes
                        n_pages += 1
            finally:
                for slab, worker in slabs:
                    if isinstance(slab, memoryview):
                        slab.release()
                    worker.close()
        run_starts = {idx0: run for _, _, run, idx0 in runs}
        i = 0
        while i < len(digests):
            if i in run_starts:
                i += run_starts[i]
                continue
            page = self.get_page(digests[i], promote=promote)
            if page is not None:
                n_bytes += len(page)
                n_pages += 1
            i += 1
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "session": session,
            "pages": n_pages,
            "tokens": n_pages * self.page_tokens,
            "bytes": n_bytes,
            "elapsed_ms": elapsed_ms,
            "promote": bool(promote),
        }

    # -- reporting ---------------------------------------------------------
    def stats(self) -> dict[str, Any]:
        return {
            "page_tokens": self.page_tokens,
            "page_bytes": self.page_bytes,
            "ram_cap_bytes": self.ram_cap_bytes,
            "ram_cap_mib": self.ram_cap_bytes / MIB,
            "tier1_pages": len(self._tier1),
            "tier1_bytes": self.tier1_bytes,
            "tier1_mib": self.tier1_bytes / MIB,
            "tier2_pages": self.tier2_pages,
            "tier2_bytes": self.tier2_pages * self.page_bytes,
            "tier2_mib": self.tier2_pages * self.page_bytes / MIB,
            "unique_pages": len(self._records),
            "unique_tokens": self.unique_tokens,
            "total_tokens": self.total_tokens,
            "put_calls": self.put_calls,
            "dedup_hits": self.dedup_hits,
            "evictions": self.evictions,
            "tier1_hits": self.tier1_hits,
            "tier2_hits": self.tier2_hits,
            "promotions": self.promotions,
            "misses": self.misses,
            "sessions": len(self._sessions),
            "tiered_swa_tail_bytes_per_session": TIERED_SWA_TAIL_BYTES,
            "tiered_swa_tail_bytes_total": len(self._sessions) * TIERED_SWA_TAIL_BYTES,
            "process_rss_mib": process_rss_mib(),
            "tier2": None if self.tier2 is None else self.tier2.stats(),
        }

    def close(self) -> None:
        if self.tier2 is not None:
            self.tier2.close()

    def __enter__(self) -> "TwoTierWhtPool":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def process_rss_mib() -> int | None:
    try:
        import psutil  # type: ignore
    except ImportError:
        return None
    try:
        return int(psutil.Process().memory_info().rss // MIB)
    except psutil.Error:
        return None


def free_system_ram_mib() -> int | None:
    try:
        import psutil  # type: ignore
    except ImportError:
        psutil = None
    if psutil is not None:
        try:
            return int(psutil.virtual_memory().available // MIB)
        except psutil.Error:
            pass
    try:

        class _MemStatus(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = _MemStatus()
        stat.dwLength = ctypes.sizeof(_MemStatus)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return None
        return int(stat.ullAvailPhys // MIB)
    except (OSError, AttributeError):
        return None


def populate_sessions(
    pool: TwoTierWhtPool,
    sessions: Iterable[tuple[str, int]],
    *,
    seed: int = 0,
    on_page: Any = None,
) -> dict[str, Any]:
    """Fill a pool from ``(session, token_count)`` pairs with unique pages."""
    seq = 0
    for session, tokens in sessions:
        pages = (int(tokens) + pool.page_tokens - 1) // pool.page_tokens
        for _ in range(pages):
            pool.put_page(synthetic_page(seq, seed), session=session)
            seq += 1
            if on_page is not None:
                on_page(pool)
    return pool.stats()
