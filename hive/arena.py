# SPDX-License-Identifier: Apache-2.0
"""KvArena: a clean Python manager for the M2 256k-512k dynamic KV arena.

The C++ engine in ``src/kv_arena/`` executes a JSONL script of ``create``,
``append``, ``slice``, ``splice``, ``clone``, ``resize``, ``swap_save``,
``swap_load`` and ``query`` ops.  This module mirrors the position arithmetic on
the CPU, tracks the host token vector for every session, and builds the script
without needing a model or a GPU.

It also carries the leak tracker the engine's invariants rest on.  A
:class:`Block` is an immutable encoded run of tokens; its ``encode_set`` is the
set of token references whose KV the block's encoding depends on (its own tokens
plus any external prefix it was encoded against).  A :class:`View` exposes a set
of blocks (possibly sliced) and :func:`visible` is the set of token references
the view actually shows.  A view is sound only when::

    encode_set(block) <= visible(view)

for every block in it.  A block that was encoded against a system prompt and is
then shown without that prefix leaks; the same holds for a partially visible
block until it is re-encoded.
"""

from __future__ import annotations

import copy
import hashlib
import json
import shutil
import subprocess
import tempfile
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

from hive.carve_up import (
    ARENA_CELLS,
    CELL_ALIGN,
    align_up,
    arena_stats_from_sessions,
    defrag_plan,
)

SEAM_REPAIR = 64
SWA_WINDOW = 1024
RECURRENT_TAIL = 4
DEFAULT_SEQ_MAX = 8
DEFAULT_N_CTX = 524288
DEFAULT_N_BATCH = 128
DEFAULT_N_UBATCH = 128
DEFAULT_CTK = "q4_0"
DEFAULT_CTV = "q4_0"
DEFAULT_COLD_MOE_LAYERS = -1
MIB = 1024 * 1024
RAM_CACHE_MIB_DEFAULT = 6144
RAM_CACHE_MIB_MAX = 10240
DMA_STAGING_MIB_DEFAULT = 512
DMA_STAGING_MIB_MAX = 512


# ---------------------------------------------------------------------------------------------
# position arithmetic (pure; mirrored in src/kv_arena/kv_arena.hpp)
# ---------------------------------------------------------------------------------------------
def slice_plan(n: int, p0: int, p1: int) -> dict[str, int | bool]:
    """Plan dropping ``[p0, p1)`` from an ``n``-token sequence.

    ``redecode_tokens`` is the suffix re-decoded after the retained prefix; it is
    ``n - p1`` (the tokens that survive after the drop).
    """
    if p0 < 0 or p1 < p0 or p1 > n:
        raise ValueError(f"bad slice [{p0}, {p1}) for n={n}")
    return {
        "new_total": n - (p1 - p0),
        "tail": p0,
        "dropped": p1 - p0,
        "redecode_tokens": n - p1,
        "needs_scratch": p0 > 0,
        "clears_all": p0 == 0,
    }


def resize_plan(n: int, cap: int) -> dict[str, int | bool]:
    """Plan compaction to ``cap`` tokens keeping a head and a tail."""
    if cap <= 0:
        return {
            "cap": cap,
            "before": n,
            "after": 0,
            "head": 0,
            "tail": 0,
            "drop_p0": 0,
            "drop_p1": n,
            "compacted": n > 0,
        }
    if n <= cap:
        return {
            "cap": cap,
            "before": n,
            "after": n,
            "head": n,
            "tail": 0,
            "drop_p0": 0,
            "drop_p1": 0,
            "compacted": False,
        }
    tail = min(cap // 2, SWA_WINDOW)
    if tail < RECURRENT_TAIL:
        tail = min(cap, RECURRENT_TAIL)
    head = cap - tail
    return {
        "cap": cap,
        "before": n,
        "after": cap,
        "head": head,
        "tail": tail,
        "drop_p0": head,
        "drop_p1": n - tail,
        "compacted": True,
    }


def splice_plan(
    lengths: Sequence[int], R: int = SEAM_REPAIR, W: int = SWA_WINDOW
) -> dict[str, Any]:
    """Offsets, seam repairs and tail refresh for a concatenation of segments."""
    lens = [max(0, int(x)) for x in lengths]
    offsets = [0]
    for length in lens:
        offsets.append(offsets[-1] + length)
    total = offsets[-1]
    repair = [
        0 if i == 0 or lens[i] <= 0 else min(max(0, int(R)), lens[i])
        for i in range(len(lens))
    ]
    tail_tokens = min(max(0, int(W)), total)
    return {
        "offsets": offsets,
        "repair": repair,
        "total": total,
        "tail_start": total - tail_tokens,
        "tail_tokens": tail_tokens,
    }


def select_cold_moe_layers(count: int) -> list[int]:
    """Q8_0 coda (20..23) first, then coda (18..19), prelude (0..5); 3x-looped core (6..17) only past 12."""
    count = int(count)
    if count <= 0:
        return []
    order = (
        20,
        21,
        22,
        23,
        18,
        19,
        0,
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        8,
        9,
        10,
        11,
        12,
        13,
        14,
        15,
        16,
        17,
    )
    return list(order[: min(count, len(order))])


def bos_strip_plan(
    k: int, tokens: Sequence[int], W: int = SWA_WINDOW
) -> dict[str, Any]:
    """Plan the ``K``-token BOS-strip compile: decode ``K + N`` then shift to ``[0, N)``."""
    k = max(0, int(k))
    toks = [int(t) for t in tokens]
    n = len(toks)
    applied = k > 0 and n > 0
    tail_tokens = min(int(W), n) if applied else 0
    return {
        "k": k,
        "n": n,
        "applied": applied,
        "decode_tokens": (k + n) if applied else n,
        "shift_p0": k if applied else 0,
        "shift_p1": (k + n) if applied else n,
        "delta": -k if applied else 0,
        "tail_start": (n - tail_tokens) if applied else 0,
        "tail_tokens": tail_tokens,
        "tokens": toks,
    }


def infill_plan(n_live: int, n_doc: int, keep_tail: int = SWA_WINDOW) -> dict[str, int]:
    """Position-only contract for injecting a GKV1 document before a live tail."""
    n_live, n_doc = max(0, int(n_live)), max(0, int(n_doc))
    keep_tail = max(0, int(keep_tail))
    split = max(0, n_live - keep_tail)
    return {
        "n_live_before": n_live,
        "n_doc": n_doc,
        "keep_tail": keep_tail,
        "split_pos": split,
        "tail_start_after": split + n_doc,
        "n_live_after": n_live + n_doc,
    }


def gkv1_header(
    n_cells: int, stream_bytes: int, *, bos_strip_tokens: int = 8
) -> dict[str, int | str]:
    """Portable GKV1 accounting metadata returned by ``save_global_kv``."""
    return {
        "magic": "GKV1",
        "version": 1,
        "n_cells": max(0, int(n_cells)),
        "stream_bytes": max(0, int(stream_bytes)),
        "bos_strip_tokens": max(0, int(bos_strip_tokens)),
    }


class RamLruCache:
    """Byte-capped LRU model of the engine's Tier-1 pageable-DRAM ``.ikv`` cache.

    Entries are always pageable host DRAM (``pageable_entries``); a single bounded
    pinned DMA ring stages copies in the C++ engine.  When ``nvme_cache_dir`` is set,
    an evicted entry is modelled as spilled to Tier-2 and a later ``get`` on the
    miss finds it there (``tier="nvme"``).
    """

    def __init__(
        self,
        cap_mib: int = RAM_CACHE_MIB_DEFAULT,
        *,
        pinned_supported: bool = False,
        nvme_cache_dir: str | Path | None = None,
        dma_staging_mib: int = DMA_STAGING_MIB_DEFAULT,
    ) -> None:
        self.cap_mib = max(0, min(int(cap_mib), RAM_CACHE_MIB_MAX))
        self.cap_bytes = self.cap_mib * MIB
        self.pinned_supported = bool(pinned_supported)
        self.pageable_entries = True
        self.dma_staging_mib = max(0, min(int(dma_staging_mib), DMA_STAGING_MIB_MAX))
        self.dma_staging_bytes = self.dma_staging_mib * MIB
        self.nvme_cache_dir = None if nvme_cache_dir is None else str(nvme_cache_dir)
        self.used_bytes = 0
        self.entries: OrderedDict[str, dict[str, Any]] = OrderedDict()  # LRU first
        self.nvme: dict[str, dict[str, Any]] = {}
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.nvme_spills = 0
        self.nvme_hits = 0
        self.nvme_misses = 0

    def _drop(self, key: str, *, spill: bool = False) -> None:
        entry = self.entries.pop(key, None)
        if entry is not None:
            self.used_bytes = max(0, self.used_bytes - int(entry["size"]))
            if spill and self.nvme_cache_dir is not None:
                self.nvme[key] = entry
                self.nvme_spills += 1

    def put(
        self,
        key: str,
        size: int,
        *,
        tokens: Sequence[int] = (),
        logits: Sequence[float] | None = None,
        logits_ok: bool = False,
    ) -> dict[str, Any]:
        if self.cap_bytes <= 0:
            raise ValueError("ram cache is disabled (cap_mib=0)")
        size = int(size)
        if size < 0:
            raise ValueError(f"negative entry size {size}")
        if size > self.cap_bytes:
            raise ValueError(f"entry {size} bytes exceeds ram cap {self.cap_bytes}")
        self._drop(key)
        while self.used_bytes + size > self.cap_bytes and self.entries:
            victim = next(iter(self.entries))
            self._drop(victim, spill=True)
            self.evictions += 1
        entry = {
            "size": size,
            "tokens": list(tokens),
            "logits": None if logits is None else list(logits),
            "logits_ok": bool(logits_ok),
            "pinned": False,
            "pageable": True,
        }
        self.entries[key] = entry
        self.used_bytes += size
        return entry

    def get(self, key: str) -> dict[str, Any] | None:
        entry = self.entries.get(key)
        if entry is not None:
            self.hits += 1
            self.entries.move_to_end(key)
            return entry
        spilled = self.nvme.get(key)
        if spilled is not None:
            self.nvme_hits += 1
            return dict(spilled, tier="nvme")
        self.misses += 1
        if self.nvme_cache_dir is not None:
            self.nvme_misses += 1
        return None

    def stats(self) -> dict[str, Any]:
        return {
            "used_bytes": self.used_bytes,
            "cap_bytes": self.cap_bytes,
            "entries": len(self.entries),
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
            "pinned_supported": self.pinned_supported,
            "pageable_entries": self.pageable_entries,
            "dma_staging_bytes": self.dma_staging_bytes,
            "nvme_cache_dir": self.nvme_cache_dir,
            "nvme_spills": self.nvme_spills,
            "nvme_hits": self.nvme_hits,
            "nvme_misses": self.nvme_misses,
        }


def sanitize_cache_key(key: str) -> str:
    """Filesystem-safe Tier-2 name for a ``ram://`` key, with a stable digest tail."""
    stem = "".join(
        c if (c.isascii() and (c.isalnum() or c in "._-")) else "_" for c in str(key)
    )
    digest = hashlib.sha1(str(key).encode("utf-8")).hexdigest()[:16]
    return f"{stem}_{digest}"


def staged_swap_parity(
    reference: dict[str, Any], restored: dict[str, Any]
) -> dict[str, Any]:
    """Bit-for-bit comparison of a pre-swap query against a post-load query.

    Both results are ``op=query`` rows.  Generated ``tokens`` must match exactly and
    the decoded ``text`` must be identical; the needle hit is reported separately.
    """
    ref_tokens = [int(t) for t in reference.get("tokens", [])]
    got_tokens = [int(t) for t in restored.get("tokens", [])]
    ref_text = str(reference.get("text", ""))
    got_text = str(restored.get("text", ""))
    match_tokens = ref_tokens == got_tokens
    match_text = ref_text == got_text
    return {
        "reference_tokens": ref_tokens,
        "restored_tokens": got_tokens,
        "match_tokens": match_tokens,
        "match_text": match_text,
        "match": match_tokens and match_text and bool(ref_tokens),
    }


# ---------------------------------------------------------------------------------------------
# leak-invariant tracker
# ---------------------------------------------------------------------------------------------
@dataclass(frozen=True, order=True)
class TokenRef:
    block_id: str
    index: int


@dataclass(frozen=True)
class Block:
    """An immutable encoded run of tokens plus the external refs it depends on."""

    block_id: str
    tokens: tuple[int, ...]
    deps: frozenset[TokenRef] = frozenset()

    def __len__(self) -> int:
        return len(self.tokens)

    def encode_set(self) -> frozenset[TokenRef]:
        own = frozenset(TokenRef(self.block_id, i) for i in range(len(self.tokens)))
        return own | frozenset(self.deps)

    def derived(
        self,
        block_id: str,
        start: int = 0,
        stop: int | None = None,
        deps: Iterable[TokenRef] | None = None,
    ) -> "Block":
        """A re-encoded slice of this block.

        By default external dependencies are kept and references to this block's
        own tokens are dropped; pass ``deps`` to override.
        """
        stop = len(self.tokens) if stop is None else stop
        if start < 0 or stop < start or stop > len(self.tokens):
            raise ValueError(
                f"bad derived span [{start}, {stop}) for {len(self.tokens)} tokens"
            )
        if deps is None:
            deps = frozenset(r for r in self.deps if r.block_id != self.block_id)
        return Block(
            block_id=block_id, tokens=self.tokens[start:stop], deps=frozenset(deps)
        )


@dataclass(frozen=True)
class Segment:
    block: Block
    start: int = 0
    stop: int | None = None

    def __post_init__(self) -> None:
        stop = len(self.block) if self.stop is None else self.stop
        if self.start < 0 or stop < self.start or stop > len(self.block):
            raise ValueError(
                f"bad segment [{self.start}, {stop}) for block {self.block.block_id!r}"
            )
        object.__setattr__(self, "stop", stop)

    def refs(self) -> frozenset[TokenRef]:
        return frozenset(
            TokenRef(self.block.block_id, i) for i in range(self.start, int(self.stop))
        )


class LeakError(ValueError):
    """A block's encode set is not visible in the view that shows it."""


class View:
    """An ordered set of block segments with an encode-set leak check."""

    def __init__(self, name: str = "") -> None:
        self.name = name
        self.segments: list[Segment] = []

    def add(self, block: Block, start: int = 0, stop: int | None = None) -> Segment:
        seg = Segment(block, start, stop)
        self.segments.append(seg)
        return seg

    def remove(
        self, block_id: str, start: int | None = None, stop: int | None = None
    ) -> int:
        kept: list[Segment] = []
        removed = 0
        for seg in self.segments:
            if seg.block.block_id != block_id:
                kept.append(seg)
                continue
            lo = seg.start if start is None else max(seg.start, start)
            hi = int(seg.stop) if stop is None else min(int(seg.stop), stop)
            removed += max(0, int(seg.stop) - seg.start - max(0, hi - lo))
            if lo > seg.start:
                kept.append(Segment(seg.block, seg.start, lo))
            if hi < int(seg.stop):
                kept.append(Segment(seg.block, hi, int(seg.stop)))
        self.segments = kept
        return removed

    def visible(self) -> frozenset[TokenRef]:
        out: set[TokenRef] = set()
        for seg in self.segments:
            out |= seg.refs()
        return frozenset(out)

    def leaks(self) -> list[tuple[str, tuple[TokenRef, ...]]]:
        vis = self.visible()
        found: list[tuple[str, tuple[TokenRef, ...]]] = []
        seen: set[str] = set()
        for seg in self.segments:
            bid = seg.block.block_id
            if bid in seen:
                continue
            seen.add(bid)
            missing = tuple(sorted(seg.block.encode_set() - vis))
            if missing:
                found.append((bid, missing))
        return found

    def check(self) -> "View":
        leaks = self.leaks()
        if leaks:
            detail = "; ".join(f"{bid} misses {len(m)} refs" for bid, m in leaks)
            raise LeakError(f"view {self.name!r} leaks: {detail}")
        return self

    def __len__(self) -> int:
        return sum(int(seg.stop) - seg.start for seg in self.segments)

    def __iter__(self) -> Iterator[Segment]:
        return iter(self.segments)


def visible(view: View | Iterable[Segment]) -> frozenset[TokenRef]:
    if isinstance(view, View):
        return view.visible()
    out: set[TokenRef] = set()
    for seg in view:
        out |= seg.refs()
    return frozenset(out)


# ---------------------------------------------------------------------------------------------
# manager
# ---------------------------------------------------------------------------------------------
@dataclass
class Session:
    seq: int
    tokens: list[int] = field(default_factory=list)
    blocks: list[Block] = field(default_factory=list)
    cap: int | None = None
    budget: int | None = None

    @property
    def pos_min(self) -> int:
        return 0 if self.tokens else -1

    @property
    def pos_max(self) -> int:
        return len(self.tokens) - 1 if self.tokens else -1

    def view(self) -> View:
        v = View(f"seq{self.seq}")
        for block in self.blocks:
            v.add(block)
        return v

    def check(self) -> View:
        return self.view().check()


@dataclass
class RunResult:
    results: list[dict[str, Any]]
    summary: dict[str, Any]
    stdout: str
    stderr: str
    returncode: int


def parse_engine_output(text: str) -> dict[str, Any]:
    """Read the single JSON summary object the engine writes to stdout."""
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object in engine output")
    obj, _ = json.JSONDecoder().raw_decode(text[start:])
    if not isinstance(obj, dict):
        raise ValueError("engine output is not a JSON object")
    return obj


class KvArena:
    """Build and run a JSONL KV-arena script, tracking sessions on the CPU."""

    def __init__(
        self,
        model: str | Path,
        exe: str | Path | None = None,
        *,
        n_ctx: int = DEFAULT_N_CTX,
        n_seq_max: int = DEFAULT_SEQ_MAX,
        scratch_seq: int | None = None,
        n_batch: int = DEFAULT_N_BATCH,
        n_ubatch: int = DEFAULT_N_UBATCH,
        ctk: str = DEFAULT_CTK,
        ctv: str = DEFAULT_CTV,
        threads: int = 8,
        swa_full: bool = False,
        flash_attn: bool = True,
        cold_moe_layers: int = DEFAULT_COLD_MOE_LAYERS,
        ram_cache_mib: int = RAM_CACHE_MIB_DEFAULT,
        dma_staging_mib: int = DMA_STAGING_MIB_DEFAULT,
        nvme_cache_dir: str | Path | None = None,
        cwd: str | Path | None = None,
        timeout: float = 3600.0,
    ) -> None:
        if n_seq_max < 2:
            raise ValueError("n_seq_max must be at least 2 (one scratch sequence)")
        scratch = n_seq_max - 1 if scratch_seq is None else int(scratch_seq)
        if not 0 <= scratch < n_seq_max:
            raise ValueError(f"scratch_seq {scratch} outside [0, {n_seq_max})")
        self.model = str(model)
        self.exe = None if exe is None else str(exe)
        self.n_ctx = int(n_ctx)
        self.n_seq_max = int(n_seq_max)
        self.scratch_seq = scratch
        self.n_batch = int(n_batch)
        self.n_ubatch = int(n_ubatch)
        self.ctk = ctk
        self.ctv = ctv
        self.threads = int(threads)
        self.swa_full = bool(swa_full)
        self.flash_attn = bool(flash_attn)
        self.cold_moe_layers = int(cold_moe_layers)
        self.ram_cache_mib = max(0, min(int(ram_cache_mib), RAM_CACHE_MIB_MAX))
        self.dma_staging_mib = max(0, min(int(dma_staging_mib), DMA_STAGING_MIB_MAX))
        self.nvme_cache_dir = None if nvme_cache_dir is None else str(nvme_cache_dir)
        self.cwd = None if cwd is None else str(cwd)
        self.timeout = float(timeout)
        self.sessions: dict[int, Session] = {}
        self.ops: list[dict[str, Any]] = []

    # -- introspection ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.ops)

    def plan(self) -> list[dict[str, Any]]:
        return copy.deepcopy(self.ops)

    def to_jsonl(self) -> str:
        return "".join(json.dumps(op, separators=(",", ":")) + "\n" for op in self.ops)

    def session(self, seq: int) -> Session:
        if seq not in self.sessions:
            raise KeyError(f"unknown session seq {seq}")
        return self.sessions[seq]

    def check(self, seq: int | None = None) -> None:
        if seq is None:
            for s in self.sessions.values():
                s.check()
            return
        self.session(seq).check()

    def _require_usable(self, seq: int) -> None:
        if seq == self.scratch_seq:
            raise ValueError(f"seq {seq} is the reserved scratch sequence")
        if not 0 <= seq < self.n_seq_max:
            raise ValueError(f"seq {seq} outside [0, {self.n_seq_max})")

    def _emit(self, op: dict[str, Any]) -> dict[str, Any]:
        self.ops.append(op)
        return op

    # -- block bookkeeping --------------------------------------------------------------
    @staticmethod
    def _drop_blocks(session: Session, p0: int, p1: int, tag: str) -> None:
        """Re-split a session's blocks after deleting global tokens [p0, p1)."""
        rebuilt: list[Block] = []
        offset = 0
        for block in session.blocks:
            b0, b1 = offset, offset + len(block)
            offset = b1
            if b1 <= p0:
                rebuilt.append(block)
                continue
            if b0 >= p1:
                rebuilt.append(
                    block.derived(f"{block.block_id}:{tag}", 0, len(block), deps=())
                )
                continue
            left = min(b1, p0)
            if b0 < left:
                rebuilt.append(block.derived(f"{block.block_id}:{tag}L", 0, left - b0))
            right = max(b0, p1)
            if right < b1:
                rebuilt.append(
                    block.derived(
                        f"{block.block_id}:{tag}R", right - b0, b1 - b0, deps=()
                    )
                )
        session.blocks = rebuilt

    # -- ops ----------------------------------------------------------------------------
    def create(
        self,
        seq: int,
        tokens: Sequence[int],
        *,
        block_id: str | None = None,
        deps: Iterable[TokenRef] = (),
        text: str | None = None,
        bos_strip: int = 0,
        budget: int | None = None,
    ) -> dict[str, Any]:
        self._require_usable(seq)
        toks = [int(t) for t in tokens]
        op: dict[str, Any] = {"op": "create", "seq": seq}
        if toks or text is None:
            op["tokens"] = toks
        if text is not None:
            op["text"] = text
        if int(bos_strip) > 0:
            op["bos_strip"] = int(bos_strip)
        if budget is not None:
            op["budget"] = align_up(int(budget))
        self._emit(op)
        block = Block(block_id or f"s{seq}:0", tuple(toks), frozenset(deps))
        self.sessions[seq] = Session(
            seq=seq,
            tokens=toks,
            blocks=[block] if toks else [],
            budget=None if budget is None else align_up(int(budget)),
        )
        return op

    def compile_cartridge(
        self,
        seq: int,
        tokens: Sequence[int],
        *,
        bos_strip: int = 8,
        path: str | Path | None = None,
        block_id: str | None = None,
        deps: Iterable[TokenRef] = (),
        text: str | None = None,
        cache_ram: bool = False,
    ) -> dict[str, Any]:
        """Compile a cartridge with a stripped BOS prefix, optionally persisting it."""
        self._require_usable(seq)
        toks = [int(t) for t in tokens]
        op: dict[str, Any] = {
            "op": "compile_cartridge",
            "seq": seq,
            "tokens": toks,
            "bos_strip": int(bos_strip),
        }
        if text is not None:
            op["text"] = text
        if path is not None:
            op["path"] = str(path)
        if cache_ram:
            op["cache_ram"] = True
        self._emit(op)
        block = Block(block_id or f"s{seq}:cart", tuple(toks), frozenset(deps))
        self.sessions[seq] = Session(
            seq=seq, tokens=toks, blocks=[block] if toks else []
        )
        return op

    def append(
        self,
        seq: int,
        tokens: Sequence[int],
        *,
        block_id: str | None = None,
        deps: Iterable[TokenRef] = (),
        text: str | None = None,
        budget: int | None = None,
    ) -> dict[str, Any]:
        self._require_usable(seq)
        s = self.session(seq)
        toks = [int(t) for t in tokens]
        op: dict[str, Any] = {"op": "append", "seq": seq}
        if toks or text is None:
            op["tokens"] = toks
        if text is not None:
            op["text"] = text
            op["add_special"] = False
        if budget is not None:
            op["budget"] = align_up(int(budget))
        self._emit(op)
        s.tokens.extend(toks)
        if toks:
            s.blocks.append(
                Block(
                    block_id or f"s{seq}:{len(s.blocks)}", tuple(toks), frozenset(deps)
                )
            )
        if budget is not None:
            s.budget = align_up(int(budget))
        elif s.budget is not None and len(s.tokens) > s.budget:
            s.budget = align_up(len(s.tokens))
        return op

    def slice(
        self, seq: int, p0: int, p1: int, *, tag: str = "slice"
    ) -> dict[str, Any]:
        self._require_usable(seq)
        s = self.session(seq)
        plan = slice_plan(len(s.tokens), p0, p1)
        op = self._emit({"op": "slice", "seq": seq, "p0": p0, "p1": p1})
        s.tokens = s.tokens[:p0] + s.tokens[p1:]
        self._drop_blocks(s, p0, p1, tag)
        _ = plan
        return op

    def splice(
        self,
        dst: int,
        segments: Iterable[dict[str, int] | tuple[int, int, int]],
        *,
        R: int = SEAM_REPAIR,
        W: int = SWA_WINDOW,
        tag: str = "splice",
    ) -> dict[str, Any]:
        self._require_usable(dst)
        norm: list[dict[str, int]] = []
        spans: list[list[int]] = []
        for seg in segments:
            if isinstance(seg, dict):
                src = int(seg["seq"])
                p0 = int(seg.get("p0", 0))
                p1 = int(seg.get("p1", len(self.session(src).tokens)))
            else:
                src, p0, p1 = (int(x) for x in seg)
            if src == self.scratch_seq:
                raise ValueError("cannot splice from the reserved scratch sequence")
            s = self.session(src)
            if p0 < 0 or p1 < p0 or p1 > len(s.tokens):
                raise ValueError(f"bad splice span [{p0}, {p1}) on seq {src}")
            norm.append({"seq": src, "p0": p0, "p1": p1})
            spans.append(s.tokens[p0:p1])
        if not norm:
            raise ValueError("splice needs at least one segment")
        op = self._emit(
            {"op": "splice", "dst": dst, "segments": norm, "R": int(R), "W": int(W)}
        )
        out = [t for span in spans for t in span]
        dst_sess = self.sessions.get(dst)
        cap = dst_sess.cap if dst_sess else None
        blocks = [
            Block(f"s{dst}:{tag}{i}", tuple(span), frozenset())
            for i, span in enumerate(spans)
            if span
        ]
        self.sessions[dst] = Session(seq=dst, tokens=out, blocks=blocks, cap=cap)
        return op

    def clone(self, src: int, dst: int) -> dict[str, Any]:
        self._require_usable(src)
        self._require_usable(dst)
        if src == dst:
            raise ValueError("clone source and destination must differ")
        s = self.session(src)
        op = self._emit({"op": "clone", "src": src, "dst": dst})
        blocks = [
            Block(f"s{dst}:clone{i}", b.tokens, frozenset())
            for i, b in enumerate(s.blocks)
        ]
        self.sessions[dst] = Session(
            seq=dst, tokens=list(s.tokens), blocks=blocks, cap=s.cap, budget=s.budget
        )
        return op

    def resize(self, seq: int, cap: int, *, tag: str = "resize") -> dict[str, Any]:
        self._require_usable(seq)
        s = self.session(seq)
        plan = resize_plan(len(s.tokens), cap)
        op = self._emit({"op": "resize", "seq": seq, "cap": int(cap)})
        if plan["compacted"]:
            head = int(plan["head"])
            tail = int(plan["tail"])
            p0 = int(plan["drop_p0"])
            p1 = int(plan["drop_p1"])
            s.tokens = s.tokens[:head] + s.tokens[p1:]
            self._drop_blocks(s, p0, p1, tag)
            _ = tail
        s.cap = int(cap)
        if s.budget is not None:
            s.budget = max(align_up(int(cap)), align_up(len(s.tokens)))
        return op

    def swap_save(
        self, seq: int, path: str | Path, *, cache_ram: bool = False
    ) -> dict[str, Any]:
        self._require_usable(seq)
        op: dict[str, Any] = {"op": "swap_save", "seq": seq, "path": str(path)}
        if cache_ram:
            op["cache_ram"] = True
        return self._emit(op)

    def save_global_kv(
        self, seq_id: int, path: str | Path, *, bos_strip_tokens: int = 8
    ) -> dict[str, Any]:
        """Persist a BOS-stripped Global-NoPE GKV1 cartridge from ``seq_id``."""
        self._require_usable(seq_id)
        self.session(seq_id)
        return self._emit(
            {
                "op": "save_global_kv",
                "seq_id": int(seq_id),
                "path": str(path),
                "bos_strip_tokens": max(0, int(bos_strip_tokens)),
            }
        )

    def inject_global_kv(
        self,
        dst_seq: int,
        path: str | Path,
        *,
        scratch_seq: int,
        keep_tail: int = SWA_WINDOW,
    ) -> dict[str, Any]:
        """Inject a cached document before ``dst_seq``'s untouched live tail."""
        self._require_usable(dst_seq)
        if not 0 <= int(scratch_seq) < self.n_seq_max:
            raise ValueError(f"scratch_seq {scratch_seq} outside [0, {self.n_seq_max})")
        if dst_seq == scratch_seq:
            raise ValueError("scratch_seq must differ from dst_seq")
        self.session(dst_seq)
        return self._emit(
            {
                "op": "inject_global_kv",
                "dst_seq": int(dst_seq),
                "path": str(path),
                "scratch_seq": int(scratch_seq),
                "keep_tail": max(0, int(keep_tail)),
            }
        )

    def swap_load(
        self,
        seq: int,
        path: str | Path,
        *,
        expected_tokens: Sequence[int] | None = None,
    ) -> dict[str, Any]:
        self._require_usable(seq)
        op = self._emit({"op": "swap_load", "seq": seq, "path": str(path)})
        if expected_tokens is not None:
            toks = [int(t) for t in expected_tokens]
            s = self.sessions.get(seq)
            cap = s.cap if s else None
            self.sessions[seq] = Session(
                seq=seq,
                tokens=toks,
                blocks=[Block(f"s{seq}:load", tuple(toks), frozenset())]
                if toks
                else [],
                cap=cap,
            )
        return op

    def ram_stats(self) -> dict[str, Any]:
        return self._emit({"op": "ram_stats"})

    def arena_stats(self) -> dict[str, Any]:
        """Request the engine's live counting-allocator stats for the arena."""
        return self._emit({"op": "arena_stats"})

    def defrag(self, *, align: int = CELL_ALIGN) -> dict[str, Any]:
        """Snapshot active sequences, clear the arena, and reload at aligned boundaries."""
        if int(align) <= 0:
            raise ValueError("defrag align must be positive")
        return self._emit({"op": "defrag", "align": int(align)})

    def model_arena_stats(self, capacity_cells: int = ARENA_CELLS) -> dict[str, Any]:
        """Compute the same stats contract from the CPU-side session mirrors."""
        sessions = {
            s.seq: {
                "tokens": len(s.tokens),
                "pos_min": s.pos_min,
                "pos_max": s.pos_max,
                "budget_cells": s.budget if s.budget is not None else len(s.tokens),
            }
            for s in self.sessions.values()
        }
        return arena_stats_from_sessions(
            sessions,
            capacity_cells=capacity_cells,
            scratch_seq=self.scratch_seq,
        )

    def defrag_plan(self, *, align: int = CELL_ALIGN) -> dict[str, Any]:
        """The snapshot keys and aligned boundaries ``op_defrag`` will use."""
        return defrag_plan(
            self.sessions.keys(),
            {seq: len(s.tokens) for seq, s in self.sessions.items()},
            align=align,
        )

    def drop(self, seq: int) -> dict[str, Any]:
        self._require_usable(seq)
        self.sessions.pop(seq, None)
        # M11 recycle contract: the engine clears the seq, resets its recurrent tail and
        # reports pos_min == -1 before the id may be reused for a fresh session.
        return self._emit({"op": "drop", "seq": int(seq), "pos_min": -1})

    def query(self, seq: int, n: int = 1, *, control: bool = False) -> dict[str, Any]:
        self._require_usable(seq)
        self.session(seq)
        return self._emit(
            {"op": "query", "seq": seq, "n": int(n), "control": bool(control)}
        )

    # -- execution ----------------------------------------------------------------------
    def command(
        self,
        script_path: str | Path,
        results_path: str | Path,
        exe: str | Path | None = None,
    ) -> list[str]:
        exe = exe or self.exe
        if exe is None:
            raise ValueError("no engine executable configured")
        cmd = [
            str(exe),
            "--model",
            self.model,
            "--in",
            str(script_path),
            "--out",
            str(results_path),
            "--n-ctx",
            str(self.n_ctx),
            "--n-seq-max",
            str(self.n_seq_max),
            "--n-batch",
            str(self.n_batch),
            "--n-ubatch",
            str(self.n_ubatch),
            "--threads",
            str(self.threads),
            "--ctk",
            self.ctk,
            "--ctv",
            self.ctv,
            "--cold-moe-layers",
            str(self.cold_moe_layers),
            "--ram-cache-mib",
            str(self.ram_cache_mib),
            "--dma-staging-mib",
            str(self.dma_staging_mib),
        ]
        if self.nvme_cache_dir:
            cmd.extend(["--nvme-cache-dir", self.nvme_cache_dir])
        if self.swa_full:
            cmd.append("--swa-full")
        if not self.flash_attn:
            cmd.append("--no-flash-attn")
        return cmd

    def run(
        self,
        *,
        exe: str | Path | None = None,
        script_path: str | Path | None = None,
        results_path: str | Path | None = None,
        cleanup: bool = True,
    ) -> RunResult:
        exe = exe or self.exe
        if exe is None:
            raise ValueError("no engine executable configured")
        tmpdir = Path(tempfile.mkdtemp(prefix="kv_arena_"))
        own_script = script_path is None
        own_results = results_path is None
        script = Path(script_path) if script_path else tmpdir / "script.jsonl"
        results = Path(results_path) if results_path else tmpdir / "results.jsonl"
        script.write_text(self.to_jsonl(), encoding="utf-8")
        cmd = self.command(script, results, exe)
        out_path = tmpdir / "stdout.txt"
        err_path = tmpdir / "stderr.txt"
        with (
            out_path.open("w", encoding="utf-8") as fo,
            err_path.open("w", encoding="utf-8") as fe,
        ):
            proc = subprocess.run(
                cmd,
                stdout=fo,
                stderr=fe,
                text=True,
                timeout=self.timeout,
                cwd=self.cwd,
            )
        stdout_txt = (
            out_path.read_text(encoding="utf-8", errors="replace")
            if out_path.exists()
            else ""
        )
        stderr_txt = (
            err_path.read_text(encoding="utf-8", errors="replace")
            if err_path.exists()
            else ""
        )
        out_path.unlink(missing_ok=True)
        err_path.unlink(missing_ok=True)
        summary = parse_engine_output(stdout_txt) if stdout_txt.strip() else {}
        parsed: list[dict[str, Any]] = []
        if results.exists():
            for line in results.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    parsed.append(json.loads(line))
        self._sync(parsed)
        if cleanup:
            if own_script:
                script.unlink(missing_ok=True)
            if own_results:
                results.unlink(missing_ok=True)
            shutil.rmtree(tmpdir)
        return RunResult(
            results=parsed,
            summary=summary,
            stdout=stdout_txt,
            stderr=stderr_txt,
            returncode=proc.returncode,
        )

    def _sync(self, results: Sequence[dict[str, Any]]) -> None:
        """Apply the engine's authoritative token vectors back to the sessions."""
        for res in results:
            if res.get("ok") is False:
                continue
            seq = res.get("seq")
            if seq is None:
                seq = res.get("dst")
            if seq is None or int(seq) not in self.sessions:
                continue
            if (
                "tokens" in res
                and isinstance(res["tokens"], list)
                and res.get("op") == "query"
            ):
                s = self.sessions[int(seq)]
                generated = [int(t) for t in res["tokens"]]
                if len(s.tokens) == int(res.get("prompt_tokens", len(s.tokens))):
                    s.tokens.extend(generated)
