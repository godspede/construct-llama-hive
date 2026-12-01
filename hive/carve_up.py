# SPDX-License-Identifier: Apache-2.0
"""M11 live heterogeneous KV-arena carve-up: a variable-size counting allocator.

The M2 arena is one unified buffer of ``524,288`` KV cells.  Unified KV needs no
contiguous span per sequence: a sequence simply owns a count of cells.  This module
models that counting allocator on the CPU so the engine contract and the proof gates
can be checked without a model or a GPU.

Key rules (mirrored in ``src/kv_arena/kv_arena_cli.cpp``):

* A budget is a multiple of :data:`CELL_ALIGN` (32 cells) and at least
  :data:`MIN_BUDGET_TOKENS` (2048 cells).
* ``clone`` is a zero-copy fork: source and destination share one physical region
  and a reference count; a later ``append`` on either side copies on write.
* ``drop`` releases the region, resets the sequence to ``pos_min == -1`` and only
  then returns its id to the recycling pool.  The reserved scratch id
  (``n_seq_max - 1``) is never handed out.
* Defragmentation compacts the physical cell map only; it never changes admission,
  token contents or positions and never leaks a cell.

The pure helpers at the bottom give the engine/benchmark one shared definition of
stats and the defrag snapshot plan.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Iterable

ARENA_CELLS = 524288
CELL_ALIGN = 32
MIN_BUDGET_TOKENS = 2048
MAX_BUDGET_TOKENS = 262144
SWA_WINDOW = 1024
RECURRENT_TAIL = 4
DEFAULT_SEQ_MAX = 8


class ArenaError(RuntimeError):
    """Base class for arena accounting failures."""


class ArenaOOM(ArenaError, MemoryError):
    """The requested budget does not fit in the remaining arena cells."""


class ArenaInvariantError(ArenaError):
    """A sequence was reused before its leak/reset invariant was restored."""


def align_up(n: int, align: int = CELL_ALIGN) -> int:
    n = int(n)
    if align <= 0:
        raise ValueError("align must be positive")
    if n <= 0:
        return 0
    return ((n + align - 1) // align) * align


def align_down(n: int, align: int = CELL_ALIGN) -> int:
    n = int(n)
    if align <= 0:
        raise ValueError("align must be positive")
    if n <= 0:
        return 0
    return (n // align) * align


def is_cell_aligned(n: int, align: int = CELL_ALIGN) -> bool:
    return int(n) % int(align) == 0


@dataclass(eq=False)
class CellRegion:
    """A physical run of cells shared by one or more sequences (zero-copy fork)."""

    cells: int
    refs: int = 1


@dataclass
class Allocation:
    seq_id: int
    region: CellRegion
    tokens: int
    pos_min: int
    pos_max: int
    budget: int

    @property
    def cells(self) -> int:
        return self.region.cells


class ElasticArenaAllocator:
    """A deterministic counting allocator model for the live 524,288-cell arena."""

    def __init__(
        self,
        capacity_cells: int = ARENA_CELLS,
        *,
        n_seq_max: int = DEFAULT_SEQ_MAX,
        min_budget_tokens: int = MIN_BUDGET_TOKENS,
        max_budget_tokens: int = MAX_BUDGET_TOKENS,
        align: int = CELL_ALIGN,
        swa_window: int = SWA_WINDOW,
    ) -> None:
        if n_seq_max < 2:
            raise ValueError("n_seq_max must be at least 2 (one scratch sequence)")
        if capacity_cells < min_budget_tokens:
            raise ValueError("capacity is smaller than one minimum budget")
        self.capacity_cells = int(capacity_cells)
        self.n_seq_max = int(n_seq_max)
        self.min_budget_tokens = align_up(int(min_budget_tokens), align)
        self.max_budget_tokens = align_up(int(max_budget_tokens), align)
        self.align = int(align)
        self.swa_window = int(swa_window)
        self.scratch_seq = self.n_seq_max - 1
        self._live: dict[int, Allocation] = {}
        self._free_ids: list[int] = []
        self._recycled: dict[int, dict[str, int]] = {}
        self._next_id = 0
        self._regions: set[CellRegion] = set()
        self._defrag_generation = 0
        self._fragmentation_cells = 0

    # -- ids ---------------------------------------------------------------------------
    @property
    def active_ids(self) -> list[int]:
        return sorted(self._live)

    def get(self, seq_id: int) -> Allocation:
        return self._live[int(seq_id)]

    def _acquire_id(self, seq_id: int | None) -> int:
        if seq_id is not None:
            seq_id = int(seq_id)
            if seq_id == self.scratch_seq:
                raise ValueError(f"seq {seq_id} is the reserved scratch sequence")
            if not 0 <= seq_id < self.scratch_seq:
                raise ValueError(f"seq {seq_id} outside [0, {self.scratch_seq})")
            if seq_id in self._live:
                raise ArenaError(f"seq {seq_id} is already live")
            if seq_id in self._free_ids:
                self._free_ids.remove(seq_id)
            last = self._recycled.pop(seq_id, None)
            if last is not None and last.get("pos_min") != -1:
                raise ArenaInvariantError(
                    f"seq {seq_id} was recycled without pos_min == -1 reset"
                )
            return seq_id
        if self._free_ids:
            # Most recently dropped id first: drop then open recycles the same id.
            seq_id = self._free_ids.pop()
            last = self._recycled.pop(seq_id, None)
            if last is None or last.get("pos_min") != -1:
                raise ArenaInvariantError(
                    f"seq {seq_id} was recycled without pos_min == -1 reset"
                )
            return seq_id
        # Mint a fresh id, skipping any explicit (foreign) ids already live.
        while self._next_id < self.scratch_seq and self._next_id in self._live:
            self._next_id += 1
        if self._next_id >= self.scratch_seq:
            raise ArenaOOM(
                f"all {self.scratch_seq} session ids are live; the scratch id is reserved"
            )
        seq_id = self._next_id
        self._next_id += 1
        return seq_id

    # -- budget accounting ------------------------------------------------------------
    def _other_cells(self, except_seq: int | None = None) -> int:
        return sum(a.region.cells for sid, a in self._live.items() if sid != except_seq)

    def _normalise_budget(self, want: int) -> int:
        want = max(int(want), self.min_budget_tokens)
        want = min(align_up(want, self.align), self.max_budget_tokens)
        return want

    def check_admission(self, want: int, *, except_seq: int | None = None) -> int:
        budget = self._normalise_budget(want)
        if self._other_cells(except_seq) + budget > self.capacity_cells:
            raise ArenaOOM(
                f"budget {budget} does not fit: "
                f"{self._other_cells(except_seq)} used of {self.capacity_cells}"
            )
        return budget

    @property
    def cells_used(self) -> int:
        return sum(a.region.cells for a in self._live.values())

    @property
    def cells_free(self) -> int:
        return max(0, self.capacity_cells - self.cells_used)

    # -- leak accounting --------------------------------------------------------------
    def leaked_cells(self) -> int:
        live = Counter(id(a.region) for a in self._live.values())
        leaked = 0
        for region in list(self._regions):
            expected = live.get(id(region), 0)
            if region.refs != expected:
                leaked += abs(region.refs - expected) * region.cells
        return leaked

    def assert_no_leaks(self) -> None:
        leaked = self.leaked_cells()
        if leaked:
            raise ArenaInvariantError(f"{leaked} leaked cells")
        if any(a.pos_min != (0 if a.tokens else -1) for a in self._live.values()):
            raise ArenaInvariantError("live sequence pos_min/pos_max invariant broken")

    # -- operations -------------------------------------------------------------------
    def open(
        self,
        *,
        budget: int | None = None,
        tokens: int = 0,
        seq_id: int | None = None,
    ) -> int:
        tokens = max(0, int(tokens))
        want = int(budget) if budget is not None else tokens
        want = self._normalise_budget(want)
        if tokens > want:
            want = self._normalise_budget(tokens)
        seq_id = self._acquire_id(seq_id)
        budget = self.check_admission(want)
        region = CellRegion(cells=budget, refs=1)
        self._regions.add(region)
        self._live[seq_id] = Allocation(
            seq_id=seq_id,
            region=region,
            tokens=tokens,
            pos_min=0 if tokens else -1,
            pos_max=tokens - 1 if tokens else -1,
            budget=budget,
        )
        return seq_id

    def append(self, seq_id: int, n_tokens: int) -> Allocation:
        alloc = self._live[int(seq_id)]
        n_tokens = int(n_tokens)
        if n_tokens < 0:
            raise ValueError("append count must be non-negative")
        if n_tokens == 0:
            return alloc
        tokens = alloc.tokens + n_tokens
        want = max(alloc.budget, tokens)
        budget = self.check_admission(want, except_seq=alloc.seq_id)
        if budget > alloc.region.cells or alloc.region.refs > 1:
            # Grow, or copy-on-write a shared zero-copy fork.
            new_region = CellRegion(cells=budget, refs=1)
            self._regions.add(new_region)
            self._release_region(alloc.region)
            alloc.region = new_region
            alloc.budget = budget
        alloc.tokens = tokens
        alloc.pos_min = 0
        alloc.pos_max = tokens - 1
        return alloc

    def slice(
        self,
        seq_id: int,
        p0: int,
        p1: int,
        *,
        keep_budget: bool = True,
        budget: int | None = None,
    ) -> Allocation:
        alloc = self._live[int(seq_id)]
        p0, p1 = int(p0), int(p1)
        if p0 < 0 or p1 < p0 or p1 > alloc.tokens:
            raise ValueError(f"bad slice [{p0}, {p1}) for {alloc.tokens} tokens")
        dropped = p1 - p0
        if dropped == 0:
            return alloc
        alloc.tokens -= dropped
        alloc.pos_min = 0 if alloc.tokens else -1
        alloc.pos_max = alloc.tokens - 1 if alloc.tokens else -1
        if budget is not None:
            self._resize_region(alloc, budget)
        elif not keep_budget:
            self._resize_region(alloc, alloc.tokens)
        return alloc

    def resize(self, seq_id: int, cap: int) -> Allocation:
        """Compact to ``cap`` tokens keeping a head and a tail, then set the budget."""
        alloc = self._live[int(seq_id)]
        cap = max(0, int(cap))
        if cap <= 0:
            alloc.tokens = 0
        elif alloc.tokens > cap:
            alloc.tokens = cap
        alloc.pos_min = 0 if alloc.tokens else -1
        alloc.pos_max = alloc.tokens - 1 if alloc.tokens else -1
        self._resize_region(alloc, max(cap, alloc.tokens))
        return alloc

    def clone(self, src: int, dst: int | None = None) -> int:
        source = self._live[int(src)]
        dst_id = self._acquire_id(dst)
        self.check_admission(source.region.cells, except_seq=dst_id)
        source.region.refs += 1
        self._live[dst_id] = Allocation(
            seq_id=dst_id,
            region=source.region,
            tokens=source.tokens,
            pos_min=source.pos_min,
            pos_max=source.pos_max,
            budget=source.budget,
        )
        return dst_id

    def drop(self, seq_id: int) -> dict[str, int]:
        seq_id = int(seq_id)
        if seq_id == self.scratch_seq:
            raise ValueError("the scratch sequence cannot be dropped")
        alloc = self._live.pop(seq_id)
        self._release_region(alloc.region)
        # Reset before the id can be reused: this is what stops a shortconv tail leak.
        alloc.tokens = 0
        alloc.pos_min = -1
        alloc.pos_max = -1
        self._recycled[seq_id] = {"pos_min": alloc.pos_min, "tokens": 0}
        self._free_ids.append(seq_id)
        return {"seq": seq_id, "tokens": 0, "pos_min": -1}

    def defrag(self) -> dict[str, object]:
        """Compact the physical map; contents, positions and admission are unchanged."""
        before = self.cells_used
        for alloc in self._live.values():
            if alloc.tokens and alloc.pos_min != 0:
                raise ArenaInvariantError(
                    f"seq {alloc.seq_id} has pos_min {alloc.pos_min} before defrag"
                )
        self._defrag_generation += 1
        moved = self._fragmentation_cells
        self._fragmentation_cells = 0
        after = self.cells_used
        if self.leaked_cells():
            raise ArenaInvariantError("defrag left leaked cells")
        plan = defrag_plan(
            self.active_ids,
            {sid: a.tokens for sid, a in self._live.items()},
            self.align,
        )
        return {
            "generation": self._defrag_generation,
            "cells_before": before,
            "cells_after": after,
            "moved_cells": moved,
            "snapshot_keys": plan["snapshot_keys"],
            "leaked_cells": 0,
        }

    # -- helpers ----------------------------------------------------------------------
    def _resize_region(self, alloc: Allocation, want: int) -> None:
        budget = self.check_admission(want, except_seq=alloc.seq_id)
        alloc.budget = budget
        if alloc.region.refs == 1 and budget == alloc.region.cells:
            return
        if alloc.region.refs == 1:
            # Sole owner: re-carve the region to the new budget in place (shrink
            # returns the freed tail to the arena, grow extends it).
            alloc.region.cells = budget
            return
        # Shared zero-copy fork: grow beyond it (or shrink off it) copies on write.
        new_region = CellRegion(cells=budget, refs=1)
        self._regions.add(new_region)
        self._release_region(alloc.region)
        alloc.region = new_region

    def _release_region(self, region: CellRegion) -> None:
        region.refs -= 1
        if region.refs < 0:
            raise ArenaInvariantError("cell region reference count went negative")
        if region.refs == 0:
            self._regions.discard(region)

    def stats(self) -> dict[str, object]:
        sessions = {
            sid: {
                "tokens": a.tokens,
                "pos_min": a.pos_min,
                "pos_max": a.pos_max,
                "budget_cells": a.region.cells,
                "shared": a.region.refs > 1,
            }
            for sid, a in self._live.items()
        }
        return arena_stats_from_sessions(
            sessions,
            capacity_cells=self.capacity_cells,
            swa_window=self.swa_window,
            scratch_seq=self.scratch_seq,
            leaked_cells=self.leaked_cells(),
        )


# ---------------------------------------------------------------------------------------------
# pure contracts shared by the Python manager, the benchmark and the engine mirror
# ---------------------------------------------------------------------------------------------
def arena_stats_from_sessions(
    sessions: dict[int, dict[str, int | bool]],
    capacity_cells: int = ARENA_CELLS,
    *,
    swa_window: int = SWA_WINDOW,
    scratch_seq: int | None = None,
    leaked_cells: int = 0,
) -> dict[str, object]:
    """Build the ``arena_stats`` result from per-sequence token/position counts."""
    active: list[int] = []
    per_seq: dict[str, dict[str, int]] = {}
    cells_used = 0
    swa_slots = 0
    leak = int(leaked_cells)
    for sid in sorted(sessions):
        row = sessions[sid]
        tokens = max(0, int(row.get("tokens", 0)))
        budget = int(row.get("budget_cells", row.get("budget", tokens)))
        budget = max(budget, tokens)
        pos_min = int(row.get("pos_min", -1))
        pos_max = int(row.get("pos_max", -1))
        if tokens and pos_min < 0:
            raise ArenaInvariantError(
                f"seq {sid} has {tokens} tokens but pos_min {pos_min}"
            )
        if tokens and pos_max - pos_min + 1 > tokens:
            leak += (pos_max - pos_min + 1) - tokens
        active.append(sid)
        cells_used += budget
        swa_slots += min(swa_window, tokens)
        per_seq[str(sid)] = {
            "tokens": tokens,
            "pos_min": pos_min,
            "pos_max": pos_max,
            "budget_cells": budget,
        }
    capacity = int(capacity_cells)
    return {
        "active_seq_ids": active,
        "seqs": per_seq,
        "capacity_cells": capacity,
        "cells_used": min(cells_used, capacity),
        "cells_free": max(0, capacity - cells_used),
        "swa_slots_used": swa_slots,
        "swa_window": int(swa_window),
        "ram_stats": {
            "used_bytes": 0,
            "entries": 0,
            "pageable_entries": True,
        },
        "leaked_cells": int(leak),
        "scratch_seq": scratch_seq,
    }


def defrag_plan(
    seq_ids: Iterable[int],
    tokens_by_seq: dict[int, int],
    align: int = CELL_ALIGN,
) -> dict[str, object]:
    """Snapshot/reload plan for ``op_defrag``: sorted seqs, keys and aligned boundaries."""
    order = sorted(int(s) for s in seq_ids)
    keys = {sid: f"ram://__defrag_{sid}" for sid in order}
    boundaries = {
        sid: align_down(int(tokens_by_seq.get(sid, 0)), align) for sid in order
    }
    return {
        "order": order,
        "snapshot_keys": keys,
        "aligned_boundaries": boundaries,
        "total_tokens": sum(max(0, int(tokens_by_seq.get(sid, 0))) for sid in order),
        "align": int(align),
    }


def carve_budgets(
    specs: dict[str, int],
    capacity_cells: int = ARENA_CELLS,
    *,
    align: int = CELL_ALIGN,
    min_budget: int = MIN_BUDGET_TOKENS,
    max_budget: int = MAX_BUDGET_TOKENS,
) -> dict[str, int]:
    """Validate and return exact 32-cell-aligned specialist budgets."""
    out: dict[str, int] = {}
    for name, cells in specs.items():
        cells = int(cells)
        if not is_cell_aligned(cells, align):
            raise ValueError(f"{name} budget {cells} is not {align}-cell aligned")
        if cells < min_budget:
            raise ValueError(f"{name} budget {cells} is below {min_budget}")
        if cells > max_budget:
            raise ValueError(f"{name} budget {cells} exceeds {max_budget}")
        out[name] = cells
    total = sum(out.values())
    if total > int(capacity_cells):
        raise ArenaOOM(f"specialist budgets {total} exceed arena {capacity_cells}")
    return out


def arena_headroom(budgets: Iterable[int], capacity_cells: int = ARENA_CELLS) -> int:
    return int(capacity_cells) - sum(int(b) for b in budgets)


__all__ = [
    "ARENA_CELLS",
    "CELL_ALIGN",
    "MIN_BUDGET_TOKENS",
    "MAX_BUDGET_TOKENS",
    "SWA_WINDOW",
    "RECURRENT_TAIL",
    "DEFAULT_SEQ_MAX",
    "ArenaError",
    "ArenaOOM",
    "ArenaInvariantError",
    "CellRegion",
    "Allocation",
    "ElasticArenaAllocator",
    "align_up",
    "align_down",
    "is_cell_aligned",
    "arena_stats_from_sessions",
    "defrag_plan",
    "carve_budgets",
    "arena_headroom",
]
