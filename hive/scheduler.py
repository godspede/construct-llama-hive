# SPDX-License-Identifier: Apache-2.0
"""M12 elastic hive scheduler: tool-call VRAM auto-yield, grace debounce and a
multi-orchestrator admission queue.

The scheduler owns one unified arena of :data:`VRAM_CELLS` (``524,288``) KV cells
plus ``n_seq_max - 1`` usable sequence slots (the last slot is the engine's
reserved scratch sequence).  A session walks this state machine::

    R (resident) --begin(g>0)--> G (grace_pending) --timer/demand--> Y
    R -----------begin(g=0)-------------------------------------> Y
    G -----------end(cid)---------------------------------------> R
    Y -----------end(cid)---------------------------------------> Y (stashed)
    Y -----------flush_done--------> P (tool_pending) | Q (tool done)
    P -----------end(cid)---------------------------------------> Q
    Q -----------admit--------> S (swapping_in) --swapin_done--> R

The one scheduler lock guards every transition.  No host I/O runs while it is
held: a yield posts a ``flush`` job and an admission posts a ``swapin`` job to a
single ordered I/O queue; each job runs outside the lock and only then posts
``flush_done`` / ``swapin_done`` back through it.  Warm pages are reference-counted
while a session is in ``S`` so the Tier-1 LRU cannot demote them mid swap-in.

Warm context lives in a two-tier store: a pageable ``<= 12 GiB`` DRAM LRU with a
Tier-2 NVMe ``.ikv`` spill, using the same 64-token pages as
:mod:`hive.wht_pool`.  The store is deliberately an accounting model by default so
a 3.12M-token proof needs no tens of gigabytes of disk; pass a
:class:`hive.wht_pool.TwoTierWhtPool` as ``backing_pool`` to drive real cartridges.

Priority is ``orchestrator`` (300) > ``interactive`` (250) > ``worker`` (150) >
``background`` (50).  Aging accrues **only** while a session waits in ``Q`` and is
reset on residency, so a tool wait (``G``/``Y``/``P``) cannot inflate priority.
A child session serving a tool-waiting parent inherits ``max(own, parent_eff)``.
Preemption is hysteresis-gated (``eff(waiter) > eff(victim) + 25``), only at a
quantum boundary and only after ``>= 4 * measured_swap_in_ms`` of residency, which
stops two sessions from ping-ponging on every turn.

Admission uses EASY head-of-line reservation: one head ``H`` earmarks both its
cells and one sequence slot, and at most four sessions may backfill into the
space left over.  Backfilled sessions are first in victim order.  ``pinned_vram``
sessions are exempt from preemption and are charged against both
``max_pinned_vram_cells`` (default ``262,144``) and the whole arena with the
current ``Q`` head's need, raising ``PinnedVramBudgetError`` when a reservation
would break either ceiling.
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

from hive import wht_pool
from hive.carve_up import ARENA_CELLS, CELL_ALIGN, MIN_BUDGET_TOKENS, align_up

SCHEMA = "m12_tool_yield_scheduler/v1"

MIB = 1024 * 1024
GIB = 1024 * MIB

VRAM_CELLS = ARENA_CELLS
DEFAULT_SEQ_MAX = 8
DEFAULT_RAM_CAP_BYTES = 12 * GIB
DEFAULT_MAX_PINNED_CELLS = 262144

STATE_RESIDENT = "R"
STATE_GRACE = "G"
STATE_YIELDING = "Y"
STATE_PARKED = "P"
STATE_QUEUED = "Q"
STATE_SWAPIN = "S"
STATES = frozenset(
    {
        STATE_RESIDENT,
        STATE_GRACE,
        STATE_YIELDING,
        STATE_PARKED,
        STATE_QUEUED,
        STATE_SWAPIN,
    }
)
RESIDENT_STATES = frozenset({STATE_RESIDENT, STATE_GRACE})

PRIORITIES: dict[str, int] = {
    "orchestrator": 300,
    "interactive": 250,
    "worker": 150,
    "background": 50,
}
DEFAULT_PRIORITY = "worker"

DEFAULT_YIELD_GRACE_MS = 0.0
GRACE_MS_MIN = 0.0
GRACE_MS_MAX = 100.0
DEFAULT_PIN_LEASE_S = 300.0

AGING_PER_SECOND = 120.0
HYSTERESIS = 25.0
QUANTUM_MS = 100.0
MIN_RESIDENCY_FACTOR = 4.0
MAX_BACKFILL = 4
MAX_SWAP_IN_RETRIES = 3
STARVATION_THRESHOLD_S = 60.0

# Measured-bandwidth model for swap-in.  A 240k-token session is 3,750 pages of
# 540,672 B = ~2.03 GiB, so DRAM lands near 92 ms and NVMe near 483 ms.
DRAM_SWAP_BYTES_PER_S = 22_000_000_000.0
NVME_SWAP_BYTES_PER_S = 4_200_000_000.0
SWAP_OVERHEAD_MS = 0.5


class SchedulerError(RuntimeError):
    """Base class for scheduler failures."""


class PinnedVramBudgetError(SchedulerError):
    """A pinned_vram reservation would break a pinned or arena ceiling."""


class SchedulerInvariantError(SchedulerError):
    """A state-machine invariant was broken."""


def clamp_grace_ms(value: Any) -> float:
    """Clamp a per-call grace to ``[0, 100]``; ``NaN``/negative become ``0``."""
    if value is None:
        return DEFAULT_YIELD_GRACE_MS
    try:
        g = float(value)
    except (TypeError, ValueError) as exc:
        raise SchedulerError(f"grace_ms must be a number, got {value!r}") from exc
    if math.isnan(g):
        return 0.0
    if g <= 0.0:
        return 0.0
    return min(g, GRACE_MS_MAX)


def _priority_value(priority: str | int | float) -> float:
    if isinstance(priority, str):
        if priority not in PRIORITIES:
            raise ValueError(f"unknown priority {priority!r}")
        return float(PRIORITIES[priority])
    return float(priority)


@dataclass
class _WarmRecord:
    key: str
    session: str
    size: int
    tier: str = "dram"
    stamp: int = 0
    refcount: int = 0


class WarmContextStore:
    """Two-tier warm KV store: Tier-1 DRAM LRU + Tier-2 NVMe ``.ikv`` spill.

    Pages are the 64-token WHT-KV4 pages from :mod:`hive.wht_pool`.  The store
    tracks every page as a record; Tier-1 holds at most ``ram_cap_bytes`` and demotes
    the least-recently-used unpinned record to Tier-2.  ``pin_session`` raises a
    session's records above LRU demotion while it swaps in.
    """

    def __init__(
        self,
        ram_cap_bytes: int = DEFAULT_RAM_CAP_BYTES,
        *,
        page_tokens: int = wht_pool.PAGE_TOKENS,
        page_bytes: int = wht_pool.PAGE_BYTES,
        backing_pool: wht_pool.TwoTierWhtPool | None = None,
    ) -> None:
        if ram_cap_bytes < 0:
            raise ValueError("ram_cap_bytes must be non-negative")
        self.page_tokens = int(page_tokens)
        self.page_bytes = int(page_bytes)
        self.ram_cap_bytes = int(ram_cap_bytes)
        self.backing_pool = backing_pool
        self._records: dict[str, _WarmRecord] = {}
        self._ever: set[str] = set()
        self._clock = 0
        self._lock = threading.RLock()
        self.tier1_bytes = 0
        self.evictions = 0
        self.swap_ins = 0
        self.swap_in_bytes = 0
        self.flush_bytes = 0
        self.flushes = 0

    # -- internal ---------------------------------------------------------
    def _tick(self) -> int:
        self._clock += 1
        return self._clock

    def _tier1_count(self) -> int:
        return sum(1 for r in self._records.values() if r.tier == "dram")

    def _evict_to_cap(self) -> int:
        if self.tier1_bytes <= self.ram_cap_bytes:
            return 0
        candidates = [
            r for r in self._records.values() if r.tier == "dram" and r.refcount == 0
        ]
        if not candidates:
            return 0
        candidates.sort(key=lambda r: r.stamp)
        evicted = 0
        for victim in candidates:
            if self.tier1_bytes <= self.ram_cap_bytes:
                break
            victim.tier = "nvme"
            self.tier1_bytes -= victim.size
            self.evictions += 1
            evicted += 1
        return evicted

    def _evict_one(self) -> bool:
        candidates = [
            r for r in self._records.values() if r.tier == "dram" and r.refcount == 0
        ]
        if not candidates:
            return False
        victim = min(candidates, key=lambda r: r.stamp)
        victim.tier = "nvme"
        self.tier1_bytes -= victim.size
        self.evictions += 1
        return True

    # -- writes -----------------------------------------------------------
    def store_session(self, session: str, tokens: int) -> dict[str, Any]:
        tokens = max(0, int(tokens))
        pages = (tokens + self.page_tokens - 1) // self.page_tokens
        with self._lock:
            added = 0
            for i in range(pages):
                key = f"{session}:{i}"
                if key in self._records:
                    self._records[key].stamp = self._tick()
                    continue
                rec = _WarmRecord(
                    key=key,
                    session=session,
                    size=self.page_bytes,
                    tier="dram",
                    stamp=self._tick(),
                )
                self._records[key] = rec
                self._ever.add(key)
                self.tier1_bytes += self.page_bytes
                added += 1
            self._evict_to_cap()
            nbytes = pages * self.page_bytes
            self.flushes += 1
            self.flush_bytes += nbytes
            return {
                "session": session,
                "pages": pages,
                "bytes": nbytes,
                "added_pages": added,
                "tier1_pages": self._tier1_count(),
            }

    def pin_session(self, session: str) -> int:
        with self._lock:
            n = 0
            for rec in self._records.values():
                if rec.session == session:
                    rec.refcount += 1
                    n += 1
            return n

    def unpin_session(self, session: str) -> None:
        with self._lock:
            for rec in self._records.values():
                if rec.session == session and rec.refcount:
                    rec.refcount -= 1

    def swap_in(self, session: str) -> dict[str, Any]:
        with self._lock:
            recs = [r for r in self._records.values() if r.session == session]
            dram_bytes = sum(r.size for r in recs if r.tier == "dram")
            nvme_bytes = sum(r.size for r in recs if r.tier == "nvme")
            for rec in recs:
                rec.refcount += 1
        # Demotion cannot run concurrently in this model, but the pin above is
        # the refcount contract the real queue relies on.
        with self._lock:
            for rec in recs:
                rec.stamp = self._tick()
            for rec in recs:
                rec.refcount -= 1
            total = dram_bytes + nvme_bytes
            ms = SWAP_OVERHEAD_MS
            ms += 1000.0 * dram_bytes / DRAM_SWAP_BYTES_PER_S
            ms += 1000.0 * nvme_bytes / NVME_SWAP_BYTES_PER_S
            self.swap_ins += 1
            self.swap_in_bytes += total
            return {
                "session": session,
                "pages": len(recs),
                "bytes": total,
                "dram_bytes": dram_bytes,
                "nvme_bytes": nvme_bytes,
                "tier": "nvme" if nvme_bytes else "dram",
                "elapsed_ms": ms,
                "ok": True,
            }

    # -- reads ------------------------------------------------------------
    def stats(self) -> dict[str, Any]:
        with self._lock:
            pages = len(self._records)
            dram_pages = sum(1 for r in self._records.values() if r.tier == "dram")
            nvme_pages = pages - dram_pages
            unique_pages = len(self._ever)
            return {
                "page_tokens": self.page_tokens,
                "page_bytes": self.page_bytes,
                "ram_cap_bytes": self.ram_cap_bytes,
                "ram_cap_mib": self.ram_cap_bytes / MIB,
                "pages": pages,
                "tier1_pages": dram_pages,
                "tier1_bytes": self.tier1_bytes,
                "tier1_mib": self.tier1_bytes / MIB,
                "tier2_pages": nvme_pages,
                "tier2_bytes": nvme_pages * self.page_bytes,
                "tier2_mib": nvme_pages * self.page_bytes / MIB,
                "unique_pages": unique_pages,
                "unique_tokens": unique_pages * self.page_tokens,
                "evictions": self.evictions,
                "flushes": self.flushes,
                "flush_bytes": self.flush_bytes,
                "swap_ins": self.swap_ins,
                "swap_in_bytes": self.swap_in_bytes,
                "backing": self.backing_pool is not None,
            }


@dataclass
class SchedulerSession:
    sid: str
    priority: str
    request_cells: int
    tokens: int
    state: str = STATE_QUEUED
    cells: int = 0
    seq_id: int | None = None
    tool_pending: bool = False
    call_id: str | None = None
    epoch: int = 0
    flush_epoch: int = 0
    swap_token: int = 0
    q_since: float | None = None
    resident_since: float = 0.0
    tool_started: float = 0.0
    grace_ms: float = DEFAULT_YIELD_GRACE_MS
    timer_deadline: float | None = None
    timer_epoch: int = 0
    pinned: bool = False
    pin_lease_s: float = DEFAULT_PIN_LEASE_S
    pin_deadline: float | None = None
    parent: str | None = None
    children: set[str] = field(default_factory=set)
    stashed: Any = None
    has_stash: bool = False
    appended_results: list[Any] = field(default_factory=list)
    swap_in_attempts: int = 0
    last_swap_in_ms: float = 0.0
    last_swap_bytes: int = 0
    last_yield_ms: float = 0.0
    last_swap_tier: str = ""
    yield_started: float = 0.0
    reserved_cells: int = 0
    reserved_seq: int | None = None
    backfilled: bool = False
    last_action: str = ""
    error: str | None = None


class ElasticHiveScheduler:
    """One ordered VRAM-cell scheduler with tool-yield, grace and an EASY queue."""

    def __init__(
        self,
        *,
        cells: int = VRAM_CELLS,
        n_seq_max: int = DEFAULT_SEQ_MAX,
        warm_store: WarmContextStore | None = None,
        ram_cap_bytes: int = DEFAULT_RAM_CAP_BYTES,
        max_pinned_vram_cells: int = DEFAULT_MAX_PINNED_CELLS,
        now_fn: Callable[[], float] | None = None,
        auto_io: bool = False,
        aging_per_second: float = AGING_PER_SECOND,
        hysteresis: float = HYSTERESIS,
        quantum_ms: float = QUANTUM_MS,
        min_residency_factor: float = MIN_RESIDENCY_FACTOR,
        starvation_threshold_s: float = STARVATION_THRESHOLD_S,
    ) -> None:
        if n_seq_max < 2:
            raise ValueError("n_seq_max must be at least 2 (one scratch sequence)")
        self.cells = int(cells)
        self.n_seq_max = int(n_seq_max)
        self.scratch_seq = self.n_seq_max - 1
        self.max_pinned_vram_cells = int(max_pinned_vram_cells)
        self.aging_per_second = float(aging_per_second)
        self.hysteresis = float(hysteresis)
        self.quantum_ms = float(quantum_ms)
        self.min_residency_factor = float(min_residency_factor)
        self.starvation_threshold_s = float(starvation_threshold_s)
        self.warm_store = (
            warm_store if warm_store is not None else WarmContextStore(ram_cap_bytes)
        )
        self._now_fn = now_fn or time.monotonic

        self._lock = threading.RLock()
        self._io_cond = threading.Condition(self._lock)
        self._io_queue: deque[tuple[str, str, int, Any]] = deque()
        self._io_inflight = 0
        self.auto_io = bool(auto_io)
        self._io_thread: threading.Thread | None = None

        self.sessions: dict[str, SchedulerSession] = {}
        self.cells_used = 0
        self.pinned_total = 0
        self._free_seqs: list[int] = list(range(self.scratch_seq))
        self.max_q_wait_s = 0.0
        self.starved_sessions = 0
        self.metrics: dict[str, float] = {
            "yields": 0,
            "immediate_yields": 0,
            "grace_armed": 0,
            "grace_cancelled": 0,
            "grace_expired": 0,
            "demand_yields": 0,
            "preemptions": 0,
            "flushes": 0,
            "flush_bytes": 0,
            "swap_ins": 0,
            "swap_in_bytes": 0,
            "swap_in_failures": 0,
            "results_appended": 0,
            "stale_call_id": 0,
            "not_resident": 0,
            "pinned_yields": 0,
            "pinned_preempted": 0,
            "admissions": 0,
            "backfill_admissions": 0,
        }
        if self.auto_io:
            self._io_thread = threading.Thread(target=self._io_loop, daemon=True)
            self._io_thread.start()

    # -- time -------------------------------------------------------------
    def now(self) -> float:
        return float(self._now_fn())

    # -- io queue ---------------------------------------------------------
    def _enqueue_locked(self, kind: str, sid: str, token: int, payload: Any) -> None:
        self._io_queue.append((kind, sid, token, payload))
        self._io_cond.notify_all()

    def process_io(self) -> int:
        """Drain the ordered I/O queue synchronously (safe without the lock)."""
        processed = 0
        while True:
            with self._lock:
                if not self._io_queue:
                    self._io_cond.notify_all()
                    return processed
                kind, sid, token, payload = self._io_queue.popleft()
                self._io_inflight += 1
            try:
                if kind == "flush":
                    info = self.warm_store.store_session(sid, payload)
                    with self._lock:
                        self.metrics["flushes"] += 1
                        self.metrics["flush_bytes"] += info["bytes"]
                        self._apply_flush_done_locked(sid, token, info, self.now())
                elif kind == "swapin":
                    info = self.warm_store.swap_in(sid)
                    with self._lock:
                        self._apply_swapin_done_locked(sid, token, info, self.now())
            finally:
                with self._lock:
                    self._io_inflight -= 1
                    self._io_cond.notify_all()
            processed += 1

    def _io_loop(self) -> None:
        while True:
            with self._lock:
                while not self._io_queue:
                    self._io_cond.wait(timeout=0.5)
            self.process_io()

    def wait_idle(self, timeout: float | None = None) -> bool:
        deadline = None if timeout is None else self.now() + float(timeout)
        with self._lock:
            while self._io_queue or self._io_inflight:
                remaining = None if deadline is None else deadline - self.now()
                if remaining is not None and remaining <= 0:
                    return False
                self._io_cond.wait(
                    timeout=0.05 if remaining is None else min(0.05, remaining)
                )
            return True

    # -- seq ids ----------------------------------------------------------
    def _alloc_seq_locked(self) -> int | None:
        if not self._free_seqs:
            return None
        seq = min(self._free_seqs)
        self._free_seqs.remove(seq)
        return seq

    def _release_seq_locked(self, sess: SchedulerSession) -> None:
        if sess.seq_id is not None:
            if sess.seq_id not in self._free_seqs:
                self._free_seqs.append(sess.seq_id)
            sess.seq_id = None
            sess.reserved_seq = None

    # -- priority ---------------------------------------------------------
    def _base_eff_locked(self, sess: SchedulerSession, now: float) -> float:
        eff = _priority_value(sess.priority)
        if sess.state == STATE_QUEUED and sess.q_since is not None:
            eff += self.aging_per_second * max(0.0, now - sess.q_since)
        return eff

    def effective_priority(self, sid: str, _seen: set[str] | None = None) -> float:
        with self._lock:
            return self._effective_locked(sid, self.now(), _seen or set())

    def _effective_locked(self, sid: str, now: float, seen: set[str]) -> float:
        sess = self.sessions.get(sid)
        if sess is None or sid in seen:
            return 0.0
        seen.add(sid)
        eff = self._base_eff_locked(sess, now)
        if sess.parent and sess.parent in self.sessions:
            parent = self.sessions[sess.parent]
            if parent.tool_pending or parent.state in RESIDENT_STATES:
                eff = max(eff, self._effective_locked(parent.sid, now, seen))
        return eff

    # -- reservation ------------------------------------------------------
    def _max_need_q_locked(self) -> int:
        needs = [
            s.request_cells for s in self.sessions.values() if s.state == STATE_QUEUED
        ]
        return max(needs) if needs else 0

    def _check_pinned_budget_locked(self, req_cells: int) -> None:
        new_total = self.pinned_total + int(req_cells)
        if new_total > self.max_pinned_vram_cells:
            raise PinnedVramBudgetError(
                f"pinned_vram_budget_exceeded: {new_total} > {self.max_pinned_vram_cells}"
            )
        head_need = self._max_need_q_locked()
        if new_total + head_need > self.cells:
            raise PinnedVramBudgetError(
                f"pinned_vram_budget_exceeded: {new_total} + head {head_need} > {self.cells}"
            )

    # -- registration -----------------------------------------------------
    def open_session(
        self,
        sid: str,
        *,
        priority: str = DEFAULT_PRIORITY,
        cells: int | None = None,
        tokens: int | None = None,
        pinned: bool = False,
        pin_lease_s: float = DEFAULT_PIN_LEASE_S,
        parent: str | None = None,
    ) -> dict[str, Any]:
        if sid in self.sessions:
            raise ValueError(f"session {sid!r} already exists")
        _priority_value(priority)
        req = int(cells) if cells is not None else int(tokens or 0)
        req = max(MIN_BUDGET_TOKENS, align_up(req, CELL_ALIGN)) if req > 0 else 0
        if req > self.cells:
            raise ValueError(f"session {sid!r} requests {req} cells > {self.cells}")
        toks = int(tokens) if tokens is not None else req
        now = self.now()
        sess = SchedulerSession(
            sid=sid,
            priority=priority,
            request_cells=req,
            tokens=max(0, toks),
            pinned=bool(pinned),
            pin_lease_s=float(pin_lease_s),
            parent=parent,
        )
        with self._lock:
            self._check_timers_locked(now)
            self.sessions[sid] = sess
            if parent and parent in self.sessions:
                self.sessions[parent].children.add(sid)
            if pinned:
                try:
                    self._check_pinned_budget_locked(req)
                except PinnedVramBudgetError:
                    del self.sessions[sid]
                    if parent and parent in self.sessions:
                        self.sessions[parent].children.discard(sid)
                    raise
            seq = self._alloc_seq_locked()
            if seq is not None and self.cells_used + req <= self.cells:
                sess.state = STATE_RESIDENT
                sess.seq_id = seq
                sess.cells = req
                sess.resident_since = now
                sess.q_since = None
                sess.last_action = "resident"
                self.cells_used += req
                if pinned:
                    self.pinned_total += req
            else:
                if seq is not None:
                    self._free_seqs.append(seq)
                sess.state = STATE_QUEUED
                sess.q_since = now
                sess.cells = 0
                sess.last_action = "queued"
            result = self._describe_locked(sid)
        return result

    # -- tool lifecycle ---------------------------------------------------
    def begin_tool(
        self,
        sid: str,
        call_id: str,
        grace_ms: float | None = None,
    ) -> dict[str, Any]:
        grace = clamp_grace_ms(grace_ms)
        now = self.now()
        out: dict[str, Any]
        with self._lock:
            self._check_timers_locked(now)
            sess = self.sessions.get(sid)
            if sess is None:
                self.metrics["not_resident"] += 1
                return {"ok": False, "reason": "not_resident", "sid": sid}
            if sess.state != STATE_RESIDENT:
                self.metrics["not_resident"] += 1
                return {
                    "ok": False,
                    "reason": "not_resident",
                    "sid": sid,
                    "state": sess.state,
                }
            if sess.tool_pending:
                self.metrics["stale_call_id"] += 1
                return {
                    "ok": False,
                    "reason": "tool_pending",
                    "sid": sid,
                    "state": sess.state,
                }
            sess.tool_pending = True
            sess.call_id = str(call_id)
            sess.tool_started = now
            sess.grace_ms = grace
            if sess.pinned:
                sess.pin_deadline = (
                    None if sess.pin_lease_s <= 0 else now + sess.pin_lease_s
                )
                sess.last_action = "pinned_hold_begin"
                out = self._describe_locked(sid)
                out["action"] = "pinned_hold"
            elif grace <= GRACE_MS_MIN or self._has_demand_locked():
                reason = "immediate" if grace <= GRACE_MS_MIN else "preempted"
                self._enter_yield_locked(sess, now, reason)
                out = self._describe_locked(sid)
                out["action"] = reason
            else:
                sess.state = STATE_GRACE
                sess.epoch += 1
                sess.timer_epoch = sess.epoch
                sess.timer_deadline = now + grace / 1000.0
                sess.last_action = "grace_armed"
                self.metrics["grace_armed"] += 1
                out = self._describe_locked(sid)
                out["action"] = "grace_armed"
                out["epoch"] = sess.epoch
        return out

    def end_tool(self, sid: str, call_id: str, result: Any = None) -> dict[str, Any]:
        now = self.now()
        out: dict[str, Any]
        with self._lock:
            sess = self.sessions.get(sid)
            if (
                sess is None
                or sess.call_id is None
                or str(call_id) != str(sess.call_id)
            ):
                self.metrics["stale_call_id"] += 1
                state = None if sess is None else sess.state
                return {
                    "ok": False,
                    "reason": "stale_call_id",
                    "sid": sid,
                    "state": state,
                }
            if sess.state == STATE_QUEUED:
                # There is no live tool to end once the session is queued.
                self.metrics["stale_call_id"] += 1
                return {
                    "ok": False,
                    "reason": "stale_call_id",
                    "sid": sid,
                    "state": sess.state,
                }
            sess.call_id = None
            sess.timer_deadline = None
            if sess.state == STATE_GRACE:
                sess.state = STATE_RESIDENT
                sess.tool_pending = False
                sess.epoch += 1
                sess.pin_deadline = None
                sess.last_action = "grace_cancelled"
                self.metrics["grace_cancelled"] += 1
                out = self._describe_locked(sid)
                out["action"] = "grace_cancelled"
                out["swap_bytes"] = 0
                out["elapsed_ms"] = max(0.0, (now - sess.tool_started) * 1000.0)
            elif sess.state == STATE_YIELDING:
                sess.tool_pending = False
                sess.pin_deadline = None
                self._stash_locked(sess, result)
                sess.last_action = "tool_finished_during_flush"
                out = self._describe_locked(sid)
                out["action"] = "tool_finished_during_flush"
            elif sess.state == STATE_PARKED:
                sess.state = STATE_QUEUED
                sess.q_since = now
                sess.tool_pending = False
                sess.pin_deadline = None
                self._stash_locked(sess, result)
                sess.last_action = "parked_to_queue"
                out = self._describe_locked(sid)
                out["action"] = "parked_to_queue"
            elif sess.state == STATE_SWAPIN:
                sess.tool_pending = False
                self._stash_locked(sess, result)
                sess.last_action = "tool_finished_during_swapin"
                out = self._describe_locked(sid)
                out["action"] = "tool_finished_during_swapin"
            else:  # STATE_RESIDENT
                sess.tool_pending = False
                sess.pin_deadline = None
                sess.last_action = "resident_tool_done"
                out = self._describe_locked(sid)
                out["action"] = "resident_tool_done"
        return out

    def _stash_locked(self, sess: SchedulerSession, result: Any) -> None:
        if result is not None:
            sess.stashed = result
            sess.has_stash = True

    # -- grace / demand ---------------------------------------------------
    def _has_demand_locked(self) -> bool:
        return any(s.state == STATE_QUEUED for s in self.sessions.values())

    def queue_pressure(self) -> bool:
        """True when any session is waiting in the queue."""
        with self._lock:
            return self._has_demand_locked()

    def force_session_yield(self, sid: str) -> dict[str, Any]:
        """Force one session's ``G`` -> ``Y`` transition because the queue wants its cells."""
        now = self.now()
        with self._lock:
            self._check_timers_locked(now)
            sess = self.sessions.get(sid)
            if sess is None:
                return {"ok": False, "reason": "unknown_session", "sid": sid}
            if sess.state == STATE_GRACE:
                self._leave_grace_to_yield_locked(sess, now, "preempted_by_demand")
                out = self._describe_locked(sid)
                out["action"] = "preempted_by_demand"
            else:
                out = {"ok": True, "action": "noop", "sid": sid, "state": sess.state}
        return out

    def check_timers(self, now: float | None = None) -> int:
        with self._lock:
            fired = self._check_timers_locked(self.now() if now is None else float(now))
        return fired

    def _check_timers_locked(self, now: float) -> int:
        fired = 0
        for sess in self.sessions.values():
            if sess.state == STATE_GRACE and sess.timer_deadline is not None:
                if now >= sess.timer_deadline:
                    if sess.timer_epoch == sess.epoch:
                        self._leave_grace_to_yield_locked(sess, now, "grace_expired")
                        self.metrics["grace_expired"] += 1
                        fired += 1
                    else:
                        sess.timer_deadline = None
            if sess.pinned and sess.tool_pending and sess.pin_deadline is not None:
                if now >= sess.pin_deadline:
                    sess.pin_deadline = None
                    if sess.state == STATE_RESIDENT:
                        self.metrics["pinned_yields"] += 1
                        self._enter_yield_locked(sess, now, "pin_lease_expired")
                        fired += 1
                    elif sess.state == STATE_GRACE:
                        self._leave_grace_to_yield_locked(
                            sess, now, "pin_lease_expired"
                        )
                        fired += 1
        return fired

    def _leave_grace_to_yield_locked(
        self, sess: SchedulerSession, now: float, reason: str
    ) -> None:
        sess.epoch += 1
        sess.timer_deadline = None
        self._enter_yield_locked(sess, now, reason)

    def _enter_yield_locked(
        self, sess: SchedulerSession, now: float, reason: str
    ) -> None:
        was_pinned = sess.pinned
        if sess.cells:
            self.cells_used -= sess.cells
            if was_pinned:
                self.pinned_total -= sess.cells
            sess.cells = 0
        sess.pinned = False
        sess.state = STATE_YIELDING
        sess.epoch += 1
        sess.flush_epoch += 1
        sess.timer_deadline = None
        sess.yield_started = now
        sess.last_yield_ms = max(0.0, (now - sess.tool_started) * 1000.0)
        sess.last_action = reason
        self.metrics["yields"] += 1
        if reason == "immediate":
            self.metrics["immediate_yields"] += 1
        if reason == "preempted":
            self.metrics["preemptions"] += 1
        if reason == "pin_lease_expired":
            self.metrics["pinned_yields"] += 1
        self._enqueue_locked("flush", sess.sid, sess.flush_epoch, sess.tokens)

    def _apply_flush_done_locked(
        self, sid: str, token: int, info: dict[str, Any], now: float
    ) -> None:
        sess = self.sessions.get(sid)
        if sess is None or sess.state != STATE_YIELDING or sess.flush_epoch != token:
            return
        sess.last_swap_bytes = int(info.get("bytes", 0))
        self._release_seq_locked(sess)
        if sess.tool_pending:
            sess.state = STATE_PARKED
            sess.q_since = None
            sess.last_action = "warm_parked"
        else:
            sess.state = STATE_QUEUED
            sess.q_since = now
            sess.last_action = "queued_after_flush"

    # -- admission --------------------------------------------------------
    def _ranked_queue_locked(self, now: float) -> list[SchedulerSession]:
        queued = [s for s in self.sessions.values() if s.state == STATE_QUEUED]
        return sorted(
            queued,
            key=lambda s: (
                -self._effective_locked(s.sid, now, set()),
                s.q_since or 0.0,
            ),
        )

    def _admission_plan_locked(self, now: float) -> dict[str, Any]:
        ranked = self._ranked_queue_locked(now)
        if not ranked:
            return {"head": None, "backfill": []}
        head = ranked[0]
        free_cells = self.cells - self.cells_used
        free_seqs = len(self._free_seqs)
        earmark_cells = head.request_cells
        earmark_seq = 1 if free_seqs > 0 else 0
        remaining_cells = free_cells - earmark_cells
        remaining_seqs = free_seqs - earmark_seq
        backfill: list[SchedulerSession] = []
        if remaining_cells >= 0 and remaining_seqs > 0:
            for sess in ranked[1:]:
                if len(backfill) >= MAX_BACKFILL:
                    break
                if sess.request_cells <= remaining_cells and remaining_seqs > 0:
                    remaining_cells -= sess.request_cells
                    remaining_seqs -= 1
                    backfill.append(sess)
        return {"head": head, "backfill": backfill}

    def head_of_line(self) -> str | None:
        with self._lock:
            plan = self._admission_plan_locked(self.now())
            head = plan["head"]
            return None if head is None else head.sid

    def admit(self, sid: str | None = None) -> dict[str, Any]:
        now = self.now()
        admitted: list[str] = []
        out: dict[str, Any]
        with self._lock:
            self._check_timers_locked(now)
            if sid is None:
                plan: dict[str, Any] = {"head": None, "backfill": []}
                for _ in range(MAX_BACKFILL + 1):
                    plan = self._admission_plan_locked(now)
                    target = plan["head"]
                    if target is None:
                        break
                    if not self._admit_one_locked(target, now, backfill=False):
                        break
                    admitted.append(target.sid)
                for target in plan.get("backfill", []) if admitted else []:
                    if self._admit_one_locked(target, now, backfill=True):
                        admitted.append(target.sid)
                out = {
                    "ok": bool(admitted),
                    "admitted": admitted,
                    "action": "admit_all",
                }
            else:
                sess = self.sessions.get(sid)
                if sess is None:
                    return {"ok": False, "reason": "unknown_session", "sid": sid}
                if sess.state != STATE_QUEUED:
                    return {
                        "ok": False,
                        "reason": "not_queued",
                        "sid": sid,
                        "state": sess.state,
                    }
                plan = self._admission_plan_locked(now)
                head = plan["head"]
                backfill = any(s.sid == sid for s in plan["backfill"])
                is_head = head is not None and head.sid == sid
                if not is_head and not backfill:
                    if self._try_preempt_locked(sess, now):
                        plan = self._admission_plan_locked(now)
                        head = plan["head"]
                        is_head = head is not None and head.sid == sid
                        backfill = any(s.sid == sid for s in plan["backfill"])
                if not is_head and not backfill:
                    return {
                        "ok": False,
                        "reason": "no_capacity",
                        "sid": sid,
                        "state": sess.state,
                    }
                ok = self._admit_one_locked(
                    sess, now, backfill=backfill and not is_head
                )
                out = self._describe_locked(sid)
                out["ok"] = ok
                out["action"] = "admitted" if ok else "no_capacity"
        return out

    def _admit_one_locked(
        self, sess: SchedulerSession, now: float, *, backfill: bool
    ) -> bool:
        req = sess.request_cells
        if self.cells_used + req > self.cells:
            if not self._try_preempt_locked(sess, now):
                return False
        seq = self._alloc_seq_locked()
        if seq is None:
            return False
        if sess.pinned:
            try:
                self._check_pinned_budget_locked(req)
            except PinnedVramBudgetError:
                self._free_seqs.append(seq)
                sess.error = "pinned_vram_budget_exceeded"
                return False
        wait = 0.0 if sess.q_since is None else max(0.0, now - sess.q_since)
        self.max_q_wait_s = max(self.max_q_wait_s, wait)
        if wait > self.starvation_threshold_s:
            self.starved_sessions += 1
        sess.state = STATE_SWAPIN
        sess.seq_id = seq
        sess.reserved_cells = req
        sess.reserved_seq = seq
        sess.swap_token += 1
        sess.backfilled = bool(backfill)
        sess.swap_in_attempts += 1
        sess.q_since = None
        sess.last_action = "swapping_in"
        self.cells_used += req
        if sess.pinned:
            self.pinned_total += req
        self.metrics["admissions"] += 1
        if backfill:
            self.metrics["backfill_admissions"] += 1
        self._enqueue_locked("swapin", sess.sid, sess.swap_token, req)
        return True

    def _apply_swapin_done_locked(
        self, sid: str, token: int, info: dict[str, Any], now: float
    ) -> None:
        sess = self.sessions.get(sid)
        if sess is None or sess.state != STATE_SWAPIN or sess.swap_token != token:
            return
        if info.get("ok", False):
            sess.state = STATE_RESIDENT
            sess.cells = sess.reserved_cells
            sess.reserved_cells = 0
            sess.reserved_seq = None
            sess.resident_since = now
            sess.q_since = None
            sess.last_swap_in_ms = float(info.get("elapsed_ms", 0.0))
            sess.last_swap_bytes = int(info.get("bytes", 0))
            sess.last_swap_tier = str(info.get("tier", ""))
            sess.swap_in_attempts = 0
            sess.last_action = "swapin_done"
            self.metrics["swap_ins"] += 1
            self.metrics["swap_in_bytes"] += int(info.get("bytes", 0))
            if sess.has_stash:
                sess.appended_results.append(sess.stashed)
                sess.stashed = None
                sess.has_stash = False
                self.metrics["results_appended"] += 1
            return
        # Failed swap-in: return the reservation and retry (up to the cap).
        self.cells_used -= sess.reserved_cells
        if sess.pinned:
            self.pinned_total -= sess.reserved_cells
        sess.reserved_cells = 0
        self._release_seq_locked(sess)
        sess.state = STATE_QUEUED
        sess.q_since = now
        self.metrics["swap_in_failures"] += 1
        if sess.swap_in_attempts >= MAX_SWAP_IN_RETRIES:
            sess.error = "swap_in_failed"
            sess.last_action = "swap_in_failed"
        else:
            sess.last_action = "retry_swapin"

    # -- preemption -------------------------------------------------------
    def _victim_order_locked(self, now: float) -> list[SchedulerSession]:
        resident = [s for s in self.sessions.values() if s.state in RESIDENT_STATES]
        return sorted(
            resident,
            key=lambda s: (
                0 if s.backfilled else 1,
                self._effective_locked(s.sid, now, set()),
                s.resident_since,
            ),
        )

    def can_preempt(self, waiter_sid: str, victim_sid: str) -> bool:
        now = self.now()
        with self._lock:
            waiter = self.sessions.get(waiter_sid)
            victim = self.sessions.get(victim_sid)
            if waiter is None or victim is None:
                return False
            return self._can_preempt_locked(waiter, victim, now)

    def _can_preempt_locked(
        self, waiter: SchedulerSession, victim: SchedulerSession, now: float
    ) -> bool:
        if victim.state not in RESIDENT_STATES:
            return False
        if victim.pinned:
            return False
        residency_s = max(0.0, now - victim.resident_since)
        min_residency_s = max(
            self.quantum_ms / 1000.0,
            self.min_residency_factor * victim.last_swap_in_ms / 1000.0,
        )
        if residency_s < min_residency_s:
            return False
        eff_w = self._effective_locked(waiter.sid, now, set())
        eff_v = self._effective_locked(victim.sid, now, set())
        return eff_w > eff_v + self.hysteresis

    def _try_preempt_locked(self, waiter: SchedulerSession, now: float) -> bool:
        for victim in self._victim_order_locked(now):
            if victim.sid == waiter.sid:
                continue
            if self._can_preempt_locked(waiter, victim, now):
                self._enter_yield_locked(victim, now, "preempted")
                return True
        return False

    def preempt_for(self, waiter_sid: str) -> dict[str, Any]:
        now = self.now()
        out: dict[str, Any]
        with self._lock:
            waiter = self.sessions.get(waiter_sid)
            if waiter is None:
                return {"ok": False, "reason": "unknown_session"}
            out = {"ok": False, "reason": "no_eligible_victim"}
            for victim in self._victim_order_locked(now):
                if victim.sid == waiter.sid:
                    continue
                if self._can_preempt_locked(waiter, victim, now):
                    self._enter_yield_locked(victim, now, "preempted")
                    out = {"ok": True, "victim": victim.sid, "action": "preempted"}
                    break
        return out

    # -- close / introspection -------------------------------------------
    def close_session(self, sid: str) -> dict[str, Any]:
        with self._lock:
            sess = self.sessions.pop(sid, None)
            if sess is None:
                return {"ok": False, "reason": "unknown_session", "sid": sid}
            if sess.cells:
                self.cells_used -= sess.cells
                if sess.pinned:
                    self.pinned_total -= sess.cells
                sess.cells = 0
            if sess.reserved_cells:
                self.cells_used -= sess.reserved_cells
                if sess.pinned:
                    self.pinned_total -= sess.reserved_cells
                sess.reserved_cells = 0
            self._release_seq_locked(sess)
            if sess.parent and sess.parent in self.sessions:
                self.sessions[sess.parent].children.discard(sid)
            return {"ok": True, "sid": sid}

    def _describe_locked(self, sid: str) -> dict[str, Any]:
        sess = self.sessions[sid]
        return {
            "ok": True,
            "sid": sid,
            "state": sess.state,
            "cells": sess.cells,
            "seq_id": sess.seq_id,
            "tool_pending": sess.tool_pending,
            "call_id": sess.call_id,
            "epoch": sess.epoch,
            "q_since": sess.q_since,
            "pinned": sess.pinned,
            "last_action": sess.last_action,
            "last_yield_ms": sess.last_yield_ms,
            "last_swap_in_ms": sess.last_swap_in_ms,
            "last_swap_bytes": sess.last_swap_bytes,
            "last_swap_tier": sess.last_swap_tier,
        }

    def stats(self) -> dict[str, Any]:
        with self._lock:
            states: dict[str, int] = {}
            for s in self.sessions.values():
                states[s.state] = states.get(s.state, 0) + 1
            return {
                "schema": SCHEMA,
                "states": states,
                "sessions": len(self.sessions),
                "cells": self.cells,
                "cells_used": self.cells_used,
                "cells_free": self.cells - self.cells_used,
                "seq_usable": self.scratch_seq,
                "seq_free": len(self._free_seqs),
                "scratch_seq": self.scratch_seq,
                "pinned_total": self.pinned_total,
                "max_pinned_vram_cells": self.max_pinned_vram_cells,
                "max_q_wait_s": self.max_q_wait_s,
                "starved_sessions": self.starved_sessions,
                "metrics": dict(self.metrics),
                "warm": self.warm_store.stats(),
            }

    def assert_invariants(self) -> None:
        with self._lock:
            resident_cells = 0
            reserved_cells = 0
            pinned_cells = 0
            seen_seqs: set[int] = set()
            scratch = self.scratch_seq
            for sess in self.sessions.values():
                if sess.state not in STATES:
                    raise SchedulerInvariantError(
                        f"{sess.sid}: bad state {sess.state!r}"
                    )
                if sess.state in RESIDENT_STATES:
                    if sess.cells != sess.request_cells:
                        raise SchedulerInvariantError(
                            f"{sess.sid}: resident cells {sess.cells} != {sess.request_cells}"
                        )
                    if sess.seq_id is None:
                        raise SchedulerInvariantError(
                            f"{sess.sid}: resident without seq_id"
                        )
                else:
                    if sess.cells != 0:
                        raise SchedulerInvariantError(
                            f"{sess.sid}: {sess.state} holds cells"
                        )
                if sess.state == STATE_GRACE and sess.timer_deadline is None:
                    raise SchedulerInvariantError(f"{sess.sid}: G without a timer")
                if sess.state == STATE_SWAPIN:
                    if sess.reserved_cells <= 0 or sess.seq_id is None:
                        raise SchedulerInvariantError(
                            f"{sess.sid}: S without a reservation"
                        )
                if (
                    sess.state in (STATE_PARKED, STATE_QUEUED)
                    and sess.seq_id is not None
                ):
                    raise SchedulerInvariantError(f"{sess.sid}: {sess.state} holds seq")
                if (sess.state == STATE_QUEUED) != (sess.q_since is not None):
                    raise SchedulerInvariantError(
                        f"{sess.sid}: q_since inconsistent with {sess.state}"
                    )
                if sess.tool_pending and sess.call_id is None:
                    raise SchedulerInvariantError(
                        f"{sess.sid}: tool_pending without call_id"
                    )
                if sess.pinned and sess.state not in (RESIDENT_STATES | {STATE_QUEUED}):
                    raise SchedulerInvariantError(
                        f"{sess.sid}: pinned outside residency"
                    )
                if sess.seq_id is not None:
                    if sess.seq_id == scratch or not 0 <= sess.seq_id < scratch:
                        raise SchedulerInvariantError(
                            f"{sess.sid}: bad seq_id {sess.seq_id}"
                        )
                    if sess.seq_id in seen_seqs:
                        raise SchedulerInvariantError(
                            f"seq {sess.seq_id} is double-booked"
                        )
                    seen_seqs.add(sess.seq_id)
                resident_cells += sess.cells
                reserved_cells += sess.reserved_cells
                if sess.pinned:
                    pinned_cells += sess.cells + sess.reserved_cells
            if resident_cells + reserved_cells != self.cells_used:
                raise SchedulerInvariantError(
                    f"cells_used {self.cells_used} != {resident_cells} + {reserved_cells}"
                )
            if pinned_cells != self.pinned_total:
                raise SchedulerInvariantError(
                    f"pinned_total {self.pinned_total} != {pinned_cells}"
                )
            if scratch in self._free_seqs:
                raise SchedulerInvariantError("scratch seq leaked into the free pool")
            if len(set(self._free_seqs)) != len(self._free_seqs):
                raise SchedulerInvariantError("duplicate seq in the free pool")
            if seen_seqs & set(self._free_seqs):
                raise SchedulerInvariantError("seq is both live and free")
            if self.cells_used > self.cells:
                raise SchedulerInvariantError(
                    f"over-admitted {self.cells_used} > {self.cells}"
                )


def run_scheduler_smoke(sessions: Iterable[tuple[str, str, int]]) -> dict[str, Any]:
    """Drive each session through one yield/park/admit cycle (CPU helper)."""
    sched = ElasticHiveScheduler(auto_io=False)
    try:
        for sid, priority, cells in sessions:
            sched.open_session(sid, priority=priority, cells=cells, tokens=cells)
        warmed = 0
        for sid, _, _ in sessions:
            sess = sched.sessions[sid]
            if sess.state != STATE_RESIDENT:
                sched.admit(sid)
                sched.process_io()
            res = sched.begin_tool(sid, f"{sid}-smoke", 0.0)
            sched.process_io()
            sched.end_tool(sid, res.get("call_id") or f"{sid}-smoke")
            warmed += sess.last_swap_bytes
        sched.assert_invariants()
        return {"ok": True, "warmed_bytes": warmed, "stats": sched.stats()}
    finally:
        for sid in list(sched.sessions):
            sched.close_session(sid)
