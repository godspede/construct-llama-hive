# SPDX-License-Identifier: Apache-2.0
"""CPU-only unit tests for the M12 elastic tool-yield scheduler.

They pin the state machine, grace debounce, priority aging/inheritance,
anti-ping-pong hysteresis, EASY head-of-line reservation, ``pinned_vram``
ceilings, the two-tier warm-store LRU/refcount, and the benchmark's gate
evaluator.  No model is loaded and no GPU is touched.  Run with::

    python -m pytest tests/test_m12_tool_yield_scheduler_unit.py -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT, ROOT / "bench"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from hive import scheduler  # noqa: E402
from hive.scheduler import (  # noqa: E402
    STATE_GRACE,
    STATE_PARKED,
    STATE_QUEUED,
    STATE_RESIDENT,
    STATE_SWAPIN,
    STATE_YIELDING,
    ElasticHiveScheduler,
    PinnedVramBudgetError,
    WarmContextStore,
    clamp_grace_ms,
)
import verify_m12_tool_yield_scheduler as m12  # noqa: E402


class Clock:
    def __init__(self, start: float = 500.0) -> None:
        self.t = float(start)

    def __call__(self) -> float:
        return self.t

    def advance_ms(self, ms: float) -> None:
        self.t += float(ms) / 1000.0

    def advance(self, s: float) -> None:
        self.t += float(s)


def make(clock: Clock | None = None, **kwargs) -> ElasticHiveScheduler:
    clock = clock or Clock()
    kwargs.setdefault("auto_io", False)
    kwargs.setdefault("now_fn", clock)
    return ElasticHiveScheduler(**kwargs)


def drain(sched: ElasticHiveScheduler) -> None:
    sched.process_io()
    sched.assert_invariants()


# ---------------------------------------------------------------------------------------------
# constants and grace clamping
# ---------------------------------------------------------------------------------------------
def test_priorities_and_clamp():
    assert scheduler.PRIORITIES == {
        "orchestrator": 300,
        "interactive": 250,
        "worker": 150,
        "background": 50,
    }
    assert scheduler.VRAM_CELLS == 524288
    assert scheduler.DEFAULT_YIELD_GRACE_MS == 0.0
    assert scheduler.DEFAULT_PIN_LEASE_S == 300.0
    assert scheduler.DEFAULT_MAX_PINNED_CELLS == 262144
    assert clamp_grace_ms(None) == 0.0
    assert clamp_grace_ms(-3.0) == 0.0
    assert clamp_grace_ms(float("nan")) == 0.0
    assert clamp_grace_ms(75.0) == 75.0
    assert clamp_grace_ms(100.0) == 100.0
    assert clamp_grace_ms(1000.0) == 100.0


# ---------------------------------------------------------------------------------------------
# grace state machine
# ---------------------------------------------------------------------------------------------
def test_begin_zero_immediate_yield_holds_no_vram():
    clock = Clock()
    sched = make(clock)
    sched.open_session("a", priority="orchestrator", cells=240000, tokens=240000)
    out = sched.begin_tool("a", "c1", 0.0)
    assert out["action"] == "immediate"
    sess = sched.sessions["a"]
    assert sess.state == STATE_YIELDING
    assert sess.cells == 0
    assert sess.tool_pending is True
    assert sess.last_yield_ms < 100.0
    assert sched.cells_used == 0
    sched.assert_invariants()
    drain(sched)
    assert sess.state == STATE_PARKED


def test_grace_cancel_returns_to_resident_with_no_swap():
    clock = Clock()
    sched = make(clock)
    sched.open_session("a", priority="interactive", cells=160000, tokens=160000)
    armed = sched.begin_tool("a", "c1", 75.0)
    assert armed["action"] == "grace_armed"
    sess = sched.sessions["a"]
    assert sess.state == STATE_GRACE
    assert sess.epoch == armed["epoch"]
    clock.advance_ms(15.0)
    out = sched.end_tool("a", "c1")
    assert out["action"] == "grace_cancelled"
    assert sess.state == STATE_RESIDENT
    assert sess.epoch == armed["epoch"] + 1
    assert out["swap_bytes"] == 0
    assert sched.metrics["flush_bytes"] == 0
    assert 0.0 <= out["elapsed_ms"] < 20.0
    sched.assert_invariants()


def test_grace_timer_expiry_yields_and_stale_epoch_is_ignored():
    clock = Clock()
    sched = make(clock)
    sched.open_session("a", priority="worker", cells=160000, tokens=160000)
    sched.begin_tool("a", "c1", 75.0)
    sess = sched.sessions["a"]
    clock.advance_ms(90.0)
    # Simulate a stale timer: the recorded epoch no longer matches the session.
    sess.timer_epoch = sess.epoch + 5
    assert sched.check_timers() == 0
    assert sess.state == STATE_GRACE
    assert sess.timer_deadline is None
    # Re-arm a fresh timer and let it fire.
    sched.end_tool("a", "c1")
    sched.begin_tool("a", "c2", 75.0)
    clock.advance_ms(90.0)
    assert sched.check_timers() == 1
    assert sess.state == STATE_YIELDING
    assert sess.cells == 0
    sched.assert_invariants()


def test_demand_forces_grace_to_yield_and_reports_pressure():
    clock = Clock()
    sched = make(clock)
    sched.open_session("a", priority="worker", cells=400000, tokens=400000)
    sched.begin_tool("a", "c1", 75.0)
    assert sched.queue_pressure() is False
    sched.open_session("b", priority="orchestrator", cells=400000, tokens=400000)
    assert sched.queue_pressure() is True
    assert sched.sessions["b"].state == STATE_QUEUED
    out = sched.force_session_yield("a")
    assert out["action"] == "preempted_by_demand"
    assert sched.sessions["a"].state == STATE_YIELDING
    assert sched.sessions["a"].cells == 0
    sched.assert_invariants()


# ---------------------------------------------------------------------------------------------
# yield / flush / park / queue
# ---------------------------------------------------------------------------------------------
def test_tool_end_during_flush_is_stashed_and_queued():
    clock = Clock()
    sched = make(clock)
    sched.open_session("a", priority="worker", cells=160000, tokens=160000)
    sched.begin_tool("a", "c1", 0.0)
    sess = sched.sessions["a"]
    assert sess.state == STATE_YIELDING
    out = sched.end_tool("a", "c1", result="late")
    assert out["action"] == "tool_finished_during_flush"
    assert sess.state == STATE_YIELDING
    assert sess.has_stash is True
    drain(sched)
    assert sess.state == STATE_QUEUED
    assert sess.q_since is not None
    sched.assert_invariants()


def test_park_queue_admit_swapin_appends_stashed_result():
    clock = Clock()
    sched = make(clock)
    sched.open_session("a", priority="orchestrator", cells=240000, tokens=240000)
    sched.begin_tool("a", "c1", 0.0)
    drain(sched)
    sess = sched.sessions["a"]
    assert sess.state == STATE_PARKED
    assert sess.cells == 0 and sess.seq_id is None
    parked_at = clock()
    clock.advance(3.0)
    out = sched.end_tool("a", "c1", result="answer")
    assert out["action"] == "parked_to_queue"
    assert sess.state == STATE_QUEUED
    assert sess.q_since == parked_at + 3.0
    admit = sched.admit("a")
    assert admit["ok"] is True
    assert sess.state == STATE_SWAPIN
    assert sess.reserved_cells == 240000
    assert sess.seq_id is not None
    drain(sched)
    assert sess.state == STATE_RESIDENT
    assert sess.cells == 240000
    assert sess.appended_results == ["answer"]
    assert sched.metrics["results_appended"] == 1
    sched.assert_invariants()


def test_stale_and_wrong_call_ids_are_idempotent_rejects():
    clock = Clock()
    sched = make(clock)
    sched.open_session("a", priority="worker", cells=160000, tokens=160000)
    sched.begin_tool("a", "good", 75.0)
    wrong = sched.end_tool("a", "bad")
    assert wrong["ok"] is False and wrong["reason"] == "stale_call_id"
    assert sched.sessions["a"].state == STATE_GRACE
    ok = sched.end_tool("a", "good")
    assert ok["ok"] is True
    again = sched.end_tool("a", "good")
    assert again["ok"] is False and again["reason"] == "stale_call_id"
    sched.assert_invariants()


def test_begin_when_not_resident_rejects_not_resident():
    clock = Clock()
    sched = make(clock)
    sched.open_session("a", priority="worker", cells=160000, tokens=160000)
    sched.begin_tool("a", "c1", 0.0)
    assert sched.sessions["a"].state == STATE_YIELDING
    rejected = sched.begin_tool("a", "c2", 0.0)
    assert rejected["ok"] is False and rejected["reason"] == "not_resident"
    assert sched.metrics["not_resident"] >= 1
    sched.assert_invariants()


# ---------------------------------------------------------------------------------------------
# priority, aging and inheritance
# ---------------------------------------------------------------------------------------------
def test_aging_accrues_only_in_queue_and_resets_on_residency():
    clock = Clock()
    sched = make(clock)
    sched.open_session("r", priority="worker", cells=400000, tokens=400000)
    sched.open_session("q", priority="worker", cells=400000, tokens=400000)
    q = sched.sessions["q"]
    assert q.state == STATE_QUEUED
    base = scheduler.PRIORITIES["worker"]
    assert sched.effective_priority("q") == base
    clock.advance(1.0)
    assert sched.effective_priority("q") == pytest.approx(base + sched.aging_per_second)
    # Park r, queue it, and show the paused (P) phase accrues nothing.
    sched.begin_tool("r", "r1", 0.0)
    drain(sched)
    r = sched.sessions["r"]
    assert r.state == STATE_PARKED
    parked_eff = sched.effective_priority("r")
    clock.advance(10.0)
    assert sched.effective_priority("r") == parked_eff
    sched.end_tool("r", "r1")
    assert r.state == STATE_QUEUED
    assert sched.effective_priority("r") == pytest.approx(base)
    # After residency, aging is reset again.
    sched.admit("q")
    drain(sched)
    assert q.state == STATE_RESIDENT
    clock.advance(20.0)
    assert sched.effective_priority("q") == base


def test_child_inherits_tool_waiting_parent_priority():
    clock = Clock()
    sched = make(clock)
    sched.open_session("parent", priority="orchestrator", cells=160000, tokens=160000)
    sched.open_session(
        "child", priority="background", cells=400000, tokens=400000, parent="parent"
    )
    sched.begin_tool("parent", "p1", 0.0)
    child = sched.sessions["child"]
    assert child.state == STATE_QUEUED
    assert sched.effective_priority("child") >= sched.effective_priority("parent")
    assert sched.effective_priority("child") >= scheduler.PRIORITIES["orchestrator"]
    sched.assert_invariants()


# ---------------------------------------------------------------------------------------------
# anti-ping-pong
# ---------------------------------------------------------------------------------------------
def test_preemption_requires_quantum_residency_and_hysteresis():
    clock = Clock()
    sched = make(clock)
    sched.open_session("victim", priority="worker", cells=300000, tokens=300000)
    sched.open_session("waiter", priority="orchestrator", cells=300000, tokens=300000)
    victim = sched.sessions["victim"]
    waiter = sched.sessions["waiter"]
    assert victim.state == STATE_RESIDENT and waiter.state == STATE_QUEUED
    clock.advance_ms(50.0)
    assert sched.can_preempt("waiter", "victim") is False
    clock.advance_ms(100.0)
    assert sched.can_preempt("waiter", "victim") is True
    # Hysteresis: an equal-priority waiter cannot steal the quantum.
    sched.open_session("peer", priority="worker", cells=400000, tokens=400000)
    assert sched.can_preempt("peer", "victim") is False
    # min_residency >= 4 * measured swap-in time.
    victim.last_swap_in_ms = 100.0
    clock.advance_ms(200.0)
    assert sched.can_preempt("waiter", "victim") is False
    clock.advance_ms(300.0)
    assert sched.can_preempt("waiter", "victim") is True
    sched.assert_invariants()


# ---------------------------------------------------------------------------------------------
# EASY head-of-line reservation
# ---------------------------------------------------------------------------------------------
def test_easy_head_earmarks_cells_and_seq_and_bounds_backfill():
    clock = Clock()
    sched = make(clock, n_seq_max=8)
    sched.open_session("head", priority="orchestrator", cells=100000, tokens=100000)
    for i in range(6):
        sched.open_session(f"bf{i}", priority="worker", cells=20000, tokens=20000)
    # Park everything so the queue is populated while cells are free.
    for sid in ["head"] + [f"bf{i}" for i in range(6)]:
        sched.begin_tool(sid, f"park-{sid}", 0.0)
        drain(sched)
        sched.end_tool(sid, f"park-{sid}")
        drain(sched)
    plan = sched._admission_plan_locked(clock())
    assert plan["head"].sid == "head"
    assert len(plan["backfill"]) == scheduler.MAX_BACKFILL
    # Head keeps both its cells and one sequence slot out of the free pool.
    assert plan["head"].request_cells == 100000
    admitted = sched.admit()
    assert admitted["ok"] is True
    assert "head" in admitted["admitted"]
    drain(sched)
    backfilled = [s for s in sched.sessions.values() if s.backfilled]
    assert 0 < len(backfilled) <= scheduler.MAX_BACKFILL
    order = sched._victim_order_locked(clock())
    assert order and all(s.backfilled for s in order[: len(backfilled)])
    sched.assert_invariants()


def test_admit_needs_both_cells_and_a_seq_slot():
    clock = Clock()
    sched = make(clock, n_seq_max=2)  # one usable sequence slot
    sched.open_session("a", priority="worker", cells=400000, tokens=400000)
    sched.open_session("b", priority="orchestrator", cells=400000, tokens=400000)
    assert sched.sessions["a"].state == STATE_RESIDENT
    assert sched.sessions["b"].state == STATE_QUEUED
    # No free seq while a is resident.
    assert sched.admit("b")["ok"] is False
    sched.begin_tool("a", "a1", 0.0)
    drain(sched)
    sched.end_tool("a", "a1")
    assert sched.sessions["a"].state == STATE_QUEUED
    assert sched.admit("b")["ok"] is True
    drain(sched)
    assert sched.sessions["b"].state == STATE_RESIDENT
    assert sched.sessions["b"].seq_id == 0
    sched.assert_invariants()


# ---------------------------------------------------------------------------------------------
# pinned_vram
# ---------------------------------------------------------------------------------------------
def test_pinned_vram_ceiling_and_clean_raise():
    clock = Clock()
    sched = make(clock)
    sched.open_session("pin0", priority="orchestrator", cells=240000, pinned=True)
    with pytest.raises(PinnedVramBudgetError, match="pinned_vram_budget_exceeded"):
        sched.open_session(
            "pin_over", priority="orchestrator", cells=40000, pinned=True
        )
    assert "pin_over" not in sched.sessions
    sched.assert_invariants()


def test_pinned_vram_arena_ceiling_uses_queue_head_need():
    clock = Clock()
    sched = make(clock)
    sched.open_session("pin0", priority="orchestrator", cells=200000, pinned=True)
    sched.open_session("big", priority="orchestrator", cells=310000, tokens=310000)
    sched.open_session("waiter", priority="worker", cells=310000, tokens=310000)
    assert sched.sessions["waiter"].state == STATE_QUEUED
    with pytest.raises(PinnedVramBudgetError, match="pinned_vram_budget_exceeded"):
        sched.open_session("pin1", priority="orchestrator", cells=20000, pinned=True)
    assert "pin1" not in sched.sessions
    sched.assert_invariants()


def test_pinned_sessions_are_not_preempted_and_lease_expiry_yields():
    clock = Clock()
    sched = make(clock)
    sched.open_session(
        "pin0", priority="orchestrator", cells=240000, pinned=True, pin_lease_s=300.0
    )
    sched.open_session("waiter", priority="interactive", cells=300000, tokens=300000)
    assert sched.preempt_for("waiter")["ok"] is False
    assert sched.metrics["pinned_preempted"] == 0
    out = sched.begin_tool("pin0", "lease", 0.0)
    assert out["action"] == "pinned_hold"
    assert sched.sessions["pin0"].state == STATE_RESIDENT
    clock.advance(301.0)
    assert sched.check_timers() == 1
    assert sched.sessions["pin0"].state == STATE_YIELDING
    assert sched.sessions["pin0"].cells == 0
    sched.assert_invariants()


# ---------------------------------------------------------------------------------------------
# seq slots and invariants
# ---------------------------------------------------------------------------------------------
def test_scratch_seq_is_never_handed_out_and_invariants_hold():
    clock = Clock()
    sched = make(clock, n_seq_max=4)  # usable 0,1,2; scratch 3
    for i in range(4):
        sched.open_session(f"s{i}", priority="worker", cells=160000, tokens=160000)
    live = [s.seq_id for s in sched.sessions.values() if s.seq_id is not None]
    assert all(0 <= seq < 3 for seq in live)
    assert 3 not in live
    assert sched.scratch_seq == 3
    for _ in range(3):
        for sid in ("s0", "s1", "s2"):
            if sched.sessions[sid].state == STATE_RESIDENT:
                sched.begin_tool(sid, f"k-{sid}", 0.0)
                drain(sched)
                sched.end_tool(sid, f"k-{sid}")
        sched.admit()
        drain(sched)
        sched.assert_invariants()
    assert 3 not in sched._free_seqs


# ---------------------------------------------------------------------------------------------
# two-tier warm store
# ---------------------------------------------------------------------------------------------
def test_warm_store_lru_spill_and_refcount_pin():
    store = WarmContextStore(ram_cap_bytes=2 * scheduler.wht_pool.PAGE_BYTES)
    store.store_session("a", store.page_tokens)  # one page, Tier-1
    store.pin_session("a")
    store.store_session("b", 2 * store.page_tokens)  # forces an eviction
    recs_a = [r for r in store._records.values() if r.session == "a"]
    assert all(r.tier == "dram" for r in recs_a)  # pinned through the spill
    assert store.evictions >= 1
    stats = store.stats()
    assert stats["tier1_bytes"] <= store.ram_cap_bytes
    assert stats["tier2_pages"] >= 1
    store.unpin_session("a")
    store.store_session("c", 2 * store.page_tokens)
    assert store.evictions >= 2
    swap = store.swap_in("a")
    assert swap["ok"] is True
    assert swap["pages"] == 1
    assert swap["tier"] in ("dram", "nvme")


def test_warm_store_swap_in_latency_bands():
    store = WarmContextStore(ram_cap_bytes=12 * scheduler.GIB)
    store.store_session("small", 4096)
    store.store_session("big", 240000)
    small = store.swap_in("small")
    big_dram = store.swap_in("big")
    # Spill the big session to Tier-2 and time it again.
    with store._lock:
        for rec in store._records.values():
            if rec.session == "big":
                rec.tier = "nvme"
        store.tier1_bytes = sum(
            r.size for r in store._records.values() if r.tier == "dram"
        )
    big_nvme = store.swap_in("big")
    assert small["elapsed_ms"] < 200.0
    assert big_dram["tier"] == "dram" and big_dram["elapsed_ms"] < 200.0
    assert big_nvme["tier"] == "nvme" and big_nvme["elapsed_ms"] < 800.0
    assert big_nvme["elapsed_ms"] > big_dram["elapsed_ms"]


# ---------------------------------------------------------------------------------------------
# benchmark gates
# ---------------------------------------------------------------------------------------------
def test_m12_unit_summary_passes_all_gates():
    summary = m12.build_unit_summary()
    assert summary["warm_tokens"] == m12.TARGET_WARM_TOKENS == 3_128_192
    assert summary["warm_tokens"] >= 3_120_000
    assert summary["tier2_pages"] > 0
    assert summary["parity"] == 1.0
    failed = [c for c in summary["checks"] if not c["ok"]]
    assert not failed, failed
    assert summary["passed"] is True


def test_m12_gate_evaluator_rejects_a_bad_summary():
    summary = m12.simulate("unit")
    summary["warm_tokens"] = 1_000
    summary["grace0"]["vram_cells"] = 4096
    checks = m12.evaluate_summary(summary)
    by_name = {c["name"]: c for c in checks}
    assert by_name["warm_tokens"]["ok"] is False
    assert by_name["grace0_immediate_yield"]["ok"] is False


def test_m12_scheduler_smoke_helper():
    result = scheduler.run_scheduler_smoke(
        [("s0", "orchestrator", 240000), ("s1", "worker", 160000)]
    )
    assert result["ok"] is True
    assert result["warmed_bytes"] > 0
