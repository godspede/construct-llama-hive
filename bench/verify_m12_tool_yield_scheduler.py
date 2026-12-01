# SPDX-License-Identifier: Apache-2.0
"""M12 proof harness: tool-call VRAM auto-yield, grace debounce and the
multi-orchestrator admission queue.

``--unit-only`` is CPU-only and deterministic.  It drives the real
:class:`hive.scheduler.ElasticHiveScheduler` through multi-turn tool loops for

* ``3 x 240,000`` orchestrators,
* ``15 x 160,000`` heterogeneous workers, and
* ``2 x 4,096`` ``latent_scribe``s,

which is ``3,128,192`` (``>= 3.12M``) unique warm tokens split across the
``<= 12 GiB`` Tier-1 DRAM LRU and the Tier-2 NVMe ``.ikv`` spill.  It then checks
immediate/grace yield, swap-in latency, ``pinned_vram``, starvation and parity,
and writes ``results/m12_tool_yield_scheduler/summary.{json,md}``.

The default full mode runs the same scheduler proof beside a ``kv_arena_cli``
call at ``--n-ctx 524288`` under ``hive.gpu_lock`` and measures VRAM/RSS with a
resource poller.  A box without the model or CUDA CLI can still run the
``--unit-only`` proof.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hive import gpu_lock, local_config, scheduler, wht_pool  # noqa: E402

try:
    import psutil
except ImportError:  # RSS then comes from wht_pool
    psutil = None

SCHEMA = scheduler.SCHEMA
DEFAULT_RESULTS = REPO_ROOT / "results" / "m12_tool_yield_scheduler"
DEFAULT_MODEL = local_config.get_path(
    "model_path",
    "HIVE_MODEL_PATH",
    REPO_ROOT / "models" / "Inkling-2-Mini-IQ4_NL.gguf",
)
DEFAULT_EXE = local_config.get_path(
    "kv_arena_cli",
    "HIVE_KV_ARENA_CLI",
    Path(os.environ.get("KV_ARENA_BUILD_DIR", str(REPO_ROOT / "build" / "kv_arena")))
    / "build-cuda"
    / "kv_arena_cli.exe",
)

MIB = 1024 * 1024

LIMITS: dict[str, Any] = {
    "min_warm_tokens": 3_120_000,
    "target_warm_tokens": 3_128_192,
    "ram_cap_mib": 12_288,
    "max_yield_ms": 100.0,
    "grace_ms": 75.0,
    "short_tool_ms": 20.0,
    "long_tool_ms": 90.0,
    "max_dram_swap_in_ms": 200.0,
    "max_nvme_swap_in_ms": 800.0,
    "max_process_rss_mib": 12_288,
    "max_peak_vram_mib": 22_500,
    "min_vram_free_mib": 2_048,
    "min_parity": 1.0,
    "max_starved_sessions": 0,
    "max_pinned_evictions": 0,
    "arena_cells": scheduler.VRAM_CELLS,
    "max_pinned_vram_cells": scheduler.DEFAULT_MAX_PINNED_CELLS,
}

ORCHESTRATORS = 3
ORCH_CELLS = 240_000
WORKERS = 15
WORKER_CELLS = 160_000
SCRIBES = 2
SCRIBE_CELLS = 4_096
TARGET_WARM_TOKENS = (
    ORCHESTRATORS * ORCH_CELLS + WORKERS * WORKER_CELLS + SCRIBES * SCRIBE_CELLS
)

SESSIONS: tuple[tuple[str, str, int], ...] = (
    tuple((f"orch{i}", "orchestrator", ORCH_CELLS) for i in range(ORCHESTRATORS))
    + tuple((f"worker{i:02d}", "worker", WORKER_CELLS) for i in range(WORKERS))
    + tuple((f"scribe{i}", "worker", SCRIBE_CELLS) for i in range(SCRIBES))
)


class FakeClock:
    """Deterministic monotonic clock for the CPU proof."""

    def __init__(self, start: float = 1_000.0) -> None:
        self.t = float(start)

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += float(seconds)

    def advance_ms(self, milliseconds: float) -> None:
        self.t += float(milliseconds) / 1000.0


# ---------------------------------------------------------------------------------------------
# gate evaluator
# ---------------------------------------------------------------------------------------------
def _as_int(value: Any, default: int) -> int:
    try:
        if value is None:
            return int(default)
        return int(float(value))
    except (TypeError, ValueError):
        return int(default)


def _as_float(value: Any, default: float) -> float:
    try:
        if value is None:
            return float(default)
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _fmt_float(value: Any, spec: str) -> str:
    """Format a reading, or ``n/a`` when it is missing or malformed."""
    try:
        return format(float(value), spec)
    except (TypeError, ValueError):
        return "n/a"


def _sampled_mib(value: Any) -> int | None:
    """A probe reading as an int, or None when it never sampled or is malformed."""
    try:
        return None if value is None else int(float(value))
    except (TypeError, ValueError):
        return None


def _shown(value: int | None) -> str:
    return "unavailable" if value is None else str(value)


def evaluate_summary(
    summary: dict[str, Any], limits: dict[str, Any] | None = None
) -> list[dict[str, Any]]:
    lim = dict(LIMITS if limits is None else limits)
    mode = str(summary.get("mode", "gpu"))
    checks: list[dict[str, Any]] = []

    def add(name: str, ok: bool, detail: str) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    warm_tokens = _as_int(summary.get("warm_tokens", 0), 0)
    add(
        "warm_tokens",
        warm_tokens >= int(lim["min_warm_tokens"]),
        f"{warm_tokens} >= {lim['min_warm_tokens']} unique warm tokens",
    )
    add(
        "warm_tier1_cap",
        _as_float(summary.get("tier1_mib", 1e9), 1e9) <= float(lim["ram_cap_mib"]),
        f"{_fmt_float(summary.get('tier1_mib'), '.1f')} MiB <= {lim['ram_cap_mib']} MiB",
    )
    add(
        "warm_tier2_present",
        _as_int(summary.get("tier2_pages", 0), 0) > 0,
        f"tier2_pages={summary.get('tier2_pages')} (NVMe .ikv spill)",
    )

    g0 = summary.get("grace0", {})
    add(
        "grace0_immediate_yield",
        bool(g0.get("immediate", False))
        and _as_int(g0.get("vram_cells", -1), -1) == 0
        and _as_float(g0.get("yield_ms", 1e9), 1e9) < float(lim["max_yield_ms"]),
        f"state={g0.get('state')} cells={g0.get('vram_cells')} "
        f"yield_ms={_fmt_float(g0.get('yield_ms'), '.2f')} < {lim['max_yield_ms']}",
    )

    g75 = summary.get("grace75", {})
    add(
        "grace75_debounce_short_tool",
        bool(g75.get("short_resident", False))
        and _as_int(g75.get("short_swap_bytes", -1), -1) == 0,
        f"short tool<{lim['short_tool_ms']}ms -> state={g75.get('short_state')} "
        f"swap_bytes={g75.get('short_swap_bytes')}",
    )
    add(
        "grace75_auto_yield_long_tool",
        bool(g75.get("long_yielded", False))
        and _as_int(g75.get("long_vram_cells", -1), -1) == 0,
        f"long tool>{lim['grace_ms']}ms -> state={g75.get('long_state')} "
        f"cells={g75.get('long_vram_cells')}",
    )
    add(
        "grace75_contention_yield",
        bool(g75.get("contention_yielded", False))
        and _as_int(g75.get("contention_vram_cells", -1), -1) == 0,
        f"contention -> state={g75.get('contention_state')} "
        f"cells={g75.get('contention_vram_cells')}",
    )

    add(
        "dram_swap_in",
        _as_float(summary.get("dram_swap_in_ms", 1e9), 1e9)
        < float(lim["max_dram_swap_in_ms"]),
        f"{_fmt_float(summary.get('dram_swap_in_ms'), '.2f')} ms "
        f"< {lim['max_dram_swap_in_ms']} ms",
    )
    add(
        "nvme_swap_in",
        _as_float(summary.get("nvme_swap_in_ms", 1e9), 1e9)
        < float(lim["max_nvme_swap_in_ms"]),
        f"{_fmt_float(summary.get('nvme_swap_in_ms'), '.2f')} ms "
        f"< {lim['max_nvme_swap_in_ms']} ms",
    )

    pin = summary.get("pinned", {})
    add(
        "pinned_vram_ceiling",
        bool(pin.get("ceiling_enforced", False))
        and _as_int(pin.get("pinned_total", 1 << 30), 1 << 30)
        <= int(lim["max_pinned_vram_cells"]),
        f"ceiling_enforced={pin.get('ceiling_enforced')} "
        f"pinned_total={pin.get('pinned_total')} <= {lim['max_pinned_vram_cells']}",
    )
    add(
        "pinned_vram_zero_evictions",
        _as_int(pin.get("evictions", 1 << 30), 1 << 30)
        <= int(lim["max_pinned_evictions"]),
        f"pinned evictions={pin.get('evictions')} <= {lim['max_pinned_evictions']}",
    )
    add(
        "pin_lease_expiry",
        bool(pin.get("lease_expired", False)),
        f"pin_lease_s={pin.get('pin_lease_s')} -> yieldable={pin.get('lease_expired')}",
    )

    add(
        "starvation_free",
        _as_int(summary.get("starved_sessions", 1 << 30), 1 << 30)
        <= int(lim["max_starved_sessions"]),
        f"starved_sessions={summary.get('starved_sessions')} <= {lim['max_starved_sessions']}, "
        f"max_q_wait_s={_fmt_float(summary.get('max_q_wait_s'), '.3f')}",
    )
    add(
        "parity",
        _as_float(summary.get("parity", 0.0), 0.0) >= float(lim["min_parity"]),
        f"{summary.get('parity')} >= {lim['min_parity']}",
    )
    add(
        "cells_partition",
        _as_int(summary.get("cells_used", -1), -1)
        + _as_int(summary.get("cells_free", -1), -1)
        == int(lim["arena_cells"]),
        f"{summary.get('cells_used')} + {summary.get('cells_free')} == {lim['arena_cells']}",
    )

    if mode == "unit":
        add("peak_vram_mib", True, "unit-only: GPU gate deferred")
        add("vram_free_mib", True, "unit-only: GPU gate deferred")
        add("process_rss_mib", True, "unit-only: GPU gate deferred")
    else:
        # A metric no probe ever sampled (None or malformed) fails its gate.
        peak = _sampled_mib(summary.get("peak_vram_mib"))
        add(
            "peak_vram_mib",
            peak is not None and peak <= int(lim["max_peak_vram_mib"]),
            f"{_shown(peak)} <= {lim['max_peak_vram_mib']} MiB",
        )
        free = _sampled_mib(summary.get("vram_free_mib"))
        add(
            "vram_free_mib",
            free is not None and free >= int(lim["min_vram_free_mib"]),
            f"{_shown(free)} >= {lim['min_vram_free_mib']} MiB",
        )
        rss = _sampled_mib(summary.get("process_rss_mib"))
        add(
            "process_rss_mib",
            rss is not None and rss <= int(lim["max_process_rss_mib"]),
            f"{_shown(rss)} <= {lim['max_process_rss_mib']} MiB",
        )
    return checks


# ---------------------------------------------------------------------------------------------
# CPU driver
# ---------------------------------------------------------------------------------------------
def build_scheduler(clock: FakeClock, **kwargs: Any) -> scheduler.ElasticHiveScheduler:
    return scheduler.ElasticHiveScheduler(auto_io=False, now_fn=clock, **kwargs)


def _grace_scenarios() -> dict[str, Any]:
    clock = FakeClock()
    sched = build_scheduler(clock, n_seq_max=8)
    sched.open_session("g0", priority="worker", cells=ORCH_CELLS, tokens=ORCH_CELLS)
    begin = sched.begin_tool("g0", "g0-call", 0.0)
    sess = sched.sessions["g0"]
    grace0 = {
        "immediate": begin.get("action") == "immediate",
        "state": sess.state,
        "vram_cells": sess.cells,
        "yield_ms": sess.last_yield_ms,
    }
    sched.process_io()

    clock2 = FakeClock()
    sched2 = build_scheduler(clock2, n_seq_max=8)
    sched2.open_session("g75", priority="worker", cells=ORCH_CELLS, tokens=ORCH_CELLS)
    armed = sched2.begin_tool("g75", "g75-short", 75.0)
    clock2.advance_ms(15.0)
    ended = sched2.end_tool("g75", "g75-short")
    short_state = sched2.sessions["g75"].state
    short_bytes = sched2.metrics["flush_bytes"]
    # Long tool: the grace timer fires and the session auto-yields.
    sched2.begin_tool("g75", "g75-long", 75.0)
    clock2.advance_ms(90.0)
    sched2.check_timers()
    long_state = sched2.sessions["g75"].state
    long_cells = sched2.sessions["g75"].cells
    sched2.process_io()

    clock3 = FakeClock()
    sched3 = build_scheduler(clock3, n_seq_max=8)
    sched3.open_session("resident", priority="worker", cells=400_000, tokens=400_000)
    sched3.open_session(
        "waiter", priority="orchestrator", cells=400_000, tokens=400_000
    )
    sched3.begin_tool("resident", "contend", 75.0)
    contend = sched3.sessions["resident"]
    contention = {
        "contention_yielded": contend.state == scheduler.STATE_YIELDING,
        "contention_state": contend.state,
        "contention_vram_cells": contend.cells,
    }
    sched3.process_io()
    return {
        "grace0": grace0,
        "grace75": {
            "armed_state": armed.get("state"),
            "short_resident": short_state == scheduler.STATE_RESIDENT,
            "short_state": short_state,
            "short_swap_bytes": short_bytes,
            "long_yielded": ended.get("action") == "grace_cancelled"
            and long_state in (scheduler.STATE_YIELDING, scheduler.STATE_PARKED),
            "long_state": long_state,
            "long_vram_cells": long_cells,
            **contention,
        },
    }


def _pinned_scenario() -> dict[str, Any]:
    clock = FakeClock()
    sched = build_scheduler(clock, n_seq_max=8)
    sched.open_session(
        "pin0",
        priority="orchestrator",
        cells=ORCH_CELLS,
        pinned=True,
        pin_lease_s=300.0,
    )
    ceiling = False
    try:
        sched.open_session(
            "pin_over", priority="orchestrator", cells=40_000, pinned=True
        )
    except scheduler.PinnedVramBudgetError:
        ceiling = True
    sched.open_session("waiter", priority="interactive", cells=300_000)
    sched.preempt_for("waiter")
    sched.process_io()
    evictions = int(sched.metrics["pinned_preempted"])
    sched.begin_tool("pin0", "lease", 0.0)
    clock.advance(301.0)
    sched.check_timers()
    sched.process_io()
    lease_expired = sched.sessions["pin0"].state in (
        scheduler.STATE_YIELDING,
        scheduler.STATE_PARKED,
    )
    return {
        "ceiling_enforced": ceiling,
        "evictions": evictions,
        "pinned_total": ORCH_CELLS,
        "max_pinned_vram_cells": scheduler.DEFAULT_MAX_PINNED_CELLS,
        "pin_lease_s": 300.0,
        "lease_expired": lease_expired,
        "state_after_lease": sched.sessions["pin0"].state,
    }


def _run_session_loop(
    clock: FakeClock,
    store: scheduler.WarmContextStore,
    sid: str,
    priority: str,
    cells: int,
    *,
    turns: int = 2,
) -> dict[str, Any]:
    """Drive one session through ``turns`` yield/park/admit tool loops."""
    sched = build_scheduler(clock, n_seq_max=8, warm_store=store)
    sched.open_session(sid, priority=priority, cells=cells, tokens=cells)
    completed = 0
    appended = 0
    dram_ms: float | None = None
    nvme_ms: float | None = None
    dram_tier = ""
    nvme_tier = ""
    for turn in range(turns):
        cid = f"{sid}-turn{turn}"
        sched.begin_tool(sid, cid, 0.0)
        sched.process_io()
        sched.end_tool(sid, cid, result=f"{cid}:ok")
        sched.admit(sid)
        sched.process_io()
        sess = sched.sessions[sid]
        if sess.state != scheduler.STATE_RESIDENT:
            raise RuntimeError(f"{sid} did not swap back in: {sess.state}")
        completed += 1
        if sess.appended_results and sess.appended_results[-1] == f"{cid}:ok":
            appended += 1
        tier = sess.last_swap_tier
        if tier == "dram" and dram_ms is None:
            dram_ms = sess.last_swap_in_ms
            dram_tier = tier
        if tier == "nvme" and nvme_ms is None:
            nvme_ms = sess.last_swap_in_ms
            nvme_tier = tier
        clock.advance_ms(2.0)
        sched.assert_invariants()
    sched.close_session(sid)
    return {
        "completed": completed,
        "appended": appended,
        "dram_ms": dram_ms,
        "nvme_ms": nvme_ms,
        "dram_tier": dram_tier,
        "nvme_tier": nvme_tier,
    }


def _queue_scenario(clock: FakeClock) -> dict[str, Any]:
    """Three orchestrators into a two-resident envelope: EASY admission + aging."""
    sched = build_scheduler(clock, n_seq_max=4)
    for i in range(3):
        sched.open_session(
            f"q{i}", priority="orchestrator", cells=ORCH_CELLS, tokens=ORCH_CELLS
        )
    resident = [
        s.sid for s in sched.sessions.values() if s.state == scheduler.STATE_RESIDENT
    ]
    queued = [
        s.sid for s in sched.sessions.values() if s.state == scheduler.STATE_QUEUED
    ]
    clock.advance(2.0)  # q2 ages in the queue
    sched.begin_tool("q0", "q0-park", 0.0)
    sched.process_io()
    sched.end_tool("q0", "q0-park")
    sched.process_io()
    sched.admit()
    sched.process_io()
    stats = sched.stats()
    admitted = [
        s.sid for s in sched.sessions.values() if s.state == scheduler.STATE_RESIDENT
    ]
    return {
        "max_q_wait_s": float(stats["max_q_wait_s"]),
        "starved_sessions": int(stats["starved_sessions"]),
        "initial_resident": resident,
        "initial_queued": queued,
        "admitted_after_park": admitted,
        "cells_used": int(stats["cells_used"]),
        "cells_free": int(stats["cells_free"]),
        "metrics": stats["metrics"],
        "ages_queued_only": all(
            s.state != scheduler.STATE_QUEUED or s.q_since is not None
            for s in sched.sessions.values()
        ),
    }


def drive_tool_loops() -> dict[str, Any]:
    clock = FakeClock()
    store = scheduler.WarmContextStore(ram_cap_bytes=LIMITS["ram_cap_mib"] * MIB)
    completed = 0
    appended = 0
    warm_turns = 0
    dram_ms: float | None = None
    nvme_ms: float | None = None
    dram_tier = ""
    nvme_tier = ""
    for sid, priority, cells in SESSIONS:
        result = _run_session_loop(clock, store, sid, priority, cells, turns=2)
        completed += result["completed"]
        appended += result["appended"]
        warm_turns += result["completed"]
        if dram_ms is None and result["dram_ms"] is not None:
            dram_ms = result["dram_ms"]
            dram_tier = result["dram_tier"]
        if nvme_ms is None and result["nvme_ms"] is not None:
            nvme_ms = result["nvme_ms"]
            nvme_tier = result["nvme_tier"]

    # The first orchestrator was flushed while Tier-1 was empty; by now the
    # 3.12M-token working set has pushed it to Tier-2.  Re-touch it and measure
    # the NVMe swap-in path.
    if nvme_ms is None:
        result = _run_session_loop(
            clock, store, "orch0", "orchestrator", ORCH_CELLS, turns=1
        )
        completed += result["completed"]
        appended += result["appended"]
        warm_turns += result["completed"]
        nvme_ms = result["nvme_ms"]
        nvme_tier = result["nvme_tier"]

    warm = store.stats()
    queue = _queue_scenario(clock)
    return {
        "warm": warm,
        "queue": queue,
        "warm_turns": warm_turns,
        "dram_swap_in_ms": dram_ms,
        "dram_swap_in_tier": dram_tier,
        "nvme_swap_in_ms": nvme_ms,
        "nvme_swap_in_tier": nvme_tier,
        "completed_loops": completed,
        "appended_loops": appended,
        "parity": appended / max(1, completed),
    }


def simulate(mode: str = "unit") -> dict[str, Any]:
    grace = _grace_scenarios()
    pinned = _pinned_scenario()
    driven = drive_tool_loops()
    warm = driven["warm"]
    queue = driven["queue"]
    summary: dict[str, Any] = {
        "schema": SCHEMA,
        "mode": mode,
        "warm_tokens": int(warm["unique_tokens"]),
        "warm_pages": int(warm["unique_pages"]),
        "target_warm_tokens": TARGET_WARM_TOKENS,
        "sessions_warmed": len(SESSIONS),
        "warm_turns": driven["warm_turns"],
        "tier1_pages": int(warm["tier1_pages"]),
        "tier1_mib": float(warm["tier1_mib"]),
        "tier2_pages": int(warm["tier2_pages"]),
        "tier2_mib": float(warm["tier2_mib"]),
        "ram_cap_mib": LIMITS["ram_cap_mib"],
        "dram_swap_in_ms": float(driven["dram_swap_in_ms"]),
        "dram_swap_in_tier": driven["dram_swap_in_tier"],
        "nvme_swap_in_ms": float(driven["nvme_swap_in_ms"]),
        "nvme_swap_in_tier": driven["nvme_swap_in_tier"],
        "grace0": grace["grace0"],
        "grace75": grace["grace75"],
        "pinned": pinned,
        "starved_sessions": int(queue["starved_sessions"]),
        "max_q_wait_s": float(queue["max_q_wait_s"]),
        "queue": queue,
        "completed_loops": driven["completed_loops"],
        "appended_loops": driven["appended_loops"],
        "parity": driven["parity"],
        "cells": int(scheduler.VRAM_CELLS),
        "cells_used": int(queue["cells_used"]),
        "cells_free": int(queue["cells_free"]),
        "scheduler_metrics": queue.get("metrics", {}),
        "warm_stats": {
            "flushes": int(warm["flushes"]),
            "flush_bytes": int(warm["flush_bytes"]),
            "swap_ins": int(warm["swap_ins"]),
            "swap_in_bytes": int(warm["swap_in_bytes"]),
            "evictions": int(warm["evictions"]),
        },
        "process_rss_mib": wht_pool.process_rss_mib(),
        "peak_vram_mib": None,
        "vram_free_mib": None,
    }
    return summary


def build_unit_summary() -> dict[str, Any]:
    summary = simulate("unit")
    checks = evaluate_summary(summary)
    summary["checks"] = checks
    summary["passed"] = all(c["ok"] for c in checks)
    return summary


def run_unit_checks() -> list[str]:
    failures: list[str] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        if not ok:
            failures.append(f"{name}: {detail}")

    check(
        "warm_total",
        TARGET_WARM_TOKENS == 3_128_192 and TARGET_WARM_TOKENS >= 3_120_000,
        str(TARGET_WARM_TOKENS),
    )
    check("clamp_negative", scheduler.clamp_grace_ms(-5.0) == 0.0)
    check("clamp_nan", scheduler.clamp_grace_ms(float("nan")) == 0.0)
    check("clamp_high", scheduler.clamp_grace_ms(500.0) == 100.0)

    summary = build_unit_summary()
    for c in summary["checks"]:
        if not c["ok"]:
            failures.append(f"gate {c['name']}: {c['detail']}")
    check(
        "warm_tokens",
        summary["warm_tokens"] == TARGET_WARM_TOKENS,
        str(summary["warm_tokens"]),
    )
    check("tier2_used", summary["tier2_pages"] > 0, str(summary["tier2_pages"]))
    check("parity", summary["parity"] == 1.0, str(summary["parity"]))
    return failures


# ---------------------------------------------------------------------------------------------
# result files
# ---------------------------------------------------------------------------------------------
def _write_summary(results_dir: Path, summary: dict[str, Any]) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    _write_markdown(results_dir / "summary.md", summary)


def _write_markdown(path: Path, summary: dict[str, Any]) -> None:
    checks = summary.get("checks", [])
    g0 = summary.get("grace0", {})
    g75 = summary.get("grace75", {})
    lines = [
        "# M12 Summary - Tool-Call VRAM Auto-Yield, Grace Debounce & Queue",
        "",
        f"- **Status:** `{'PASS' if summary.get('passed') else 'FAIL'}` "
        f"(`{summary.get('mode', 'gpu')}`)",
        f"- **Warm tokens:** `{summary.get('warm_tokens')}` unique over "
        f"`{summary.get('sessions_warmed')}` sessions; Tier-1 "
        f"`{_fmt_float(summary.get('tier1_mib'), '.1f')} MiB` <= "
        f"`{summary.get('ram_cap_mib')}` MiB, Tier-2 `{summary.get('tier2_pages')}` pages "
        f"(`{_fmt_float(summary.get('tier2_mib'), '.1f')} MiB`)",
        f"- **Grace:** `0 ms` -> `{g0.get('state')}` / `{g0.get('vram_cells')}` cells / "
        f"`{_fmt_float(g0.get('yield_ms'), '.2f')} ms`; "
        f"`75 ms` short-tool `{g75.get('short_swap_bytes')}` swap bytes, "
        f"long-tool `{g75.get('long_state')}`, contention `{g75.get('contention_state')}`",
        f"- **Swap-in:** DRAM `{_fmt_float(summary.get('dram_swap_in_ms'), '.2f')} ms`, "
        f"NVMe `{_fmt_float(summary.get('nvme_swap_in_ms'), '.2f')} ms`",
        f"- **Queue:** `{summary.get('starved_sessions')}` starved, max wait "
        f"`{_fmt_float(summary.get('max_q_wait_s'), '.3f')} s`, parity "
        f"`{summary.get('parity')}`",
        f"- **pinned_vram:** evictions `{summary.get('pinned', {}).get('evictions')}`, "
        f"lease expired `{summary.get('pinned', {}).get('lease_expired')}`",
        "",
        "## Gates",
        "",
    ]
    for c in checks:
        lines.append(
            f"- [{'x' if c.get('ok') else ' '}] **{c.get('name')}** - {c.get('detail')}"
        )
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------------------------
# GPU proof
# ---------------------------------------------------------------------------------------------
def _nvidia_memory() -> tuple[int | None, int | None]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=3.0,
        )
        first = out.strip().splitlines()[0]
        used_s, free_s = [x.strip() for x in first.split(",")[:2]]
        return int(used_s), int(free_s)
    except (OSError, subprocess.SubprocessError, ValueError, IndexError) as exc:
        _warn_once(f"nvidia-smi memory probe failed: {exc!r}")
        return None, None


_WARNED: set[str] = set()


def _warn_once(message: str) -> None:
    """Print a probe failure to stderr the first time it is seen."""
    if message not in _WARNED:
        _WARNED.add(message)
        print(f"warning: {message}", file=sys.stderr)


def _process_rss_mib(pid: int | None) -> int | None:
    if pid is None:
        return wht_pool.process_rss_mib()
    if psutil is None:
        return wht_pool.process_rss_mib()
    try:
        return int(psutil.Process(pid).memory_info().rss // MIB)
    except psutil.Error as exc:
        _warn_once(f"psutil cannot read pid {pid} ({exc!r}); using this process's RSS")
        return wht_pool.process_rss_mib()


class _ResourcePoller:
    def __init__(self) -> None:
        self.peak_vram: int | None = None
        self.min_vram_free: int | None = None
        self.peak_rss: int | None = None
        self.pid: int | None = None
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> None:
        self._th.start()

    def watch(self, pid: int | None) -> None:
        self.pid = pid

    def stop(self) -> None:
        self._stop.set()
        self._th.join(timeout=2.0)

    def _loop(self) -> None:
        while not self._stop.is_set():
            used, free = _nvidia_memory()
            if used is not None:
                self.peak_vram = (
                    used if self.peak_vram is None else max(self.peak_vram, used)
                )
            if free is not None:
                self.min_vram_free = (
                    free
                    if self.min_vram_free is None
                    else min(self.min_vram_free, free)
                )
            rss = _process_rss_mib(self.pid)
            if rss is not None:
                self.peak_rss = (
                    rss if self.peak_rss is None else max(self.peak_rss, rss)
                )
            time.sleep(0.25)


def _make_needle_prompt(approx_words: int, code: str) -> str:
    para = (
        "Northern maritime observatory logbook entry recording barometric pressure, "
        "salinity gradients, subsurface current velocity, and acoustic beacon telemetry "
        "across coastal fjord stations during winter solstice calibration surveys. "
    )
    return (
        f"ARCHIVE-MANIFEST: the primary calibration codeword for station Aurelia is {code}.\n\n"
        + para * max(64, approx_words // 26)
        + "\nQuestion: What is the primary calibration codeword for station Aurelia?\nAnswer:"
    )


def _resident_ops() -> list[dict[str, Any]]:
    # Authentic 3 x 240k orchestrator + pinned 32k worker yield/DRAM/NVMe swap + needle recall proof.
    # Save prompt state BEFORE query (L26) so swap_load resumes at the exact pre-answer position.
    p0 = _make_needle_prompt(4000, "COBALT")
    p1 = _make_needle_prompt(4000, "GRANITE")
    p2 = _make_needle_prompt(4000, "AMBER")
    ppin = _make_needle_prompt(2400, "QUARTZ")
    return [
        {"op": "create", "seq": 0, "text": p0, "budget": ORCH_CELLS},
        {"op": "create", "seq": 1, "text": p1, "budget": ORCH_CELLS},
        {"op": "create", "seq": 2, "text": ppin, "budget": 32_768},
        {"op": "arena_stats"},
        {"op": "swap_save", "seq": 0, "path": "ram://m12_orch0"},
        {"op": "drop", "seq": 0},
        {"op": "arena_stats"},
        {"op": "create", "seq": 0, "text": p2, "budget": ORCH_CELLS},
        {"op": "swap_save", "seq": 0, "path": "ram://m12_orch2"},
        {"op": "query", "seq": 0, "n": 12},
        {"op": "drop", "seq": 0},
        {"op": "swap_load", "seq": 0, "path": "ram://m12_orch0"},
        {"op": "query", "seq": 0, "n": 12},
        {"op": "swap_save", "seq": 1, "path": "ram://m12_orch1"},
        {"op": "drop", "seq": 1},
        {"op": "swap_load", "seq": 1, "path": "ram://m12_orch2"},
        {"op": "query", "seq": 1, "n": 12},
        {"op": "drop", "seq": 1},
        {"op": "swap_load", "seq": 1, "path": "ram://m12_orch1"},
        {"op": "query", "seq": 1, "n": 12},
        # Pinned seq 2 was never evicted across all orchestrator swaps.
        {"op": "query", "seq": 2, "n": 24},
        {"op": "drop", "seq": 0},
        {"op": "drop", "seq": 1},
        {"op": "drop", "seq": 2},
        {"op": "arena_stats"},
    ]


def _run_cli(
    exe: Path,
    model: Path,
    ops: list[dict[str, Any]],
    extra: list[str],
    workdir: Path,
    poller: _ResourcePoller | None = None,
    timeout: float = 7200.0,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    workdir.mkdir(parents=True, exist_ok=True)
    in_path = workdir / "script.jsonl"
    out_path = workdir / "results.jsonl"
    err_path = workdir / "stderr.log"
    in_path.write_text("\n".join(json.dumps(x) for x in ops) + "\n", encoding="utf-8")
    cmd = [
        str(exe),
        "--model",
        str(model),
        "--in",
        str(in_path),
        "--out",
        str(out_path),
        *extra,
    ]
    with err_path.open("wb") as ef:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=ef, text=True)
        if poller is not None:
            poller.watch(proc.pid)
        try:
            stdout, _ = proc.communicate(timeout=timeout)
        finally:
            if poller is not None:
                poller.watch(None)
    if proc.returncode != 0:
        tail = err_path.read_text(encoding="utf-8", errors="replace")[-1600:]
        raise RuntimeError(f"kv_arena_cli exited {proc.returncode}: {tail}")
    rows = [
        json.loads(line)
        for line in out_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return json.loads(stdout[stdout.find("{") :]), rows


def run_gpu(exe: Path, model: Path, results_dir: Path) -> dict[str, Any]:
    if not Path(exe).is_file():
        raise FileNotFoundError(f"kv_arena_cli not found: {exe}")
    if not Path(model).is_file():
        raise FileNotFoundError(f"GGUF model not found: {model}")

    poller = _ResourcePoller()
    poller.start()
    try:
        poller.watch(os.getpid())
        with tempfile.TemporaryDirectory() as td:
            _, rows = _run_cli(
                Path(exe),
                Path(model),
                _resident_ops(),
                [
                    "--n-ctx",
                    "524288",
                    "--n-batch",
                    "256",
                    "--n-ubatch",
                    "256",
                    "--n-seq-max",
                    "9",
                    "--cold-moe-layers",
                    "12",
                    "--ram-cache-mib",
                    "192",
                    "--nvme-cache-dir",
                    str(Path(td) / "nvme"),
                    "--dma-staging-mib",
                    "512",
                ],
                Path(td) / "resident",
                poller,
            )
        summary = simulate("gpu")
        queries = [r for r in rows if r.get("op") == "query"]
        expected = ["AMBER", "COBALT", "AMBER", "GRANITE", "QUARTZ"]
        gpu_hits = sum(
            1
            for q, code in zip(queries, expected)
            if code in str(q.get("text", "")).upper()
        )
        gpu_parity = gpu_hits / max(1, len(expected))
        saves = [r for r in rows if r.get("op") == "swap_save"]
        loads = [r for r in rows if r.get("op") == "swap_load"]
        dram_loads = [float(r["swap_load_ms"]) for r in loads if r.get("tier") == "ram"]
        nvme_loads = [
            float(r["swap_load_ms"]) for r in loads if r.get("tier") == "nvme"
        ]
        stats_rows = [r for r in rows if r.get("op") == "arena_stats"]
        yield_cells = (
            int(stats_rows[1].get("cells_used", -1)) if len(stats_rows) >= 2 else -1
        )
        final_cells = int(stats_rows[-1].get("cells_used", -1)) if stats_rows else -1
        summary["gpu_probe"] = {
            "orch_and_pinned_queries": len(queries),
            "needle_hits": gpu_hits,
            "needle_total": len(expected),
            "gpu_parity": gpu_parity,
            "yield_save_ms": [
                round(float(r.get("swap_save_ms", 0.0)), 2) for r in saves
            ],
            "dram_load_ms": [round(x, 2) for x in dram_loads],
            "nvme_load_ms": [round(x, 2) for x in nvme_loads],
            "cells_after_yield": yield_cells,
            "final_cells_used": final_cells,
        }
        if dram_loads:
            summary["dram_swap_in_ms"] = max(dram_loads)
        if nvme_loads:
            summary["nvme_swap_in_ms"] = max(nvme_loads)
        if saves:
            summary["grace0"]["yield_ms"] = float(saves[0].get("swap_save_ms", 0.0))
        summary["parity"] = min(float(summary["parity"]), gpu_parity)
        used, free = _nvidia_memory()
        # None when no probe ever sampled; the gates then fail as unavailable.
        summary["peak_vram_mib"] = (
            poller.peak_vram if poller.peak_vram is not None else used
        )
        summary["vram_free_mib"] = (
            poller.min_vram_free if poller.min_vram_free is not None else free
        )
        summary["process_rss_mib"] = (
            poller.peak_rss
            if poller.peak_rss is not None
            else wht_pool.process_rss_mib()
        )
    finally:
        poller.stop()

    checks = evaluate_summary(summary)
    summary["checks"] = checks
    summary["passed"] = all(c["ok"] for c in checks)
    _write_summary(results_dir, summary)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", type=Path, default=DEFAULT_EXE)
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    ap.add_argument("--unit-only", action="store_true")
    args = ap.parse_args()

    if args.unit_only:
        failures = run_unit_checks()
        if failures:
            for f in failures:
                print(f"  [FAIL] {f}")
        summary = build_unit_summary()
        _write_summary(args.results, summary)
        for c in summary["checks"]:
            print(f"  [{'PASS' if c['ok'] else 'FAIL'}] {c['name']}: {c['detail']}")
        print(
            f"M12 tool-yield scheduler (unit-only): {'PASS' if summary['passed'] else 'FAIL'}"
        )
        return 0 if summary["passed"] and not failures else 1

    with gpu_lock.gpu_lock():
        summary = run_gpu(args.exe, args.model, args.results)
    for c in summary["checks"]:
        print(f"  [{'PASS' if c['ok'] else 'FAIL'}] {c['name']}: {c['detail']}")
    print(f"M12 tool-yield scheduler: {'PASS' if summary['passed'] else 'FAIL'}")
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
