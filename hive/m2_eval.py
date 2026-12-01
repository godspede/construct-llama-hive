# SPDX-License-Identifier: Apache-2.0
"""M2 dynamic KV arena statistical gates and deterministic CPU self-checks."""

from __future__ import annotations

import json
import math
import random
from typing import Any, Iterable, Sequence

from hive.arena import (
    Block,
    KvArena,
    LeakError,
    TokenRef,
    View,
    parse_engine_output,
    resize_plan,
    slice_plan,
    splice_plan,
    visible,
)

SCHEMA = "m2_kv_arena/v1"

REQUIRED_CATEGORIES = (
    "system_prompt_swap",
    "tool_schema_slide",
    "middle_turn_drop",
    "splice_r64",
    "clone_3way",
    "multi_session_layout",
)

LIMITS: dict[str, Any] = {
    "min_queries": 50,
    "min_parity": 0.98,
    "max_degradation": 0.02,
    "max_warm_ttft_ms": 1000.0,
    "min_swap_tokens": 100000,
    "min_layout_tokens": 510000,
    "min_layout_slots": 4,
    "seam_r": 64,
    "max_encode_leaks": 0,
}


# ---------------------------------------------------------------------------------------------
# statistics
# ---------------------------------------------------------------------------------------------
def wilson_interval(
    k: int, n: int, z: float = 1.959963984540054
) -> tuple[float, float]:
    """Two-sided Wilson score interval for a binomial proportion."""
    if n <= 0:
        return 0.0, 1.0
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def _quantile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def paired_bootstrap(
    diffs: Sequence[float],
    n_boot: int = 2000,
    seed: int = 20261128,
) -> tuple[float, float, float]:
    """Paired bootstrap 95% interval of the mean degradation (control - reuse)."""
    vals = [float(x) for x in diffs]
    if not vals:
        raise ValueError("paired_bootstrap needs at least one difference")
    rng = random.Random(int(seed))
    n = len(vals)
    means: list[float] = []
    for _ in range(max(1, int(n_boot))):
        means.append(sum(rng.choices(vals, k=n)) / n)
    means.sort()
    return _quantile(means, 0.025), _quantile(means, 0.975), sum(vals) / n


def parity_stats(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Summarise per-query exact-match records.

    Each record needs a boolean ``ok`` (the KV-reuse path matched the full-prefill
    control) and a ``category``.  Control defines correctness, so the paired
    degradation indicator is ``0`` on a match and ``1`` otherwise.
    """
    rows = list(records)
    n = len(rows)
    if not n:
        raise ValueError("parity_stats needs at least one record")
    k = sum(1 for r in rows if r.get("ok"))
    parity = k / n
    low, high = wilson_interval(k, n)
    diffs = [0.0 if r.get("ok") else 1.0 for r in rows]
    boot_low, boot_high, boot_mean = paired_bootstrap(diffs)
    by_cat: dict[str, dict[str, Any]] = {}
    for r in rows:
        cat = str(r.get("category", "unknown"))
        c = by_cat.setdefault(cat, {"n": 0, "matches": 0})
        c["n"] += 1
        c["matches"] += 1 if r.get("ok") else 0
    for c in by_cat.values():
        c["parity"] = (c["matches"] / c["n"]) if c["n"] else 0.0
    return {
        "n_queries": n,
        "matches": k,
        "parity": parity,
        "parity_ci_low": low,
        "parity_ci_high": high,
        "degradation_mean": boot_mean,
        "degradation_ci_low": boot_low,
        "degradation_ci_high": boot_high,
        "categories": sorted(by_cat),
        "by_category": by_cat,
    }


# ---------------------------------------------------------------------------------------------
# gates
# ---------------------------------------------------------------------------------------------
def evaluate_summary(
    summary: dict[str, Any], limits: dict[str, Any] | None = None
) -> list[dict[str, Any]]:
    lim = dict(LIMITS if limits is None else limits)
    checks: list[dict[str, Any]] = []

    def add(name: str, ok: bool, detail: str) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    def as_int(key: str, default: int = -1) -> int:
        try:
            return int(summary.get(key, default))
        except (TypeError, ValueError):
            add(f"{key}_valid", False, f"{key}={summary.get(key)!r} is not an integer")
            return default

    def as_float(key: str, default: float = -1.0) -> float:
        try:
            return float(summary.get(key, default))
        except (TypeError, ValueError):
            add(f"{key}_valid", False, f"{key}={summary.get(key)!r} is not a number")
            return default

    n_q = as_int("n_queries")
    add("n_queries", n_q >= int(lim["min_queries"]), f"{n_q} >= {lim['min_queries']}")

    parity = as_float("parity")
    add(
        "parity",
        parity >= float(lim["min_parity"]),
        f"{parity:.4f} >= {lim['min_parity']}",
    )

    deg_hi = as_float("degradation_ci_high", 1.0)
    add(
        "degradation_ci",
        deg_hi <= float(lim["max_degradation"]),
        f"paired-bootstrap upper {deg_hi:.4f} <= {lim['max_degradation']}",
    )

    cats = set(summary.get("categories") or [])
    missing = [c for c in REQUIRED_CATEGORIES if c not in cats]
    add(
        "categories",
        not missing,
        "all required categories present" if not missing else f"missing {missing}",
    )

    swap_n = as_int("swap_tokens")
    add(
        "swap_tokens",
        swap_n >= int(lim["min_swap_tokens"]),
        f"{swap_n} >= {lim['min_swap_tokens']}",
    )

    ttft = as_float("warm_ttft_ms")
    add(
        "warm_ttft_ms",
        ttft <= float(lim["max_warm_ttft_ms"]),
        f"{ttft:.1f} ms <= {lim['max_warm_ttft_ms']} ms",
    )

    layout_n = as_int("layout_tokens")
    add(
        "layout_tokens",
        layout_n >= int(lim["min_layout_tokens"]),
        f"{layout_n} >= {lim['min_layout_tokens']}",
    )

    layout_slots = as_int("layout_slots")
    add(
        "layout_slots",
        layout_slots >= int(lim["min_layout_slots"]),
        f"{layout_slots} >= {lim['min_layout_slots']}",
    )

    add(
        "layout_ok",
        summary.get("layout_ok") is True,
        f"{summary.get('layout_ok')!r} is True",
    )

    add(
        "swap_ok", summary.get("swap_ok") is True, f"{summary.get('swap_ok')!r} is True"
    )

    leaks = as_int("encode_leaks", 1)
    add("encode_leaks", leaks == int(lim["max_encode_leaks"]), f"{leaks} == 0")

    seam = as_int("seam_r")
    add("seam_r", seam == int(lim["seam_r"]), f"{seam} == {lim['seam_r']}")

    failed = as_int("ops_failed", 1)
    add("ops_failed", failed == 0, f"{failed} == 0")
    return checks


def all_passed(checks: Iterable[dict[str, Any]]) -> bool:
    return all(bool(c.get("ok")) for c in checks)


# ---------------------------------------------------------------------------------------------
# CPU self-checks
# ---------------------------------------------------------------------------------------------
GOOD_SUMMARY: dict[str, Any] = {
    "n_queries": 58,
    "parity": 1.0,
    "degradation_ci_high": 0.0,
    "categories": list(REQUIRED_CATEGORIES),
    "swap_tokens": 100000,
    "warm_ttft_ms": 420.0,
    "layout_tokens": 510000,
    "layout_slots": 4,
    "layout_ok": True,
    "swap_ok": True,
    "encode_leaks": 0,
    "seam_r": 64,
    "ops_failed": 0,
}


def run_unit_checks() -> list[str]:
    failures: list[str] = []

    p = slice_plan(100, 10, 20)
    if p != {
        "new_total": 90,
        "tail": 10,
        "dropped": 10,
        "redecode_tokens": 80,
        "needs_scratch": True,
        "clears_all": False,
    }:
        failures.append(f"slice_plan middle = {p}")
    p0 = slice_plan(100, 0, 10)
    if p0["new_total"] != 90 or p0["needs_scratch"] or not p0["clears_all"]:
        failures.append(f"slice_plan head = {p0}")

    r = resize_plan(1000, 500)
    if (r["after"], r["head"], r["tail"], r["drop_p0"], r["drop_p1"]) != (
        500,
        250,
        250,
        250,
        750,
    ):
        failures.append(f"resize_plan = {r}")
    if resize_plan(100, 200)["compacted"]:
        failures.append("resize_plan shrank below cap")

    s = splice_plan([10, 20, 30])
    if (
        s["offsets"] != [0, 10, 30, 60]
        or s["repair"] != [0, 20, 30]
        or s["total"] != 60
    ):
        failures.append(f"splice_plan small = {s}")
    s2 = splice_plan([1000, 200])
    if s2["tail_start"] != 176 or s2["tail_tokens"] != 1024 or s2["repair"] != [0, 64]:
        failures.append(f"splice_plan tail = {s2}")

    sys_block = Block("sys", (1, 2, 3))
    body = Block("body", (4, 5), frozenset({TokenRef("sys", 0)}))
    if len(body.encode_set()) != 3:
        failures.append("encode_set did not include deps")
    good = View("good")
    good.add(sys_block)
    good.add(body)
    if good.leaks():
        failures.append(f"sound view reported leaks: {good.leaks()}")
    bad = View("bad")
    bad.add(body)
    if not bad.leaks():
        failures.append("missing dependency was not flagged")
    try:
        bad.check()
        failures.append("bad view did not raise")
    except LeakError:
        pass
    partial = View("partial")
    partial.add(sys_block, 1, 3)
    if not partial.leaks():
        failures.append("partial block visibility was not flagged")
    derived = body.derived("body2", 0, 2, deps=frozenset({TokenRef("sys", 0)}))
    fixed = View("fixed")
    fixed.add(sys_block)
    fixed.add(derived)
    if fixed.leaks():
        failures.append(f"re-encoded view leaks: {fixed.leaks()}")
    if visible(good) != good.visible():
        failures.append("visible() disagrees with View.visible()")

    arena = KvArena("model.gguf", exe="kv_arena_cli.exe", n_seq_max=4, scratch_seq=3)
    arena.create(0, list(range(100)), block_id="b0")
    arena.slice(0, 10, 20)
    if arena.session(0).tokens != list(range(10)) + list(range(20, 100)):
        failures.append("manager slice token mirror is wrong")
    arena.check(0)
    arena.splice(1, [(0, 0, 5), (0, 50, 60)], R=64)
    if len(arena.session(1).tokens) != 15:
        failures.append("manager splice token mirror is wrong")
    arena.check(1)
    arena.clone(1, 2)
    if arena.session(2).tokens != arena.session(1).tokens:
        failures.append("manager clone token mirror is wrong")
    arena.check(2)
    arena.resize(0, 30)
    if len(arena.session(0).tokens) != 30:
        failures.append("manager resize did not compact to cap")
    arena.check(0)
    arena.query(0, 2, control=True)
    try:
        arena.create(3, [1, 2, 3])
        failures.append("reserved scratch seq was accepted")
    except ValueError:
        pass
    json.loads(arena.to_jsonl().splitlines()[0])
    if len(arena.plan()) != len(arena.ops):
        failures.append("arena plan and ops differ")
    cmd = arena.command("script.jsonl", "results.jsonl", exe="e.exe")
    if "--n-seq-max" not in cmd or "--out" not in cmd:
        failures.append(f"arena command is incomplete: {cmd}")

    checks = evaluate_summary(GOOD_SUMMARY)
    if not all_passed(checks):
        failures.append("a passing summary was rejected: " + json.dumps(checks))
    mutations = [
        ("n_queries", 49),
        ("parity", 0.97),
        ("degradation_ci_high", 0.03),
        ("categories", list(REQUIRED_CATEGORIES[:-1])),
        ("swap_tokens", 99999),
        ("warm_ttft_ms", 1001.0),
        ("layout_tokens", 509999),
        ("layout_slots", 3),
        ("layout_ok", False),
        ("swap_ok", False),
        ("encode_leaks", 1),
        ("seam_r", 32),
        ("ops_failed", 1),
    ]
    for key, value in mutations:
        bad = dict(GOOD_SUMMARY)
        bad[key] = value
        if all_passed(evaluate_summary(bad)):
            failures.append(f"gate for {key}={value!r} did not fail")

    lo, hi = wilson_interval(10, 10)
    if not (0.70 < lo < 0.80 and 0.99 < hi <= 1.0):
        failures.append(f"wilson 10/10 = {(lo, hi)}")
    lo0, hi0 = wilson_interval(0, 10)
    if not (lo0 == 0.0 and 0.25 < hi0 < 0.30):
        failures.append(f"wilson 0/10 = {(lo0, hi0)}")

    b0 = paired_bootstrap([0.0] * 20)
    if b0 != (0.0, 0.0, 0.0):
        failures.append(f"zero-difference bootstrap = {b0}")
    b1 = paired_bootstrap([0.0, 0.0, 1.0], n_boot=500, seed=7)
    if b1 != paired_bootstrap([0.0, 0.0, 1.0], n_boot=500, seed=7):
        failures.append("bootstrap is not deterministic for a fixed seed")
    if not (0.0 <= b1[0] <= b1[2] <= b1[1] <= 1.0):
        failures.append(f"bootstrap interval is malformed: {b1}")

    stats = parity_stats(
        [
            {"ok": True, "category": "a"},
            {"ok": True, "category": "a"},
            {"ok": False, "category": "b"},
        ]
    )
    if stats["n_queries"] != 3 or stats["matches"] != 2:
        failures.append(f"parity_stats counts = {stats}")
    if abs(stats["parity"] - 2 / 3) > 1e-12:
        failures.append(f"parity_stats parity = {stats['parity']}")

    if parse_engine_output('log\n{"schema": "m2_kv_arena/v1"}\n') != {"schema": SCHEMA}:
        failures.append("parse_engine_output did not skip noise")
    try:
        parse_engine_output("no json")
        failures.append("parse_engine_output accepted noise")
    except ValueError:
        pass

    return failures
