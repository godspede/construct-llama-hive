# SPDX-License-Identifier: Apache-2.0
"""CPU-only unit tests for the M2 dynamic KV arena.

These never load the model and never touch the GPU: they pin the position
arithmetic, the slice/splice/compact plans, the block/view encode-set leak
invariant, the Python manager's token mirrors, and the proof gates.  Run with:

    python -m pytest tests/test_m2_arena_unit.py -q
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hive.arena import (  # noqa: E402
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

from hive.m2_eval import (  # noqa: E402
    all_passed,
    evaluate_summary,
    GOOD_SUMMARY,
    paired_bootstrap,
    parity_stats,
    REQUIRED_CATEGORIES,
    run_unit_checks,
    wilson_interval,
)  # noqa: E402

_SPEC = importlib.util.spec_from_file_location(
    "verify_m2_kv_arena", ROOT / "bench" / "verify_m2_kv_arena.py"
)
assert _SPEC is not None and _SPEC.loader is not None
verify = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(verify)


# ---------------------------------------------------------------------------------------------
# position arithmetic
# ---------------------------------------------------------------------------------------------
def test_slice_plan_middle_and_head():
    mid = slice_plan(100, 10, 20)
    assert mid == {
        "new_total": 90,
        "tail": 10,
        "dropped": 10,
        "redecode_tokens": 80,
        "needs_scratch": True,
        "clears_all": False,
    }
    head = slice_plan(100, 0, 10)
    assert head["new_total"] == 90
    assert head["redecode_tokens"] == 90
    assert head["needs_scratch"] is False
    assert head["clears_all"] is True
    tail = slice_plan(100, 90, 100)
    assert tail["new_total"] == 90
    assert tail["redecode_tokens"] == 0


@pytest.mark.parametrize("n,p0,p1", [(10, -1, 5), (10, 5, 4), (10, 0, 11)])
def test_slice_plan_rejects_bad_spans(n, p0, p1):
    with pytest.raises(ValueError):
        slice_plan(n, p0, p1)


def test_resize_plan_keeps_head_and_tail():
    p = resize_plan(1000, 500)
    assert (p["after"], p["head"], p["tail"]) == (500, 250, 250)
    assert (p["drop_p0"], p["drop_p1"]) == (250, 750)
    assert p["compacted"] is True
    assert resize_plan(100, 200)["compacted"] is False
    empty = resize_plan(100, 0)
    assert empty["after"] == 0 and empty["drop_p1"] == 100


def test_splice_plan_offsets_seams_and_tail():
    small = splice_plan([10, 20, 30])
    assert small["offsets"] == [0, 10, 30, 60]
    assert small["repair"] == [0, 20, 30]
    assert small["total"] == 60
    assert small["tail_start"] == 0
    assert small["tail_tokens"] == 60

    large = splice_plan([1000, 200])
    assert large["offsets"] == [0, 1000, 1200]
    assert large["repair"] == [0, 64]
    assert large["tail_start"] == 176
    assert large["tail_tokens"] == 1024


# ---------------------------------------------------------------------------------------------
# encode-set / view leak invariant
# ---------------------------------------------------------------------------------------------
def test_encode_set_includes_own_tokens_and_deps():
    sys_block = Block("sys", (1, 2, 3))
    body = Block("body", (4, 5), frozenset({TokenRef("sys", 0)}))
    assert sys_block.encode_set() == {
        TokenRef("sys", 0),
        TokenRef("sys", 1),
        TokenRef("sys", 2),
    }
    assert body.encode_set() == {
        TokenRef("body", 0),
        TokenRef("body", 1),
        TokenRef("sys", 0),
    }


def test_view_with_dependency_visible_is_sound():
    sys_block = Block("sys", (1, 2, 3))
    body = Block("body", (4, 5), frozenset({TokenRef("sys", 2)}))
    v = View("sound")
    v.add(sys_block)
    v.add(body)
    assert v.leaks() == []
    assert visible(v) == v.visible()
    v.check()


def test_view_missing_dependency_leaks():
    body = Block("body", (4, 5), frozenset({TokenRef("sys", 0)}))
    v = View("missing")
    v.add(body)
    leaks = v.leaks()
    assert leaks == [("body", (TokenRef("sys", 0),))]
    with pytest.raises(LeakError):
        v.check()


def test_partial_block_is_a_leak_until_reencoded():
    block = Block("b", (1, 2, 3, 4))
    partial = View("partial")
    partial.add(block, 1, 3)
    assert partial.leaks() == [("b", (TokenRef("b", 0), TokenRef("b", 3)))]
    fixed = View("fixed")
    fixed.add(block.derived("b2", 1, 3))
    assert fixed.leaks() == []


def test_view_remove_reports_removed_tokens():
    block = Block("b", (1, 2, 3, 4))
    v = View()
    v.add(block)
    removed = v.remove("b", 1, 3)
    assert removed == 2
    assert v.visible() == {TokenRef("b", 0), TokenRef("b", 3)}


# ---------------------------------------------------------------------------------------------
# Python manager
# ---------------------------------------------------------------------------------------------
def _arena() -> KvArena:
    return KvArena("model.gguf", exe="kv_arena_cli.exe", n_seq_max=4, scratch_seq=3)


def test_manager_create_slice_tracks_tokens_and_blocks():
    arena = _arena()
    arena.create(0, list(range(100)), block_id="b0")
    arena.slice(0, 10, 20)
    assert arena.session(0).tokens == list(range(10)) + list(range(20, 100))
    arena.check(0)
    assert [op["op"] for op in arena.ops] == ["create", "slice"]
    assert arena.ops[-1] == {"op": "slice", "seq": 0, "p0": 10, "p1": 20}


def test_manager_system_prompt_slice_plan():
    arena = _arena()
    system = list(range(320))
    body = list(range(320, 1820))
    arena.create(0, system + body)
    plan = slice_plan(len(arena.session(0).tokens), 0, len(system))
    arena.slice(0, 0, len(system))
    assert arena.session(0).tokens == body
    assert plan["clears_all"] and plan["new_total"] == len(body)
    arena.check(0)


def test_manager_tool_schema_and_middle_turn_drop():
    arena = _arena()
    system = list(range(200))
    schema = list(range(200, 900))
    body = list(range(900, 2100))
    arena.create(0, system + schema + body)
    arena.slice(0, len(system), len(system) + len(schema))
    assert arena.session(0).tokens == system + body
    arena.check(0)

    arena.create(0, list(range(1000)))
    arena.slice(0, 100, 400)
    assert arena.session(0).tokens == list(range(100)) + list(range(400, 1000))
    arena.check(0)


def test_manager_splice_clone_resize():
    arena = _arena()
    arena.create(0, list(range(100)), block_id="b0")
    arena.splice(1, [(0, 0, 5), (0, 50, 60)], R=64)
    assert arena.session(1).tokens == list(range(5)) + list(range(50, 60))
    arena.check(1)

    arena.clone(1, 2)
    assert arena.session(2).tokens == arena.session(1).tokens
    arena.check(2)

    arena.resize(0, 30)
    assert len(arena.session(0).tokens) == 30
    arena.check(0)
    assert arena.session(0).cap == 30

    arena.query(0, 2, control=True)
    assert arena.ops[-1] == {"op": "query", "seq": 0, "n": 2, "control": True}


def test_manager_rejects_reserved_scratch_and_unknown_seq():
    arena = _arena()
    with pytest.raises(ValueError):
        arena.create(3, [1, 2, 3])
    with pytest.raises(KeyError):
        arena.append(2, [1])
    with pytest.raises(ValueError):
        KvArena("m", n_seq_max=1)


def test_manager_command_and_jsonl():
    arena = _arena()
    arena.create(0, [1, 2, 3])
    arena.query(0, 1)
    cmd = arena.command("script.jsonl", "results.jsonl", exe="e.exe")
    assert cmd[0] == "e.exe"
    assert "--n-seq-max" in cmd and "4" in cmd
    assert "--out" in cmd and "results.jsonl" in cmd
    lines = arena.to_jsonl().splitlines()
    assert len(lines) == len(arena.ops)
    assert json.loads(lines[0])["op"] == "create"
    assert arena.plan() == arena.ops


# ---------------------------------------------------------------------------------------------
# statistics and gates
# ---------------------------------------------------------------------------------------------
def test_wilson_interval_bounds():
    lo, hi = wilson_interval(10, 10)
    assert 0.70 < lo < 0.80
    assert 0.99 < hi <= 1.0
    lo0, hi0 = wilson_interval(0, 10)
    assert lo0 == 0.0
    assert 0.25 < hi0 < 0.30
    lo5, hi5 = wilson_interval(5, 10)
    assert lo5 < 0.5 < hi5
    assert wilson_interval(0, 0) == (0.0, 1.0)


def test_paired_bootstrap_is_deterministic_and_bounded():
    zero = paired_bootstrap([0.0] * 20)
    assert zero == (0.0, 0.0, 0.0)
    a = paired_bootstrap([0.0, 0.0, 1.0], n_boot=500, seed=7)
    b = paired_bootstrap([0.0, 0.0, 1.0], n_boot=500, seed=7)
    assert a == b
    assert 0.0 <= a[0] <= a[2] <= a[1] <= 1.0


def test_parity_stats():
    stats = parity_stats(
        [
            {"ok": True, "category": "a"},
            {"ok": True, "category": "a"},
            {"ok": False, "category": "b"},
        ]
    )
    assert stats["n_queries"] == 3
    assert stats["matches"] == 2
    assert abs(stats["parity"] - 2 / 3) < 1e-12
    assert stats["by_category"]["a"]["parity"] == 1.0
    assert stats["by_category"]["b"]["parity"] == 0.0
    assert 0.0 <= stats["parity_ci_low"] <= stats["parity_ci_high"] <= 1.0


def test_collect_query_records_pairs_categories_and_failures():
    ops = [
        {"op": "create"},
        {"op": "query", "control": True},
        {"op": "query", "control": True},
        {"op": "query", "control": False},
    ]
    results = [
        {"op": "create", "ok": True},
        {"op": "query", "ok": True, "control": {"match": True}, "top1": 1},
        {"op": "query", "ok": True, "control": {"match": False}, "top1": 2},
        {"op": "query", "ok": True, "n_generated": 1},
    ]
    records = verify.collect_query_records(ops, results, ["a", "b"])
    assert [(r["category"], r["ok"]) for r in records] == [("a", True), ("b", False)]
    assert records[0]["result"]["top1"] == 1


def test_evaluate_summary_passes_and_each_gate_fails():
    good = dict(GOOD_SUMMARY)
    checks = evaluate_summary(good)
    assert all_passed(checks)
    names = {c["name"] for c in checks}
    for required in (
        "n_queries",
        "parity",
        "degradation_ci",
        "categories",
        "swap_tokens",
        "warm_ttft_ms",
        "layout_tokens",
        "layout_slots",
        "layout_ok",
        "swap_ok",
        "encode_leaks",
        "seam_r",
        "ops_failed",
    ):
        assert required in names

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
        bad = dict(good)
        bad[key] = value
        assert not all_passed(evaluate_summary(bad)), key


def test_parse_engine_output():
    assert parse_engine_output('log\n{"schema": "m2_kv_arena/v1"}\n') == {
        "schema": "m2_kv_arena/v1"
    }
    with pytest.raises(ValueError):
        parse_engine_output("no json")


def test_unit_checks_pass():
    assert run_unit_checks() == []


def test_ram_lru_cache_evicts_least_recently_used_first():
    from hive.arena import RamLruCache

    cache = RamLruCache(cap_mib=3)
    mib = 1024 * 1024
    for k in "abc":
        cache.put(k, mib)
    cache.get("a")  # recency: b, c, a
    cache.put("d", mib)  # evicts b
    assert set(cache.entries) == {"c", "a", "d"}
    cache.put("c", mib)  # re-put refreshes: a, d, c
    cache.put("e", mib)  # evicts a
    assert set(cache.entries) == {"d", "c", "e"}
    assert cache.evictions == 2
