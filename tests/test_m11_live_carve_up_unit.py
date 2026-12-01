# SPDX-License-Identifier: Apache-2.0
"""CPU-only unit tests for the M11 live heterogeneous carve-up and specialists.

They cover the exact specialist cell table, the elastic counting allocator
(open/append/slice/resize/clone/drop/defrag with seq-id recycling), the pure
stats/defrag contracts shared with the engine, the ``latent_scribe`` prefix-pin
slice-compaction math and the M11 gate evaluator.  No model is loaded and no GPU
is touched.  Run with:

    python -m pytest tests/test_m11_live_carve_up_unit.py -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT, ROOT / "bench"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from hive import arena, carve_up, specialists  # noqa: E402
import verify_m11_live_carve_up as m11  # noqa: E402


# ---------------------------------------------------------------------------------------------
# Exact specialist recipes
# ---------------------------------------------------------------------------------------------
def test_m11_specialist_table_exact_cells():
    assert specialists.SPECIALIST_CELLS == {
        "latent_scribe": 4096,
        "intent_router": 16000,
        "diff_auditor": 32000,
        "log_surgeon": 64000,
        "worker": 160000,
        "orchestrator": 240000,
    }
    assert specialists.SPECIALIST_TOTAL == 516096
    assert specialists.ARENA_HEADROOM == 8192
    assert carve_up.ARENA_CELLS == 524288
    assert all(
        c % carve_up.CELL_ALIGN == 0 for c in specialists.SPECIALIST_CELLS.values()
    )
    assert specialists.SPECIALIST_ORDER == tuple(specialists.SPECIALIST_CELLS)


def test_m11_specialist_table_validation():
    table = specialists.validate_specialist_table()
    assert table["budgets"] == specialists.SPECIALIST_CELLS
    assert table["total"] == 516096
    assert table["capacity"] == carve_up.ARENA_CELLS
    assert table["headroom"] == 8192
    assert table["all_aligned"] is True


def test_m11_carve_budgets_rejects_bad_cells():
    with pytest.raises(ValueError, match="aligned"):
        carve_up.carve_budgets({"x": 4002})
    with pytest.raises(ValueError, match="below"):
        carve_up.carve_budgets({"x": 1984})
    with pytest.raises(ValueError, match="exceeds"):
        carve_up.carve_budgets({"x": carve_up.MAX_BUDGET_TOKENS + 32})
    with pytest.raises(carve_up.ArenaOOM):
        carve_up.carve_budgets(
            {"a": 262144, "b": 262144}, capacity_cells=carve_up.ARENA_CELLS - 32
        )


def test_m11_single_sequence_grows_to_256k_budget_then_counting_oom():
    alloc = carve_up.ElasticArenaAllocator(carve_up.ARENA_CELLS, n_seq_max=4)
    sid = alloc.open(
        seq_id=0,
        budget=specialists.SPECIALIST_CELLS["orchestrator"],
        tokens=specialists.SPECIALIST_CELLS["orchestrator"],
    )
    assert alloc.get(sid).budget == 240000
    alloc.append(sid, 22144)  # grow live into the 256k+ tier
    assert alloc.get(sid).tokens == alloc.get(sid).budget == 262144
    assert alloc.get(sid).budget == carve_up.MAX_BUDGET_TOKENS
    other = alloc.open(seq_id=1, budget=262016)
    alloc.append(other, 262016)
    assert alloc.get(other).budget == 262016
    assert alloc.cells_used == 524160
    alloc.assert_no_leaks()
    # One more cell beyond 2 * 256k cannot fit the counting arena no matter its size.
    with pytest.raises(carve_up.ArenaOOM):
        alloc.open(seq_id=2, budget=carve_up.MIN_BUDGET_TOKENS)


# ---------------------------------------------------------------------------------------------
# Elastic counting allocator
# ---------------------------------------------------------------------------------------------
def test_m11_allocator_open_append_slice_resize_contract():
    alloc = carve_up.ElasticArenaAllocator(carve_up.ARENA_CELLS, n_seq_max=4)
    sid = alloc.open(seq_id=0, budget=4096, tokens=4096)
    a = alloc.get(sid)
    assert (a.tokens, a.budget, a.pos_min, a.pos_max) == (4096, 4096, 0, 4095)
    assert a.cells == 4096
    alloc.append(sid, 64)
    a = alloc.get(sid)
    assert (a.tokens, a.budget, a.pos_max) == (4160, 4160, 4159)
    alloc.slice(sid, 1024, 4096, keep_budget=True)
    a = alloc.get(sid)
    assert (a.tokens, a.pos_min, a.pos_max) == (1088, 0, 1087)
    assert a.cells == 4160  # keep_budget keeps the carved region
    alloc.slice(sid, 320, 480, keep_budget=False)
    # The freed tail returns to the arena; the budget floor is the 2048-cell minimum.
    assert alloc.get(sid).tokens == 928
    assert alloc.get(sid).cells == 2048
    assert alloc.cells_used == alloc.get(sid).cells == alloc.get(sid).budget
    alloc.resize(sid, 2048)
    a = alloc.get(sid)
    assert (a.tokens, a.budget, a.pos_min, a.pos_max) == (928, 2048, 0, 927)
    alloc.resize(sid, 0)
    a = alloc.get(sid)
    assert (a.tokens, a.pos_min, a.pos_max) == (0, -1, -1)


def test_m11_allocator_clone_is_zero_copy_then_copy_on_write():
    alloc = carve_up.ElasticArenaAllocator(carve_up.ARENA_CELLS, n_seq_max=4)
    src = alloc.open(seq_id=0, budget=4096, tokens=4096)
    dst = alloc.clone(src)
    assert dst == 1
    assert alloc.get(dst).region is alloc.get(src).region
    assert alloc.get(dst).region.refs == 2
    assert alloc.leaked_cells() == 0
    alloc.append(dst, 32)  # COW: the fork splits into two physical regions
    assert alloc.get(dst).region is not alloc.get(src).region
    assert alloc.get(src).region.refs == 1
    assert alloc.get(dst).tokens == 4128 > alloc.get(src).tokens
    alloc.drop(src)
    assert alloc.get(dst).region.refs == 1
    alloc.drop(dst)
    assert alloc.leaked_cells() == 0
    assert alloc.cells_used == 0


def test_m11_allocator_recycles_ids_after_clean_drop():
    alloc = carve_up.ElasticArenaAllocator(carve_up.ARENA_CELLS, n_seq_max=4)
    sid = alloc.open(seq_id=0, budget=2048, tokens=2048)
    assert alloc.append(sid, 500).tokens == 2548
    result = alloc.drop(sid)
    assert result == {"seq": 0, "tokens": 0, "pos_min": -1}
    assert alloc.active_ids == []
    new_sid = alloc.open(tokens=1)
    assert new_sid == sid  # most recently dropped id is reused
    assert alloc.get(new_sid).pos_min == 0
    assert alloc.scratch_seq == 3
    with pytest.raises(ValueError, match="scratch"):
        alloc.open(seq_id=3, tokens=1)
    with pytest.raises(ValueError, match="scratch"):
        alloc.drop(3)


def test_m11_allocator_refuses_recycle_without_invariant():
    alloc = carve_up.ElasticArenaAllocator(carve_up.ARENA_CELLS, n_seq_max=4)
    sid = alloc.open(seq_id=0, budget=2048, tokens=2048)
    alloc.drop(sid)
    alloc._recycled[sid] = {"pos_min": 7, "tokens": 5}
    with pytest.raises(carve_up.ArenaInvariantError, match="pos_min"):
        alloc.open(tokens=1)


def test_m11_allocator_oom_never_overcommits_cells():
    alloc = carve_up.ElasticArenaAllocator(65536, n_seq_max=8)
    alloc.open(seq_id=0, budget=32768, tokens=32768)
    alloc.open(seq_id=1, budget=32768, tokens=32768)
    assert alloc.cells_free == 0
    with pytest.raises(carve_up.ArenaOOM):
        alloc.open(seq_id=2, budget=2048, tokens=2048)
    alloc.drop(1)
    assert alloc.cells_free == 32768
    alloc.open(seq_id=2, budget=32768, tokens=32768)
    with pytest.raises(carve_up.ArenaOOM):
        alloc.append(2, 1)


def test_m11_allocator_stats_and_assert_no_leaks():
    alloc = carve_up.ElasticArenaAllocator(carve_up.ARENA_CELLS, n_seq_max=4)
    alloc.open(seq_id=0, budget=2048, tokens=2048)
    alloc.open(seq_id=1, budget=4096, tokens=2048)
    stats = alloc.stats()
    assert stats["active_seq_ids"] == [0, 1]
    assert stats["cells_used"] == 6144
    assert stats["cells_free"] == carve_up.ARENA_CELLS - 6144
    assert stats["swa_slots_used"] == 2 * carve_up.SWA_WINDOW
    assert stats["leaked_cells"] == 0
    assert stats["ram_stats"]["pageable_entries"] is True
    assert stats["scratch_seq"] == 3
    assert stats["seqs"]["1"]["budget_cells"] == 4096
    alloc.assert_no_leaks()
    alloc.drop(0)
    alloc.drop(1)
    assert alloc.cells_used == 0
    alloc.assert_no_leaks()


def test_m11_allocator_defrag_preserves_cells_and_contents():
    alloc = carve_up.ElasticArenaAllocator(carve_up.ARENA_CELLS, n_seq_max=4)
    alloc.open(seq_id=0, budget=2048, tokens=2048)
    alloc.open(seq_id=2, budget=8192, tokens=2048)
    used = alloc.cells_used
    snap = alloc.defrag()
    assert snap["cells_before"] == snap["cells_after"] == used
    assert snap["leaked_cells"] == 0
    assert snap["snapshot_keys"] == {0: "ram://__defrag_0", 2: "ram://__defrag_2"}
    assert snap["generation"] >= 1
    assert snap["moved_cells"] >= 0
    plan = carve_up.defrag_plan(
        alloc.active_ids, {s: alloc.get(s).tokens for s in alloc.active_ids}
    )
    assert plan["order"] == [0, 2]
    assert plan["aligned_boundaries"] == {0: 2048, 2: 2048}
    alloc.assert_no_leaks()


# ---------------------------------------------------------------------------------------------
# Pure stats / defrag contracts shared with the engine
# ---------------------------------------------------------------------------------------------
def test_m11_arena_stats_contract():
    sessions = {
        0: {"tokens": 2048, "pos_min": 0, "pos_max": 2047, "budget_cells": 2048},
        2: {"tokens": 2048, "pos_min": 0, "pos_max": 2063, "budget_cells": 8192},
    }
    stats = carve_up.arena_stats_from_sessions(
        sessions, capacity_cells=carve_up.ARENA_CELLS, scratch_seq=3
    )
    assert stats["active_seq_ids"] == [0, 2]
    assert stats["cells_used"] == 10240
    assert stats["cells_free"] == carve_up.ARENA_CELLS - 10240
    assert stats["swa_slots_used"] == 2048
    assert stats["leaked_cells"] == 16  # pos span [0, 2063] exceeds 2048 tokens
    assert stats["capacity_cells"] == carve_up.ARENA_CELLS
    with pytest.raises(carve_up.ArenaInvariantError):
        carve_up.arena_stats_from_sessions(
            {0: {"tokens": 16, "pos_min": -1, "pos_max": -1, "budget_cells": 2048}}
        )


def test_m11_defrag_plan_pure():
    plan = carve_up.defrag_plan([2, 0, 1], {0: 2050, 1: 4096, 2: 8}, align=32)
    assert plan["order"] == [0, 1, 2]
    assert plan["snapshot_keys"] == {
        0: "ram://__defrag_0",
        1: "ram://__defrag_1",
        2: "ram://__defrag_2",
    }
    assert plan["aligned_boundaries"] == {0: 2048, 1: 4096, 2: 0}
    assert plan["total_tokens"] == 2050 + 4096 + 8
    assert plan["align"] == 32


def test_m11_align_helpers():
    assert carve_up.align_up(0) == 0
    assert carve_up.align_up(1) == 32
    assert carve_up.align_up(2048) == 2048
    assert carve_up.align_down(2050) == 2048
    assert carve_up.align_down(-5) == 0
    assert carve_up.is_cell_aligned(512) and not carve_up.is_cell_aligned(513)


# ---------------------------------------------------------------------------------------------
# Python manager mirror (hive.arena)
# ---------------------------------------------------------------------------------------------
def _manager() -> arena.KvArena:
    return arena.KvArena(
        "model.gguf", exe="kv_arena_cli.exe", n_seq_max=4, scratch_seq=3
    )


def test_m11_manager_budget_ops_and_stats_mirror():
    a = _manager()
    a.create(0, list(range(2048)), budget=4096)
    a.append(0, list(range(32)))
    assert a.ops[0]["budget"] == 4096
    s = a.session(0)
    assert s.budget == 4096
    assert s.pos_min == 0 and s.pos_max == 2079 == len(s.tokens) - 1
    stats = a.model_arena_stats()
    assert stats["active_seq_ids"] == [0]
    assert stats["seqs"]["0"]["budget_cells"] == 4096
    assert stats["seqs"]["0"]["pos_max"] == 2079
    assert stats["leaked_cells"] == 0
    a.append(0, list(range(4096)))  # over-budget append grows the carved budget
    assert a.session(0).budget == carve_up.align_up(6176) == 6176
    assert a.model_arena_stats()["seqs"]["0"]["budget_cells"] == 6176


def test_m11_manager_resize_clone_drop_mirror():
    a = _manager()
    a.create(0, list(range(6000)), budget=6144)
    a.resize(0, 2048)
    assert a.session(0).budget == 2048
    a.clone(0, 1)
    assert a.session(1).budget == 2048
    dr = a.drop(0)
    assert dr["pos_min"] == -1
    assert 0 not in a.sessions
    with pytest.raises(ValueError, match="scratch"):
        a.create(3, [1])


def test_m11_manager_arena_stats_and_defrag_ops():
    a = _manager()
    a.create(0, [1, 2, 3], budget=2048)
    stats_op = a.arena_stats()
    assert stats_op["op"] == "arena_stats"
    defrag_op = a.defrag()
    assert defrag_op["op"] == "defrag" and defrag_op["align"] == 32
    assert a.defrag()["op"] == "defrag"
    plan = a.defrag_plan()
    assert plan["order"] == [0]
    assert plan["snapshot_keys"] == {0: "ram://__defrag_0"}
    with pytest.raises(ValueError):
        a.defrag(align=0)


# ---------------------------------------------------------------------------------------------
# latent_scribe: prefix-pin + slice compaction
# ---------------------------------------------------------------------------------------------
def test_m11_scribe_prefix_pin_and_admission():
    pin = specialists.scribe_prefix_pin(512, 32)
    assert pin == {"p": 512, "h": 32, "pk": 544}
    with pytest.raises(ValueError):
        specialists.scribe_prefix_pin(513)
    with pytest.raises(ValueError):
        specialists.scribe_prefix_pin(512, 33)
    with pytest.raises(ValueError):
        specialists.scribe_prefix_pin(512, 3)
    amax = specialists.scribe_admission(4096)
    assert amax["pk"] == 544 and amax["admission_min"] == 1599
    assert amax["a_max"] == 2497 and amax["admissible"] is True
    fallback = specialists.scribe_admission(2048)
    assert fallback["a_max"] == 449 and fallback["admissible"] is True
    assert specialists.scribe_admission(2048, w=2048)["admissible"] is False


def test_m11_scribe_trigger_split_and_plan():
    assert specialists.scribe_trigger(4096, 1, budget=4096) is True
    assert specialists.scribe_trigger(3072, 1024, budget=4096) is False
    assert specialists.split_append(6000, 2497) == [2497, 2497, 1006]
    assert specialists.split_append(1, 2497) == [1]
    with pytest.raises(ValueError):
        specialists.split_append(10, 0)
    plan = specialists.scribe_slice_plan(4096, a_next=32)
    assert plan["trigger"] is True and plan["needs_compaction"] is True
    assert int(plan["drop"]) % 32 == 0
    assert 1024 <= int(plan["tail"]) <= 1055
    assert plan["seq_add_ops"] == 0
    assert plan["pos_min"] == 0 and plan["pos_max"] == int(plan["t_prime"]) - 1
    assert plan["write_ahead_to"] == int(plan["pk"]) + int(plan["drop"])
    assert plan["drop_p0"] == 544 and plan["drop_p1"] == 544 + int(plan["drop"])
    assert plan["redecode_tokens"] == int(plan["t_prime"]) - 544
    assert plan["ubatch_chunks"] == -(
        -int(plan["redecode_tokens"]) // int(plan["n_ubatch"])
    )


def test_m11_scribe_plan_no_trigger_and_short_seq():
    plan = specialists.scribe_slice_plan(1000, a_next=100)
    assert plan["trigger"] is False and plan["drop"] == 0
    assert plan["needs_compaction"] is False and plan["t_prime"] == 1000
    with pytest.raises(ValueError):
        specialists.scribe_slice_plan(543, a_next=10)  # sequence shorter than pk


def test_m11_scribe_needles_and_markov():
    needles = specialists.scribe_needles(512, 544, 640)
    assert 0 <= needles["implant_pos"] < 512
    assert 544 <= needles["negative_pos"] < 544 + 640
    with pytest.raises(ValueError):
        specialists.scribe_needles(512, 544, 16)  # negative needle needs a full drop
    verdict = specialists.scribe_needle_verdict(
        "OBSIDIAN-7", "GHOST", "the key is OBSIDIAN-7"
    )
    assert verdict["implant_pass"] is True and verdict["negative_fail"] is True
    assert specialists.scribe_needle_verdict("A", "B", "B here")["ok"] is False
    assert specialists.markov_invariant(5e-4) and not specialists.markov_invariant(1e-3)


def test_m11_scribe_multicycle_simulation():
    sim = specialists.simulate_scribe_cycles(
        [3000] * 6, budget=specialists.SCRIBE_BUDGET
    )
    s = sim.summary()
    assert s["compaction_cycles"] >= 2
    assert s["failed_cycles"] == 0
    assert s["leaked_cells"] == 0 and s["seq_add_ops"] == 0
    assert s["pos_min"] == 0 and s["pos_max"] == s["tokens_after"] - 1
    assert 0 < s["tokens_after"] <= specialists.SCRIBE_BUDGET
    assert s["implant_pass"] is True and s["negative_fail"] is True
    assert s["kl_ok"] is True
    for cycle in sim.cycles:
        assert 0 < cycle.tokens_after <= specialists.SCRIBE_BUDGET
        assert int(cycle.plan["drop"]) % 32 == 0


def test_m11_scribe_2k_fallback_budget():
    sim = specialists.simulate_scribe_cycles(
        [400] * 12, budget=specialists.SCRIBE_FALLBACK_BUDGET
    )
    s = sim.summary()
    assert s["budget"] == 2048 and s["failed_cycles"] == 0
    assert s["compaction_cycles"] >= 1
    admission = specialists.scribe_admission(specialists.SCRIBE_FALLBACK_BUDGET)
    assert admission["a_max"] == specialists.SCRIBE_FALLBACK_AMAX


# ---------------------------------------------------------------------------------------------
# Bench gate evaluator + deterministic churn
# ----------------------------------------------------------------------------------------------
def test_m11_unit_summary_passes_all_gates():
    summary = m11.build_unit_summary()
    assert summary["mode"] == "unit"
    assert summary["simultaneous_resident"] is True
    assert int(summary["resident_cells"]) == 516096
    assert int(summary["out_of_window_tokens"]) >= 1350
    assert int(summary["micro_sessions"]) >= 12
    assert int(summary["churn_cycles"]) >= 60
    assert summary["zero_after_drop"] is True
    failed = [c for c in summary["checks"] if not c["ok"]]
    assert summary["passed"] is True, failed


def test_m11_gate_evaluator_flags_regressions():
    base = m11.build_unit_summary()

    def failed(**overrides) -> set[str]:
        summary = dict(base)
        summary.pop("checks", None)
        summary.pop("passed", None)
        summary.update(overrides)
        return {c["name"] for c in m11.evaluate_summary(summary) if not c["ok"]}

    assert "leaked_cells" in failed(leaked_cells=5)
    assert "failed_ops" in failed(failed_ops=1)
    assert "oom_count" in failed(oom_count=1)
    assert "parity" in failed(parity=0.9)
    assert "specialist_parity" in failed(specialist_parity=0.5)
    assert "out_of_window_tokens" in failed(out_of_window_tokens=1023)
    assert "micro_sessions" in failed(micro_sessions=11)
    assert "churn_cycles" in failed(churn_cycles=59)
    assert "simultaneous_resident" in failed(simultaneous_resident=False)
    assert "resident_cells" in failed(resident_cells=516095)
    assert "cells_partition" in failed(cells_used=1, cells_free=1)
    assert "seq_add_ops" in failed(seq_add_ops=3)
    assert "specialist_total" in failed(specialist_total=516095)
    assert "specialist_headroom" in failed(headroom=4096)
    assert "scribe_compaction" in failed(
        scribe={"pos_min": 1, "pos_max": 9, "leaked_cells": 2}
    )
    assert "cold_moe_configs" in failed(
        cold_moe_configs=[
            {"cold_moe_layers": 12, "n_seq_max": 9, "vram_ok": False},
        ]
    )


def test_m11_churn_exercise_zero_leak_and_all_ops():
    churn = m11._exercise_churn(cycles=96)
    assert churn["micro_sessions"] >= 12
    assert churn["churn_cycles"] == 96
    assert churn["op_kinds"] == 6
    assert churn["failed_ops"] == 0
    assert churn["oom_count"] == 0
    assert churn["leaked_cells"] == 0
    assert churn["final_zero"] is True
    assert churn["final_cells_used"] == 0


def test_m11_limits_and_gpu_deferral():
    assert m11.LIMITS["max_peak_vram_mib"] == 22500
    assert m11.LIMITS["min_vram_free_mib"] == 2048
    assert m11.LIMITS["max_process_rss_mib"] == 12288
    assert m11.LIMITS["cold_moe_configs"] == [(12, 9), (14, 14)]
    assert m11.LIMITS["min_churn_cycles"] == 60
    assert m11.LIMITS["min_micro_sessions"] == 12
    summary = {
        "mode": "unit",
        "peak_vram_mib": 1 << 30,
        "vram_free_mib": -1,
        "process_rss_mib": 1 << 30,
    }
    names_ok = {c["name"]: c["ok"] for c in m11.evaluate_summary(summary)}
    assert names_ok["peak_vram_mib"] is True
    assert names_ok["vram_free_mib"] is True
    assert names_ok["process_rss_mib"] is True


# ---------------------------------------------------------------------------------------------
# Engine mirror contracts (constexpr and helpers in kv_arena.hpp read as text)
# ----------------------------------------------------------------------------------------------
def test_m11_engine_header_mirrors_python_constants():
    header = (ROOT / "src" / "kv_arena" / "kv_arena.hpp").read_text(encoding="utf-8")
    assert "constexpr int kArenaCells       = 524288;" in header
    assert "constexpr int kCellAlign       = 32;" in header
    assert "constexpr int kMinBudgetTokens = 2048;" in header
    assert "0xaf143cd8u" in (ROOT / "src" / "kv_arena" / "kv_arena_cli.cpp").read_text(
        encoding="utf-8"
    )
