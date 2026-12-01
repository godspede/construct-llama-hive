# SPDX-License-Identifier: Apache-2.0
"""CPU-only unit tests for the M4 shared Lamport-DAG Board_KV.

These tests never load the model and never touch the GPU: they pin the Lamport
clock, the causal DAG visibility, the channel ACL and leak rule, the virtual
position bands, and the benchmark gates.  Run with:

    python -m pytest tests/test_m4_board_unit.py -q
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hive import board as board_mod  # noqa: E402

_SPEC = importlib.util.spec_from_file_location(
    "verify_m4_board_kv", ROOT / "bench" / "verify_m4_board_kv.py"
)
assert _SPEC is not None and _SPEC.loader is not None
verify = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(verify)


def make_coord() -> board_mod.BoardCoordinator:
    c = board_mod.BoardCoordinator(
        n_workers=4,
        channels={
            "pub": [1, 2, 3, 4],
            "secret": [1],
            "ops": [1, 2],
        },
    )
    for w in (1, 2, 3, 4):
        c.subscribe(w, "pub")
    c.subscribe(1, "secret")
    c.subscribe(1, "ops")
    c.subscribe(2, "ops")
    return c


@pytest.mark.parametrize("node", [0, 1, 2, 3, 4])
def test_lamport_clock_is_strictly_monotonic(node):
    c = make_coord()
    a = c.tick(node)
    b = c.tick(node)
    assert b > a
    observed = c.observe(node, 100)
    assert observed >= 100
    assert c.tick(node) > observed


def test_post_lamport_strictly_after_observed_parents():
    c = make_coord()
    parent = c.post(1, "pub", "parent", 4)
    child = c.post(1, "pub", "child", 4, observes=[parent.post_id])
    assert child.lamport > parent.lamport
    assert child.parents == (parent.post_id,)
    assert child.encode_set == frozenset({"pub"})


def test_secret_post_cannot_be_delivered_to_unsubscribed_worker():
    c = make_coord()
    secret = c.post(1, "secret", "secret bytes", 8)
    ok, reason = c.check_delivery(secret, 2)
    assert not ok
    assert reason == "acl"
    assert not c.can_deliver(secret, 2)
    assert c.can_deliver(secret, 1)


def test_leak_rule_rejects_public_post_conditioned_on_secret():
    c = make_coord()
    secret = c.post(1, "secret", "secret bytes", 8)
    public = c.post(1, "pub", "derived", 8, observes=[secret.post_id])
    assert public.encode_set == frozenset({"secret", "pub"})
    ok, reason = c.check_delivery(public, 2)
    assert not ok
    assert "leak" in reason
    # Worker 2 is subscribed to pub but not to secret, so it is withheld even
    # though the post's own channel is public.
    report = c.deliver(2)
    assert public.post_id not in report.delivered
    assert report.reasons[public.post_id].endswith("leak")
    # Worker 1 can read both channels and receives the causal chain.
    assert c.can_deliver(public, 1)


def test_dag_visibility_requires_visible_ancestors():
    c = make_coord()
    secret = c.post(1, "secret", "s", 4)
    ops = c.post(1, "ops", "from secret", 4, observes=[secret.post_id])
    ok, reason = c.check_delivery(ops, 2)
    assert not ok
    # The ancestor's secret bytes are in the child's encode_set, so the leak
    # rule fires (and the causal walk confirms the same).
    assert reason in {"leak", "causal:acl"}
    assert not c.can_deliver(ops, 2)
    # Worker 2 has ops but not secret, so the secret ancestor blocks it.
    assert c.can_deliver(ops, 1)


def test_delivery_is_causal_and_incremental():
    c = make_coord()
    p0 = c.post(0, "pub", "zero", 4)
    p1 = c.post(1, "pub", "one", 4, observes=[p0.post_id])
    p2 = c.post(2, "pub", "two", 4, observes=[p1.post_id])
    expected = [p0.post_id, p1.post_id, p2.post_id]
    assert c.causal_order([p2.post_id, p0.post_id, p1.post_id]) == expected
    first = c.deliver(3)
    assert first.delivered == expected
    assert c.deliver(3).delivered == []
    p3 = c.post(3, "pub", "three", 4, observes=[p2.post_id])
    assert c.deliver(3).delivered == [p3.post_id]


def test_virtual_band_allocation_is_disjoint_and_reserved():
    band = board_mod.VirtualBand(
        start=board_mod.BOARD_POS_START,
        end=board_mod.BOARD_POS_END,
        reserve=board_mod.BOARD_POS_RESERVE,
    )
    a = band.allocate(10)
    b = band.allocate(20)
    assert a == (0, 10)
    assert b == (10, 30)
    assert b[0] >= a[1]
    assert band.next_pos == 30
    assert band.remaining == board_mod.BOARD_POS_END - board_mod.BOARD_POS_RESERVE - 30
    with pytest.raises(board_mod.BandError):
        band.allocate(band.remaining + 1)
    with pytest.raises(board_mod.BandError):
        board_mod.VirtualBand(start=0, end=10, reserve=10)


def test_private_band_starts_above_the_board():
    b0, b1 = board_mod.private_band(1, 123)
    assert b0 == board_mod.PRIVATE_POS_START
    assert b1 == board_mod.PRIVATE_POS_START + 123
    assert b0 >= board_mod.BOARD_POS_END
    with pytest.raises(board_mod.BandError):
        board_mod.private_band(0, 10)
    with pytest.raises(board_mod.BandError):
        board_mod.private_band(1, 0)


def test_post_positions_stay_in_the_board_band():
    c = make_coord()
    last = None
    for i in range(8):
        last = c.post(i % 2, "pub", f"message {i}", 7)
        assert last.b1 <= board_mod.BOARD_POS_END - board_mod.BOARD_POS_RESERVE
    assert c.board_tokens() == 8 * 7
    assert c.band_used() == 8 * 7


def test_acl_denies_posting_to_a_foreign_channel():
    c = make_coord()
    with pytest.raises(board_mod.BoardPermissionError):
        c.post(3, "ops", "not mine", 4)
    with pytest.raises(KeyError):
        c.post(1, "missing", "no such channel", 4)


GOOD = {
    "n_workers": 4,
    "private_kv_invalidated_tokens": 0,
    "board_kv_solve_rate": 1.0,
    "text_bus_solve_rate": 0.95,
    "board_kv_wall_ms": 1200.0,
    "text_bus_wall_ms": 4800.0,
    "reader_dist_ms_mean": 0.25,
    "peak_vram_mib": 20000,
}


def test_evaluate_summary_passes_and_fails_each_gate():
    checks = verify.evaluate_summary(GOOD)
    assert verify.all_passed(checks)
    assert {c["name"] for c in checks} == {
        "n_workers",
        "private_kv_invalidated_tokens",
        "board_kv_solve_rate_vs_text_bus",
        "board_kv_solve_rate",
        "board_kv_wall_ms",
        "reader_dist_ms_mean",
        "peak_vram_mib",
    }
    for key, value in [
        ("n_workers", 3),
        ("private_kv_invalidated_tokens", 1),
        ("board_kv_solve_rate", 0.89),
        ("text_bus_solve_rate", 1.01),
        ("board_kv_wall_ms", 5000.0),
        ("reader_dist_ms_mean", 5.0),
        ("peak_vram_mib", 22324),
    ]:
        bad = dict(GOOD)
        bad[key] = value
        assert not verify.all_passed(verify.evaluate_summary(bad)), key


def test_evaluate_summary_rejects_missing_or_bad_fields():
    bad = dict(GOOD)
    bad.pop("peak_vram_mib")
    assert not verify.all_passed(verify.evaluate_summary(bad))
    bad = dict(GOOD)
    bad["reader_dist_ms_mean"] = "fast"
    assert not verify.all_passed(verify.evaluate_summary(bad))


def test_merge_results_prefers_overrides_and_keeps_nested():
    board = {
        "n_workers": 4,
        "board_kv_solve_rate": 1.0,
        "peak_vram_mib": 1000,
        "reader_dist_ms_mean": 0.1,
    }
    text = {"solve_rate": 0.9, "peak_vram_mib": 900}
    merged = verify.merge_results(
        board, text, peak_vram_mib=2048, reader_dist_ms_mean=0.3
    )
    assert merged["peak_vram_mib"] == 2048
    assert merged["reader_dist_ms_mean"] == 0.3
    assert merged["board_kv"] is board
    assert merged["text_bus"] is text
    default = verify.merge_results(board, text)
    assert default["peak_vram_mib"] == 1000
    assert default["reader_dist_ms_mean"] == 0.1


def test_parse_output_skips_noise():
    assert verify.parse_output('log line\n{"mode": "board_kv", "n": 1}\n') == {
        "mode": "board_kv",
        "n": 1,
    }
    with pytest.raises(ValueError):
        verify.parse_output("no json here")


def test_unit_checks_pass():
    assert verify.run_unit_checks() == []
