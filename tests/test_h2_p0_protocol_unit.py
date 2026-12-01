# SPDX-License-Identifier: Apache-2.0
"""H2 phase 0: schema round-trip against the golden transcripts, replay, and block arithmetic."""

from __future__ import annotations

import json

import pytest

from h2_support import GOLDEN, Rig, engine_scenario, record, scenarios
from hive.serve import protocol as P
from hive.serve.blocks import (
    BlockError,
    BlockTable,
    align_up,
    budget_is_aligned,
    budget_warning,
    rebuild_cost,
)
from hive.serve.fake_engine import FakeEngine

NAMES = ["native_scene", "native_busy", "native_policy", "engine_session"]


def rows(name):
    return [
        json.loads(x)
        for x in (GOLDEN / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()
    ]


@pytest.mark.parametrize("name", NAMES)
def test_golden_lines_round_trip_byte_identical(name):
    text = (GOLDEN / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()
    for line in text:
        row = json.loads(line)
        assert P.encode(row) == line
        if "msg" in row:
            msg = P.decode(P.encode(row["msg"]))
            assert msg == row["msg"]
            try:
                P.check_message(msg, engine=(name == "engine_session"))
            except (
                P.ProtocolError
            ) as exc:  # the goldens carry a few deliberately bad requests
                assert exc.code in (P.METHOD_NOT_FOUND, P.INVALID_PARAMS), msg


@pytest.mark.parametrize("name", NAMES)
def test_golden_replay_matches(name):
    steps = engine_scenario() if name == "engine_session" else scenarios()[name]
    fresh = record(steps, "engine" if name == "engine_session" else "front")
    assert fresh == rows(name)


def test_every_verb_has_a_phase_and_hello_lists_them():
    assert {v.phase for v in P.VERBS.values()} <= set(range(7))
    assert {
        "hello",
        "session.create",
        "board.post",
        "neuralese.send",
        "monitor.tee",
    } <= set(P.VERBS)
    rig = Rig()
    res = rig.hello(None)
    assert res["protocol"] == "hive-native/0"
    assert set(res["verbs"]) < set(
        P.VERBS
    )  # only what the engine supports in its phase
    assert {"session.create", "session.generate", "kv.swap"} <= set(res["verbs"])
    assert "board.post" not in res["verbs"]


def test_decode_rejects_bad_frames():
    for bad in ["not json", "[]", '{"jsonrpc":"1.0","id":1,"method":"x"}']:
        with pytest.raises(P.ProtocolError):
            P.decode(bad)


def test_unknown_param_and_missing_param():
    with pytest.raises(P.ProtocolError):
        P.validate_params("session.append", {"sessionId": "s1"})
    with pytest.raises(P.ProtocolError):
        P.validate_params("session.drop", {"sessionId": "s1", "bogus": 1})


def test_engine_protocol_adds_three_methods():
    assert {"engine.hello", "engine.sessions", "engine.ping"} <= set(P.ENGINE_METHODS)
    eng = FakeEngine()
    out: list[str] = []
    c = eng.attach(out.append)
    c.send(P.encode(P.request("engine.ping", {}, 1)))
    assert json.loads(out[-1])["result"] == {"pong": True}


# ----------------------------------------------------------------- blocks


def test_align_and_budget():
    assert [align_up(n) for n in (0, 1, 32, 33, 1000)] == [0, 32, 32, 64, 1024]
    assert (
        budget_is_aligned(64) and not budget_is_aligned(65) and not budget_is_aligned(0)
    )
    assert not budget_warning(90, 100) and budget_warning(91, 100)
    with pytest.raises(ValueError):
        align_up(-1)


def test_rebuild_cost():
    assert rebuild_cost(0, 0) == 0
    assert rebuild_cost(10, 100) == 10 + 90  # seam clipped at position 0
    assert rebuild_cost(500, 600) == P.SEAM + 100
    assert rebuild_cost(100, 10_000) == P.SEAM + P.WINDOW  # tail capped at W
    with pytest.raises(ValueError):
        rebuild_cost(5, 4)


def test_block_table_edits_keep_tiling():
    t = BlockTable()
    t.append("a", "system", 4)
    t.append("b", "user", 6)
    t.append("c", "assistant", 3)
    assert t.cursor == 13 and t.is_tiled()
    assert t.replace("b", 2) == 4 and t.get("c").span == [6, 9] and t.is_tiled()
    t.insert("a", "x", "user", 5, after=True)
    assert (
        [b.id for b in t.blocks] == ["a", "x", "b", "c"]
        and t.is_tiled()
        and t.cursor == 14
    )
    t.insert("a", "w", "user", 1, after=False)
    assert t.blocks[0].id == "w" and t.get("a").start == 1 and t.is_tiled()
    with pytest.raises(BlockError):
        t.append("a", "user", 1)
    with pytest.raises(BlockError):
        t.index("zz")


def test_block_table_cuts():
    t = BlockTable()
    for i, n in enumerate((4, 6, 3)):
        t.append(f"b{i}", "user", n)
    u = t.copy()
    assert u.cut_at_block("b1", inclusive=True) == 10 and [b.id for b in u.blocks] == [
        "b0",
        "b1",
    ]
    u = t.copy()
    assert u.cut_at_block("b1", inclusive=False) == 4
    assert t.cut_position("b1", True) == 10 and t.cut_position("b1", False) == 4
    u = t.copy()
    assert u.cut_at_token(7) == 7 and u.get("b1").span == [4, 7] and len(u.blocks) == 2
    with pytest.raises(BlockError):
        t.copy().cut_at_token(99)
    assert t.cursor == 13  # copies are independent
