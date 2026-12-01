# SPDX-License-Identifier: Apache-2.0
"""H2 phase 0: the section 8.3 verb-on-busy matrix, against a generating FakeEngine session."""

from __future__ import annotations

import pytest

from h2_support import ORCH, SCRIPT, Rig
from hive.serve import protocol as P

LONG = {"fakeScript": [f" w{i}" for i in range(40)]}

# (verb, variant) -> (method, params).  The "board.post" and "neuralese.send" rows
# belong to later phases; the fake answers unsupported_phase for them.
CALLS = {
    ("session.clone", "full"): ("session.clone", {"sessionId": "s1"}),
    ("session.clone", "atBlock"): (
        "session.clone",
        {"sessionId": "s1", "atBlock": "a"},
    ),
    ("session.resize", "grow"): ("session.resize", {"sessionId": "s1", "budget": 4096}),
    ("session.resize", "shrink"): (
        "session.resize",
        {"sessionId": "s1", "budget": 1024},
    ),
    ("session.append", ""): (
        "session.append",
        {"sessionId": "s1", "blocks": [{"text": "more"}]},
    ),
    ("session.splice", ""): (
        "session.splice",
        {"sessionId": "s1", "blockId": "a", "text": "x"},
    ),
    ("session.slice", ""): ("session.slice", {"sessionId": "s1", "atToken": 1}),
    ("kv.swap", "save"): ("kv.swap", {"sessionId": "s1", "to": "dram"}),
    ("kv.swap", "load"): ("kv.swap", {"sessionId": "s1", "from": "dram"}),
    ("tool.yield", ""): ("tool.yield", {"sessionId": "s1"}),
    ("implant.attach", ""): (
        "implant.attach",
        {"sessionId": "s1", "implant": {"id": "i"}},
    ),
    ("implant.detach", ""): ("implant.detach", {"sessionId": "s1", "implant": "i"}),
    ("session.drop", ""): ("session.drop", {"sessionId": "s1"}),
    ("session.generate", ""): ("session.generate", {"sessionId": "s1", "maxTokens": 1}),
    ("session.cancel", ""): ("session.cancel", {"sessionId": "s1"}),
}
LATER = {("board.post", ""), ("neuralese.send", "")}


def generating() -> Rig:
    rig = Rig()
    rig.hello(ORCH)
    rig.ok(
        "session.create",
        {
            "budget": 2048,
            "blocks": [
                {"id": "a", "text": "alpha one"},
                {"id": "b", "text": "beta two"},
            ],
        },
    )
    rig.send("session.generate", {"sessionId": "s1", "maxTokens": 30, "sampling": LONG})
    rig.engine.tick()
    assert rig.engine.sessions["s1"].state == "generating"
    return rig


def test_matrix_is_covered():
    assert set(CALLS) | LATER == set(P.BUSY_MATRIX)


@pytest.mark.parametrize("key", sorted(CALLS))
def test_matrix_row(key):
    rig = generating()
    method, params = CALLS[key]
    rid = rig.send(method, params)
    want = P.BUSY_MATRIX[key]
    if want == P.BUSY_REJECT:
        assert rig.reply(rid)["error"]["code"] == P.BUSY
    elif want == P.REJECT_STATE:
        assert rig.reply(rid)["error"]["code"] == P.BAD_STATE
    elif want == P.QUEUE:
        assert all(m.get("id") != rid for m in rig.msgs())  # held
        rig.run()
        assert "result" in rig.reply(rid)
    else:
        msg = rig.reply(rid)
        assert msg.get("error", {}).get("code") != P.BUSY, msg
        assert msg.get("error", {}).get("code") != P.BAD_STATE or key[0] == "kv.swap", (
            msg
        )


@pytest.mark.parametrize("key", sorted(LATER))
def test_later_phase_rows_declared_but_unsupported(key):
    rig = generating()
    err = rig.err(
        key[0],
        {"boardId": "b", "text": "t"}
        if key[0] == "board.post"
        else {"from": "s1", "to": "s1", "layer": 1, "span": [0, 1]},
    )
    assert err["code"] == P.UNSUPPORTED_PHASE


@pytest.mark.parametrize(
    "verb,params",
    [
        ("session.splice", {"sessionId": "s1", "blockId": "a", "text": "x"}),
        ("session.slice", {"sessionId": "s1", "atToken": 1}),
        ("session.clone", {"sessionId": "s1", "atBlock": "a"}),
        ("session.resize", {"sessionId": "s1", "budget": 1024}),
    ],
)
def test_on_busy_queue_runs_after_the_turn(verb, params):
    rig = generating()
    rid = rig.send(verb, {**params, "onBusy": "queue"})
    assert all(m.get("id") != rid for m in rig.msgs())
    rig.run()
    assert "result" in rig.reply(rid), rig.reply(rid)


def test_on_busy_interrupt_cancels_then_runs():
    rig = generating()
    res = rig.ok(
        "session.splice",
        {"sessionId": "s1", "blockId": "a", "text": "changed", "onBusy": "interrupt"},
    )
    assert res["blockId"] == "a"
    states = [e for e in rig.events("s1", "state")]
    assert states[-1]["state"] == "idle" and states[-1]["reason"] == "cancelled"


def test_tool_yield_while_generating_is_bad_state():
    rig = generating()
    err = rig.err("tool.yield", {"sessionId": "s1"})
    assert err["code"] == P.BAD_STATE


def test_idle_at_block_clone_is_full_clone_plus_rebuild():
    rig = Rig()
    rig.hello(ORCH)
    rig.ok(
        "session.create",
        {
            "budget": 2048,
            "blocks": [
                {"id": "a", "text": "alpha one"},
                {"id": "b", "text": "beta two three"},
            ],
        },
    )
    res = rig.ok("session.clone", {"sessionId": "s1", "atBlock": "a"})
    kept = [b["id"] for b in res["blocks"]]
    assert (
        kept == ["a"]
        and res["used"] < rig.ok("arena.status", {})["sessions"]["s1"]["used"]
    )
    assert res["sessionId"] != "s1"


def test_review_log_rule_idle_edit_before_cursor_is_allowed():
    rig = Rig()
    rig.hello(ORCH)
    rig.ok(
        "session.create",
        {
            "budget": 2048,
            "blocks": [{"id": "a", "text": "alpha"}, {"id": "b", "text": "beta"}],
        },
    )
    rig.send(
        "session.generate", {"sessionId": "s1", "maxTokens": 2, "sampling": SCRIPT}
    )
    rig.run()
    assert (
        rig.ok(
            "session.splice", {"sessionId": "s1", "blockId": "a", "text": "new text"}
        )["blockId"]
        == "a"
    )
