# SPDX-License-Identifier: Apache-2.0
"""H2 phase 0: firewall on append, quotas per tier, auth and ownership at the front."""

from __future__ import annotations

import pytest

from h2_support import ORCH, ORCH2, SCRIBE, SPECIALIST, WORKER, Rig
from hive import mcp_server as m
from hive.serve import protocol as P


def test_unauthenticated_connection_may_only_hello():
    rig = Rig(require=True)
    assert rig.err("session.create", {"budget": 64})["code"] == P.UNAUTHENTICATED
    assert rig.err("hello", {"token": "nope"})["code"] == P.UNAUTHENTICATED
    assert rig.err("hello", {})["code"] == P.UNAUTHENTICATED
    assert rig.hello(SCRIBE)["tier"] == "scribe"


def test_firewall_on_append_rejects_unseen_channel_and_changes_nothing():
    rig = Rig()
    rig.hello(ORCH)
    rig.ok(
        "session.create",
        {"budget": 256, "channel": "ada", "visibleChannels": ["public", "ada"]},
    )
    before = rig.ok("arena.status", {})["sessions"]["s1"]["used"]
    err = rig.err(
        "session.append",
        {"sessionId": "s1", "blocks": [{"text": "leak", "channel": "bob"}]},
    )
    assert err["code"] == P.LEAK_VIOLATION
    assert rig.ok("arena.status", {})["sessions"]["s1"]["used"] == before
    ok = rig.ok(
        "session.append",
        {"sessionId": "s1", "blocks": [{"text": "ok", "channel": "ada"}]},
    )
    assert ok["used"] > before


def test_firewall_on_create_and_splice():
    rig = Rig()
    rig.hello(ORCH)
    assert (
        rig.err(
            "session.create",
            {
                "budget": 256,
                "visibleChannels": ["public"],
                "blocks": [{"text": "x", "channel": "bob"}],
            },
        )["code"]
        == P.LEAK_VIOLATION
    )
    sid = rig.ok(
        "session.create",
        {
            "budget": 256,
            "visibleChannels": ["public"],
            "blocks": [{"id": "a", "text": "x"}],
        },
    )["sessionId"]
    assert (
        rig.err(
            "session.splice",
            {"sessionId": sid, "blockId": "a", "text": "y", "channel": "bob"},
        )["code"]
        == P.LEAK_VIOLATION
    )


def test_clone_cannot_widen_visibility():
    rig = Rig()
    rig.hello(ORCH)
    rig.ok("session.create", {"budget": 256, "visibleChannels": ["public"]})
    err = rig.err(
        "session.clone", {"sessionId": "s1", "visibleChannels": ["public", "bob"]}
    )
    assert err["code"] == P.QUOTA_DENIED and "channel_escalation" in err["message"]


@pytest.mark.parametrize("tier", ["scribe", "specialist", "worker", "orchestrator"])
def test_quota_per_tier(tier):
    token = {
        "scribe": SCRIBE,
        "specialist": SPECIALIST,
        "worker": WORKER,
        "orchestrator": ORCH,
    }[tier]
    quota = m.TIER_QUOTAS[tier]
    rig = Rig(n_seq_max=16)
    assert rig.hello(token)["tier"] == tier
    over = quota.max_session_cells + 32
    assert rig.err("session.create", {"budget": over})["code"] == P.QUOTA_DENIED
    first = rig.ok("session.create", {"budget": 64})
    assert first["sessionId"]
    creates = 1
    while creates < quota.max_sessions:
        rig.ok("session.create", {"budget": 64})
        creates += 1
    assert rig.err("session.create", {"budget": 64})["code"] == P.QUOTA_DENIED


def test_total_cells_quota_counts_all_sessions():
    quota = m.TIER_QUOTAS["specialist"]
    rig = Rig()
    rig.hello(SPECIALIST)
    rig.ok("session.create", {"budget": quota.max_session_cells})
    rig.ok(
        "session.create", {"budget": quota.max_total_cells - quota.max_session_cells}
    )
    # tier is out of session slots by now; free one and the total still binds
    rig.ok("session.drop", {"sessionId": "s2"})
    assert (
        rig.err(
            "session.create",
            {"budget": quota.max_total_cells - quota.max_session_cells + 32},
        )["code"]
        == P.QUOTA_DENIED
    )


def test_drop_frees_the_quota():
    rig = Rig()
    rig.hello(SCRIBE)
    rig.ok("session.create", {"budget": 64})
    assert rig.err("session.create", {"budget": 64})["code"] == P.QUOTA_DENIED
    rig.ok("session.drop", {"sessionId": "s1"})
    rig.ok("session.create", {"budget": 64})


def test_ownership_and_orchestrator_sees_all():
    rig = Rig()
    c1, o1 = rig.connection()
    c2, o2 = rig.connection()
    c3, o3 = rig.connection()
    rig.hello(WORKER, conn=c1, out=o1)
    rig.hello(SPECIALIST, conn=c2, out=o2)
    rig.hello(ORCH2, conn=c3, out=o3)
    sid = rig.ok("session.create", {"budget": 64}, conn=c1, out=o1)["sessionId"]
    assert rig.err("session.drop", {"sessionId": sid}, conn=c2, out=o2)["code"] in (
        P.NOT_FOUND,
        P.QUOTA_DENIED,
    )
    res = rig.ok(
        "session.append",
        {"sessionId": sid, "blocks": [{"text": "hi"}]},
        conn=c3,
        out=o3,
    )
    assert res["used"] > 0
