# SPDX-License-Identifier: Apache-2.0
"""CPU-only unit tests for the M13 per-token capability quotas.

They pin the four capability tiers, transport-bound identity, quota narrowing,
the atomic check order (session -> total -> count -> pin -> arena), ownership
and channel isolation, the elastic resident gate, swap namespaces and telemetry
filtering.  No model is loaded and no GPU is touched.  Run with::

    python -m pytest tests/test_m13_elastic_mcp_unit.py -q
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hive import mcp_server as m  # noqa: E402

ORCH = "test-token-orchestrator"
ORCH2 = "test-token-orchestrator-2"
ORCH3 = "test-token-orchestrator-3"
SCRIBE = "test-token-scribe"
SPECIALIST = "test-token-specialist"
WORKER = "test-token-worker"

TOKENS = {
    ORCH: "orchestrator",
    ORCH2: "orchestrator",
    ORCH3: "orchestrator",
    SCRIBE: "scribe",
    SPECIALIST: "specialist",
    WORKER: "worker",
}


def make_state(*, elastic: bool = False, require: bool = False):
    policy = m.TokenQuotaPolicy(
        dict(TOKENS), default_tier="scribe", require_token=require
    )
    return m.HiveState(live_engine=False, policy=policy, elastic=elastic)


def call(state, name, token=None, **arguments):
    return state.call_tool(name, arguments, transport_token=token)


def test_tier_table_is_exact():
    expected = {
        "scribe": (8192, 8192, 1, False, 0),
        "specialist": (32768, 65536, 2, False, 0),
        "worker": (163840, 163840, 2, False, 0),
        "orchestrator": (262144, 524288, 8, True, 131072),
    }
    for tier, values in expected.items():
        quota = m.TIER_QUOTAS[tier]
        assert (
            quota.max_session_cells,
            quota.max_total_cells,
            quota.max_sessions,
            quota.allow_pinned_vram,
            quota.max_pinned_cells,
        ) == values
    assert m.GLOBAL_PINNED_CEILING == 262144


def test_token_ids_are_hashed_and_never_raw():
    record = m.token_id_for("a-very-secret-token")
    assert len(record) == 12
    assert "secret" not in record
    policy = m.TokenQuotaPolicy({SCRIBE: "scribe"})
    assert policy.lookup(SCRIBE) == (m.token_id_for(SCRIBE), "scribe")
    assert policy.lookup("wrong") is None
    assert policy.lookup(None) is None
    assert policy.configured() is True
    assert m.TokenQuotaPolicy().configured() is False


def test_per_call_token_only_narrows():
    state = make_state()
    narrowed = call(
        state,
        "hive_create_session",
        ORCH,
        session_id="narrowed",
        max_tokens=240000,
        auth_token=SCRIBE,
    )
    assert narrowed["accepted"] is False
    assert narrowed["reason"].startswith("session_cap_exceeded")
    elevated = call(
        state,
        "hive_create_session",
        SCRIBE,
        session_id="elevated",
        max_tokens=4096,
        auth_token=ORCH,
    )
    assert elevated["accepted"] is False
    assert elevated["reason"].startswith("token_escalation")


def test_unauthenticated_default_and_required():
    open_state = make_state(require=False)
    default = call(
        open_state, "hive_create_session", None, session_id="anon", max_tokens=4096
    )
    assert default["accepted"] is True
    assert default["tier"] == "scribe"
    locked = make_state(require=True)
    denied = call(
        locked, "hive_create_session", None, session_id="anon", max_tokens=4096
    )
    assert denied["accepted"] is False
    assert denied["reason"].startswith("unauthenticated")
    invalid = call(
        locked, "hive_create_session", "not-a-token", session_id="anon", max_tokens=1
    )
    assert invalid["accepted"] is False
    assert invalid["reason"].startswith("invalid_token")


def test_exactly_fifteen_tools():
    assert len(m.TOOL_SPECS) == 15
    assert len(set(m.TOOL_NAMES)) == 15
    for name in (
        "hive_tool_yield",
        "hive_tool_resume",
        "hive_pin_vram",
        "hive_arena_status",
    ):
        assert name in m.TOOL_NAMES


def test_scribe_caps_session_total_count_and_pin():
    state = make_state()
    too_big = call(
        state, "hive_create_session", SCRIBE, session_id="big", max_tokens=240000
    )
    assert too_big["accepted"] is False
    assert too_big["reason"].startswith("session_cap_exceeded")
    assert "big" not in state.sessions

    made = call(state, "hive_create_session", SCRIBE, session_id="s0", max_tokens=4096)
    assert made["accepted"] is True
    resized = call(
        state, "hive_resize_session", SCRIBE, session_id="s0", new_max_tokens=9000
    )
    assert resized["accepted"] is False
    assert resized["reason"].startswith("session_cap_exceeded")
    assert state.sessions["s0"].max_tokens == 4096

    second = call(
        state, "hive_create_session", SCRIBE, session_id="s1", max_tokens=4096
    )
    assert second["accepted"] is False
    assert second["reason"].startswith("session_count_exceeded")
    fork = call(
        state,
        "hive_clone_session",
        SCRIBE,
        source_session_id="s0",
        new_session_id="fork",
    )
    assert fork["accepted"] is False
    assert fork["reason"].startswith("session_count_exceeded")
    assert "fork" not in state.sessions

    pin = call(state, "hive_pin_vram", SCRIBE, session_id="s0", pinned=True)
    assert pin["accepted"] is False
    assert pin["reason"].startswith("pinned_vram_denied")
    assert state.sessions["s0"].pinned_vram is False


def test_specialist_caps():
    state = make_state()
    assert (
        call(
            state, "hive_create_session", SPECIALIST, session_id="a", max_tokens=32769
        )["accepted"]
        is False
    )
    assert (
        call(
            state, "hive_create_session", SPECIALIST, session_id="a", max_tokens=32768
        )["accepted"]
        is True
    )
    assert (
        call(
            state, "hive_create_session", SPECIALIST, session_id="b", max_tokens=32768
        )["accepted"]
        is True
    )
    third = call(state, "hive_create_session", SPECIALIST, session_id="c", max_tokens=1)
    assert third["accepted"] is False
    assert third["reason"].startswith("total_cap_exceeded")


def test_worker_caps():
    state = make_state()
    assert (
        call(state, "hive_create_session", WORKER, session_id="a", max_tokens=163841)[
            "accepted"
        ]
        is False
    )
    assert (
        call(state, "hive_create_session", WORKER, session_id="a", max_tokens=163840)[
            "accepted"
        ]
        is True
    )
    second = call(state, "hive_create_session", WORKER, session_id="b", max_tokens=1)
    assert second["accepted"] is False
    assert second["reason"].startswith("total_cap_exceeded")


def test_orchestrator_pin_quota_and_global_ceiling():
    state = make_state()
    assert (
        call(state, "hive_create_session", ORCH, session_id="p0", max_tokens=131072)[
            "accepted"
        ]
        is True
    )
    assert (
        call(state, "hive_pin_vram", ORCH, session_id="p0", pinned=True)["accepted"]
        is True
    )
    assert state._pinned_total() == 131072

    assert (
        call(state, "hive_create_session", ORCH2, session_id="p1", max_tokens=131072)[
            "accepted"
        ]
        is True
    )
    assert (
        call(state, "hive_pin_vram", ORCH2, session_id="p1", pinned=True)["accepted"]
        is True
    )
    assert state._pinned_total() == 262144

    assert (
        call(state, "hive_create_session", ORCH3, session_id="p2", max_tokens=131072)[
            "accepted"
        ]
        is True
    )
    over_global = call(state, "hive_pin_vram", ORCH3, session_id="p2", pinned=True)
    assert over_global["accepted"] is False
    assert over_global["reason"].startswith("pinned_vram_denied")
    assert state._pinned_total() == 262144

    wide_state = make_state()
    assert (
        call(
            wide_state,
            "hive_create_session",
            ORCH,
            session_id="huge",
            max_tokens=262144,
        )["accepted"]
        is True
    )
    too_wide = call(wide_state, "hive_pin_vram", ORCH, session_id="huge", pinned=True)
    assert too_wide["accepted"] is False
    assert "per-token max_pinned_cells" in too_wide["reason"]


def test_ownership_across_tokens():
    state = make_state()
    assert (
        call(state, "hive_create_session", ORCH, session_id="owned", max_tokens=4096)[
            "accepted"
        ]
        is True
    )
    assert (
        call(state, "hive_create_session", ORCH2, session_id="other", max_tokens=4096)[
            "accepted"
        ]
        is True
    )

    attempts = [
        ("hive_resize_session", {"session_id": "owned", "new_max_tokens": 4096}),
        ("hive_clone_session", {"source_session_id": "owned", "new_session_id": "x"}),
        ("hive_tool_yield", {"session_id": "owned"}),
        ("hive_tool_resume", {"session_id": "owned"}),
        ("hive_pin_vram", {"session_id": "owned", "pinned": True}),
        (
            "hive_post_board",
            {"sender_session_id": "owned", "channel": "public", "content": "x"},
        ),
        (
            "hive_send_neuralese",
            {
                "sender_session_id": "owned",
                "receiver_session_id": "other",
                "channel": "public",
            },
        ),
    ]
    for name, args in attempts:
        result = call(state, name, ORCH2, **args)
        assert result["accepted"] is False, (name, result)
        assert result["reason"].startswith("token_not_owner"), (name, result)


def test_channel_escalation_rejected():
    state = make_state()
    call(
        state,
        "hive_create_session",
        ORCH,
        session_id="parent",
        max_tokens=4096,
        visible_channels=["public"],
    )
    spawn = call(
        state,
        "hive_single_shot_tool",
        ORCH,
        session_id="parent",
        schema_name="spawn_session_or_reject",
        prompt="child",
        implant={"max_tokens": 1024, "visible_channels": ["public", "secret"]},
    )
    assert spawn["accepted"] is False
    assert spawn["reason"].startswith("token_channel_escalation")
    clone = call(
        state,
        "hive_clone_session",
        ORCH,
        source_session_id="parent",
        new_session_id="child",
        visible_channels=["public", "secret"],
    )
    assert clone["accepted"] is False
    assert clone["reason"].startswith("token_channel_escalation")
    assert "child" not in state.sessions


def test_swap_namespace_and_owner(tmp_path, monkeypatch):
    arena = tmp_path / "arena"
    monkeypatch.setenv("HIVE_SCRATCH_DIR", str(arena))
    state = make_state()
    call(state, "hive_create_session", ORCH, session_id="a", max_tokens=1024)
    call(state, "hive_create_session", ORCH2, session_id="b", max_tokens=1024)
    token_dir = arena / state.sessions["a"].owner_token_id

    good = token_dir / "a.ikv"
    saved = call(
        state, "hive_swap_kv", ORCH, session_id="a", action="save", ikv_path=str(good)
    )
    assert saved["accepted"] is True, saved
    assert good.exists()

    outside = arena / state.sessions["b"].owner_token_id / "b.ikv"
    denied_namespace = call(
        state,
        "hive_swap_kv",
        ORCH,
        session_id="a",
        action="save",
        ikv_path=str(outside),
    )
    assert denied_namespace["accepted"] is False
    assert denied_namespace["reason"].startswith("token_not_owner")

    cross = call(
        state, "hive_swap_kv", ORCH2, session_id="b", action="load", ikv_path=str(good)
    )
    assert cross["accepted"] is False
    assert cross["reason"].startswith("token_not_owner")

    loaded = call(
        state, "hive_swap_kv", ORCH, session_id="a", action="load", ikv_path=str(good)
    )
    assert loaded["accepted"] is True


def test_telemetry_isolation():
    state = make_state()
    call(state, "hive_create_session", ORCH, session_id="orch", max_tokens=2048)
    call(state, "hive_create_session", SCRIBE, session_id="scribe", max_tokens=1024)
    call(
        state,
        "hive_send_neuralese",
        ORCH,
        sender_session_id="orch",
        receiver_session_id="orch",
        channel="public",
        k_vectors=1,
    )
    call(
        state,
        "hive_send_neuralese",
        SCRIBE,
        sender_session_id="scribe",
        receiver_session_id="scribe",
        channel="public",
        k_vectors=1,
    )

    scribe_view = call(state, "hive_arena_status", SCRIBE)
    assert list(scribe_view["token_usage"]) == [state.sessions["scribe"].owner_token_id]
    assert state.sessions["orch"].owner_token_id not in scribe_view["token_usage"]

    orch_view = call(state, "hive_arena_status", ORCH)
    assert len(orch_view["token_usage"]) >= 2

    scribe_posts = call(state, "hive_monitor_inspect", SCRIBE, limit=10)
    assert scribe_posts["found"] is True
    assert scribe_posts["count"] == 1
    orch_posts = call(state, "hive_monitor_inspect", ORCH, limit=10)
    assert orch_posts["count"] >= 2


def test_elastic_yield_resume_and_resident_gate():
    state = make_state(elastic=True)
    for token, sid in ((ORCH, "o1"), (ORCH2, "o2"), (ORCH3, "o3")):
        assert (
            call(
                state, "hive_create_session", token, session_id=sid, max_tokens=240000
            )["accepted"]
            is True
        )
        yielded = call(
            state, "hive_tool_yield", token, session_id=sid, tool_call_id=f"{sid}-call"
        )
        assert yielded["accepted"] is True
        assert yielded["resident"] is False and yielded["quota_retained"] is True
    status = call(state, "hive_arena_status", ORCH)
    assert status["elastic"] is True
    assert status["resident_cells"] == 0
    assert status["arena"]["committed"] == 720000

    assert call(state, "hive_tool_resume", ORCH, session_id="o1")["accepted"] is True
    assert call(state, "hive_tool_resume", ORCH2, session_id="o2")["accepted"] is True
    blocked = call(state, "hive_tool_resume", ORCH3, session_id="o3")
    assert blocked["accepted"] is False
    assert blocked["reason"].startswith("arena_budget_exceeded")
    assert state.sessions["o3"].resident is False

    call(state, "hive_tool_yield", ORCH, session_id="o1")
    assert call(state, "hive_tool_resume", ORCH3, session_id="o3")["accepted"] is True


def test_orchestrator_yield_keeps_quota_charged():
    state = make_state(elastic=True)
    call(state, "hive_create_session", ORCH, session_id="a", max_tokens=240000)
    call(state, "hive_tool_yield", ORCH, session_id="a")
    assert (
        call(state, "hive_create_session", ORCH, session_id="b", max_tokens=240000)[
            "accepted"
        ]
        is True
    )
    third = call(state, "hive_create_session", ORCH, session_id="c", max_tokens=240000)
    assert third["accepted"] is False
    assert third["reason"].startswith("total_cap_exceeded")


def test_defrag_is_orchestrator_only():
    state = make_state()
    call(state, "hive_create_session", SCRIBE, session_id="s", max_tokens=1024)
    denied = call(
        state,
        "hive_resize_session",
        SCRIBE,
        session_id="s",
        new_max_tokens=2048,
        defrag=True,
    )
    assert denied["accepted"] is False
    assert denied["reason"].startswith("defrag_forbidden")
    call(state, "hive_create_session", ORCH, session_id="o", max_tokens=4096)
    assert (
        call(
            state,
            "hive_resize_session",
            ORCH,
            session_id="o",
            new_max_tokens=8192,
            defrag=True,
        )["accepted"]
        is True
    )


def test_legacy_mode_matches_m7():
    state = m.HiveState(live_engine=False)
    assert (
        call(state, "hive_create_session", None, session_id="root", max_tokens=240000)[
            "accepted"
        ]
        is True
    )
    for index in range(3):
        assert (
            call(
                state,
                "hive_create_session",
                None,
                session_id=f"w{index}",
                max_tokens=90000,
            )["accepted"]
            is True
        )
    rejected = call(
        state, "hive_create_session", None, session_id="tail", max_tokens=90000
    )
    assert rejected["accepted"] is False
    assert rejected["reason"].startswith("arena_budget_exceeded")
    accepted = call(
        state,
        "hive_single_shot_tool",
        None,
        session_id="root",
        schema_name="spawn_session_or_reject",
        prompt="tail",
        implant={"max_tokens": 14288, "visible_channels": ["public"]},
    )
    assert accepted["accepted"] is True
    assert state.committed() == 524288


ARENA_ROW_FIELDS = {
    "sid",
    "session_id",
    "state",
    "cells",
    "max_tokens",
    "used_tokens",
    "seq_id",
    "priority",
    "specialist_recipe",
    "yield_grace_ms",
    "tool_pending",
    "call_id",
    "pinned",
    "last_yield_ms",
    "last_swap_in_ms",
    "last_swap_tier",
    "parent_session_id",
    "children",
    "shared_prefix_cells",
    "shared",
    "owner_token_id",
}

WARM_FIELDS = {
    "page_tokens",
    "page_bytes",
    "pages",
    "tier1_pages",
    "tier1_bytes",
    "tier1_mib",
    "tier2_pages",
    "tier2_bytes",
    "tier2_mib",
    "unique_pages",
    "unique_tokens",
    "evictions",
    "flushes",
    "swap_ins",
    "backing",
}


def test_arena_status_scheduler_aliases_and_warm_summary():
    state = make_state(elastic=True)
    call(
        state,
        "hive_create_session",
        ORCH,
        session_id="root",
        max_tokens=8192,
        system_prompt="You are the root of the shared reviewer arena.",
    )
    status = call(state, "hive_arena_status", ORCH)
    for key in (
        "ok",
        "schema",
        "cells",
        "cells_used",
        "cells_free",
        "pinned_total",
        "max_pinned_vram_cells",
        "states",
        "warm",
    ):
        assert key in status, key
    assert status["ok"] is True
    assert status["schema"] == "hive.scheduler.v1"
    assert status["cells"] == state.arena_budget
    assert status["cells_used"] == state._resident_cells()
    assert status["cells_free"] == max(0, state.arena_budget - state._resident_cells())
    assert status["max_pinned_vram_cells"] == m.GLOBAL_PINNED_CEILING
    assert status["states"] == {"R": 1, "P": 0}
    assert set(status["warm"]) == WARM_FIELDS
    assert status["warm"]["page_tokens"] == 64
    assert status["warm"]["page_bytes"] == 540672
    assert "sessions" not in status

    full = call(state, "hive_arena_status", ORCH, include_sessions=True)
    assert "sessions" in full
    assert ARENA_ROW_FIELDS <= set(full["sessions"][0])
    assert full["sessions"][0]["sid"] == "root"
    assert full["sessions"][0]["state"] == "R"
    assert full["sessions"][0]["shared"] is False


def test_arena_status_k3_forked_reviewers_track_shared_prefix():
    state = make_state()
    source = call(
        state,
        "hive_create_session",
        ORCH,
        session_id="reviewer-source",
        max_tokens=8192,
        system_prompt="Shared reviewer preamble that is cloned verbatim.",
    )
    assert source["accepted"] is True
    shared_cells = state.sessions["reviewer-source"].used_tokens()
    assert shared_cells > 0
    for index in range(3):
        fork = call(
            state,
            "hive_clone_session",
            ORCH,
            source_session_id="reviewer-source",
            new_session_id=f"reviewer-{index}",
        )
        assert fork["accepted"] is True, fork
        assert fork["session_id"] == f"reviewer-{index}"
        assert fork["parent_session_id"] == "reviewer-source"
        assert fork["shared_prefix_cells"] == shared_cells

    status = call(state, "hive_arena_status", ORCH, include_sessions=True)
    rows = {row["session_id"]: row for row in status["sessions"]}
    for index in range(3):
        row = rows[f"reviewer-{index}"]
        assert row["parent_session_id"] == "reviewer-source"
        assert row["shared_prefix_cells"] == shared_cells
        assert row["shared"] is True
        assert row["children"] == []
    root = rows["reviewer-source"]
    assert set(root["children"]) == {"reviewer-0", "reviewer-1", "reviewer-2"}
    assert root["shared"] is True
    assert root["shared_prefix_cells"] == 0


def test_arena_status_b6_isolation_filters_sessions():
    state = make_state()
    call(state, "hive_create_session", ORCH, session_id="orch", max_tokens=4096)
    call(state, "hive_create_session", SCRIBE, session_id="scribe", max_tokens=4096)

    scribe_view = call(state, "hive_arena_status", SCRIBE, include_sessions=True)
    assert [row["session_id"] for row in scribe_view["sessions"]] == ["scribe"]
    assert all(
        row["owner_token_id"] == state.sessions["scribe"].owner_token_id
        for row in scribe_view["sessions"]
    )

    orch_view = call(state, "hive_arena_status", ORCH, include_sessions=True)
    assert {row["session_id"] for row in orch_view["sessions"]} == {"orch", "scribe"}
