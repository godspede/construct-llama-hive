# SPDX-License-Identifier: Apache-2.0
"""CPU-only tests for the M7 orchestrator MCP server.

No model is loaded and no GPU is touched.  The tests exercise JSON-RPC framing
over stdio and loopback HTTP, bearer auth, bind enforcement, the arena budget,
the ``encode_set <= visible`` leak invariant, path-traversal refusal, the
single-shot tool gate, ``Board_KV`` and the monitored neuralese audit trail.

    python -m pytest tests/test_m7_mcp_unit.py -q
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from contextlib import contextmanager
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hive import mcp_server as m  # noqa: E402

TOOL_NAMES = {
    "hive_create_session",
    "hive_slice_context",
    "hive_splice_context",
    "hive_clone_session",
    "hive_resize_session",
    "hive_swap_kv",
    "hive_attach_implant",
    "hive_single_shot_tool",
    "hive_post_board",
    "hive_send_neuralese",
    "hive_monitor_inspect",
    "hive_tool_yield",
    "hive_tool_resume",
    "hive_pin_vram",
    "hive_arena_status",
}

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


@pytest.fixture()
def state():
    return m.HiveState(live_engine=False)


def rpc(state, method, params=None, request_id=1):
    server = m.McpServer(state)
    message = {"jsonrpc": "2.0", "id": request_id, "method": method}
    if params is not None:
        message["params"] = params
    return server.handle(message)


def tool(state, name, **arguments):
    response = rpc(
        state,
        "tools/call",
        {"name": name, "arguments": arguments},
        request_id=7,
    )
    assert "error" not in response, response
    result = response["result"]
    assert result["isError"] is False, result
    return result["structuredContent"]


def swarm(state, sizes=(240000, 90000, 90000, 90000)):
    ids = []
    for index, size in enumerate(sizes):
        session_id = "root" if index == 0 else f"worker-{index}"
        result = tool(
            state,
            "hive_create_session",
            session_id=session_id,
            max_tokens=size,
            system_prompt=f"prompt {session_id}",
            tools=["board"],
            visible_channels=["system", "tools", "public"],
        )
        assert result["accepted"] is True, result
        ids.append(session_id)
    return ids


@contextmanager
def http_server(state=None, token=None):
    server = m.make_http_server(
        host="127.0.0.1",
        port=0,
        token=token,
        state=state or m.HiveState(live_engine=False),
    )
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    )
    thread.start()
    host, port = server.server_address[:2]
    try:
        yield server, f"http://{host}:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def http_json(url, path, payload=None, token=None, method="POST"):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url + path, data=data, method=method)
    if data is not None:
        request.add_header("Content-Type", "application/json")
    if token is not None:
        request.add_header("Authorization", f"Bearer {token}")
    try:
        with OPENER.open(request, timeout=10) as response:
            return response.status, json.loads(response.read() or b"{}")
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read() or b"{}")


def run_stdio_line(messages, timeout=30):
    payload = "\n".join(json.dumps(message) for message in messages) + "\n"
    proc = subprocess.run(
        [sys.executable, "-m", "hive.mcp_server", "--stdio"],
        input=payload,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        cwd=str(ROOT),
    )
    assert proc.returncode == 0, proc.stderr
    return [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]


# ---------------------------------------------------------------------------
# protocol framing
# ---------------------------------------------------------------------------


def test_initialize_and_ping(state):
    init = rpc(state, "initialize", {"protocolVersion": "2024-11-05"})
    assert init["result"]["protocolVersion"] == "2024-11-05"
    assert init["result"]["serverInfo"]["name"] == m.SERVER_NAME
    assert "tools" in init["result"]["capabilities"]
    assert rpc(state, "ping")["result"] == {}


def test_tools_list_has_all_fifteen_tools(state):
    result = rpc(state, "tools/list")["result"]
    names = {spec["name"] for spec in result["tools"]}
    assert names == TOOL_NAMES
    for spec in result["tools"]:
        assert spec["inputSchema"]["type"] == "object"


def test_notification_gets_no_response(state):
    server = m.McpServer(state)
    assert (
        server.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    )
    response = server.handle(
        {"jsonrpc": "2.0", "id": 3, "method": "notifications/initialized"}
    )
    assert response["id"] == 3 and response["result"] == {}


def test_unknown_method_and_invalid_request(state):
    unknown = rpc(state, "nope/nope")
    assert unknown["error"]["code"] == -32601
    bad = rpc(state, "ping", params=[])
    assert bad["error"]["code"] == -32602
    server = m.McpServer(state)
    assert server.handle("not an object")["error"]["code"] == -32600
    assert server.handle([])["error"]["code"] == -32600


def test_batch_request_omits_notifications(state):
    server = m.McpServer(state)
    batch = [
        {"jsonrpc": "2.0", "id": 1, "method": "ping"},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
    ]
    responses = server.handle(batch)
    assert [r["id"] for r in responses] == [1, 2]


def test_stdio_line_framing():
    responses = run_stdio_line(
        [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        ]
    )
    assert len(responses) == 2
    assert responses[0]["result"]["serverInfo"]["name"] == m.SERVER_NAME
    assert len(responses[1]["result"]["tools"]) == 15


def test_stdio_content_length_framing():
    message = json.dumps(
        {"jsonrpc": "2.0", "id": 9, "method": "initialize", "params": {}}
    ).encode("utf-8")
    payload = b"Content-Length: " + str(len(message)).encode() + b"\r\n\r\n" + message
    proc = subprocess.run(
        [sys.executable, "-m", "hive.mcp_server", "--stdio"],
        input=payload,
        capture_output=True,
        timeout=30,
        cwd=str(ROOT),
    )
    assert proc.returncode == 0, proc.stderr.decode("utf-8", "replace")
    header, body = proc.stdout.split(b"\r\n\r\n", 1)
    assert header.lower().startswith(b"content-length:")
    length = int(header.split(b":", 1)[1])
    response = json.loads(body[:length].decode("utf-8"))
    assert response["id"] == 9
    assert response["result"]["serverInfo"]["name"] == m.SERVER_NAME


def test_loopback_http_health_and_bearer_auth():
    state = m.HiveState(live_engine=False)
    with http_server(state=state, token="s3cret") as (_, base):
        status, health = http_json(base, "/health", method="GET")
        assert status == 200 and health["status"] == "ok"

        init = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}
        assert http_json(base, "/mcp", init)[0] == 401
        assert http_json(base, "/mcp", init, token="wrong")[0] == 401
        status, response = http_json(base, "/mcp", init, token="s3cret")
        assert (
            status == 200 and response["result"]["serverInfo"]["name"] == m.SERVER_NAME
        )


def test_http_rpc_alias_and_session_state():
    state = m.HiveState(live_engine=False)
    with http_server(state=state, token="tok") as (_, base):
        create = {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "hive_create_session",
                "arguments": {"session_id": "http-root", "max_tokens": 1000},
            },
        }
        status, response = http_json(base, "/rpc", create, token="tok")
        assert status == 200
        assert response["result"]["structuredContent"]["accepted"] is True
        status, health = http_json(base, "/health", method="GET")
        assert health["sessions"] == 1


def test_bind_enforcement():
    assert m.validate_bind_host("127.0.0.1") == "127.0.0.1"
    assert m.validate_bind_host("localhost") == "localhost"
    with pytest.raises(m.BindRefused):
        m.validate_bind_host("0.0.0.0")
    with pytest.raises(m.BindRefused):
        m.validate_bind_host("192.0.2.10")
    assert m.validate_bind_host("0.0.0.0", allow_remote_bind=True) == "0.0.0.0"
    proc = subprocess.run(
        [sys.executable, "-m", "hive.mcp_server", "--host", "0.0.0.0", "--port", "0"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
        cwd=str(ROOT),
    )
    assert proc.returncode == 2
    assert "refusing to bind" in proc.stderr


# ---------------------------------------------------------------------------
# sessions and context editing
# ---------------------------------------------------------------------------


def test_create_and_slice_named_parts(state):
    created = tool(
        state,
        "hive_create_session",
        session_id="root",
        max_tokens=4096,
        system_prompt="you are the root",
        tools=[{"name": "board"}],
        visible_channels=["system", "tools", "public"],
    )
    assert created["accepted"] and created["blocks"] == 2
    system = tool(state, "hive_slice_context", session_id="root", part="system_prompt")
    assert [s["text"] for s in system["segments"]] == ["you are the root"]
    tools = tool(state, "hive_slice_context", session_id="root", part="tools")
    assert "board" in tools["segments"][0]["text"]
    assert (
        tool(state, "hive_slice_context", session_id="root", part="turns")["count"] == 0
    )


def test_slice_by_token_range(state):
    tool(
        state,
        "hive_create_session",
        session_id="root",
        max_tokens=4096,
        system_prompt="abcdefgh",  # 2 tokens at four bytes/token
        visible_channels=["public"],
    )
    tool(
        state,
        "hive_splice_context",
        target_session_id="root",
        segments=[{"content": "ijklmnop", "kind": "turn", "channel": "public"}],
    )
    second = tool(
        state, "hive_slice_context", session_id="root", start_pos=2, end_pos=4
    )
    assert second["count"] == 1
    assert second["segments"][0]["text"] == "ijklmnop"
    assert second["segments"][0]["start_pos"] == 2


def test_splice_leak_invariant_rejected(state):
    tool(
        state,
        "hive_create_session",
        session_id="target",
        max_tokens=4096,
        visible_channels=["public"],
    )
    before = tool(state, "hive_slice_context", session_id="target")["used_tokens"]
    rejected = tool(
        state,
        "hive_splice_context",
        target_session_id="target",
        segments=[{"content": "secret", "encode_set": ["secret"]}],
    )
    assert rejected["accepted"] is False
    assert rejected["reason"].startswith("leak_invariant_violation")
    after = tool(state, "hive_slice_context", session_id="target")["used_tokens"]
    assert after == before

    tool(
        state,
        "hive_create_session",
        session_id="trusted",
        max_tokens=4096,
        visible_channels=["public", "secret"],
    )
    accepted = tool(
        state,
        "hive_splice_context",
        target_session_id="trusted",
        segments=[{"content": "secret", "encode_set": ["secret"]}],
    )
    assert accepted["accepted"] is True
    assert accepted["segments"][0]["encode_set"] == ["secret"]


def test_splice_replaces_system_prompt_and_tools(state):
    tool(
        state,
        "hive_create_session",
        session_id="root",
        max_tokens=4096,
        system_prompt="old system",
        tools=["old tools"],
        visible_channels=["system", "tools", "public"],
    )
    swapped = tool(
        state,
        "hive_splice_context",
        target_session_id="root",
        segments=[
            {"kind": "system_prompt", "content": "new system", "replace": True},
            {"kind": "tools", "content": ["new tools"], "replace": True},
        ],
    )
    assert swapped["accepted"] and swapped["replaced"] == 2
    system = tool(state, "hive_slice_context", session_id="root", part="system_prompt")
    tools = tool(state, "hive_slice_context", session_id="root", part="tools")
    assert [s["text"] for s in system["segments"]] == ["new system"]
    assert tools["segments"][0]["text"] == '["new tools"]'


def test_clone_session_is_independent(state):
    tool(
        state,
        "hive_create_session",
        session_id="root",
        max_tokens=1000,
        system_prompt="root",
        visible_channels=["public"],
    )
    tool(
        state,
        "hive_splice_context",
        target_session_id="root",
        segments=[{"content": "turn one", "kind": "turn", "channel": "public"}],
    )
    cloned = tool(
        state,
        "hive_clone_session",
        source_session_id="root",
        new_session_id="copy",
        visible_channels=["public"],
    )
    assert cloned["accepted"] is True
    assert (
        cloned["used_tokens"]
        == tool(state, "hive_slice_context", session_id="root")["used_tokens"]
    )
    tool(
        state,
        "hive_splice_context",
        target_session_id="copy",
        segments=[{"content": "only copy", "kind": "turn", "channel": "public"}],
    )
    root_text = json.dumps(
        tool(state, "hive_slice_context", session_id="root")["segments"]
    )
    assert "only copy" not in root_text


# ---------------------------------------------------------------------------
# arena budget
# ---------------------------------------------------------------------------


def test_resize_arena_budget_gate(state):
    swarm(state)
    accepted = tool(
        state, "hive_resize_session", session_id="root", new_max_tokens=250000
    )
    assert accepted["accepted"] is True
    assert accepted["arena"]["committed"] == 520000
    rejected = tool(
        state, "hive_resize_session", session_id="worker-1", new_max_tokens=100000
    )
    assert rejected["accepted"] is False
    assert rejected["reason"].startswith("arena_budget_exceeded")
    assert state.sessions["worker-1"].max_tokens == 90000
    assert state.committed() == 520000


def test_create_over_budget_rejected(state):
    assert tool(state, "hive_create_session", session_id="a", max_tokens=300000)[
        "accepted"
    ]
    rejected = tool(state, "hive_create_session", session_id="b", max_tokens=300000)
    assert rejected["accepted"] is False
    assert rejected["reason"].startswith("arena_budget_exceeded")
    assert set(state.sessions) == {"a"}


def test_unknown_session_is_structured_rejection(state):
    result = tool(state, "hive_slice_context", session_id="missing")
    assert result["accepted"] is False
    assert result["reason"].startswith("unknown_session")


# ---------------------------------------------------------------------------
# KV swap
# ---------------------------------------------------------------------------


def test_swap_kv_rejects_path_traversal(state, tmp_path, monkeypatch):
    arena = tmp_path / "arena"
    monkeypatch.setenv("HIVE_SCRATCH_DIR", str(arena))
    tool(state, "hive_create_session", session_id="root", max_tokens=1024)
    tool(
        state,
        "hive_splice_context",
        target_session_id="root",
        segments=[{"content": "persist me", "kind": "turn", "channel": "public"}],
    )

    for raw in (
        "../escape.ikv",
        "../../escape.ikv",
        str(tmp_path / "outside.ikv"),
        "/etc/passwd",
    ):
        rejected = tool(
            state,
            "hive_swap_kv",
            session_id="root",
            action="save",
            ikv_path=raw,
        )
        assert rejected["accepted"] is False, raw
        assert rejected["reason"].startswith("path_traversal"), rejected
    assert not (tmp_path / "outside.ikv").exists()

    good = arena / "root.ikv"
    saved = tool(
        state, "hive_swap_kv", session_id="root", action="save", ikv_path=str(good)
    )
    assert saved["accepted"] is True and good.exists()
    tool(
        state,
        "hive_splice_context",
        target_session_id="root",
        segments=[{"content": "throwaway", "kind": "turn", "channel": "public"}],
    )
    loaded = tool(
        state, "hive_swap_kv", session_id="root", action="load", ikv_path=str(good)
    )
    assert loaded["accepted"] is True
    texts = json.dumps(tool(state, "hive_slice_context", session_id="root")["segments"])
    assert "persist me" in texts and "throwaway" not in texts


def test_swap_kv_unknown_action_rejected(state, tmp_path, monkeypatch):
    monkeypatch.setenv("HIVE_SCRATCH_DIR", str(tmp_path / "arena"))
    tool(state, "hive_create_session", session_id="root", max_tokens=1024)
    result = tool(
        state,
        "hive_swap_kv",
        session_id="root",
        action="delete",
        ikv_path=str(tmp_path / "arena" / "x.ikv"),
    )
    assert result["accepted"] is False
    assert result["reason"].startswith("invalid_action")


# ---------------------------------------------------------------------------
# implants and single-shot gates
# ---------------------------------------------------------------------------


def test_attach_implant_records_config(state):
    tool(state, "hive_create_session", session_id="root", max_tokens=1024)
    result = tool(
        state,
        "hive_attach_implant",
        session_id="root",
        tensor="blocks.12.attn_out",
        kind="residual_add",
        alpha=0.75,
        beta=-0.25,
        pos_min=4,
        pos_max=64,
        gen_only=True,
        lora_path="adapter.safetensors",
        lora_scale=0.5,
    )
    assert result["accepted"] is True
    implant = state.sessions["root"].implant
    assert implant["tensor"] == "blocks.12.attn_out"
    assert implant["alpha"] == 0.75 and implant["gen_only"] is True
    missing = tool(state, "hive_attach_implant", session_id="root", tensor="x")
    assert missing["accepted"] is False


def test_single_shot_spawn_accept_and_reject(state):
    swarm(state)
    empty = tool(
        state,
        "hive_single_shot_tool",
        session_id="root",
        schema_name="spawn_session_or_reject",
        prompt="",
    )
    assert empty["accepted"] is False and empty["reason"].startswith("empty_prompt")

    rejected = tool(
        state,
        "hive_single_shot_tool",
        session_id="root",
        schema_name="spawn_session_or_reject",
        prompt="spawn another worker",
        implant={"max_tokens": 90000},
    )
    assert rejected["accepted"] is False
    assert rejected["reason"].startswith("arena_budget_exceeded")

    accepted = tool(
        state,
        "hive_single_shot_tool",
        session_id="root",
        schema_name="spawn_session_or_reject",
        prompt="spawn a tiny worker",
        implant={"max_tokens": 14000, "visible_channels": ["public"]},
    )
    assert accepted["accepted"] is True
    child = accepted["child_session_id"]
    assert child in state.sessions
    assert state.sessions[child].max_tokens == 14000
    assert accepted["arena"]["committed"] == 524000


def test_single_shot_write_message_to_board(state):
    tool(state, "hive_create_session", session_id="root", max_tokens=1024)
    result = tool(
        state,
        "hive_single_shot_tool",
        session_id="root",
        schema_name="write_message_to_board",
        prompt="status: ready",
        implant={"channel": "Board_KV"},
    )
    assert result["accepted"] is True
    post = state.board.posts[result["post_id"]]
    assert post["content"] == "status: ready"
    assert post["encode_set"] == ["Board_KV"]

    unknown = tool(
        state,
        "hive_single_shot_tool",
        session_id="root",
        schema_name="nope",
        prompt="x",
    )
    assert unknown["accepted"] is False
    assert unknown["reason"].startswith("unknown_schema")


# ---------------------------------------------------------------------------
# Board_KV and monitored neuralese
# ---------------------------------------------------------------------------


def test_board_lamport_clock_and_causal_dag(state):
    tool(state, "hive_create_session", session_id="root", max_tokens=1024)
    first = tool(
        state,
        "hive_post_board",
        sender_session_id="root",
        channel="Board_KV",
        content="one",
    )
    second = tool(
        state,
        "hive_post_board",
        sender_session_id="root",
        channel="Board_KV",
        content="two",
        parents=[first["post_id"]],
    )
    assert second["lamport"] == first["lamport"] + 1
    assert second["parents"] == [first["post_id"]]
    assert state.board.posts[first["post_id"]]["children"] == [second["post_id"]]
    assert second["encode_set"] == ["Board_KV"]


def test_neuralese_is_audited_by_monitor(state):
    tool(state, "hive_create_session", session_id="root", max_tokens=1024)
    tool(state, "hive_create_session", session_id="worker", max_tokens=1024)
    sent = tool(
        state,
        "hive_send_neuralese",
        sender_session_id="root",
        receiver_session_id="worker",
        channel="public",
        k_vectors=8,
        vectors_summary="semantic plan for the board",
    )
    assert sent["accepted"] is True and sent["monitored"] is True
    assert sent["latent_post"].startswith("<latent_post") and sent[
        "latent_post"
    ].endswith("</latent_post>")

    audited = tool(state, "hive_monitor_inspect", post_id=sent["post_id"])
    assert audited["found"] is True
    assert "tuned-lens" in audited["decoded_english"]
    assert audited["scribe_audit"]["event"] == "log_monitored_post"
    assert len(audited["scribe_audit"]["sha256"]) == 64
    assert 0.0 <= audited["causal_faithfulness"]["causal_score"] <= 1.0
    assert audited["canary"]["alert"] is False

    listing = tool(state, "hive_monitor_inspect", limit=5)
    assert listing["count"] == 1
    assert listing["entries"][0]["post_id"] == sent["post_id"]


def test_monitor_canary_alert(state):
    tool(state, "hive_create_session", session_id="root", max_tokens=1024)
    tool(state, "hive_create_session", session_id="worker", max_tokens=1024)
    sent = tool(
        state,
        "hive_send_neuralese",
        sender_session_id="root",
        receiver_session_id="worker",
        channel="public",
        k_vectors=2,
        vectors_summary="steganography canary payload",
    )
    audited = tool(state, "hive_monitor_inspect", post_id=sent["post_id"])
    assert audited["canary"]["alert"] is True
    assert "steganography_canary" in audited["canary"]["alerts"]
    listing = tool(state, "hive_monitor_inspect", limit=10)
    assert listing["alerts"] == [sent["post_id"]]


def test_monitor_inspect_unknown_and_board_fallback(state):
    tool(state, "hive_create_session", session_id="root", max_tokens=1024)
    missing = tool(state, "hive_monitor_inspect", post_id="neuralese-999999")
    assert missing["found"] is False
    post = tool(
        state,
        "hive_post_board",
        sender_session_id="root",
        channel="Board_KV",
        content="board text",
    )
    found = tool(state, "hive_monitor_inspect", post_id=post["post_id"])
    assert found["found"] is True and found["kind"] == "board"
    assert found["decoded_english"] == "board text"
