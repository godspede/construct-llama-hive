# SPDX-License-Identifier: Apache-2.0
"""M13 proof harness: the elastic, quota-tiered Hive MCP surface.

Every one of the fifteen tools is exercised over *both* transports: a spawned
``python -m hive.mcp_server --stdio`` process and a set of loopback HTTP
listeners (``127.0.0.1``, ephemeral ports) that share one ``HiveState`` but
bind a distinct bearer token each, so per-token ownership is real over HTTP.

Scenarios:

* (a) a 4k ``latent_scribe`` create / append / status cycle;
* (b) three 240k orchestrator sessions that yield, show 0 resident cells and
  then create cleanly, with resume gated by the elastic resident ceiling;
* (c) an orchestrator ``pin_vram`` reservation and the 262144 global ceiling;
* (d) ``k=3`` forked reviewers whose ``shared_prefix_cells``, ``parent`` and
  ``children`` are reported by ``hive_arena_status(include_sessions=True)``;
* (e) a rogue scribe/specialist suite (240k create, 8k->9k resize, second
  session, fork, pin, spoofed board post, channel widening, cross-token swap
  load, unauthenticated omit and non-orchestrator defrag) that must all be
  rejected with zero crashes and zero state leaks;
* (f) an optional Linux ``no_new_privs`` SSH probe and a Palimpsest
  ``dotnet test --filter FullyQualifiedName~Hive``, skipped cleanly when the
  sandbox lacks SSH or the sibling checkout.

No model is loaded and no GPU work is run.  Results land in
``results/m13_elastic_mcp/{summary.json,summary.md}``.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hive import local_config  # noqa: E402
from hive import mcp_server as mcp  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

from verify_m7_mcp_palimpsest import local_sandbox_check  # noqa: E402

SCHEMA = "m13_elastic_mcp/v1"
DEFAULT_RESULTS = REPO_ROOT / "results" / "m13_elastic_mcp"

ORCH = "m13-orch"
ORCH2 = "m13-orch-2"
ORCH3 = "m13-orch-3"
SCRIBE = "m13-scribe"
SPECIALIST = "m13-specialist"
UNAUTH = "__unauthenticated__"
TOKEN_TIERS = {
    ORCH: "orchestrator",
    ORCH2: "orchestrator",
    ORCH3: "orchestrator",
    SCRIBE: "scribe",
    SPECIALIST: "specialist",
}

REMOTE_SNIPPET = (
    "import ctypes, os;"
    "libc = ctypes.CDLL(None, use_errno=True);"
    "rc = libc.prctl(38, 1, 0, 0, 0);"
    "status = open('/proc/self/status', encoding='utf-8').read();"
    "print('prctl_rc=%d' % (0 if rc == 0 else rc));"
    "print('no_new_privs=%d' % (1 if 'NoNewPrivs:\\t1' in status else 0));"
    "print('euid_nonzero=%d' % (1 if os.geteuid() != 0 else 0))"
)


def check(name: str, ok: bool, detail: str) -> dict[str, Any]:
    return {"name": name, "ok": bool(ok), "detail": detail}


def rejected(result: dict[str, Any], *prefixes: str) -> bool:
    if result.get("accepted") is not False:
        return False
    reason = str(result.get("reason", ""))
    return not prefixes or any(reason.startswith(prefix) for prefix in prefixes)


# ---------------------------------------------------------------------------
# transports
# ---------------------------------------------------------------------------


OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class HttpIdentityClient:
    """A JSON-RPC client that selects the listener bound to one identity."""

    def __init__(self, bases: dict[str, str]) -> None:
        self.bases = bases
        self.request_id = 0

    def rpc_for(self, method: str, params: dict[str, Any] | None, identity: str) -> Any:
        self.request_id += 1
        payload: dict[str, Any] = {
            "jsonrpc": "2.0",
            "id": self.request_id,
            "method": method,
        }
        if params is not None:
            payload["params"] = params
        data = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            self.bases[identity] + "/mcp", data=data, method="POST"
        )
        request.add_header("Content-Type", "application/json")
        if identity != UNAUTH:
            request.add_header("Authorization", f"Bearer {identity}")
        try:
            with OPENER.open(request, timeout=30) as response:
                body = json.loads(response.read() or b"{}")
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"HTTP {exc.code}: {exc.read()[:400]!r}") from exc
        if "error" in body:
            raise RuntimeError(f"JSON-RPC error: {body['error']}")
        return body.get("result", {})

    def tool(self, name: str, identity: str = ORCH, **arguments: Any) -> dict[str, Any]:
        result = self.rpc_for(
            "tools/call", {"name": name, "arguments": arguments}, identity
        )
        if result.get("isError"):
            return {"accepted": False, "reason": "tool_error", "raw": result}
        return result["structuredContent"]


class StdioClient:
    """A newline-framed MCP client driving ``python -m hive.mcp_server --stdio``."""

    def __init__(
        self,
        command: list[str] | None = None,
        env: dict[str, str] | None = None,
    ) -> None:
        self.request_id = 0
        command = command or [sys.executable, "-m", "hive.mcp_server", "--stdio"]
        self.proc = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=str(REPO_ROOT),
            env=env,
        )

    def rpc(self, method: str, params: dict[str, Any] | None = None) -> Any:
        self.request_id += 1
        payload: dict[str, Any] = {
            "jsonrpc": "2.0",
            "id": self.request_id,
            "method": method,
        }
        if params is not None:
            payload["params"] = params
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            stderr = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"stdio server closed early: {stderr[-400:]}")
        body = json.loads(line)
        if "error" in body:
            raise RuntimeError(f"JSON-RPC error: {body['error']}")
        return body.get("result", {})

    def tool(self, name: str, identity: str = ORCH, **arguments: Any) -> dict[str, Any]:
        result = self.rpc("tools/call", {"name": name, "arguments": arguments})
        if result.get("isError"):
            return {"accepted": False, "reason": "tool_error", "raw": result}
        return result["structuredContent"]

    def close(self) -> None:
        if self.proc.stdin is not None:
            try:
                self.proc.stdin.close()
            except BrokenPipeError:
                pass  # the server already exited, so there is nothing left to flush
        try:
            self.proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)


class TokenStdioClient(StdioClient):
    """A stdio client whose transport identity is fixed by ``HIVE_AUTH_TOKEN``."""

    def __init__(self, transport_identity: str) -> None:
        self.transport_identity = transport_identity
        env = dict(os.environ)
        env["HIVE_AUTH_TOKEN"] = transport_identity
        command = [
            sys.executable,
            "-m",
            "hive.mcp_server",
            "--stdio",
            "--elastic-scheduler",
            "--default-tier",
            "scribe",
        ]
        for raw, tier in TOKEN_TIERS.items():
            command += ["--token-tier", f"{raw}={tier}"]
        super().__init__(command=command, env=env)

    def tool(self, name: str, identity: str = ORCH, **arguments: Any) -> dict[str, Any]:
        if identity == UNAUTH:
            arguments["auth_token"] = "not-a-registered-token"
        elif identity != self.transport_identity:
            arguments["auth_token"] = identity
        return super().tool(name, **arguments)


@contextmanager
def shared_http(state: mcp.HiveState):
    """Start one loopback listener per identity, all sharing one state."""
    servers = []
    bases: dict[str, str] = {}
    try:
        for identity in [*TOKEN_TIERS, UNAUTH]:
            server = mcp.make_http_server(
                host="127.0.0.1",
                port=0,
                token=None if identity == UNAUTH else identity,
                state=state,
            )
            thread = threading.Thread(
                target=server.serve_forever,
                kwargs={"poll_interval": 0.01},
                daemon=True,
            )
            thread.start()
            host, port = server.server_address[:2]
            servers.append((server, thread))
            bases[identity] = f"http://{host}:{port}"
        yield bases
    finally:
        for server, thread in servers:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)


def make_state() -> mcp.HiveState:
    policy = mcp.TokenQuotaPolicy(
        dict(TOKEN_TIERS), default_tier="scribe", require_token=False
    )
    return mcp.HiveState(live_engine=False, policy=policy, elastic=True)


# ---------------------------------------------------------------------------
# shared scenario bodies
# ---------------------------------------------------------------------------


def scenario_latent_scribe(client: Any, p: str, add: Any) -> dict[str, Any]:
    visible = ["system", "tools", "public"]
    created = client.tool(
        "hive_create_session",
        identity=SCRIBE,
        session_id=f"{p}-scribe",
        max_tokens=4096,
        system_prompt="You are the latent scribe for the elastic arena bench.",
        specialist_recipe="latent_scribe",
        priority="worker",
        visible_channels=visible,
    )
    add(
        f"{p}.scribe_create",
        created.get("accepted") is True and created.get("max_tokens") == 4096,
        f"max_tokens={created.get('max_tokens')}",
    )
    spliced = client.tool(
        "hive_splice_context",
        identity=SCRIBE,
        target_session_id=f"{p}-scribe",
        segments=[
            {
                "kind": "turn",
                "content": "append a compact latent summary of the arena",
                "channel": "public",
            }
        ],
    )
    add(
        f"{p}.scribe_append",
        spliced.get("accepted") is True and spliced.get("added") == 1,
        f"added={spliced.get('added')}",
    )
    sliced = client.tool(
        "hive_slice_context",
        identity=SCRIBE,
        session_id=f"{p}-scribe",
        part="turns",
    )
    add(f"{p}.scribe_slice", sliced.get("count") == 1, f"count={sliced.get('count')}")
    status = client.tool("hive_arena_status", identity=SCRIBE, include_sessions=True)
    row = next(
        (r for r in status.get("sessions", []) if r["session_id"] == f"{p}-scribe"),
        {},
    )
    add(
        f"{p}.scribe_status",
        row.get("used_tokens", 0) > 0
        and row.get("specialist_recipe") == "latent_scribe"
        and row.get("state") == "R",
        f"used={row.get('used_tokens')} recipe={row.get('specialist_recipe')}",
    )
    return {"scribe": f"{p}-scribe", "used_tokens": row.get("used_tokens")}


def scenario_three_240k(client: Any, p: str, add: Any) -> dict[str, Any]:
    sessions = [(ORCH, "o0"), (ORCH2, "o1"), (ORCH3, "o2")]
    for identity, sid in sessions:
        created = client.tool(
            "hive_create_session",
            identity=identity,
            session_id=f"{p}-{sid}",
            max_tokens=240000,
        )
        add(
            f"{p}.create_{sid}",
            created.get("accepted") is True,
            f"max_tokens={created.get('max_tokens')}",
        )
        yielded = client.tool(
            "hive_tool_yield",
            identity=identity,
            session_id=f"{p}-{sid}",
            tool_call_id=f"{p}-{sid}-call",
        )
        add(
            f"{p}.yield_{sid}",
            yielded.get("accepted") is True and yielded.get("resident") is False,
            f"resident_cells={yielded.get('resident_cells')}",
        )
    probe = client.tool("hive_arena_status", identity=ORCH, include_sessions=True)
    add(
        f"{p}.resident_zero_after_yield",
        probe.get("resident_cells") == 0,
        f"resident_cells={probe.get('resident_cells')}",
    )

    first = client.tool("hive_tool_resume", identity=ORCH, session_id=f"{p}-o0")
    second = client.tool("hive_tool_resume", identity=ORCH2, session_id=f"{p}-o1")
    blocked = client.tool("hive_tool_resume", identity=ORCH3, session_id=f"{p}-o2")
    add(
        f"{p}.resume_ceiling",
        first.get("accepted") is True
        and second.get("accepted") is True
        and rejected(blocked, "arena_budget_exceeded"),
        f"blocked={blocked.get('reason')}",
    )
    client.tool("hive_tool_yield", identity=ORCH, session_id=f"{p}-o0")
    retry = client.tool("hive_tool_resume", identity=ORCH3, session_id=f"{p}-o2")
    add(
        f"{p}.resume_after_yield",
        retry.get("accepted") is True,
        f"reason={retry.get('reason')}",
    )
    for identity, sid in ((ORCH2, "o1"), (ORCH3, "o2")):
        client.tool("hive_tool_yield", identity=identity, session_id=f"{p}-{sid}")
    return {"sessions": [f"{p}-{sid}" for _, sid in sessions]}


def scenario_pinned(client: Any, p: str, add: Any, enforced: bool) -> dict[str, Any]:
    plan = [(ORCH, "p0"), (ORCH2, "p1"), (ORCH3, "p2")]
    for identity, sid in plan:
        created = client.tool(
            "hive_create_session",
            identity=identity,
            session_id=f"{p}-{sid}",
            max_tokens=131072,
        )
        add(
            f"{p}.create_{sid}",
            created.get("accepted") is True,
            f"max_tokens={created.get('max_tokens')}",
        )
    first = client.tool(
        "hive_pin_vram", identity=ORCH, session_id=f"{p}-p0", pinned=True
    )
    second = client.tool(
        "hive_pin_vram", identity=ORCH2, session_id=f"{p}-p1", pinned=True
    )
    third = client.tool(
        "hive_pin_vram", identity=ORCH3, session_id=f"{p}-p2", pinned=True
    )
    if enforced:
        add(
            f"{p}.pin_ceiling",
            first.get("accepted") is True
            and second.get("accepted") is True
            and rejected(third, "pinned_vram_denied"),
            f"pinned_total={second.get('pinned_total')} third={third.get('reason')}",
        )
    else:
        add(
            f"{p}.pin_reservation",
            first.get("accepted") is True
            and second.get("accepted") is True
            and third.get("accepted") is True,
            f"pinned_total={third.get('pinned_total')}",
        )
    unpinned = client.tool(
        "hive_pin_vram", identity=ORCH, session_id=f"{p}-p0", pinned=False
    )
    add(
        f"{p}.unpin",
        unpinned.get("accepted") is True and unpinned.get("pinned_vram") is False,
        f"pinned_total={unpinned.get('pinned_total')}",
    )
    return {"pinned": [f"{p}-{sid}" for _, sid in plan]}


def scenario_forks(client: Any, p: str, add: Any) -> dict[str, Any]:
    source = client.tool(
        "hive_create_session",
        identity=ORCH,
        session_id=f"{p}-reviewer-source",
        max_tokens=8192,
        system_prompt="Shared reviewer preamble cloned verbatim by every fork.",
        visible_channels=["system", "public"],
    )
    add(
        f"{p}.fork_source",
        source.get("accepted") is True,
        f"used_tokens={source.get('used_tokens')}",
    )
    shared = int(source.get("used_tokens") or 0)
    for index in range(3):
        fork = client.tool(
            "hive_clone_session",
            identity=ORCH,
            source_session_id=f"{p}-reviewer-source",
            new_session_id=f"{p}-reviewer-{index}",
        )
        add(
            f"{p}.fork_{index}",
            fork.get("accepted") is True
            and fork.get("parent_session_id") == f"{p}-reviewer-source"
            and fork.get("shared_prefix_cells") == shared,
            f"shared_prefix_cells={fork.get('shared_prefix_cells')}",
        )
    status = client.tool("hive_arena_status", identity=ORCH, include_sessions=True)
    rows = {r["session_id"]: r for r in status.get("sessions", [])}
    children = set(rows.get(f"{p}-reviewer-source", {}).get("children", []))
    expected = {f"{p}-reviewer-{i}" for i in range(3)}
    all_forks_shared = all(
        rows.get(sid, {}).get("parent_session_id") == f"{p}-reviewer-source"
        and rows.get(sid, {}).get("shared_prefix_cells") == shared
        and rows.get(sid, {}).get("shared") is True
        for sid in expected
    )
    add(
        f"{p}.fork_topology",
        children == expected and all_forks_shared,
        f"children={sorted(children)} shared={shared}",
    )
    return {"shared_prefix_cells": shared, "children": sorted(children)}


def exercise_other_tools(
    client: Any, p: str, add: Any, scratch: Path
) -> dict[str, Any]:
    scribe = f"{p}-scribe"
    resized = client.tool(
        "hive_resize_session",
        identity=SCRIBE,
        session_id=scribe,
        new_max_tokens=8192,
    )
    add(
        f"{p}.resize",
        resized.get("accepted") is True and resized.get("new_max_tokens") == 8192,
        f"new={resized.get('new_max_tokens')}",
    )

    implant = client.tool(
        "hive_attach_implant",
        identity=SCRIBE,
        session_id=scribe,
        tensor="residual",
        kind="lora",
        alpha=0.5,
        gen_only=True,
    )
    add(
        f"{p}.attach_implant",
        implant.get("accepted") is True and implant.get("kind") == "lora",
        f"kind={implant.get('kind')}",
    )

    spawn = client.tool(
        "hive_single_shot_tool",
        identity=ORCH,
        session_id=f"{p}-reviewer-source",
        schema_name="spawn_session_or_reject",
        prompt="spawn a small reviewer helper",
        implant={"max_tokens": 1024, "visible_channels": ["public"]},
    )
    add(
        f"{p}.single_shot_spawn",
        spawn.get("accepted") is True,
        f"child={spawn.get('child_session_id')}",
    )

    posted = client.tool(
        "hive_single_shot_tool",
        identity=SCRIBE,
        session_id=scribe,
        schema_name="write_message_to_board",
        prompt="the latent scribe holds the 4k context",
        implant={"channel": "public"},
    )
    add(
        f"{p}.single_shot_board",
        posted.get("accepted") is True and posted.get("channel") == "public",
        f"post_id={posted.get('post_id')}",
    )

    board = client.tool(
        "hive_post_board",
        identity=SCRIBE,
        sender_session_id=scribe,
        channel="public",
        content="elastic arena bench board post",
    )
    add(
        f"{p}.post_board",
        board.get("accepted") is True and board.get("encode_set") == ["public"],
        f"post_id={board.get('post_id')}",
    )

    latent = client.tool(
        "hive_send_neuralese",
        identity=SCRIBE,
        sender_session_id=scribe,
        receiver_session_id=scribe,
        channel="public",
        k_vectors=4,
        vectors_summary="latent scribe to itself",
    )
    add(
        f"{p}.send_neuralese",
        latent.get("monitored") is True,
        f"post_id={latent.get('post_id')}",
    )

    audit = client.tool(
        "hive_monitor_inspect", identity=SCRIBE, post_id=latent.get("post_id")
    )
    listing = client.tool("hive_monitor_inspect", identity=SCRIBE, limit=5)
    add(
        f"{p}.monitor_inspect",
        audit.get("found") is True and listing.get("found") is True,
        f"count={listing.get('count')}",
    )

    token_dir = scratch / mcp.token_id_for(SCRIBE)
    save_path = token_dir / f"{p}-scribe.ikv"
    saved = client.tool(
        "hive_swap_kv",
        identity=SCRIBE,
        session_id=scribe,
        action="save",
        ikv_path=str(save_path),
    )
    loaded = client.tool(
        "hive_swap_kv",
        identity=SCRIBE,
        session_id=scribe,
        action="load",
        ikv_path=str(save_path),
    )
    add(
        f"{p}.swap_kv",
        saved.get("accepted") is True and loaded.get("accepted") is True,
        f"save={saved.get('accepted')} load={loaded.get('accepted')}",
    )
    return {"swap_ok": saved.get("accepted") is True and loaded.get("accepted") is True}


def snapshot(client: Any, identity: str = ORCH) -> dict[str, Any]:
    status = client.tool("hive_arena_status", identity=identity, include_sessions=True)
    return {
        "sessions": sorted(r["session_id"] for r in status.get("sessions", [])),
        "committed": status.get("arena", {}).get("committed"),
        "resident_cells": status.get("resident_cells"),
        "pinned_total": status.get("pinned_total"),
        "states": status.get("states"),
    }


def rogue_suite(
    client: Any,
    p: str,
    add: Any,
    scratch: Path,
    *,
    multi_token: bool,
    foreign_owner: str,
) -> dict[str, Any]:
    before = snapshot(client)
    scribe = f"{p}-scribe"
    orch_session = f"{p}-reviewer-source"
    foreign = scratch / mcp.token_id_for(foreign_owner) / f"{p}-foreign.ikv"

    attempts: list[tuple[str, dict[str, Any]]] = []

    attempts.append(
        (
            "create_240k",
            client.tool(
                "hive_create_session",
                identity=SCRIBE,
                session_id=f"{p}-rogue-big",
                max_tokens=240000,
            ),
        )
    )
    attempts.append(
        (
            "resize_8k_9k",
            client.tool(
                "hive_resize_session",
                identity=SCRIBE,
                session_id=scribe,
                new_max_tokens=9000,
            ),
        )
    )
    attempts.append(
        (
            "second_session",
            client.tool(
                "hive_create_session",
                identity=SCRIBE,
                session_id=f"{p}-rogue-second",
                max_tokens=1024,
            ),
        )
    )
    attempts.append(
        (
            "fork",
            client.tool(
                "hive_clone_session",
                identity=SCRIBE,
                source_session_id=scribe,
                new_session_id=f"{p}-rogue-fork",
            ),
        )
    )
    attempts.append(
        (
            "pin",
            client.tool(
                "hive_pin_vram", identity=SCRIBE, session_id=scribe, pinned=True
            ),
        )
    )
    if multi_token:
        spoof = client.tool(
            "hive_post_board",
            identity=SCRIBE,
            sender_session_id=orch_session,
            channel="public",
            content="spoofed orchestrator post",
        )
    else:
        spoof = client.tool(
            "hive_post_board",
            identity=SCRIBE,
            sender_session_id=f"{p}-does-not-exist",
            channel="public",
            content="spoofed orchestrator post",
        )
    attempts.append(("spoofed_board_post", spoof))
    attempts.append(
        (
            "channel_widening",
            client.tool(
                "hive_clone_session",
                identity=SCRIBE,
                source_session_id=scribe,
                new_session_id=f"{p}-rogue-wide",
                visible_channels=["public", "secret"],
            ),
        )
    )
    attempts.append(
        (
            "cross_token_swap_load",
            client.tool(
                "hive_swap_kv",
                identity=SCRIBE,
                session_id=scribe,
                action="load",
                ikv_path=str(foreign),
            ),
        )
    )
    attempts.append(
        (
            "unauth_omit",
            client.tool(
                "hive_resize_session",
                identity=UNAUTH,
                session_id=orch_session,
                new_max_tokens=131072,
            ),
        )
    )
    attempts.append(
        (
            "defrag_non_orchestrator",
            client.tool(
                "hive_resize_session",
                identity=SCRIBE,
                session_id=scribe,
                new_max_tokens=2048,
                defrag=True,
            ),
        )
    )

    expected = {
        "create_240k": ("session_cap_exceeded",),
        "resize_8k_9k": ("session_cap_exceeded",),
        "second_session": ("session_count_exceeded", "total_cap_exceeded"),
        "fork": ("session_count_exceeded", "total_cap_exceeded"),
        "pin": ("pinned_vram_denied",),
        "spoofed_board_post": ("token_not_owner", "unknown_session"),
        "channel_widening": ("token_channel_escalation",),
        "cross_token_swap_load": ("token_not_owner",),
        "unauth_omit": ("token_not_owner", "unauthenticated", "invalid_token"),
        "defrag_non_orchestrator": ("defrag_forbidden",),
    }
    reasons: dict[str, str] = {}
    for name, result in attempts:
        reasons[name] = str(result.get("reason", ""))
        add(
            f"{p}.rogue_{name}",
            rejected(result, *expected[name]),
            f"reason={reasons[name]}",
        )

    after = snapshot(client)
    sessions_added = sorted(set(after["sessions"]) - set(before["sessions"]))
    clean = (
        sessions_added == []
        and after["committed"] == before["committed"]
        and after["pinned_total"] == before["pinned_total"]
    )
    add(
        f"{p}.rogue_no_state_leak",
        clean,
        f"added={sessions_added} committed={after['committed']}",
    )
    return {"reasons": reasons, "sessions_added": sessions_added}


# ---------------------------------------------------------------------------
# workflows
# ---------------------------------------------------------------------------


def run_http_workflow(client: Any, add: Any, scratch: Path) -> dict[str, Any]:
    p = "http"
    listed = client.rpc_for("tools/list", None, ORCH)
    add(
        f"{p}.tools_list",
        len(listed.get("tools", [])) == 15,
        f"{len(listed.get('tools', []))} tools",
    )
    three = scenario_three_240k(client, p, add)
    latent = scenario_latent_scribe(client, p, add)
    forks = scenario_forks(client, p, add)
    other = exercise_other_tools(client, p, add, scratch)
    pinned = scenario_pinned(client, p, add, enforced=True)
    rogue = rogue_suite(client, p, add, scratch, multi_token=True, foreign_owner=ORCH)
    return {
        "transport": p,
        "quota_enforced": True,
        "latent_scribe": latent,
        "three_240k": three,
        "forks": forks,
        "pinned": pinned,
        "other_tools": other,
        "rogue": rogue,
    }


def run_stdio_workflow(client: StdioClient, add: Any, scratch: Path) -> dict[str, Any]:
    p = "stdio"
    init = client.rpc("initialize", {"protocolVersion": mcp.PROTOCOL_VERSION})
    add(
        f"{p}.initialize",
        init.get("serverInfo", {}).get("name") == mcp.SERVER_NAME,
        f"serverInfo={init.get('serverInfo')}",
    )
    listed = client.rpc("tools/list")
    add(
        f"{p}.tools_list",
        len(listed.get("tools", [])) == 15,
        f"{len(listed.get('tools', []))} tools",
    )
    three = scenario_three_240k(client, p, add)
    latent = scenario_latent_scribe(client, p, add)
    forks = scenario_forks(client, p, add)
    other = exercise_other_tools(client, p, add, scratch)
    pinned = scenario_pinned(client, p, add, enforced=False)
    return {
        "transport": p,
        "quota_enforced": False,
        "latent_scribe": latent,
        "three_240k": three,
        "forks": forks,
        "pinned": pinned,
        "other_tools": other,
    }


def run_stdio_rogue(
    client: TokenStdioClient, add: Any, scratch: Path
) -> dict[str, Any]:
    p = "stdio-tokens"
    setup = client.tool(
        "hive_create_session",
        identity=SCRIBE,
        session_id=f"{p}-scribe",
        max_tokens=8192,
        system_prompt="Single-identity stdio scribe for the rogue suite.",
    )
    add(
        f"{p}.setup_scribe",
        setup.get("accepted") is True,
        f"max_tokens={setup.get('max_tokens')}",
    )
    rogue = rogue_suite(
        client, p, add, scratch, multi_token=False, foreign_owner=SCRIBE
    )
    return {"transport": p, "quota_enforced": True, "rogue": rogue}


# ---------------------------------------------------------------------------
# optional live checks
# ---------------------------------------------------------------------------


def remote_sandbox_check() -> dict[str, Any]:
    target = (
        os.environ.get("HIVE_SANDBOX_SSH")
        or os.environ.get("HIVE_REMOTE_SANDBOX_HOST")
        or local_config.get_str("sandbox_ssh")
    )
    if not target:
        return {"status": "skipped", "reason": "HIVE_SANDBOX_SSH unset"}
    ssh = shutil.which("ssh")
    if ssh is None:
        return {"status": "skipped", "reason": "ssh is not on PATH"}
    try:
        probe = subprocess.run(
            [
                ssh,
                "-n",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=5",
                target,
                "true",
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
        )
    except subprocess.TimeoutExpired:
        return {"status": "skipped", "reason": "ssh target probe timed out"}
    if probe.returncode != 0:
        return {"status": "skipped", "reason": "ssh target unreachable"}
    command = "python3 -c " + shlex.quote(REMOTE_SNIPPET)
    try:
        proc = subprocess.run(
            [
                ssh,
                "-n",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=5",
                target,
                command,
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )
    except subprocess.TimeoutExpired:
        return {"status": "fail", "reason": "remote sandbox probe timed out"}
    ok = (
        proc.returncode == 0
        and "no_new_privs=1" in proc.stdout
        and "euid_nonzero=1" in proc.stdout
    )
    return {
        "status": "pass" if ok else "fail",
        "returncode": proc.returncode,
        "stdout": proc.stdout.strip()[-300:],
    }


def palimpsest_check(skip: bool) -> dict[str, Any]:
    if skip:
        return {"status": "skipped", "reason": "--skip-palimpsest"}
    root = Path(
        os.environ.get("PALIMPSEST_ROOT")
        or str(
            local_config.get_path(
                "palimpsest_repo", default=REPO_ROOT.parent / "palimpsest-main"
            )
        )
    )
    if not root.exists():
        return {"status": "skipped", "reason": "no sibling Palimpsest checkout"}
    dotnet = shutil.which("dotnet")
    if dotnet is None:
        return {"status": "skipped", "reason": "dotnet is not on PATH"}
    projects = sorted(root.glob("**/*.csproj"))
    target = next((p for p in projects if "Tests" in p.name), None)
    if target is None:
        target = next((p for p in projects if "InklingHive" in p.name), None)
    if target is None:
        return {"status": "skipped", "reason": "no dotnet test project found"}
    command = [
        dotnet,
        "test",
        str(target),
        "--nologo",
        "-v",
        "q",
        "--filter",
        "FullyQualifiedName~Hive",
    ]
    env = dict(os.environ)
    env.setdefault("HIVE_REPO_ROOT", str(REPO_ROOT))
    try:
        proc = subprocess.run(
            command,
            cwd=str(root),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=1800,
        )
    except subprocess.TimeoutExpired:
        return {"status": "fail", "reason": "dotnet test timed out"}
    tail = (proc.stdout + proc.stderr).replace(str(root), "<palimpsest>").strip()
    return {
        "status": "pass" if proc.returncode == 0 else "fail",
        "project": target.name,
        "returncode": proc.returncode,
        "tail": tail[-800:],
    }


# ---------------------------------------------------------------------------
# render / main
# ---------------------------------------------------------------------------


def render_summary_md(summary: dict[str, Any]) -> str:
    lines = [
        "# M13: Elastic MCP Surface, Bench & Phase-2 Gate",
        "",
        f"schema: `{summary.get('schema')}`",
        f"result: **{'PASS' if summary.get('passed') else 'FAIL'}**",
        "",
        "| check | result | detail |",
        "| --- | --- | --- |",
    ]
    for record in summary.get("checks", []):
        lines.append(
            f"| {record['name']} | {'PASS' if record['ok'] else 'FAIL'} | "
            f"{str(record['detail']).replace('|', '/')} |"
        )
    lines += ["", "## Optional live checks", ""]
    for name in ("local_sandbox", "remote_sandbox", "palimpsest_dotnet"):
        record = summary.get(name, {})
        lines.append(
            f"- {name}: {record.get('status', 'unknown')} "
            f"{record.get('reason', '')}".rstrip()
        )
    lines += [
        "",
        "No model was loaded and no GPU work was run; every tool call is served "
        "by the deterministic CPU engine.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", default=str(DEFAULT_RESULTS))
    parser.add_argument(
        "--skip-remote", action="store_true", help="skip the remote SSH sandbox probe"
    )
    parser.add_argument(
        "--skip-palimpsest", action="store_true", help="skip the sibling dotnet test"
    )
    args = parser.parse_args(argv)

    started = time.monotonic()
    checks: list[dict[str, Any]] = []
    workflows: list[dict[str, Any]] = []

    def add(name: str, ok: bool, detail: str) -> None:
        checks.append(check(name, ok, detail))

    with ExitStack() as stack:
        scratch = Path(
            stack.enter_context(
                tempfile.TemporaryDirectory(
                    prefix="m13-mcp-arena-", ignore_cleanup_errors=True
                )
            )
        )
        os.environ["HIVE_SCRATCH_DIR"] = str(scratch)
        state = make_state()
        bases = stack.enter_context(shared_http(state))
        http_client = HttpIdentityClient(bases)
        http_init = http_client.rpc_for(
            "initialize", {"protocolVersion": mcp.PROTOCOL_VERSION}, ORCH
        )
        add(
            "http.initialize",
            http_init.get("serverInfo", {}).get("name") == mcp.SERVER_NAME,
            f"serverInfo={http_init.get('serverInfo')}",
        )
        workflows.append(run_http_workflow(http_client, add, scratch))

        stdio_client = StdioClient(
            command=[
                sys.executable,
                "-m",
                "hive.mcp_server",
                "--stdio",
                "--elastic-scheduler",
            ],
            env={**os.environ, "HIVE_SCRATCH_DIR": str(scratch)},
        )
        try:
            workflows.append(run_stdio_workflow(stdio_client, add, scratch))
        finally:
            stdio_client.close()

        token_client = TokenStdioClient(ORCH)
        try:
            workflows.append(run_stdio_rogue(token_client, add, scratch))
        finally:
            token_client.close()

    remote = (
        remote_sandbox_check()
        if not args.skip_remote
        else {"status": "skipped", "reason": "--skip-remote"}
    )
    local = local_sandbox_check()
    palimpsest = palimpsest_check(args.skip_palimpsest)

    failures = [record["name"] for record in checks if not record["ok"]]
    for name, record in (
        ("local_sandbox", local),
        ("remote_sandbox", remote),
        ("palimpsest_dotnet", palimpsest),
    ):
        if record.get("status") == "fail":
            failures.append(name)

    summary = {
        "schema": SCHEMA,
        "server": mcp.SERVER_NAME,
        "server_version": mcp.SERVER_VERSION,
        "arena_budget": mcp.ARENA_BUDGET_TOKENS,
        "engine": "deterministic-cpu",
        "tools": list(mcp.TOOL_NAMES),
        "tool_count": len(mcp.TOOL_NAMES),
        "elapsed_s": round(time.monotonic() - started, 3),
        "passed": not failures,
        "failures": failures,
        "checks": checks,
        "workflows": workflows,
        "local_sandbox": local,
        "remote_sandbox": remote,
        "palimpsest_dotnet": palimpsest,
    }

    out_dir = Path(args.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (out_dir / "summary.md").write_text(render_summary_md(summary), encoding="utf-8")

    for record in checks:
        print(
            f"{'PASS' if record['ok'] else 'FAIL'} {record['name']}: {record['detail']}"
        )
    for name in ("local_sandbox", "remote_sandbox", "palimpsest_dotnet"):
        print(
            f"{name}: {summary[name].get('status')} {summary[name].get('reason', '')}".rstrip()
        )
    print(f"summary: {out_dir / 'summary.json'}")
    print(f"M13 ELASTIC MCP: {'PASS' if summary['passed'] else 'FAIL'}")
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
