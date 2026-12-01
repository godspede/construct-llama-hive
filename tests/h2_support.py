# SPDX-License-Identifier: Apache-2.0
"""Shared rig for the H2 phase 0 tests: front + FakeEngine in process, and the golden scenarios."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hive import mcp_server as m  # noqa: E402
from hive.serve import protocol as P  # noqa: E402
from hive.serve.engine_client import EngineClient  # noqa: E402
from hive.serve.fake_engine import FakeEngine  # noqa: E402
from hive.serve.front import Front  # noqa: E402

GOLDEN = ROOT / "tests" / "golden" / "h2"

ORCH = "test-token-orchestrator"
ORCH2 = "test-token-orchestrator-2"
SCRIBE = "test-token-scribe"
SPECIALIST = "test-token-specialist"
WORKER = "test-token-worker"
TOKENS = {
    ORCH: "orchestrator",
    ORCH2: "orchestrator",
    SCRIBE: "scribe",
    SPECIALIST: "specialist",
    WORKER: "worker",
}


def make_policy(require: bool = False) -> m.TokenQuotaPolicy:
    return m.TokenQuotaPolicy(
        dict(TOKENS), default_tier="scribe", require_token=require
    )


class Rig:
    """A front wired to a FakeEngine in process.  Nothing runs until ``run`` is called."""

    def __init__(
        self, n_ctx: int = 262144, n_seq_max: int = 8, require: bool = False
    ) -> None:
        self.engine = FakeEngine(n_ctx=n_ctx, n_seq_max=n_seq_max)
        self.client = EngineClient()
        self.client.connect_loopback(self.engine)
        self.front = Front(self.client, make_policy(require))
        self.out: list[str] = []
        self.conn = self.front.open(self.out.append)
        self._id = 0

    def connection(self) -> tuple[Any, list[str]]:
        out: list[str] = []
        return self.front.open(out.append), out

    def send(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        conn: Any = None,
        rid: Any = None,
    ) -> int:
        if rid is None:
            self._id += 1
            rid = self._id
        self.front.handle_line(
            conn or self.conn, P.encode(P.request(method, params, rid))
        )
        return rid

    def hello(
        self, token: str | None = ORCH, conn: Any = None, out: list[str] | None = None
    ) -> dict[str, Any]:
        return self.ok("hello", {"token": token} if token else {}, conn=conn, out=out)

    def run(self) -> int:
        return self.engine.run_until_idle()

    def msgs(self, out: list[str] | None = None) -> list[dict[str, Any]]:
        return [json.loads(line) for line in (self.out if out is None else out)]

    def reply(self, rid: Any, out: list[str] | None = None) -> dict[str, Any]:
        for msg in self.msgs(out):
            if msg.get("id") == rid and "method" not in msg:
                return msg
        raise AssertionError(f"no reply for id {rid}")

    def ok(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        conn: Any = None,
        out: list[str] | None = None,
    ) -> dict[str, Any]:
        rid = self.send(method, params, conn=conn)
        msg = self.reply(rid, out)
        assert "result" in msg, msg
        return msg["result"]

    def err(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        conn: Any = None,
        out: list[str] | None = None,
    ) -> dict[str, Any]:
        rid = self.send(method, params, conn=conn)
        msg = self.reply(rid, out)
        assert "error" in msg, msg
        return msg["error"]

    def events(
        self, sid: str | None = None, kind: str | None = None
    ) -> list[dict[str, Any]]:
        evs = [x["params"] for x in self.msgs() if x.get("method") == P.EVENT_METHOD]
        return [
            e
            for e in evs
            if (sid is None or e["sessionId"] == sid)
            and (kind is None or e["kind"] == kind)
        ]


# ---------------------------------------------------------------------------
# golden scenarios.  A step is ("c", method, params) | ("run",) | ("tick", n).
# ---------------------------------------------------------------------------

SCRIPT = {"fakeScript": [" alpha", " beta", " gamma", " delta", " epsilon", " zeta"]}


def scenarios() -> dict[str, list[tuple]]:
    scene = [
        ("c", "hello", {"token": ORCH}),
        (
            "c",
            "session.create",
            {
                "budget": 4096,
                "channel": "public",
                "visibleChannels": ["public"],
                "blocks": [
                    {
                        "id": "system",
                        "role": "system",
                        "text": "You are a narrator.",
                        "template": True,
                    },
                    {"id": "world", "role": "system", "text": "A harbor town at dusk."},
                ],
            },
        ),
        (
            "c",
            "session.clone",
            {"sessionId": "s1", "channel": "ada", "visibleChannels": ["public", "ada"]},
        ),
        (
            "c",
            "session.append",
            {
                "sessionId": "s2",
                "blocks": [
                    {"id": "secret-1", "text": "Ada hides a key.", "channel": "ada"}
                ],
            },
        ),
        (
            "c",
            "session.turn",
            {
                "sessionId": "s2",
                "user": "What does Ada do?",
                "maxTokens": 3,
                "sampling": SCRIPT,
            },
        ),
        ("run",),
        (
            "c",
            "session.generate",
            {
                "sessionId": "s2",
                "maxTokens": 8,
                "stop": ["delta"],
                "coalesceMs": 2,
                "sampling": {
                    "fakeScript": [" one", " two", " three", " delta", " five"]
                },
            },
        ),
        ("run",),
        (
            "c",
            "session.splice",
            {"sessionId": "s2", "blockId": "world", "text": "A mountain pass at dawn."},
        ),
        (
            "c",
            "session.splice",
            {
                "sessionId": "s2",
                "blockId": "world",
                "text": "Gulls cry.",
                "mode": "insert_after",
                "newBlockId": "ambient",
            },
        ),
        (
            "c",
            "session.clone",
            {"sessionId": "s2", "atBlock": "world", "ephemeral": True},
        ),
        ("c", "session.slice", {"sessionId": "s2", "fromBlock": "secret-1"}),
        ("c", "session.resize", {"sessionId": "s1", "budget": 8192}),
        ("c", "arena.status", {}),
        ("c", "session.drop", {"sessionId": "s3"}),
        ("c", "session.drop", {"sessionId": "s2"}),
        ("c", "session.drop", {"sessionId": "s1"}),
    ]
    busy = [
        ("c", "hello", {"token": ORCH}),
        (
            "c",
            "session.create",
            {
                "budget": 2048,
                "blocks": [
                    {"id": "a", "text": "alpha one"},
                    {"id": "b", "text": "beta two three"},
                ],
            },
        ),
        (
            "c",
            "session.generate",
            {"sessionId": "s1", "maxTokens": 4, "sampling": SCRIPT},
        ),
        ("tick", 1),
        ("c", "session.splice", {"sessionId": "s1", "blockId": "a", "text": "changed"}),
        ("c", "session.slice", {"sessionId": "s1", "atToken": 1}),
        ("c", "session.clone", {"sessionId": "s1", "atBlock": "a"}),
        ("c", "tool.yield", {"sessionId": "s1"}),
        ("c", "session.resize", {"sessionId": "s1", "budget": 1024}),
        ("c", "session.resize", {"sessionId": "s1", "budget": 4096}),
        ("c", "session.clone", {"sessionId": "s1"}),
        (
            "c",
            "session.append",
            {"sessionId": "s1", "blocks": [{"id": "late", "text": "queued text"}]},
        ),
        ("c", "session.generate", {"sessionId": "s1", "maxTokens": 1}),
        ("run",),
        ("c", "session.clone", {"sessionId": "s1", "atBlock": "a"}),
        (
            "c",
            "session.generate",
            {"sessionId": "s3", "maxTokens": 2, "sampling": SCRIPT},
        ),
        ("tick", 1),
        (
            "c",
            "session.splice",
            {
                "sessionId": "s3",
                "blockId": "a",
                "text": "interrupted",
                "onBusy": "interrupt",
            },
        ),
        ("run",),
    ]
    policy = [
        ("c", "session.create", {"budget": 64}),
        ("c", "hello", {"token": "nope"}),
        ("c", "hello", {"token": SCRIBE}),
        ("c", "session.create", {"budget": 100000}),
        (
            "c",
            "session.create",
            {
                "budget": 64,
                "visibleChannels": ["public", "ada"],
                "channel": "ada",
                "blocks": [{"id": "x", "text": "hello"}],
            },
        ),
        (
            "c",
            "session.append",
            {"sessionId": "s2", "blocks": [{"text": "leak", "channel": "bob"}]},
        ),
        (
            "c",
            "session.append",
            {"sessionId": "s2", "blocks": [{"text": "fine", "channel": "ada"}]},
        ),
        ("c", "session.create", {"budget": 64}),
        ("c", "session.nope", {}),
        ("c", "session.append", {"sessionId": "s1"}),
        ("c", "session.generate", {"sessionId": "zz"}),
        ("c", "board.post", {"boardId": "b", "text": "t"}),
    ]
    return {"native_scene": scene, "native_busy": busy, "native_policy": policy}


def engine_scenario() -> list[tuple]:
    """The engine protocol as the front speaks it (no auth, front-assigned ids)."""
    return [
        ("c", "engine.hello", {}),
        (
            "c",
            "session.create",
            {
                "sessionId": "s1",
                "budget": 1024,
                "channel": "public",
                "visibleChannels": ["public"],
                "meta": {"owner": "t1", "tier": "worker"},
                "blocks": [{"id": "system", "text": "be brief"}],
            },
        ),
        (
            "c",
            "session.generate",
            {"sessionId": "s1", "maxTokens": 3, "sampling": SCRIPT},
        ),
        ("tick", 1),
        (
            "c",
            "session.clone",
            {"sessionId": "s1", "newSessionId": "s2", "meta": {"owner": "t1"}},
        ),
        ("c", "session.splice", {"sessionId": "s1", "blockId": "system", "text": "x"}),
        ("run",),
        (
            "c",
            "session.clone",
            {"sessionId": "s1", "newSessionId": "s3", "atBlock": "system"},
        ),
        ("c", "kv.swap", {"sessionId": "s2", "to": "dram", "evict": True}),
        ("c", "session.append", {"sessionId": "s2", "blocks": [{"text": "more"}]}),
        ("c", "session.load", {"sessionId": "s2"}),
        ("c", "engine.sessions", {}),
        ("c", "engine.ping", {}),
        ("c", "board.post", {"boardId": "b", "text": "t"}),
        ("c", "session.drop", {"sessionId": "s3"}),
    ]


def record(steps: list[tuple], target: str) -> list[dict[str, Any]]:
    """Run ``steps`` against ``target`` ('front' or 'engine') and return golden rows."""
    rows: list[dict[str, Any]] = []
    if target == "front":
        rig = Rig()
        sink = rig.out
        feed = lambda line: rig.front.handle_line(rig.conn, line)  # noqa: E731
        run, tick = rig.run, rig.engine.tick
    else:
        eng = FakeEngine()
        sink = []
        econn = eng.attach(sink.append)
        feed = econn.send
        run, tick = eng.run_until_idle, eng.tick
    rid = 0
    for step in steps:
        if step[0] == "c":
            rid += 1
            line = P.encode(P.request(step[1], step[2], rid))
            rows.append({"dir": ">", "msg": json.loads(line)})
            mark = len(sink)
            feed(line)
            rows.extend({"dir": "<", "msg": json.loads(x)} for x in sink[mark:])
        else:
            op = {"op": step[0]} if step[0] == "run" else {"op": "tick", "n": step[1]}
            rows.append(op)
            mark = len(sink)
            if step[0] == "run":
                run()
            else:
                for _ in range(step[1]):
                    tick()
            rows.extend({"dir": "<", "msg": json.loads(x)} for x in sink[mark:])
    return rows


def dump(rows: list[dict[str, Any]]) -> str:
    return "".join(P.encode(r) + "\n" for r in rows)


def regen() -> None:
    GOLDEN.mkdir(parents=True, exist_ok=True)
    for name, steps in scenarios().items():
        (GOLDEN / f"{name}.jsonl").write_text(
            dump(record(steps, "front")), encoding="utf-8", newline="\n"
        )
    (GOLDEN / "engine_session.jsonl").write_text(
        dump(record(engine_scenario(), "engine")), encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    regen()
