# SPDX-License-Identifier: Apache-2.0
"""H2 phase 0: front hop latency over a real engine socket, and the ``hive.serve`` process smoke."""

from __future__ import annotations

import json
import socket
import threading
import time
import urllib.error
import urllib.request

from h2_support import ORCH, make_policy
from hive.serve import protocol as P
from hive.serve.engine_client import EngineClient
from hive.serve.fake_engine import FakeEngine
from hive.serve.front import Front
from hive.serve.server import build_parser, serve

HOP_BOUND_MS = 5.0  # generous for a loaded CI box; the design target is 1 ms


def test_front_hop_p99(capsys):
    eng = FakeEngine()
    port = eng.serve("127.0.0.1", 0)
    client = EngineClient()
    front = Front(client, make_policy())
    out: list[str] = []
    done = threading.Event()

    def sink(line: str) -> None:
        out.append(line)
        if '"stop"' in line and '"result"' in line:
            done.set()

    try:
        client.connect_socket("127.0.0.1", port)
        conn = front.open(sink)
        front.handle_line(conn, P.encode(P.request("hello", {"token": ORCH}, 1)))
        front.handle_line(
            conn, P.encode(P.request("session.create", {"budget": 8192}, 2))
        )
        deadline = time.monotonic() + 10
        while not any('"id":2' in x for x in out) and time.monotonic() < deadline:
            time.sleep(
                0.005
            )  # a client waits for the create reply before it uses the id
        words = [f" w{i}" for i in range(1500)]
        front.handle_line(
            conn,
            P.encode(
                P.request(
                    "session.generate",
                    {
                        "sessionId": "s1",
                        "maxTokens": 1500,
                        "coalesceMs": 0,
                        "sampling": {"fakeScript": words},
                    },
                    3,
                )
            ),
        )
        assert done.wait(30), (
            "generate did not finish: "
            + " | ".join(x[:160] for x in out[:6])
            + f" ({len(out)} lines)"
        )
        tokens = [json.loads(x) for x in out if '"kind":"token"' in x]
        assert tokens, "no token events reached the client"
        p99 = front.hop_percentile(99.0)
        samples = len(front.hop_ns)
        assert samples >= 1000
        print(f"front-hop p99 = {p99:.3f} ms over {samples} events")
        assert p99 < HOP_BOUND_MS
    finally:
        client.on_down = None
        client.close()
        eng.stop()
    with capsys.disabled():
        print(f"\nH2P0 front-hop p99 {p99:.3f} ms ({samples} events)")


def _get(port: int, path: str, token: str | None = None):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}")
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


def test_serve_fake_engine_health_and_native_verbs():
    args = build_parser().parse_args(
        [
            "--fake-engine",
            "--native-port",
            "0",
            "--http-port",
            "0",
            "--engine-port",
            "0",
            "--token",
            f"{ORCH}=orchestrator",
        ]
    )
    run = serve(args)
    try:
        status, health = _get(run.http_port, "/health")
        assert status == 200 and health["status"] == "ready"
        sock = socket.create_connection(("127.0.0.1", run.native_port), timeout=5)
        rf = sock.makefile("rb")

        def call(method, params, rid):
            sock.sendall(P.encode(P.request(method, params, rid)).encode() + b"\n")
            while True:
                msg = json.loads(rf.readline())
                if msg.get("id") == rid:
                    return msg

        assert call("hello", {"token": ORCH}, 1)["result"]["tier"] == "orchestrator"
        created = call(
            "session.create", {"budget": 256, "visibleChannels": ["public"]}, 2
        )["result"]
        sid = created["sessionId"]
        leak = call(
            "session.append",
            {"sessionId": sid, "blocks": [{"text": "x", "channel": "bob"}]},
            3,
        )
        assert leak["error"]["code"] == P.LEAK_VIOLATION
        gen = call(
            "session.generate",
            {
                "sessionId": sid,
                "maxTokens": 3,
                "sampling": {"fakeScript": [" a", " b", " c"]},
            },
            4,
        )
        assert gen["result"]["tokens"] == 3
        status, arena = _get(run.http_port, "/arena", ORCH)
        assert status == 200 and "sessions" in arena
        assert _get(run.http_port, "/arena", "bad")[0] == 401
        sock.close()
    finally:
        run.shutdown()


def test_health_is_loading_without_engine():
    args = build_parser().parse_args(
        ["--native-port", "0", "--http-port", "0", "--engine-port", "1"]
    )
    run = serve(args)
    try:
        status, health = _get(run.http_port, "/health")
        assert status == 503 and health["status"] != "ready"
        time.sleep(0)
    finally:
        run.shutdown()
