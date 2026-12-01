# SPDX-License-Identifier: Apache-2.0
"""Listeners and the command line for ``python -m hive.serve`` (H2 design, 7.1).

* 8194: the native protocol, one JSON-RPC message per line over TCP.
* 8193: HTTP, ``/health`` and ``/arena`` (alias ``/api/hive/arena``).
* 8195: the engine socket the front connects to (loopback only).

All three are loopback unless ``--allow-remote-bind`` is given (the engine
socket never is).  ``--fake-engine`` runs a ``FakeEngine`` in this process on
the engine port, so the front still talks to it through a real socket.
"""

from __future__ import annotations

import argparse
import json
import socket
import socketserver
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from hive import mcp_server as m

from . import protocol as P
from .engine_client import EngineClient
from .fake_engine import FakeEngine
from .front import Front


class NativeServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, addr: tuple[str, int], front: Front) -> None:
        self.front = front
        super().__init__(addr, _NativeHandler)


class _NativeHandler(socketserver.StreamRequestHandler):
    def handle(self) -> None:
        front: Front = self.server.front  # type: ignore[attr-defined]
        sock = self.request
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.settimeout(None)

        def write(line: str) -> None:
            sock.sendall(line.encode("utf-8") + b"\n")

        conn = front.open(write, str(self.client_address))
        try:
            for raw in self.rfile:
                if raw.strip():
                    front.handle_line(conn, raw.rstrip(b"\r\n"))
        except OSError:
            pass
        finally:
            front.close(conn)


class HttpServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, addr: tuple[str, int], front: Front) -> None:
        self.front = front
        super().__init__(addr, _HttpHandler)


class _HttpHandler(BaseHTTPRequestHandler):
    server_version = "hive-serve/0"

    def log_message(self, fmt: str, *args: Any) -> None:  # quiet
        pass

    def _json(self, status: int, body: Any) -> None:
        data = json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        front: Front = self.server.front  # type: ignore[attr-defined]
        path = self.path.split("?", 1)[0].rstrip("/")
        if path == "/health":
            health = front.health()
            self._json(200 if health["status"] == "ready" else 503, health)
        elif path in ("/arena", "/api/hive/arena"):
            bearer = self.headers.get("Authorization", "")
            token = bearer[7:].strip() if bearer.lower().startswith("bearer ") else None
            try:
                auth = front.policy.resolve(token)
                if not front.engine.connected:
                    raise P.ProtocolError(P.ENGINE_DOWN, "engine is down")
                self._json(200, front.arena(auth))
            except m.QuotaDenied as exc:
                self._json(401, {"error": str(exc)})
            except P.ProtocolError as exc:
                self._json(503 if exc.code == P.ENGINE_DOWN else 500, exc.as_error())
        else:
            self._json(404, {"error": "not found", "paths": ["/health", "/arena"]})


def _tokens(pairs: list[str]) -> dict[str, str]:
    out = {}
    for pair in pairs:
        token, _, tier = pair.rpartition("=")
        if not token or tier not in m.TIER_RANK:
            raise SystemExit(
                f"--token wants TOKEN=TIER with tier in {sorted(m.TIER_RANK)}: {pair!r}"
            )
        out[token] = tier
    return out


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m hive.serve", description=__doc__.split("\n\n")[0]
    )
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--native-port", type=int, default=P.DEFAULT_NATIVE_PORT)
    ap.add_argument("--http-port", type=int, default=P.DEFAULT_HTTP_PORT)
    ap.add_argument("--engine-host", default="127.0.0.1")
    ap.add_argument("--engine-port", type=int, default=P.DEFAULT_ENGINE_PORT)
    ap.add_argument(
        "--engine-secret", default=None, help="shared secret for engine.hello"
    )
    ap.add_argument(
        "--fake-engine", action="store_true", help="run a FakeEngine on the engine port"
    )
    ap.add_argument("--token", action="append", default=[], metavar="TOKEN=TIER")
    ap.add_argument("--require-token", action="store_true")
    ap.add_argument(
        "--default-tier", default=m.DEFAULT_TIER, choices=sorted(m.TIER_RANK)
    )
    ap.add_argument("--allow-remote-bind", action="store_true")
    return ap


class Running:
    """Everything ``serve`` started, so a test or a signal handler can stop it."""

    def __init__(self) -> None:
        self.front: Front
        self.native: NativeServer
        self.http: HttpServer
        self.engine: EngineClient
        self.fake: FakeEngine | None = None
        self._threads: list[threading.Thread] = []
        self._stop = threading.Event()

    @property
    def native_port(self) -> int:
        return self.native.server_address[1]

    @property
    def http_port(self) -> int:
        return self.http.server_address[1]

    def shutdown(self) -> None:
        self._stop.set()
        for srv in (self.native, self.http):
            srv.shutdown()
            srv.server_close()
        self.engine.on_down = None
        self.engine.close()
        if self.fake is not None:
            self.fake.stop()


def _reconnect_loop(run: Running, host: str, port: int) -> None:
    """Re-attach to the engine after a drop, then rebuild the table from ``engine.sessions``."""
    while not run._stop.wait(1.0):
        if run.engine.connected:
            continue
        try:
            run.engine.connect_socket(host, port)
            run.front.recover()
        except (OSError, P.ProtocolError):
            pass


def serve(args: argparse.Namespace) -> Running:
    host = m.validate_bind_host(args.host, args.allow_remote_bind)
    run = Running()
    if args.fake_engine:
        run.fake = FakeEngine(secret=args.engine_secret)
        args.engine_port = run.fake.serve("127.0.0.1", args.engine_port)
    policy = m.TokenQuotaPolicy(
        _tokens(args.token),
        default_tier=args.default_tier,
        require_token=args.require_token,
    )
    run.engine = EngineClient(secret=args.engine_secret)
    run.front = Front(run.engine, policy)
    try:
        run.engine.connect_socket(args.engine_host, args.engine_port)
        run.front.recover()
    except OSError:
        pass  # /health reads "loading"; the loop below keeps trying
    run.native = NativeServer((host, args.native_port), run.front)
    run.http = HttpServer((host, args.http_port), run.front)
    for target in (run.native.serve_forever, run.http.serve_forever):
        t = threading.Thread(target=target, daemon=True)
        t.start()
        run._threads.append(t)
    t = threading.Thread(
        target=_reconnect_loop,
        args=(run, args.engine_host, args.engine_port),
        daemon=True,
    )
    t.start()
    run._threads.append(t)
    return run


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        run = serve(args)
    except (m.BindRefused, OSError) as exc:
        print(f"hive.serve: {exc}", file=sys.stderr)
        return 2
    print(
        f"hive.serve: native {run.native_port}, http {run.http_port}, "
        f"engine {'fake' if run.fake else 'external'} on {args.engine_port}",
        flush=True,
    )
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        pass
    finally:
        run.shutdown()
    return 0
