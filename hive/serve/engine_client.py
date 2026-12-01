# SPDX-License-Identifier: Apache-2.0
"""EngineClient: the front's side of the engine protocol (H2 design, section 2).

The engine protocol is the native protocol's framing and verb names on a
loopback socket (8195), minus auth, plus ``engine.hello`` (shared secret),
``engine.sessions`` and ``engine.ping``.  This client is the one seam between
the front and an engine: ``FakeEngine`` in phase 0 and the C++ ``hive_resident``
in phase 1 both sit behind it, over a socket or, for deterministic tests, in
process.
"""

from __future__ import annotations

import socket
import sys
import threading
import time
from typing import Any, Callable

from . import protocol as P

Callback = Callable[[dict[str, Any]], None]
EventHandler = Callable[[dict[str, Any], str, int], None]


class EngineClient:
    """Async request/response over line-delimited JSON-RPC, with an event handler.

    ``request`` returns at once and calls ``callback(response_message)`` when the
    engine answers.  ``call`` blocks (for HTTP threads and tests).  Events arrive
    through ``on_event(params, raw_line, t0_ns)``; ``t0_ns`` is the
    ``perf_counter_ns`` at which the line was read, for the front-hop measure.
    """

    def __init__(self, secret: str | None = None) -> None:
        self.secret = secret
        self.on_event: EventHandler | None = None
        self.on_down: Callable[[], None] | None = None
        self.info: dict[str, Any] = {}
        self.connected = False
        self.ever_connected = False
        self._send: Callable[[str], None] | None = None
        self._sock: socket.socket | None = None
        self._pending: dict[int, Callback] = {}
        self._next_id = 0
        self._lock = threading.Lock()
        self._wlock = threading.Lock()

    # ------------------------------------------------------------ connection

    def connect_socket(
        self, host: str, port: int, timeout: float = 5.0
    ) -> dict[str, Any]:
        sock = socket.create_connection((host, port), timeout=timeout)
        sock.settimeout(None)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._sock = sock

        def send(line: str) -> None:
            with self._wlock:
                sock.sendall(line.encode("utf-8") + b"\n")

        self._send = send
        self.connected = True
        threading.Thread(target=self._read_loop, args=(sock,), daemon=True).start()
        return self._handshake()

    def connect_loopback(self, engine: Any) -> dict[str, Any]:
        """Attach to an in-process ``FakeEngine``; replies arrive on the caller's thread."""
        conn = engine.attach(lambda line: self._on_line(line, time.perf_counter_ns()))
        self._send = conn.send
        self.connected = True
        return self._handshake()

    def _handshake(self) -> dict[str, Any]:
        params = {"secret": self.secret} if self.secret is not None else {}
        try:
            self.info = self.call("engine.hello", params)
        except Exception:
            self.close()
            raise
        self.ever_connected = True
        return self.info

    def close(self) -> None:
        was = self.connected
        self.connected = False
        sock, self._sock = self._sock, None
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass
        self._fail_pending()
        if was and self.on_down is not None:
            self.on_down()

    def _fail_pending(self) -> None:
        with self._lock:
            pending, self._pending = self._pending, {}
        for rid, cb in pending.items():
            cb(
                P.error_response(
                    rid, P.ProtocolError(P.ENGINE_DOWN, "engine connection lost")
                )
            )

    # ----------------------------------------------------------------- wire

    def _read_loop(self, sock: socket.socket) -> None:
        try:
            with sock.makefile("rb") as reader:
                for raw in reader:
                    t0 = time.perf_counter_ns()
                    if raw.strip() and not self._on_line(
                        raw.decode("utf-8", "replace").rstrip("\r\n"), t0
                    ):
                        break
        except OSError:
            pass
        if self._sock is sock:
            self.close()

    def _on_line(self, line: str, t0: int) -> bool:
        """Handle one line; False means the stream is broken and the read loop must stop."""
        try:
            msg = P.decode(line)
        except P.ProtocolError as exc:
            # A reply we cannot parse may be the one a pending request waits
            # for, so the connection is dropped and pending requests fail.
            print(
                f"hive.serve: malformed engine line, dropping connection: {exc}",
                file=sys.stderr,
            )
            self.close()
            return False
        kind = P.kind_of(msg)
        if kind == "notification":
            if msg["method"] == P.EVENT_METHOD and self.on_event is not None:
                self.on_event(msg.get("params") or {}, line, t0)
            return True
        if kind in ("result", "error"):
            with self._lock:
                cb = self._pending.pop(msg["id"], None)
            if cb is not None:
                cb(msg)
        return True

    def request(
        self, method: str, params: dict[str, Any] | None, callback: Callback
    ) -> int:
        if not self.connected or self._send is None:
            callback(
                P.error_response(None, P.ProtocolError(P.ENGINE_DOWN, "engine is down"))
            )
            return -1
        with self._lock:
            self._next_id += 1
            rid = self._next_id
            self._pending[rid] = callback
        try:
            self._send(P.encode(P.request(method, params, rid)))
        except OSError:
            with self._lock:
                self._pending.pop(rid, None)
            callback(
                P.error_response(
                    rid, P.ProtocolError(P.ENGINE_DOWN, "engine write failed")
                )
            )
        return rid

    def call(
        self, method: str, params: dict[str, Any] | None = None, timeout: float = 10.0
    ) -> Any:
        done = threading.Event()
        box: list[dict[str, Any]] = []

        def cb(msg: dict[str, Any]) -> None:
            box.append(msg)
            done.set()

        self.request(method, params, cb)
        if not done.wait(timeout):
            raise P.ProtocolError(
                P.ENGINE_DOWN, f"engine did not answer {method} in {timeout}s"
            )
        msg = box[0]
        if "error" in msg:
            raise P.ProtocolError.from_error(msg["error"])
        return msg["result"]

    # ------------------------------------------------------------ properties

    @property
    def verbs(self) -> list[str]:
        return list(self.info.get("verbs", []))

    @property
    def model(self) -> dict[str, Any]:
        return dict(self.info.get("model", {}))

    @property
    def phase(self) -> int:
        return int(self.info.get("phase", 0))
