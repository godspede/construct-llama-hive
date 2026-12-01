# SPDX-License-Identifier: Apache-2.0
"""The policy front (H2 design, sections 2, 3.1, 8.1).

``Front`` owns tokens, tiers, quotas and the leak firewall, and forwards every
admitted verb to the engine through an :class:`EngineClient`.  It reuses
``TokenQuotaPolicy`` and ``segment_leak`` from ``hive.mcp_server``.

Concurrency follows section 8.1: one ``RLock`` covers check-and-reserve (quota,
firewall, the session table) and is released before the verb is sent.  It is
never held across a stream.  Nothing here blocks on the engine: a request is
forwarded with a callback, so a ``cancel`` can overtake a running ``generate``
on the same socket.
"""

from __future__ import annotations

import collections
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable

from hive import mcp_server as m

from . import protocol as P
from .blocks import align_up
from .engine_client import EngineClient

HOP_SAMPLES = 200_000


class ClientConn:
    """One native client connection: a line writer plus its auth context."""

    def __init__(self, writer: Callable[[str], None], peer: str = "") -> None:
        self._writer = writer
        self.peer = peer
        self.auth: m.AuthContext | None = None
        self.closed = False
        self._lock = threading.Lock()

    def write(self, line: str) -> bool:
        if self.closed:
            return False
        try:
            with self._lock:
                self._writer(line)
            return True
        except OSError:
            self.closed = True
            return False

    def send(self, msg: dict[str, Any]) -> bool:
        return self.write(P.encode(msg))


@dataclass
class Rec:
    """The front's record of one engine session."""

    session_id: str
    owner: str
    tier: str
    budget: int
    channel: str
    visible: list[str]
    conn: ClientConn | None
    pinned: bool = False
    ephemeral: bool = False
    state: str = "idle"
    lost: bool = False
    pending: bool = True  # reserved, not yet confirmed by the engine

    def meta(self) -> dict[str, Any]:
        return {
            "owner": self.owner,
            "tier": self.tier,
            "channel": self.channel,
            "visible": list(self.visible),
            "ephemeral": self.ephemeral,
        }


def _denied(reason: str) -> P.ProtocolError:
    return P.ProtocolError(P.QUOTA_DENIED, reason)


class Front:
    def __init__(
        self, engine: EngineClient, policy: m.TokenQuotaPolicy | None = None
    ) -> None:
        self.engine = engine
        self.policy = policy or m.TokenQuotaPolicy()
        self.lock = threading.RLock()
        self.sessions: dict[str, Rec] = {}
        self.conns: set[ClientConn] = set()
        self.counter = 0
        self.hop_ns: collections.deque[int] = collections.deque(maxlen=HOP_SAMPLES)
        engine.on_event = self._on_engine_event
        engine.on_down = self._on_engine_down

    # --------------------------------------------------------------- health

    def health(self) -> dict[str, Any]:
        if not self.engine.connected:
            status = "engine_down" if self.engine.ever_connected else "loading"
        elif any(r.lost for r in self.sessions.values()):
            status = "degraded"
        else:
            status = "ready"
        return {
            "status": status,
            "protocol": P.PROTOCOL,
            "engine": self.engine.info.get("engine"),
            "phase": self.engine.phase if self.engine.connected else None,
            "sessions": len(self.sessions),
        }

    def recover(self) -> int:
        """Rebuild the session table from the engine's ``engine.sessions`` (front restart, reconnect)."""
        rows = self.engine.call("engine.sessions")["sessions"]
        n = 0
        with self.lock:
            live = {r["sessionId"] for r in rows}
            for row in rows:
                meta = row.get("meta") or {}
                tier = meta.get("tier", m.DEFAULT_TIER)
                self.sessions[row["sessionId"]] = Rec(
                    row["sessionId"],
                    meta.get("owner", "legacy"),
                    tier,
                    row["budget"],
                    meta.get("channel", "public"),
                    list(meta.get("visible", ["public"])),
                    None,
                    ephemeral=bool(meta.get("ephemeral")),
                    state=row["state"],
                    pending=False,
                )
                n += 1
            for sid, rec in self.sessions.items():
                if sid not in live:
                    rec.lost = True
            for sid in live:
                digits = "".join(ch for ch in sid if ch.isdigit())
                if digits:
                    self.counter = max(self.counter, int(digits))
        return n

    def _on_engine_down(self) -> None:
        with self.lock:
            for rec in self.sessions.values():
                rec.lost = True

    # ------------------------------------------------------------ connection

    def open(self, writer: Callable[[str], None], peer: str = "") -> ClientConn:
        conn = ClientConn(writer, peer)
        with self.lock:
            self.conns.add(conn)
        return conn

    def close(self, conn: ClientConn) -> None:
        conn.closed = True
        with self.lock:
            self.conns.discard(conn)
            for rec in self.sessions.values():
                if rec.conn is conn:
                    rec.conn = None

    # --------------------------------------------------------------- inbound

    def handle_line(self, conn: ClientConn, line: str | bytes) -> None:
        rid = None
        try:
            msg = P.decode(line)
            if P.kind_of(msg) != "request":
                return
            rid = msg["id"]
            self._handle(conn, rid, msg["method"], msg.get("params"))
        except P.ProtocolError as exc:
            conn.send(P.error_response(rid, exc))
        except Exception as exc:  # a front bug must not kill the connection
            conn.send(
                P.error_response(
                    rid,
                    P.ProtocolError(P.INTERNAL_ERROR, f"{type(exc).__name__}: {exc}"),
                )
            )

    def _handle(
        self, conn: ClientConn, rid: Any, method: str, params: dict[str, Any] | None
    ) -> None:
        if method == "hello":
            P.validate_params(method, params)
            return self._hello(conn, rid, params or {})
        if conn.auth is None:
            raise P.ProtocolError(P.UNAUTHENTICATED, "call hello first")
        verb = P.verb_for(method)
        params = P.validate_params(method, params)
        if method not in self.engine.verbs:
            raise P.ProtocolError(
                P.UNSUPPORTED_PHASE,
                f"{method} arrives in phase {verb.phase}",
                {"phase": verb.phase, "enginePhase": self.engine.phase},
            )
        if not self.engine.connected:
            raise P.ProtocolError(P.ENGINE_DOWN, "engine is down")
        auth = conn.auth
        fwd = dict(params)
        rec: Rec | None = None
        if verb.session:
            rec = self._authorize(auth, params["sessionId"])
            if rec.lost:
                raise P.ProtocolError(
                    P.BAD_STATE,
                    f"{rec.session_id} is lost; rebuild it from its block log",
                    {"state": "lost"},
                )
            rec.conn = conn

        def respond(resp: dict[str, Any]) -> None:
            self._respond(conn, rid, resp)

        done: Callable[[dict[str, Any]], None] = respond
        if method == "session.create":
            fwd, done = self._create(conn, rid, auth, fwd)
        elif method == "session.clone":
            fwd, done = self._clone(conn, rid, auth, rec, fwd)  # type: ignore[arg-type]
        elif method == "session.resize":
            fwd, done = self._resize(conn, rid, auth, rec, fwd)  # type: ignore[arg-type]
        elif method == "session.drop":
            done = self._drop(conn, rid, rec)  # type: ignore[arg-type]
        elif method == "session.pin":
            self._check_pin(auth, rec, params["pinned"])  # type: ignore[arg-type]
            done = self._pin_done(conn, rid, rec, params["pinned"])  # type: ignore[arg-type]
        elif method == "arena.status":

            def respond_arena(resp: dict[str, Any]) -> None:
                self._respond(conn, rid, self._filter_arena(auth, resp))

            done = respond_arena
        elif (
            method in ("session.append", "session.splice", "tool.resume")
            and rec is not None
        ):
            self._firewall(rec, method, params)
        elif method == "session.turn" and rec is not None:
            self._firewall(rec, method, {"blocks": [{"text": params["user"]}]})
        self.engine.request(method, fwd, done)

    def _hello(self, conn: ClientConn, rid: Any, params: dict[str, Any]) -> None:
        try:
            auth = self.policy.resolve(params.get("token"))
        except m.QuotaDenied as exc:
            raise P.ProtocolError(P.UNAUTHENTICATED, str(exc)) from None
        conn.auth = auth
        conn.send(
            P.result(
                rid,
                {
                    "protocol": P.PROTOCOL,
                    "verbs": ["hello"] + self.engine.verbs,
                    "phase": self.engine.phase,
                    "engine": self.engine.info.get("engine"),
                    "model": self.engine.model,
                    "tier": auth.tier,
                    "tokenId": auth.token_id,
                    "quota": {
                        "maxSessionCells": auth.quota.max_session_cells,
                        "maxTotalCells": auth.quota.max_total_cells,
                        "maxSessions": auth.quota.max_sessions,
                        "allowPinned": auth.quota.allow_pinned_vram,
                        "maxPinnedCells": auth.quota.max_pinned_cells,
                    },
                },
            )
        )

    # --------------------------------------------------------------- policy

    def _authorize(self, auth: m.AuthContext, session_id: str) -> Rec:
        with self.lock:
            rec = self.sessions.get(session_id)
        if rec is None or rec.pending or not self._can_see(auth, rec):
            raise P.ProtocolError(P.NOT_FOUND, f"no session {session_id!r}")
        return rec

    @staticmethod
    def _can_see(auth: m.AuthContext, rec: Rec) -> bool:
        return not auth.enforced or auth.is_orchestrator or rec.owner == auth.token_id

    def _owned(self, auth: m.AuthContext) -> list[Rec]:
        return [
            r for r in self.sessions.values() if r.owner == auth.token_id and not r.lost
        ]

    def _reserve(self, auth: m.AuthContext, rec: Rec, replacing: int = 0) -> None:
        """Quota check in M13's order (session, total, count, pin).  Caller holds the lock."""
        q = auth.quota
        if rec.budget > q.max_session_cells:
            raise _denied(
                f"quota_session_cells: {rec.budget} > {q.max_session_cells} for {auth.tier}"
            )
        mine = self._owned(auth)
        total = sum(r.budget for r in mine) - replacing + rec.budget
        if total > q.max_total_cells:
            raise _denied(
                f"quota_total_cells: {total} > {q.max_total_cells} for {auth.tier}"
            )

    def _firewall(self, rec: Rec, method: str, params: dict[str, Any]) -> None:
        """Leak firewall: every block's encode set must be visible to the target view."""
        segs: list[dict[str, Any]]
        if method == "session.splice":
            segs = [{k: params[k] for k in ("channel", "encode_set") if k in params}]
        else:
            segs = list(params.get("blocks", []))
        for seg in segs:
            leak = m.segment_leak(rec.session_id, rec.visible, seg)
            if leak:
                raise P.ProtocolError(
                    P.LEAK_VIOLATION, leak, {"sessionId": rec.session_id}
                )

    def _next_id(self) -> str:
        self.counter += 1
        return f"s{self.counter}"

    def _create(
        self, conn: ClientConn, rid: Any, auth: m.AuthContext, p: dict[str, Any]
    ):
        budget = align_up(p["budget"])
        channel = p.get("channel", "public")
        visible = list(p.get("visibleChannels") or sorted({"public", channel}))
        with self.lock:
            rec = Rec(
                self._next_id(),
                auth.token_id,
                auth.tier,
                budget,
                channel,
                visible,
                conn,
                pinned=bool(p.get("pin")),
                pending=True,
            )
            if len(self._owned(auth)) >= auth.quota.max_sessions:
                raise _denied(
                    f"quota_session_count: {auth.quota.max_sessions} sessions for {auth.tier}"
                )
            self._reserve(auth, rec)
            if rec.pinned:
                self._check_pin(auth, rec, True)
            self._firewall(rec, "session.create", p)
            self.sessions[rec.session_id] = rec
        fwd = {
            **p,
            "budget": budget,
            "sessionId": rec.session_id,
            "channel": channel,
            "visibleChannels": visible,
            "meta": rec.meta(),
        }

        def done(resp: dict[str, Any]) -> None:
            with self.lock:
                if "error" in resp:
                    self.sessions.pop(rec.session_id, None)
                else:
                    rec.pending = False
            self._respond(conn, rid, resp)

        return fwd, done

    def _clone(
        self,
        conn: ClientConn,
        rid: Any,
        auth: m.AuthContext,
        src: Rec,
        p: dict[str, Any],
    ):
        visible = p.get("visibleChannels")
        if visible is not None and auth.enforced and "*" not in src.visible:
            widened = set(visible) - set(src.visible)
            if widened:
                raise _denied(
                    "token_channel_escalation: child visibleChannels "
                    f"{sorted(widened)} exceed the source view"
                )
        budget = align_up(p["budget"]) if "budget" in p else src.budget
        with self.lock:
            rec = Rec(
                self._next_id(),
                auth.token_id,
                auth.tier,
                budget,
                p.get("channel", src.channel),
                list(visible if visible is not None else src.visible),
                conn,
                ephemeral=bool(p.get("ephemeral")),
                pending=True,
            )
            if len(self._owned(auth)) >= auth.quota.max_sessions:
                raise _denied(
                    f"quota_session_count: {auth.quota.max_sessions} sessions for {auth.tier}"
                )
            self._reserve(auth, rec)
            self.sessions[rec.session_id] = rec
        fwd = {
            **p,
            "budget": budget,
            "newSessionId": rec.session_id,
            "channel": rec.channel,
            "visibleChannels": rec.visible,
            "meta": rec.meta(),
        }

        def done(resp: dict[str, Any]) -> None:
            with self.lock:
                if "error" in resp:
                    self.sessions.pop(rec.session_id, None)
                else:
                    rec.pending = False
            self._respond(conn, rid, resp)

        return fwd, done

    def _resize(
        self,
        conn: ClientConn,
        rid: Any,
        auth: m.AuthContext,
        rec: Rec,
        p: dict[str, Any],
    ):
        budget = align_up(p["budget"])
        old = rec.budget
        if budget > old:
            with self.lock:
                probe = Rec(
                    rec.session_id,
                    rec.owner,
                    rec.tier,
                    budget,
                    rec.channel,
                    rec.visible,
                    None,
                )
                self._reserve(auth, probe, replacing=old)

        def done(resp: dict[str, Any]) -> None:
            if "result" in resp:
                with self.lock:
                    rec.budget = resp["result"].get("budget", budget)
            self._respond(conn, rid, resp)

        return {**p, "budget": budget}, done

    def _check_pin(self, auth: m.AuthContext, rec: Rec, pinned: bool) -> None:
        if not pinned:
            return
        q = auth.quota
        if not q.allow_pinned_vram:
            raise _denied(f"quota_pin: {auth.tier} may not pin VRAM")
        total = (
            sum(r.budget for r in self._owned(auth) if r.pinned and r is not rec)
            + rec.budget
        )
        if total > q.max_pinned_cells:
            raise _denied(
                f"quota_pinned_cells: {total} > {q.max_pinned_cells} for {auth.tier}"
            )

    def _pin_done(self, conn: ClientConn, rid: Any, rec: Rec, pinned: bool):
        def done(resp: dict[str, Any]) -> None:
            if "result" in resp:
                rec.pinned = pinned
            self._respond(conn, rid, resp)

        return done

    def _drop(self, conn: ClientConn, rid: Any, rec: Rec):
        def done(resp: dict[str, Any]) -> None:
            if "result" in resp:
                with self.lock:
                    self.sessions.pop(rec.session_id, None)
            self._respond(conn, rid, resp)

        return done

    def _filter_arena(
        self, auth: m.AuthContext, resp: dict[str, Any]
    ) -> dict[str, Any]:
        if "result" not in resp:
            return resp
        out = dict(resp["result"])
        rows = out.get("sessions", {})
        with self.lock:
            out["sessions"] = {
                sid: row
                for sid, row in rows.items()
                if sid in self.sessions and self._can_see(auth, self.sessions[sid])
            }
        return {**resp, "result": out}

    def arena(self, auth: m.AuthContext) -> dict[str, Any]:
        """The HTTP ``/arena`` view: the engine's status filtered to what ``auth`` may see."""
        resp = {"result": self.engine.call("arena.status")}
        return self._filter_arena(auth, resp)["result"]

    # -------------------------------------------------------------- outbound

    def _respond(self, conn: ClientConn, rid: Any, resp: dict[str, Any]) -> None:
        conn.send({**resp, "id": rid})

    def _on_engine_event(self, params: dict[str, Any], line: str, t0: int) -> None:
        rec = self.sessions.get(params.get("sessionId", ""))
        if rec is None:
            return
        if params.get("kind") == "state":
            rec.state = params.get("state", rec.state)
        conn = rec.conn
        if conn is not None and conn.write(line):
            self.hop_ns.append(time.perf_counter_ns() - t0)

    def hop_percentile(self, q: float = 99.0) -> float:
        """The ``q``-th percentile of front-hop time in milliseconds (0 if no samples)."""
        data = sorted(self.hop_ns)
        if not data:
            return 0.0
        return data[min(len(data) - 1, int(len(data) * q / 100.0))] / 1e6
