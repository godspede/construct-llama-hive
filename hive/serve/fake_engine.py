# SPDX-License-Identifier: Apache-2.0
"""FakeEngine: a Python stand-in for ``hive_resident`` (H2 design, sections 2, 8).

It speaks the engine protocol (JSON-RPC lines, see :mod:`hive.serve.protocol`)
and keeps a fake token mirror and block table per session.  It models the
section 8.2 session states and the section 8.3 verb-on-busy matrix, including
the review-log rule: ``clone`` at a block before the cursor is rejected while
the source generates, and runs as a full clone plus a rebuild when it is idle.

There is no model.  Tokens are CRC32 ids of whitespace pieces; generated text
is a deterministic function of position and seed, so a clone taken mid-turn
continues exactly as its source would.  Verbs of phase 4+ answer
``unsupported_phase``.

Two ways to drive it:

* in process: ``conn = engine.attach(emit)``, ``conn.send(line)``, then
  ``engine.run_until_idle()`` (deterministic, no threads);
* over a loopback socket: ``engine.serve(host, port)`` starts an accept thread
  and an engine thread that ticks (one decode step across every generating
  session, then back to the control queue).
"""

from __future__ import annotations

import json
import re
import secrets
import socket
import sys
import threading
import zlib
from dataclasses import dataclass, field
from typing import Any, Callable

from . import protocol as P
from .blocks import (
    BlockError,
    BlockTable,
    budget_is_aligned,
    budget_warning,
    rebuild_cost,
)

IMPLEMENTED_PHASE = 3  # P1 verbs, P2 swap/yield/pin, P3 implant bookkeeping
UNSUPPORTED = {
    "board.post",
    "neuralese.send",
    "monitor.inspect",
    "monitor.tee",
    "arena.subscribe",
}
_PIECE = re.compile(r"\s*\S+|\s+")


class Vocab:
    """CRC32 piece ids with a reverse map, so text round-trips."""

    def __init__(self) -> None:
        self.pieces: dict[int, str] = {}

    def encode(self, text: str) -> list[int]:
        ids = []
        for piece in _PIECE.findall(text):
            tid = 256 + zlib.crc32(piece.encode("utf-8")) % 50000
            self.pieces.setdefault(tid, piece)
            ids.append(tid)
        return ids

    def decode(self, ids: list[int]) -> str:
        return "".join(self.pieces.get(i, f"<{i}>") for i in ids)


@dataclass
class Gen:
    rid: Any
    conn: "Conn"
    params: dict[str, Any]
    block_id: str
    start: int
    extra: dict[str, Any] = field(default_factory=dict)
    ids: list[int] = field(default_factory=list)
    text: str = ""
    buf_ids: list[int] = field(default_factory=list)
    buf_text: str = ""
    buf_pos: int = 0
    word: int = 0
    cancel: bool = False


@dataclass
class FSession:
    id: str
    slot: int
    budget: int
    meta: dict[str, Any]
    channel: str = "public"
    visible: list[str] = field(default_factory=lambda: ["public"])
    tokens: list[int] = field(default_factory=list)
    table: BlockTable = field(default_factory=BlockTable)
    state: str = "idle"
    gen: Gen | None = None
    last_gen: dict[str, Any] | None = None
    at_tool_call: bool = False
    pinned: bool = False
    board_reader: bool = False
    implants: list[dict[str, Any]] = field(default_factory=list)
    pending: list[tuple[Any, "Conn", Callable[[], None]]] = field(default_factory=list)
    n_gen: int = 0
    n_auto: int = 0
    warned: bool = False
    ephemeral: bool = False

    @property
    def used(self) -> int:
        return len(self.tokens)


class Conn:
    """One attached front: its emit function and auth state."""

    def __init__(self, engine: "FakeEngine", emit: Callable[[str], None]) -> None:
        self.engine = engine
        self.emit = emit
        self.authed = engine.secret is None

    def send(self, line: str) -> None:
        self.engine.handle_line(line, self)


class FakeEngine:
    def __init__(
        self, n_ctx: int = 262144, n_seq_max: int = 8, secret: str | None = None
    ) -> None:
        self.n_ctx = n_ctx
        self.n_seq_max = n_seq_max
        self.secret = secret
        self.vocab = Vocab()
        self.sessions: dict[str, FSession] = {}
        self.pool: dict[str, dict[str, Any]] = {}  # session id -> saved snapshot
        self.lock = threading.RLock()
        self.sink: Conn | None = None  # where events go: the latest attached front
        self.counter = 0
        self.running = False
        self._wake = threading.Condition()
        self._threads: list[threading.Thread] = []
        self._server: socket.socket | None = None

    # ------------------------------------------------------------- plumbing

    def attach(self, emit: Callable[[str], None]) -> Conn:
        conn = Conn(self, emit)
        with self.lock:
            self.sink = conn
        return conn

    def verbs(self) -> list[str]:
        return [
            n
            for n, v in P.VERBS.items()
            if v.phase <= IMPLEMENTED_PHASE and n not in UNSUPPORTED and n != "hello"
        ]

    def _out(self, conn: Conn, msg: dict[str, Any]) -> None:
        conn.emit(P.encode(msg))

    def _event(self, sid: str, kind: str, **payload: Any) -> None:
        if self.sink is not None:
            self._out(self.sink, P.event(sid, kind, **payload))

    def handle_line(self, line: str, conn: Conn) -> None:
        try:
            msg = P.decode(line)
        except P.ProtocolError as exc:
            self._out(conn, P.error_response(None, exc))
            return
        if P.kind_of(msg) != "request":
            return
        rid = msg["id"]
        try:
            with self.lock:
                self._dispatch(msg["method"], msg.get("params") or {}, rid, conn)
        except P.ProtocolError as exc:
            self._out(conn, P.error_response(rid, exc))
        except BlockError as exc:
            self._out(
                conn, P.error_response(rid, P.ProtocolError(P.NOT_FOUND, str(exc)))
            )
        self._notify()

    def _reply(self, conn: Conn, rid: Any, value: Any) -> None:
        self._out(conn, P.result(rid, value))

    def _fail(self, conn: Conn, rid: Any, exc: P.ProtocolError) -> None:
        self._out(conn, P.error_response(rid, exc))

    # ------------------------------------------------------------- dispatch

    def _dispatch(
        self, method: str, params: dict[str, Any], rid: Any, conn: Conn
    ) -> None:
        if method == "engine.hello":
            if self.secret is not None and not secrets.compare_digest(
                str(params.get("secret", "")), self.secret
            ):
                raise P.ProtocolError(P.UNAUTHENTICATED, "bad engine secret")
            conn.authed = True
            self.sink = conn
            self._reply(
                conn,
                rid,
                {
                    "protocol": P.ENGINE_PROTOCOL,
                    "engine": "fake",
                    "phase": IMPLEMENTED_PHASE,
                    "verbs": self.verbs(),
                    "model": {
                        "name": P.MODEL_NAME,
                        "nCtx": self.n_ctx,
                        "nSeqMax": self.n_seq_max,
                        "window": P.WINDOW,
                        "cellAlign": P.CELL_ALIGN,
                    },
                },
            )
            return
        if not conn.authed:
            raise P.ProtocolError(P.UNAUTHENTICATED, "engine.hello first")
        if method == "engine.ping":
            self._reply(conn, rid, {"pong": True})
            return
        if method == "engine.sessions":
            self._reply(
                conn,
                rid,
                {
                    "sessions": [
                        {
                            "sessionId": s.id,
                            "state": s.state,
                            "budget": s.budget,
                            "used": s.used,
                            "slot": s.slot,
                            "meta": s.meta,
                        }
                        for s in self.sessions.values()
                    ]
                },
            )
            return
        if method in UNSUPPORTED or method not in P.VERBS or method == "hello":
            phase = P.VERBS[method].phase if method in P.VERBS else None
            raise P.ProtocolError(
                P.UNSUPPORTED_PHASE,
                f"{method} is not implemented by this engine",
                {"phase": phase},
            )
        P.validate_params(method, params, engine=True)
        getattr(self, "_v_" + method.replace(".", "_"))(params, rid, conn)

    # --------------------------------------------------------------- helpers

    def _get(self, params: dict[str, Any], key: str = "sessionId") -> FSession:
        s = self.sessions.get(params[key])
        if s is None:
            raise P.ProtocolError(P.NOT_FOUND, f"no session {params[key]!r}")
        return s

    def _next_id(self, prefix: str = "e") -> str:
        self.counter += 1
        return f"{prefix}{self.counter}"

    def _free_slot(self) -> int:
        # seq n-1 is the rebuild scratch; seq 0 is an ordinary session before P4
        taken = {s.slot for s in self.sessions.values() if s.state != "parked"}
        for slot in range(0, self.n_seq_max - 1):
            if slot not in taken:
                return slot
        raise P.ProtocolError(
            P.NO_SLOT, "no free seq slot", {"nSeqMax": self.n_seq_max}
        )

    def _check_budget(self, budget: int, replacing: int = 0) -> None:
        if not budget_is_aligned(budget):
            raise P.ProtocolError(
                P.INVALID_PARAMS, f"budget {budget} is not a multiple of {P.CELL_ALIGN}"
            )
        total = sum(s.budget for s in self.sessions.values()) - replacing + budget
        if total > self.n_ctx:
            raise P.ProtocolError(
                P.NO_SLOT,
                "not enough free cells",
                {"free": self.n_ctx - (total - budget)},
            )

    def _block_tokens(self, block: dict[str, Any]) -> list[int]:
        if "tokens" in block:
            return list(block["tokens"])
        text = block["text"]
        if block.get("template"):
            role = block.get("role", "user")
            text = f"<|{role}|>{text}<|end|>"
        return self.vocab.encode(text)

    def _set_state(self, s: FSession, state: str, reason: str) -> None:
        s.state = state
        self._event(s.id, "state", state=state, reason=reason)

    def _busy_gate(
        self,
        s: FSession,
        verb: str,
        variant: str,
        params: dict[str, Any],
        rid: Any,
        conn: Conn,
        run: Callable[[], None],
    ) -> None:
        """Apply the section 8.3 matrix, then run ``run`` now or when the turn ends."""
        if s.state == "parked":
            raise P.ProtocolError(
                P.BAD_STATE, f"{s.id} is parked; session.load it", {"state": "parked"}
            )
        if s.state != "generating":
            run()
            return
        behaviour = P.BUSY_MATRIX[(verb, variant)]
        if behaviour == P.ALLOW:
            run()
        elif behaviour == P.REJECT_STATE:
            raise P.ProtocolError(
                P.BAD_STATE,
                f"{verb} is not allowed while {s.id} generates",
                {"state": "generating"},
            )
        else:
            mode = params.get("onBusy") or (
                "queue" if behaviour == P.QUEUE else "reject"
            )
            if mode == "reject":
                raise P.ProtocolError(
                    P.BUSY,
                    f"{s.id} is generating; {verb} {variant}".strip(),
                    {"state": "generating", "onBusy": ["queue", "interrupt"]},
                )
            if mode == "queue":
                s.pending.append((rid, conn, run))
            else:  # interrupt
                self._finish(s, "cancelled")
                run()

    def _run_queued(self, rid: Any, conn: Conn, run: Callable[[], None]) -> None:
        try:
            run()
        except P.ProtocolError as exc:
            self._fail(conn, rid, exc)
        except BlockError as exc:
            self._fail(conn, rid, P.ProtocolError(P.NOT_FOUND, str(exc)))

    def _span_rows(self, s: FSession, ids: list[str]) -> list[dict[str, Any]]:
        return [s.table.get(i).as_dict() for i in ids]

    def _add_blocks(self, s: FSession, blocks: list[dict[str, Any]]) -> list[str]:
        """Prefill blocks at the cursor; atomic: nothing changes if the budget would overflow."""
        toks = [self._block_tokens(b) for b in blocks]
        if s.used + sum(len(t) for t in toks) > s.budget:
            raise P.ProtocolError(
                P.BUDGET_FULL,
                "append would pass the budget",
                {"used": s.used, "budget": s.budget},
            )
        ids = []
        for b, t in zip(blocks, toks):
            s.n_auto += 1
            bid = b.get("id") or f"b{s.n_auto}"
            if s.table.has(bid):
                raise P.ProtocolError(P.INVALID_PARAMS, f"duplicate block {bid!r}")
            s.table.append(
                bid, b.get("role", "user"), len(t), b.get("channel", s.channel)
            )
            s.tokens.extend(t)
            ids.append(bid)
        s.at_tool_call = False
        return ids

    def _snapshot(self, s: FSession, tier: str) -> dict[str, Any]:
        snap = {
            "tier": tier,
            "tokens": list(s.tokens),
            "table": s.table.copy(),
            "size": s.used,
        }
        self.pool[s.id] = snap
        return snap

    # ---------------------------------------------------------------- verbs

    def _v_session_create(self, p: dict[str, Any], rid: Any, conn: Conn) -> None:
        sid = p.get("sessionId") or self._next_id("s")
        if sid in self.sessions:
            raise P.ProtocolError(P.INVALID_PARAMS, f"session {sid!r} exists")
        self._check_budget(p["budget"])
        s = FSession(
            sid,
            self._free_slot(),
            p["budget"],
            dict(p.get("meta") or {}),
            p.get("channel", "public"),
            list(p.get("visibleChannels") or ["public"]),
            pinned=bool(p.get("pin")),
            board_reader=bool(p.get("boardReader")),
        )
        ids = self._add_blocks(s, p.get("blocks", []))
        self.sessions[sid] = s
        self._reply(
            conn,
            rid,
            {
                "sessionId": sid,
                "slot": s.slot,
                "budget": s.budget,
                "used": s.used,
                "blocks": self._span_rows(s, ids),
            },
        )

    def _v_session_append(self, p: dict[str, Any], rid: Any, conn: Conn) -> None:
        s = self._get(p)
        if s.state == "yielded":
            raise P.ProtocolError(
                P.BAD_STATE, "yielded; use tool.resume", {"state": "yielded"}
            )

        def run() -> None:
            ids = self._add_blocks(s, p["blocks"])
            self._reply(
                conn,
                rid,
                {"sessionId": s.id, "used": s.used, "blocks": self._span_rows(s, ids)},
            )

        self._busy_gate(s, "session.append", "", p, rid, conn, run)

    def _begin(
        self,
        s: FSession,
        p: dict[str, Any],
        rid: Any,
        conn: Conn,
        extra: dict[str, Any] | None = None,
    ) -> None:
        s.n_gen += 1
        gen = Gen(
            rid, conn, p, p.get("blockId") or f"gen-{s.n_gen}", s.used, extra or {}
        )
        if s.table.has(gen.block_id):
            raise P.ProtocolError(P.INVALID_PARAMS, f"duplicate block {gen.block_id!r}")
        s.gen, s.last_gen, s.at_tool_call = gen, p, False
        self._set_state(s, "generating", "generate")

    def _check_generate(self, s: FSession) -> None:
        if s.state == "generating":
            raise P.ProtocolError(
                P.BUSY, f"{s.id} is already generating", {"state": "generating"}
            )
        if s.state != "idle":
            raise P.ProtocolError(
                P.BAD_STATE, f"{s.id} is {s.state}", {"state": s.state}
            )

    def _v_session_generate(self, p: dict[str, Any], rid: Any, conn: Conn) -> None:
        s = self._get(p)
        self._check_generate(s)
        self._begin(s, p, rid, conn)

    def _v_session_turn(self, p: dict[str, Any], rid: Any, conn: Conn) -> None:
        s = self._get(p)
        self._check_generate(s)
        ids = self._add_blocks(
            s, [{"role": "user", "text": p["user"], "template": True}]
        )
        gen_params = {k: v for k, v in p.items() if k not in ("user",)}
        self._begin(s, gen_params, rid, conn, {"appended": self._span_rows(s, ids)})

    def _v_session_cancel(self, p: dict[str, Any], rid: Any, conn: Conn) -> None:
        s = self._get(p)
        was = s.state == "generating"
        if was and s.gen is not None:
            s.gen.cancel = True
        self._reply(conn, rid, {"sessionId": s.id, "cancelled": was})

    def _v_session_splice(self, p: dict[str, Any], rid: Any, conn: Conn) -> None:
        s = self._get(p)

        def run() -> None:
            mode = p.get("mode", "replace")
            new = self._block_tokens({k: p[k] for k in ("text", "tokens") if k in p})
            old = s.table.get(p["blockId"])
            delta = len(new) - (old.length if mode == "replace" else 0)
            if s.used + delta > s.budget:
                raise P.ProtocolError(P.BUDGET_FULL, "splice would pass the budget")
            if mode == "replace":
                cut = old.start
                s.tokens[old.start : old.end] = new
                s.table.replace(old.id, len(new))
                out = old.id
            else:
                s.n_auto += 1
                out = p.get("newBlockId") or f"b{s.n_auto}"
                blk = s.table.insert(
                    old.id,
                    out,
                    old.role,
                    len(new),
                    mode == "insert_after",
                    p.get("channel", old.channel),
                )
                cut = blk.start
                s.tokens[cut:cut] = new
            s.at_tool_call = False
            self._reply(
                conn,
                rid,
                {
                    "sessionId": s.id,
                    "blockId": out,
                    "span": s.table.get(out).span,
                    "used": s.used,
                    "redecoded": rebuild_cost(cut, s.used),
                },
            )

        self._busy_gate(s, "session.splice", "", p, rid, conn, run)

    def _truncate(self, s: FSession, cut: int, by_block: str | None = None) -> None:
        if by_block is not None:
            s.table.cut_at_block(by_block, inclusive=False)
        else:
            s.table.cut_at_token(cut)
        del s.tokens[cut:]
        s.at_tool_call = False

    def _v_session_slice(self, p: dict[str, Any], rid: Any, conn: Conn) -> None:
        s = self._get(p)

        def run() -> None:
            before = s.used
            if "fromBlock" in p:
                cut = s.table.cut_position(p["fromBlock"], inclusive=False)
                self._truncate(s, cut, by_block=p["fromBlock"])
            else:
                cut = p["atToken"]
                if not 0 <= cut <= s.used:
                    raise P.ProtocolError(
                        P.INVALID_PARAMS, f"atToken {cut} outside [0, {s.used}]"
                    )
                self._truncate(s, cut)
            s.warned = False
            self._reply(
                conn,
                rid,
                {
                    "sessionId": s.id,
                    "used": s.used,
                    "dropped": before - s.used,
                    "redecoded": min(s.used, P.WINDOW),
                },
            )

        self._busy_gate(s, "session.slice", "", p, rid, conn, run)

    def _v_session_clone(self, p: dict[str, Any], rid: Any, conn: Conn) -> None:
        src = self._get(p)
        cut = None
        if "atBlock" in p:
            end = src.table.cut_position(p["atBlock"], inclusive=True)
            cut = end if end < src.used else None  # at the cursor it is a full clone
        variant = "full" if cut is None else "atBlock"

        def run() -> None:
            budget = p.get("budget", src.budget)
            self._check_budget(budget)
            sid = p.get("newSessionId") or self._next_id("s")
            if sid in self.sessions:
                raise P.ProtocolError(P.INVALID_PARAMS, f"session {sid!r} exists")
            dst = FSession(
                sid,
                self._free_slot(),
                budget,
                dict(p.get("meta") or {}),
                p.get("channel", src.channel),
                list(p.get("visibleChannels") or src.visible),
                tokens=list(src.tokens),
                table=src.table.copy(),
                board_reader=src.board_reader,
                ephemeral=bool(p.get("ephemeral")),
                last_gen=src.last_gen,
            )
            redecoded = 0
            if cut is not None:  # full clone, then rebuild_suffix on the destination
                self._truncate(dst, cut, by_block=None)
                redecoded = min(dst.used, P.WINDOW)
            if dst.used > budget:
                raise P.ProtocolError(
                    P.BUDGET_FULL, "clone budget is below the cloned fill"
                )
            self.sessions[sid] = dst
            self._reply(
                conn,
                rid,
                {
                    "sessionId": sid,
                    "source": src.id,
                    "used": dst.used,
                    "budget": dst.budget,
                    "redecoded": redecoded,
                    "blocks": dst.table.as_list(),
                },
            )

        self._busy_gate(src, "session.clone", variant, p, rid, conn, run)

    def _v_session_drop(self, p: dict[str, Any], rid: Any, conn: Conn) -> None:
        s = self._get(p)
        if s.state == "generating":
            self._finish(s, "cancelled")
        for job_rid, job_conn, _ in s.pending:  # queued work on a dropped session fails
            self._fail(
                job_conn, job_rid, P.ProtocolError(P.NOT_FOUND, f"{s.id} was dropped")
            )
        s.pending.clear()
        del self.sessions[s.id]
        self.pool.pop(s.id, None)
        self._reply(conn, rid, {"sessionId": s.id, "freed": s.budget})

    def _v_session_resize(self, p: dict[str, Any], rid: Any, conn: Conn) -> None:
        s = self._get(p)
        new = p["budget"]
        variant = "grow" if new >= s.budget else "shrink"

        def run() -> None:
            self._check_budget(new, replacing=s.budget)
            sliced = 0
            if new < s.used:
                if not p.get("force"):
                    raise P.ProtocolError(
                        P.BUDGET_FULL,
                        "shrink below the fill needs force",
                        {"used": s.used, "budget": new},
                    )
                sliced = s.used - new
                self._truncate(s, new)
            s.budget = new
            s.warned = False
            self._reply(
                conn,
                rid,
                {"sessionId": s.id, "budget": new, "used": s.used, "sliced": sliced},
            )

        self._busy_gate(s, "session.resize", variant, p, rid, conn, run)

    def _v_session_load(self, p: dict[str, Any], rid: Any, conn: Conn) -> None:
        s = self._get(p)
        if s.state == "parked":
            snap = self.pool.get(s.id)
            if snap is None:
                raise P.ProtocolError(
                    P.NOT_FOUND, "KV is gone; rebuild from the block log"
                )
            s.slot = self._free_slot()
            s.tokens, s.table = list(snap["tokens"]), snap["table"].copy()
            self._set_state(s, "idle", "load")
        self._reply(conn, rid, {"sessionId": s.id, "state": s.state, "used": s.used})

    def _v_arena_status(self, p: dict[str, Any], rid: Any, conn: Conn) -> None:
        rows = {
            s.id: {
                "state": s.state,
                "used": s.used,
                "budget": s.budget,
                "slot": s.slot,
                "pinned": s.pinned,
                "blocks": len(s.table.blocks),
            }
            for s in self.sessions.values()
            if "sessionId" not in p or p["sessionId"] == s.id
        }
        budgets = sum(s.budget for s in self.sessions.values())
        self._reply(
            conn,
            rid,
            {
                "nCtx": self.n_ctx,
                "nSeqMax": self.n_seq_max,
                "freeCells": self.n_ctx - budgets,
                "freeSlots": self.n_seq_max
                - 1
                - sum(1 for s in self.sessions.values() if s.state != "parked"),
                "sessions": rows,
            },
        )

    def _v_kv_swap(self, p: dict[str, Any], rid: Any, conn: Conn) -> None:
        s = self._get(p)
        save = "to" in p

        def run() -> None:
            if save:
                snap = self._snapshot(
                    s, p["to"]
                )  # the D2H copy is synchronous at the boundary
                if p.get("evict"):
                    self._set_state(s, "parked", "swap")
                self._reply(
                    conn,
                    rid,
                    {
                        "sessionId": s.id,
                        "tier": p["to"],
                        "size": snap["size"],
                        "state": s.state,
                    },
                )
            else:
                snap = self.pool.get(s.id)
                if snap is None:
                    raise P.ProtocolError(P.NOT_FOUND, f"nothing saved for {s.id}")
                if s.state == "parked":
                    s.slot = self._free_slot()
                    self._set_state(s, "idle", "swap")
                s.tokens, s.table = list(snap["tokens"]), snap["table"].copy()
                self._reply(
                    conn,
                    rid,
                    {
                        "sessionId": s.id,
                        "tier": p["from"],
                        "used": s.used,
                        "state": s.state,
                    },
                )

        if s.state == "parked" and not save:
            run()
            return
        self._busy_gate(s, "kv.swap", "save" if save else "load", p, rid, conn, run)

    def _v_kv_pool(self, p: dict[str, Any], rid: Any, conn: Conn) -> None:
        self._reply(
            conn,
            rid,
            {
                "entries": [
                    {"sessionId": k, "tier": v["tier"], "size": v["size"]}
                    for k, v in self.pool.items()
                ]
            },
        )

    def _v_tool_yield(self, p: dict[str, Any], rid: Any, conn: Conn) -> None:
        s = self._get(p)

        def run() -> None:
            if not (s.state == "idle" and s.at_tool_call):
                raise P.ProtocolError(
                    P.BAD_STATE,
                    "only a session stopped at tool_call can yield",
                    {"state": s.state},
                )
            self._set_state(s, "yielded", "tool_call")
            self._reply(conn, rid, {"sessionId": s.id, "state": "yielded"})

        self._busy_gate(s, "tool.yield", "", p, rid, conn, run)

    def _v_tool_resume(self, p: dict[str, Any], rid: Any, conn: Conn) -> None:
        s = self._get(p)
        if not (s.state == "yielded" or (s.state == "idle" and s.at_tool_call)):
            raise P.ProtocolError(
                P.BAD_STATE, "nothing waits on a tool", {"state": s.state}
            )
        res = p["result"]
        text = res if isinstance(res, str) else json.dumps(res, separators=(",", ":"))
        s.state = "idle"
        ids = self._add_blocks(s, [{"role": "tool", "text": text, "template": True}])
        self._begin(
            s, dict(s.last_gen or {}), rid, conn, {"appended": self._span_rows(s, ids)}
        )

    def _v_session_pin(self, p: dict[str, Any], rid: Any, conn: Conn) -> None:
        s = self._get(p)
        s.pinned = p["pinned"]
        self._reply(conn, rid, {"sessionId": s.id, "pinned": s.pinned})

    def _v_implant_attach(self, p: dict[str, Any], rid: Any, conn: Conn) -> None:
        s = self._get(p)
        s.implants.append(p["implant"])
        self._reply(
            conn,
            rid,
            {"sessionId": s.id, "firstPos": s.used, "active": len(s.implants)},
        )

    def _v_implant_detach(self, p: dict[str, Any], rid: Any, conn: Conn) -> None:
        s = self._get(p)
        s.implants.clear()
        self._reply(conn, rid, {"sessionId": s.id, "firstPos": s.used, "active": 0})

    # ----------------------------------------------------------- decode loop

    def _next_word(self, s: FSession, gen: Gen) -> str | None:
        script = (gen.params.get("sampling") or {}).get("fakeScript")
        if script is not None:  # a fake-only knob: a fixed word list, then end
            if gen.word >= len(script):
                return None
            word = script[gen.word]
            gen.word += 1
            return word
        seed = int((gen.params.get("sampling") or {}).get("seed", 0))
        return f" w{(s.used * 7 + seed) % 97}"

    def tick(self) -> bool:
        """One engine step: one token for every generating session, in slot order."""
        with self.lock:
            live = sorted(
                (s for s in self.sessions.values() if s.state == "generating"),
                key=lambda s: s.slot,
            )
            for s in live:
                if s.gen is not None:
                    self._step(s, s.gen)
            return bool(live)

    def _step(self, s: FSession, gen: Gen) -> None:
        params = gen.params
        if gen.cancel:
            return self._finish(s, "cancelled")
        if len(gen.ids) >= params.get("maxTokens", 256):
            return self._finish(s, "max_tokens")
        if s.used >= s.budget:
            self._event(s.id, "budget", used=s.used, budget=s.budget)
            return self._finish(s, "budget_full")
        word = self._next_word(s, gen)
        if word is None:
            return self._finish(s, "end")
        if word == "<tool_call>":
            self._event(
                s.id, "tool_call", name="tool", arguments={}, callId=f"call-{s.n_gen}"
            )
            return self._finish(s, "tool_call")
        ids = self.vocab.encode(word)
        pos = s.used
        s.tokens.extend(ids)
        if not gen.buf_ids:
            gen.buf_pos = pos
        gen.ids.extend(ids)
        gen.text += word
        gen.buf_ids.extend(ids)
        gen.buf_text += word
        coalesce = int(params.get("coalesceMs") or 0)
        if coalesce <= 0 or len(gen.buf_ids) >= coalesce:
            self._flush(s, gen)
        if not s.warned and budget_warning(s.used, s.budget):
            s.warned = True
            self._event(s.id, "budget", used=s.used, budget=s.budget)
        for stop in params.get("stop") or []:
            if stop and stop in gen.text:
                return self._finish(s, "stop_string")
        if len(gen.ids) >= params.get("maxTokens", 256):
            self._finish(s, "max_tokens")

    def _flush(self, s: FSession, gen: Gen) -> None:
        if gen.buf_ids:
            self._event(
                s.id,
                "token",
                text=gen.buf_text,
                tokenIds=gen.buf_ids,
                pos=gen.buf_pos,
                channel="answer",
            )
            gen.buf_ids, gen.buf_text = [], ""

    def _finish(self, s: FSession, reason: str) -> None:
        gen = s.gen
        if gen is None:
            return
        self._flush(s, gen)
        s.gen = None
        block_id = None
        if gen.ids:
            blk = s.table.append(gen.block_id, "assistant", len(gen.ids), s.channel)
            block_id = blk.id
            self._event(s.id, "block", blockId=blk.id, span=blk.span)
        s.at_tool_call = reason == "tool_call"
        self._set_state(s, "idle", reason)
        self._out(
            gen.conn,
            P.result(
                gen.rid,
                {
                    "sessionId": s.id,
                    "stop": reason,
                    "blockId": block_id,
                    "tokens": len(gen.ids),
                    "used": s.used,
                    **gen.extra,
                },
            ),
        )
        jobs, s.pending = s.pending, []
        for job_rid, job_conn, job in jobs:
            self._run_queued(job_rid, job_conn, job)

    def run_until_idle(self, max_ticks: int = 1_000_000) -> int:
        n = 0
        while n < max_ticks and self.tick():
            n += 1
        return n

    # ------------------------------------------------------------ TCP server

    def _notify(self) -> None:
        with self._wake:
            self._wake.notify_all()

    def _engine_loop(self) -> None:
        while self.running:
            if not self.tick():
                with self._wake:
                    if self.running and not any(
                        s.state == "generating" for s in list(self.sessions.values())
                    ):
                        self._wake.wait(0.05)

    def serve(self, host: str = "127.0.0.1", port: int = P.DEFAULT_ENGINE_PORT) -> int:
        """Listen on a loopback socket and tick in a thread; returns the bound port."""
        srv = socket.create_server((host, port))
        self._server = srv
        self.running = True
        for target in (self._accept_loop, self._engine_loop):
            t = threading.Thread(target=target, daemon=True)
            t.start()
            self._threads.append(t)
        return srv.getsockname()[1]

    def _accept_loop(self) -> None:
        assert self._server is not None
        while self.running:
            try:
                sock, _ = self._server.accept()
            except OSError:
                return
            threading.Thread(target=self._serve_conn, args=(sock,), daemon=True).start()

    def _serve_conn(self, sock: socket.socket) -> None:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        wlock = threading.Lock()

        def emit(line: str) -> None:
            with wlock:
                try:
                    sock.sendall(line.encode("utf-8") + b"\n")
                except OSError as exc:
                    print(
                        f"hive.serve: fake engine write failed: {exc}", file=sys.stderr
                    )
                    with self.lock:
                        if self.sink is conn:
                            self.sink = None

        conn = Conn(self, emit)
        with sock, sock.makefile("rb") as reader:
            for raw in reader:
                if raw.strip():
                    conn.send(raw.decode("utf-8", "replace"))
        with self.lock:
            if self.sink is conn:
                self.sink = None

    def stop(self) -> None:
        self.running = False
        self._notify()
        if self._server is not None:
            try:
                self._server.close()
            except OSError:
                pass
        for t in self._threads:
            t.join(timeout=1.0)
