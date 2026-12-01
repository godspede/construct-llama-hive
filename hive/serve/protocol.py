# SPDX-License-Identifier: Apache-2.0
"""The hive native session protocol (H2 design, section 3), as data.

JSON-RPC 2.0, one message per line (UTF-8 JSON, no embedded newlines).  This
module is the single schema: every verb and event of phases P0-P6, each tagged
with the phase that implements it, the section 8.3 verb-on-busy matrix, error
codes, and the line codec.  It imports nothing outside the standard library.

The same framing and verb names are used on the engine socket (section 2): the
front adds ``sessionId`` and ``meta`` on create/clone, and the engine adds the
``engine.*`` methods listed in :data:`ENGINE_METHODS`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

PROTOCOL = "hive-native/0"
ENGINE_PROTOCOL = "hive-engine/0"
JSONRPC = "2.0"

MODEL_NAME = "inkling-2-mini"
CELL_ALIGN = 32  # budgets are cells, aligned to 32
WINDOW = 1024  # W: the most tail an edit re-decodes
SEAM = 64  # R: the seam an edit re-decodes

DEFAULT_NATIVE_PORT = 8194
DEFAULT_HTTP_PORT = 8193
DEFAULT_ENGINE_PORT = 8195

STOP_REASONS = (
    "end",
    "max_tokens",
    "stop_string",
    "cancelled",
    "tool_call",
    "budget_full",
    "preempted",
    "yielded",
)
SESSION_STATES = ("idle", "prefilling", "generating", "yielded", "swapping", "parked")
EVENT_KINDS = ("token", "block", "tool_call", "state", "budget", "probe")
CHANNELS = ("answer", "thought")
ON_BUSY = ("reject", "queue", "interrupt")
SPLICE_MODES = ("replace", "insert_before", "insert_after")
SCHED_STATES = ("R", "G", "Y", "P", "Q", "S")


# ---------------------------------------------------------------------------
# errors
# ---------------------------------------------------------------------------

PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603
UNAUTHENTICATED = -32001
QUOTA_DENIED = -32002
LEAK_VIOLATION = -32003
BUSY = -32004  # HTTP 409 on the HTTP faces
NOT_FOUND = -32005
BAD_STATE = -32006
UNSUPPORTED_PHASE = -32008
NO_SLOT = -32009
ENGINE_DOWN = -32010
BUDGET_FULL = -32011

ERROR_NAMES = {
    PARSE_ERROR: "parse_error",
    INVALID_REQUEST: "invalid_request",
    METHOD_NOT_FOUND: "method_not_found",
    INVALID_PARAMS: "invalid_params",
    INTERNAL_ERROR: "internal_error",
    UNAUTHENTICATED: "unauthenticated",
    QUOTA_DENIED: "quota_denied",
    LEAK_VIOLATION: "leak_invariant_violation",
    BUSY: "busy",
    NOT_FOUND: "not_found",
    BAD_STATE: "bad_state",
    UNSUPPORTED_PHASE: "unsupported_phase",
    NO_SLOT: "no_slot",
    ENGINE_DOWN: "engine_down",
    BUDGET_FULL: "budget_full",
}


class ProtocolError(Exception):
    """A JSON-RPC error: ``code``, a message, and optional ``data``."""

    def __init__(self, code: int, message: str, data: Any = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.data = data

    def as_error(self) -> dict[str, Any]:
        data: dict[str, Any] = {"reason": ERROR_NAMES.get(self.code, "error")}
        if isinstance(self.data, dict):
            data.update(self.data)
        return {"code": self.code, "message": self.message, "data": data}

    @classmethod
    def from_error(cls, err: dict[str, Any]) -> "ProtocolError":
        return cls(int(err["code"]), str(err["message"]), err.get("data"))


# ---------------------------------------------------------------------------
# verbs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Verb:
    name: str
    phase: int
    required: tuple[str, ...] = ()
    optional: tuple[str, ...] = ()
    session: bool = True  # params carry a sessionId the front must authorize
    doc: str = ""

    @property
    def params(self) -> tuple[str, ...]:
        return self.required + self.optional


_GEN = ("maxTokens", "sampling", "stop", "grammar", "coalesceMs", "blockId", "onBusy")
_NUM = (int, float)

#: value type per param name (None = not checked)
PARAM_TYPES: dict[str, type | tuple[type, ...]] = {
    "sessionId": str,
    "newSessionId": str,
    "budget": int,
    "blocks": list,
    "channel": str,
    "visibleChannels": list,
    "boardReader": bool,
    "pin": bool,
    "maxTokens": int,
    "sampling": dict,
    "stop": list,
    "grammar": str,
    "coalesceMs": _NUM,
    "blockId": str,
    "newBlockId": str,
    "text": str,
    "tokens": list,
    "mode": str,
    "fromBlock": str,
    "atToken": int,
    "atBlock": str,
    "ephemeral": bool,
    "force": bool,
    "onBusy": str,
    "user": str,
    "pinned": bool,
    "to": str,
    "from": str,
    "result": (str, dict, list),
    "implant": dict,
    "boardId": str,
    "readers": list,
    "probes": list,
    "evict": bool,
    "meta": dict,
    "token": str,
    "protocol": str,
    "client": str,
    "encode_set": list,
}


VERBS: dict[str, Verb] = {
    v.name: v
    for v in (
        Verb(
            "hello",
            0,
            optional=("token", "protocol", "client"),
            session=False,
            doc="authenticate; returns protocol, verbs, model facts, tier",
        ),
        Verb(
            "session.create",
            1,
            ("budget",),
            ("blocks", "channel", "visibleChannels", "boardReader", "pin"),
            session=False,
            doc="take a seq, prefill the initial blocks",
        ),
        Verb(
            "session.append",
            1,
            ("sessionId", "blocks"),
            ("onBusy",),
            doc="prefill new blocks at the cursor",
        ),
        Verb(
            "session.generate",
            1,
            ("sessionId",),
            _GEN,
            doc="join the batch; stream token events",
        ),
        Verb(
            "session.turn",
            1,
            ("sessionId", "user"),
            _GEN,
            doc="append a templated user turn, then generate",
        ),
        Verb(
            "session.cancel",
            1,
            ("sessionId",),
            doc="stop at the next step; emitted KV stays",
        ),
        Verb(
            "session.splice",
            1,
            ("sessionId", "blockId"),
            ("text", "tokens", "mode", "onBusy", "channel", "encode_set", "newBlockId"),
            doc="edit behind the cursor: replace or insert around a block",
        ),
        Verb(
            "session.slice",
            1,
            ("sessionId",),
            ("fromBlock", "atToken", "onBusy"),
            doc="truncate at a block or token boundary",
        ),
        Verb(
            "session.clone",
            1,
            ("sessionId",),
            ("atBlock", "budget", "ephemeral", "visibleChannels", "channel", "onBusy"),
            doc="seq_cp into a new seq; atBlock before the cursor is rejected while generating",
        ),
        Verb("session.drop", 1, ("sessionId",), doc="free the seq and its cells"),
        Verb(
            "session.resize",
            1,
            ("sessionId", "budget"),
            ("force", "onBusy"),
            doc="grow in place; a shrink below the fill needs force",
        ),
        Verb(
            "session.load",
            2,
            ("sessionId",),
            doc="re-attach a resident, parked or swapped session",
        ),
        Verb(
            "arena.status",
            1,
            (),
            ("sessionId",),
            session=False,
            doc="cells per session, free cells, states",
        ),
        Verb("arena.subscribe", 2, (), (), session=False, doc="stream arena changes"),
        Verb(
            "kv.swap",
            2,
            ("sessionId",),
            ("to", "from", "evict", "onBusy"),
            doc="save to or load from the .ikv pool",
        ),
        Verb("kv.pool", 2, (), (), session=False, doc="list .ikv entries"),
        Verb(
            "tool.yield", 2, ("sessionId",), doc="park a session stopped at tool_call"
        ),
        Verb(
            "tool.resume",
            2,
            ("sessionId", "result"),
            doc="append the tool result and continue",
        ),
        Verb(
            "session.pin",
            2,
            ("sessionId", "pinned"),
            doc="exempt from scheduler eviction",
        ),
        Verb(
            "implant.attach",
            3,
            ("sessionId", "implant"),
            doc="arm a hook from the next step",
        ),
        Verb("implant.detach", 3, ("sessionId",), ("implant",), doc="disarm a hook"),
        Verb(
            "board.post",
            4,
            ("boardId", "text"),
            ("readers",),
            session=False,
            doc="encode once, seq_cp to readers",
        ),
        Verb(
            "neuralese.send",
            5,
            ("from", "to", "layer", "span"),
            ("sessionId",),
            session=False,
            doc="copy hidden states as an embd batch",
        ),
        Verb("monitor.inspect", 5, ("sessionId", "probes"), doc="read probe tensors"),
        Verb(
            "monitor.tee",
            5,
            ("sessionId", "probes"),
            doc="stream probe tensors per token",
        ),
    )
}

#: Engine-only methods (the engine socket, section 2).  Not on the native port.
ENGINE_METHODS: dict[str, str] = {
    "engine.hello": "shared secret in; protocol, phase, engine name, verbs, model facts out",
    "engine.sessions": "every resident session with state, budget, fill and its opaque meta",
    "engine.ping": "liveness",
}

EVENT_METHOD = "session.event"

#: required payload keys per event kind (``channel`` on ``token`` defaults to answer)
EVENT_PAYLOADS: dict[str, tuple[str, ...]] = {
    "token": ("text", "tokenIds", "pos"),
    "block": ("blockId", "span"),
    "tool_call": ("name", "arguments", "callId"),
    "state": ("state", "reason"),
    "budget": ("used", "budget"),
    "probe": ("tensor", "layer", "stats"),
}
EVENT_PHASE = {
    "token": 1,
    "block": 1,
    "tool_call": 1,
    "state": 1,
    "budget": 1,
    "probe": 5,
}


def verbs_for_phase(phase: int) -> list[str]:
    return [n for n, v in VERBS.items() if v.phase <= phase]


# ---------------------------------------------------------------------------
# section 8.3: verbs on a session that is generating
# ---------------------------------------------------------------------------

ALLOW = "allow"  # runs at the next boundary
QUEUE = "queue"  # held until the turn ends
BUSY_REJECT = "busy"  # busy unless onBusy says queue / interrupt
REJECT_STATE = "bad_state"  # rejected whatever onBusy says

#: (verb, variant) -> behaviour while the target session is generating.
BUSY_MATRIX: dict[tuple[str, str], str] = {
    ("session.clone", "full"): ALLOW,
    (
        "session.clone",
        "atBlock",
    ): BUSY_REJECT,  # before the cursor; rebuild_suffix is multi-step
    ("session.resize", "grow"): ALLOW,
    ("session.resize", "shrink"): BUSY_REJECT,
    ("session.append", ""): QUEUE,
    ("session.splice", ""): BUSY_REJECT,
    ("session.slice", ""): BUSY_REJECT,
    ("kv.swap", "save"): ALLOW,
    ("kv.swap", "load"): BUSY_REJECT,
    ("tool.yield", ""): REJECT_STATE,
    ("implant.attach", ""): ALLOW,
    ("implant.detach", ""): ALLOW,
    ("board.post", ""): ALLOW,
    ("neuralese.send", ""): QUEUE,
    ("session.drop", ""): ALLOW,  # cancels the turn, then frees the seq
    ("session.generate", ""): BUSY_REJECT,  # one turn at a time
    ("session.cancel", ""): ALLOW,
}


# ---------------------------------------------------------------------------
# codec
# ---------------------------------------------------------------------------


def encode(msg: dict[str, Any]) -> str:
    """Canonical one-line form: compact separators, key order kept, UTF-8."""
    return json.dumps(msg, separators=(",", ":"), ensure_ascii=False)


def decode(line: str | bytes) -> dict[str, Any]:
    """Parse one line into a message; raise :class:`ProtocolError` if invalid."""
    if isinstance(line, bytes):
        try:
            line = line.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ProtocolError(PARSE_ERROR, f"not UTF-8: {exc}") from None
    try:
        msg = json.loads(line)
    except ValueError as exc:
        raise ProtocolError(PARSE_ERROR, f"not JSON: {exc}") from None
    return validate_message(msg)


def kind_of(msg: dict[str, Any]) -> str:
    """``request``, ``notification``, ``result`` or ``error``."""
    if "method" in msg:
        return "request" if "id" in msg else "notification"
    return "error" if "error" in msg else "result"


def validate_message(msg: Any) -> dict[str, Any]:
    if not isinstance(msg, dict) or msg.get("jsonrpc") != JSONRPC:
        raise ProtocolError(INVALID_REQUEST, "not a JSON-RPC 2.0 message")
    if "method" in msg:
        if not isinstance(msg["method"], str):
            raise ProtocolError(INVALID_REQUEST, "method must be a string")
        if "params" in msg and not isinstance(msg["params"], dict):
            raise ProtocolError(INVALID_REQUEST, "params must be an object")
    elif "id" not in msg or ("result" in msg) == ("error" in msg):
        raise ProtocolError(
            INVALID_REQUEST, "a response has an id and exactly one of result, error"
        )
    elif "error" in msg:
        err = msg["error"]
        if (
            not isinstance(err, dict)
            or not isinstance(err.get("code"), int)
            or not isinstance(err.get("message"), str)
        ):
            raise ProtocolError(
                INVALID_REQUEST, "error needs an int code and a string message"
            )
    return msg


def request(method: str, params: dict[str, Any] | None, rid: Any) -> dict[str, Any]:
    msg: dict[str, Any] = {"jsonrpc": JSONRPC, "id": rid, "method": method}
    if params is not None:
        msg["params"] = params
    return msg


def notification(method: str, params: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": JSONRPC, "method": method, "params": params}


def result(rid: Any, value: Any) -> dict[str, Any]:
    return {"jsonrpc": JSONRPC, "id": rid, "result": value}


def error_response(rid: Any, err: ProtocolError) -> dict[str, Any]:
    return {"jsonrpc": JSONRPC, "id": rid, "error": err.as_error()}


def event(session_id: str, kind: str, **payload: Any) -> dict[str, Any]:
    return notification(
        EVENT_METHOD, {"sessionId": session_id, "kind": kind, **payload}
    )


# ---------------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------------


def verb_for(method: str) -> Verb:
    verb = VERBS.get(method)
    if verb is None:
        raise ProtocolError(METHOD_NOT_FOUND, f"unknown method {method!r}")
    return verb


def _type_ok(value: Any, want: type | tuple[type, ...]) -> bool:
    kinds = want if isinstance(want, tuple) else (want,)
    if isinstance(value, bool) and bool not in kinds:
        return False
    return isinstance(value, kinds)


#: keys the front adds on the engine socket (never accepted from a native client)
ENGINE_EXTRA: dict[str, tuple[str, ...]] = {
    "session.create": ("sessionId", "meta"),
    "session.clone": ("newSessionId", "meta"),
}


def validate_params(
    method: str, params: dict[str, Any] | None, engine: bool = False
) -> dict[str, Any]:
    """Check required keys, no unknown keys, and value types for ``method``.

    ``engine=True`` also admits the keys the front adds on the engine socket.
    """
    verb = verb_for(method)
    extra = ENGINE_EXTRA.get(method, ()) if engine else ()
    params = {} if params is None else params
    if not isinstance(params, dict):
        raise ProtocolError(INVALID_PARAMS, "params must be an object")
    for key in verb.required:
        if key not in params:
            raise ProtocolError(INVALID_PARAMS, f"{method}: missing {key!r}")
    for key, value in params.items():
        if key not in verb.params and key not in extra:
            raise ProtocolError(INVALID_PARAMS, f"{method}: unknown param {key!r}")
        want = PARAM_TYPES.get(key)
        if want is not None and value is not None and not _type_ok(value, want):
            raise ProtocolError(INVALID_PARAMS, f"{method}: {key!r} has the wrong type")
    if method in ("session.create", "session.append"):
        for block in params.get("blocks", []):
            validate_block(block)
    if method == "session.splice":
        if ("text" in params) == ("tokens" in params):
            raise ProtocolError(
                INVALID_PARAMS, "session.splice: exactly one of text, tokens"
            )
        if params.get("mode", "replace") not in SPLICE_MODES:
            raise ProtocolError(INVALID_PARAMS, "session.splice: bad mode")
    if method == "session.slice" and ("fromBlock" in params) == ("atToken" in params):
        raise ProtocolError(
            INVALID_PARAMS, "session.slice: exactly one of fromBlock, atToken"
        )
    if method == "kv.swap":
        if ("to" in params) == ("from" in params):
            raise ProtocolError(INVALID_PARAMS, "kv.swap: exactly one of to, from")
        for key in ("to", "from"):
            if key in params and params[key] not in ("dram", "nvme"):
                raise ProtocolError(INVALID_PARAMS, f"kv.swap: {key} is dram or nvme")
    if "onBusy" in params and params["onBusy"] not in ON_BUSY:
        raise ProtocolError(INVALID_PARAMS, f"{method}: onBusy is one of {ON_BUSY}")
    return params


def validate_block(block: Any) -> dict[str, Any]:
    if not isinstance(block, dict):
        raise ProtocolError(INVALID_PARAMS, "a block is an object")
    if ("text" in block) == ("tokens" in block):
        raise ProtocolError(INVALID_PARAMS, "a block has exactly one of text, tokens")
    if "text" in block and not isinstance(block["text"], str):
        raise ProtocolError(INVALID_PARAMS, "block text must be a string")
    if "tokens" in block and not (
        isinstance(block["tokens"], list)
        and all(isinstance(t, int) and not isinstance(t, bool) for t in block["tokens"])
    ):
        raise ProtocolError(INVALID_PARAMS, "block tokens must be a list of ints")
    for key in ("id", "role", "channel"):
        if key in block and not isinstance(block[key], str):
            raise ProtocolError(INVALID_PARAMS, f"block {key} must be a string")
    return block


def validate_event(params: dict[str, Any]) -> dict[str, Any]:
    kind = params.get("kind")
    if kind not in EVENT_KINDS or not isinstance(params.get("sessionId"), str):
        raise ProtocolError(INVALID_PARAMS, "an event has a sessionId and a known kind")
    for key in EVENT_PAYLOADS[kind]:
        if key not in params:
            raise ProtocolError(INVALID_PARAMS, f"{kind} event: missing {key!r}")
    if kind == "token" and params.get("channel", "answer") not in CHANNELS:
        raise ProtocolError(INVALID_PARAMS, "token event: bad channel")
    return params


def check_message(msg: dict[str, Any], engine: bool = False) -> None:
    """Full schema check of any wire message (used on the goldens)."""
    validate_message(msg)
    kind = kind_of(msg)
    if kind == "request":
        if msg["method"] not in ENGINE_METHODS:
            validate_params(msg["method"], msg.get("params"), engine=engine)
    elif kind == "notification":
        if msg["method"] != EVENT_METHOD:
            raise ProtocolError(
                METHOD_NOT_FOUND, f"unknown notification {msg['method']!r}"
            )
        validate_event(msg.get("params") or {})
    elif kind == "result":
        value = msg["result"]
        stop = value.get("stop") if isinstance(value, dict) else None
        if stop is not None and stop not in STOP_REASONS:
            raise ProtocolError(INVALID_PARAMS, f"unknown stop {stop!r}")
