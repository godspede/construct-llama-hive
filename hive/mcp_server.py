# SPDX-License-Identifier: Apache-2.0
"""``inkling-hive-mcp`` -- the Hive orchestrator Model Context Protocol server.

This module is deliberately stdlib-only (Python 3.11+) so an arbitrary sandbox
Python can serve it without a virtualenv.  It implements the JSON-RPC 2.0 MCP
surface over two transports:

* ``python -m hive.mcp_server --stdio`` -- newline-delimited JSON (and
  ``Content-Length`` framed JSON for clients that prefer LSP-style framing).
* ``python -m hive.mcp_server --host 127.0.0.1 --port 8191 [--token T]`` --
  loopback HTTP with ``POST /mcp``, ``POST /rpc`` and ``GET /health``.

Fifteen tools: session creation, context slicing/splicing, cloning, arena
resizing, KV swapping, residual implants, single-shot tool gates, the shared
Lamport-DAG ``Board_KV``, the monitored ``<latent_post>`` neuralese bus, the
Tuned-Lens monitor audit, tool yield/resume, VRAM pinning and arena status.

The default engine is a fast deterministic in-memory state machine on the CPU.
With ``HIVE_LIVE_ENGINE=1`` the same calls are additionally mirrored to the
native ``*_cli`` engines when they are discoverable; if they are not, the
deterministic state remains authoritative so orchestrator integration tests stay
reproducible in under a second.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import queue
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterable, Iterator
from urllib.parse import urlsplit

SERVER_NAME = "inkling-hive-mcp"
SERVER_VERSION = "0.8.0"
PROTOCOL_VERSION = "2024-11-05"
ARENA_BUDGET_TOKENS = 524288
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8191
DEFAULT_SPAWN_TOKENS = 90000
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
DEFAULT_VISIBLE = ("system", "tools", "public")

TIER_RANK = {"scribe": 0, "specialist": 1, "worker": 2, "orchestrator": 3}
DEFAULT_TIER = "scribe"
GLOBAL_PINNED_CEILING = 262144
WARM_PAGE_TOKENS = 64
WARM_PAGE_BYTES = 540672
ENGINE_BRIDGE_TIMEOUT_S = 15.0

REPO_ROOT = Path(__file__).resolve().parents[1]


class BindRefused(ValueError):
    """The HTTP transport was asked to bind a non-loopback address."""


class ToolError(RuntimeError):
    """A tool argument was malformed enough to raise a JSON-RPC tool error."""


class QuotaDenied(ToolError):
    """A per-token capability quota or identity check refused the call."""


# ---------------------------------------------------------------------------
# per-token capability quotas
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TokenQuota:
    """The capability envelope a single token may exercise."""

    tier: str
    max_session_cells: int
    max_total_cells: int
    max_sessions: int
    allow_pinned_vram: bool
    max_pinned_cells: int


TIER_QUOTAS: dict[str, TokenQuota] = {
    "scribe": TokenQuota("scribe", 8192, 8192, 1, False, 0),
    "specialist": TokenQuota("specialist", 32768, 65536, 2, False, 0),
    "worker": TokenQuota("worker", 163840, 163840, 2, False, 0),
    "orchestrator": TokenQuota("orchestrator", 262144, 524288, 8, True, 131072),
}


@dataclass(frozen=True)
class AuthContext:
    """The identity and effective quota tier of one tool call."""

    token_id: str
    tier: str
    quota: TokenQuota
    enforced: bool
    authenticated: bool

    @property
    def is_orchestrator(self) -> bool:
        return self.tier == "orchestrator"


def token_id_for(raw: str) -> str:
    """A stable, non-reversible record key for a bearer token."""
    return hashlib.sha256(str(raw).encode("utf-8")).hexdigest()[:12]


class TokenQuotaPolicy:
    """A token table mapping opaque bearer tokens to capability tiers.

    Tokens are never stored or echoed raw: the table is keyed by
    ``sha256(token)[:12]`` and lookups use :func:`secrets.compare_digest`.
    An empty table keeps the M7 loopback/stdio backward-compatible mode.
    """

    def __init__(
        self,
        tokens: dict[str, str] | None = None,
        default_tier: str = DEFAULT_TIER,
        require_token: bool = False,
    ) -> None:
        if default_tier not in TIER_RANK:
            raise ValueError(f"unknown tier: {default_tier!r}")
        self.default_tier = default_tier
        self.require_token = bool(require_token)
        self._raw: dict[str, str] = {}
        self._tiers: dict[str, str] = {}
        for raw, tier in dict(tokens or {}).items():
            self.add_token(raw, tier)

    def add_token(self, raw: str, tier: str) -> str:
        if tier not in TIER_RANK:
            raise ValueError(f"unknown tier: {tier!r}")
        value = str(raw)
        if not value:
            raise ValueError("empty token")
        record = token_id_for(value)
        self._raw[record] = value
        self._tiers[record] = tier
        return record

    def configured(self) -> bool:
        return bool(self._tiers)

    def lookup(self, raw: Any) -> tuple[str, str] | None:
        if raw is None:
            return None
        value = str(raw)
        record = token_id_for(value)
        stored = self._raw.get(record)
        if stored is None or not secrets.compare_digest(stored, value):
            return None
        return record, self._tiers[record]

    def resolve(
        self, transport_token: str | None = None, per_call_token: Any = None
    ) -> AuthContext:
        """Resolve the effective identity, narrowing but never elevating."""
        if not self.configured():
            quota = TIER_QUOTAS[self.default_tier]
            return AuthContext("legacy", self.default_tier, quota, False, False)

        identity = self.lookup(transport_token) if transport_token else None
        if transport_token and identity is None:
            raise QuotaDenied("invalid_token: unknown bearer token")
        if identity is None:
            if self.require_token:
                raise QuotaDenied("unauthenticated: a bearer token is required")
            tier = self.default_tier
            context = AuthContext(
                f"unauth:{tier}", tier, TIER_QUOTAS[tier], True, False
            )
        else:
            record, tier = identity
            context = AuthContext(record, tier, TIER_QUOTAS[tier], True, True)

        if per_call_token:
            narrowed = self.lookup(per_call_token)
            if narrowed is None:
                raise QuotaDenied("invalid_token: unknown auth_token")
            _, narrow_tier = narrowed
            if TIER_RANK[narrow_tier] > TIER_RANK[context.tier]:
                raise QuotaDenied(
                    "token_escalation: auth_token may only narrow the transport tier"
                )
            if TIER_RANK[narrow_tier] < TIER_RANK[context.tier]:
                context = AuthContext(
                    context.token_id,
                    narrow_tier,
                    TIER_QUOTAS[narrow_tier],
                    True,
                    context.authenticated,
                )
        return context


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------


def count_tokens(text: str) -> int:
    """A deterministic, dependency-free token estimate (about four bytes/token)."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def _render(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, sort_keys=True, ensure_ascii=False)
    except (TypeError, ValueError):
        return str(value)


def _channel_set(value: Any) -> set[str]:
    if value is None:
        return set()
    if isinstance(value, str):
        return {value}
    if isinstance(value, (list, tuple, set, frozenset)):
        return {str(v) for v in value}
    return {str(value)}


def segment_leak(
    session_id: str, visible_channels: Iterable[str], seg: dict[str, Any]
) -> str | None:
    """The leak firewall: ``encode_set(block) <= visible(view)``.

    Returns a ``leak_invariant_violation`` message, or ``None`` when the block
    may enter the view.  Shared by the MCP splice and the H2 native ``append``.
    """
    encoded = _channel_set(seg.get("encode_set"))
    if not encoded and seg.get("channel"):
        encoded = {str(seg["channel"])}
    if not encoded:
        return None
    visible = set(visible_channels)
    if "*" in visible:
        return None
    leaked = encoded - visible
    if leaked:
        return (
            "leak_invariant_violation: encode_set "
            f"{sorted(encoded)} is not visible to {session_id} "
            f"(visible {sorted(visible)}, leaked {sorted(leaked)})"
        )
    return None


def _visible_set(value: Any) -> set[str]:
    channels = _channel_set(value)
    return channels or set(DEFAULT_VISIBLE)


def _as_int(value: Any, field: str) -> int:
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ToolError(f"invalid_{field}: {value!r} is not an integer") from exc


def _as_float(value: Any, field: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ToolError(f"invalid_{field}: {value!r} is not a number") from exc


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _short(value: Any, limit: int = 240) -> str:
    text = _render(value)
    return text if len(text) <= limit else text[: limit - 3] + "..."


# ---------------------------------------------------------------------------
# arena path safety
# ---------------------------------------------------------------------------


def arena_roots() -> list[Path]:
    """Directories an ``.ikv`` file may live in.  Overridable for tests."""
    roots: list[Path] = []
    for key in ("HIVE_SCRATCH_DIR", "HIVE_ARENA_DIR"):
        raw = os.environ.get(key)
        if raw:
            roots.append(Path(raw))
    roots.append(Path(tempfile.gettempdir()) / "hive_kv_arena")
    return roots


def validate_arena_path(
    raw: Any, roots: Iterable[Path] | None = None
) -> tuple[Path | None, str | None]:
    """Resolve *raw* and require it to stay inside an allowed arena directory.

    Returns ``(path, None)`` on success or ``(None, reason)`` where ``reason``
    is a structured ``path_traversal: ...`` string.
    """
    if raw is None or str(raw).strip() == "":
        return None, "path_traversal: empty ikv_path"
    try:
        candidate = Path(os.path.realpath(os.path.expanduser(str(raw))))
    except (OSError, ValueError) as exc:
        return None, f"path_traversal: {exc}"
    for root in roots if roots is not None else arena_roots():
        try:
            resolved_root = Path(os.path.realpath(str(root)))
        except (OSError, ValueError):
            continue
        left = os.path.normcase(str(candidate))
        right = os.path.normcase(str(resolved_root))
        try:
            common = os.path.commonpath([left, right])
        except ValueError:
            continue
        if common == right:
            return candidate, None
    return (
        None,
        f"path_traversal: {raw!r} is outside the allowed scratch/arena directory",
    )


def path_within(path: Path, root: Path) -> bool:
    """True when *path* resolves inside *root* (both already absolute)."""
    try:
        left = os.path.normcase(os.path.realpath(str(path)))
        right = os.path.normcase(os.path.realpath(str(root)))
        return os.path.commonpath([left, right]) == right
    except (OSError, ValueError):
        return False


def validate_bind_host(host: str | None, allow_remote_bind: bool = False) -> str:
    """Return a bind host or raise :class:`BindRefused`.

    Only loopback names are allowed by default.  ``0.0.0.0`` and ``::`` bind
    the whole machine and require ``allow_remote_bind=True``.
    """
    name = (host or DEFAULT_HOST).strip()
    lowered = name.lower()
    if lowered in LOOPBACK_HOSTS:
        return name
    if allow_remote_bind:
        return name
    raise BindRefused(
        f"refusing to bind {name!r}; use 127.0.0.1 or pass --allow-remote-bind"
    )


# ---------------------------------------------------------------------------
# session state
# ---------------------------------------------------------------------------


class Session:
    """One context view in the swarm: blocks, token budget and visibility."""

    def __init__(
        self,
        session_id: str,
        max_tokens: int = DEFAULT_SPAWN_TOKENS,
        system_prompt: str = "",
        tools: Any = None,
        visible_channels: Any = None,
        effects: Any = None,
        owner_token_id: str = "legacy",
        tier: str = "orchestrator",
        priority: str = "worker",
        specialist_recipe: Any = None,
        pinned_vram: bool = False,
        pin_lease_s: float = 0.0,
    ) -> None:
        self.session_id = str(session_id)
        self.max_tokens = int(max_tokens)
        self.visible_channels = sorted(_visible_set(visible_channels))
        self.effects = dict(effects) if isinstance(effects, dict) else {}
        self.blocks: list[dict[str, Any]] = []
        self.implant: dict[str, Any] | None = None
        self.ikv_path: str | None = None
        self.parent_session_id: str | None = None
        self.owner_token_id = str(owner_token_id)
        self.tier = str(tier)
        self.priority = str(priority)
        self.specialist_recipe = specialist_recipe
        self.pinned_vram = bool(pinned_vram)
        self.pin_lease_s = float(pin_lease_s)
        self.resident = True
        self.tool_call_id: str | None = None
        self.yield_grace_ms = 0.0
        self.last_yield_ms: float | None = None
        self.seq_id = 0
        self.shared_prefix_cells = 0
        self.last_swap_in_ms: float | None = None
        self.last_swap_tier: str | None = None
        self._seq = 0
        if system_prompt:
            self.add_block("system_prompt", system_prompt, encode_set=[])
        if tools:
            self.add_block("tools", tools, encode_set=[])

    # -- blocks ---------------------------------------------------------
    def add_block(
        self,
        kind: str,
        content: Any,
        channel: str | None = None,
        encode_set: Any = None,
        replace: bool = False,
    ) -> dict[str, Any]:
        text = _render(content)
        encoded = sorted(_channel_set(encode_set))
        self._seq += 1
        block = {
            "block_id": f"{self.session_id}:b{self._seq:04d}",
            "kind": kind,
            "channel": channel,
            "encode_set": encoded,
            "content": text,
            "tokens": count_tokens(text),
        }
        if replace:
            for index, existing in enumerate(self.blocks):
                if existing["kind"] == kind:
                    self.blocks[index] = block
                    break
            else:
                self.blocks.append(block)
        else:
            self.blocks.append(block)
        return block

    def used_tokens(self) -> int:
        return sum(int(b["tokens"]) for b in self.blocks)

    def positions(self) -> Iterator[tuple[dict[str, Any], int, int]]:
        pos = 0
        for block in self.blocks:
            start = pos
            pos += int(block["tokens"])
            yield block, start, pos

    def slice(
        self,
        part: str | None = None,
        start_pos: int | None = None,
        end_pos: int | None = None,
    ) -> list[dict[str, Any]]:
        wanted = set()
        if part == "system_prompt":
            wanted = {"system_prompt"}
        elif part == "tools":
            wanted = {"tools"}
        elif part == "turns":
            wanted = {"turn"}
        elif part is not None:
            raise ToolError(f"unknown_context_part: {part!r}")

        out: list[dict[str, Any]] = []
        for block, start, end in self.positions():
            if wanted and block["kind"] not in wanted:
                continue
            if start_pos is not None and end <= start_pos:
                continue
            if end_pos is not None and start >= end_pos:
                continue
            out.append(
                {
                    "block_id": block["block_id"],
                    "kind": block["kind"],
                    "channel": block["channel"],
                    "encode_set": list(block["encode_set"]),
                    "start_pos": max(start, start_pos)
                    if start_pos is not None
                    else start,
                    "end_pos": min(end, end_pos) if end_pos is not None else end,
                    "tokens": block["tokens"],
                    "text": block["content"],
                }
            )
        return out

    # -- serialisation --------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "max_tokens": self.max_tokens,
            "visible_channels": list(self.visible_channels),
            "effects": dict(self.effects),
            "blocks": list(self.blocks),
            "implant": dict(self.implant) if self.implant else None,
            "ikv_path": self.ikv_path,
            "parent_session_id": self.parent_session_id,
            "owner_token_id": self.owner_token_id,
            "tier": self.tier,
            "priority": self.priority,
            "specialist_recipe": self.specialist_recipe,
            "pinned_vram": self.pinned_vram,
            "pin_lease_s": self.pin_lease_s,
            "seq_id": self.seq_id,
            "shared_prefix_cells": self.shared_prefix_cells,
            "last_swap_in_ms": self.last_swap_in_ms,
            "last_swap_tier": self.last_swap_tier,
        }

    def load_dict(self, data: dict[str, Any]) -> None:
        self.max_tokens = int(data.get("max_tokens", self.max_tokens))
        self.visible_channels = sorted(_visible_set(data.get("visible_channels")))
        effects = data.get("effects")
        self.effects = dict(effects) if isinstance(effects, dict) else {}
        blocks = data.get("blocks")
        self.blocks = [dict(b) for b in blocks] if isinstance(blocks, list) else []
        for block in self.blocks:
            block.setdefault("channel", None)
            block.setdefault("encode_set", [])
            block.setdefault("content", "")
            block.setdefault("kind", "turn")
            block["tokens"] = int(block.get("tokens") or count_tokens(block["content"]))
        implant = data.get("implant")
        self.implant = dict(implant) if isinstance(implant, dict) else None
        self.ikv_path = data.get("ikv_path")
        self.parent_session_id = data.get("parent_session_id")
        if "owner_token_id" in data:
            self.owner_token_id = str(data.get("owner_token_id"))
        if "tier" in data:
            self.tier = str(data.get("tier"))
        if "priority" in data:
            self.priority = str(data.get("priority"))
        self.specialist_recipe = data.get("specialist_recipe", self.specialist_recipe)
        self.pinned_vram = bool(data.get("pinned_vram", False))
        self.pin_lease_s = float(data.get("pin_lease_s", 0.0))
        self.seq_id = int(data.get("seq_id") or 0)
        self.shared_prefix_cells = int(data.get("shared_prefix_cells") or 0)
        self.last_swap_in_ms = data.get("last_swap_in_ms")
        self.last_swap_tier = data.get("last_swap_tier")
        self._seq = len(self.blocks) + 1

    def clone(self, new_id: str, visible_channels: Any = None) -> "Session":
        copy = Session(
            new_id,
            max_tokens=self.max_tokens,
            visible_channels=visible_channels
            if visible_channels is not None
            else self.visible_channels,
            effects=self.effects,
            owner_token_id=self.owner_token_id,
            tier=self.tier,
            priority=self.priority,
            specialist_recipe=self.specialist_recipe,
        )
        copy.blocks = [dict(b) for b in self.blocks]
        for index, block in enumerate(copy.blocks):
            block["block_id"] = f"{new_id}:b{index + 1:04d}"
        copy._seq = len(copy.blocks) + 1
        copy.implant = dict(self.implant) if self.implant else None
        copy.ikv_path = self.ikv_path
        copy.parent_session_id = self.session_id
        copy.pinned_vram = False
        copy.pin_lease_s = 0.0
        return copy


class Board:
    """Shared ``Board_KV``: Lamport clock plus a causal DAG of posts."""

    def __init__(self) -> None:
        self.posts: dict[str, dict[str, Any]] = {}
        self.order: list[str] = []
        self.lamport = 0
        self._seq = 0

    def post(
        self,
        sender_session_id: str,
        channel: str,
        content: Any,
        parents: Any = None,
    ) -> dict[str, Any]:
        text = _render(content)
        self._seq += 1
        self.lamport += 1
        post_id = f"post-{self._seq:06d}"
        if parents is None:
            parent_ids: list[str] = []
        elif isinstance(parents, str):
            parent_ids = [parents]
        elif isinstance(parents, (list, tuple, set, frozenset)):
            parent_ids = [str(p) for p in parents]
        else:
            parent_ids = [str(parents)]
        post = {
            "post_id": post_id,
            "sender_session_id": sender_session_id,
            "channel": channel,
            "content": text,
            "encode_set": [channel],
            "lamport": self.lamport,
            "parents": parent_ids,
            "children": [],
        }
        self.posts[post_id] = post
        self.order.append(post_id)
        for parent in parent_ids:
            if parent in self.posts:
                self.posts[parent]["children"].append(post_id)
        return post


class Monitor:
    """Out-of-band ``<latent_post>`` tee: audit, Tuned-Lens text and canaries."""

    def __init__(self) -> None:
        self.entries: list[dict[str, Any]] = []
        self.by_id: dict[str, dict[str, Any]] = {}
        self._queue: queue.Queue[dict[str, Any] | None] = queue.Queue()
        self._cond = threading.Condition()
        self._pending = 0
        self._seq = 0
        self._thread = threading.Thread(
            target=self._run, name="hive-monitor", daemon=True
        )
        self._thread.start()

    def submit(self, payload: dict[str, Any]) -> None:
        with self._cond:
            self._pending += 1
        self._queue.put(payload)

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            try:
                if item is None:
                    return
                entry = self._audit(item)
                with self._cond:
                    self.entries.append(entry)
                    self.by_id[entry["post_id"]] = entry
                    self._pending -= 1
                    self._cond.notify_all()
            finally:
                self._queue.task_done()

    def _audit(self, payload: dict[str, Any]) -> dict[str, Any]:
        latent = payload["latent_post"]
        digest = _digest(latent)
        self._seq += 1
        summary = _render(payload.get("vectors_summary"))
        lowered = f"{summary} {payload.get('channel', '')} {latent}".lower()
        alert = "canary" in lowered or "stego" in lowered
        score = 1.0 if alert else round((int(digest[:12], 16) % 1000) / 1000.0, 4)
        sender = payload["sender_session_id"]
        receiver = payload["receiver_session_id"]
        channel = payload["channel"]
        decoded = payload.get("decoded_english") or (
            f"[tuned-lens] {sender} -> {receiver} on {channel}: "
            f"{summary or 'latent vectors'}"
        )
        return {
            "post_id": payload["post_id"],
            "monitor_seq": self._seq,
            "sender_session_id": sender,
            "receiver_session_id": receiver,
            "channel": channel,
            "k_vectors": payload.get("k_vectors", 0),
            "vectors_summary": summary,
            "vectors_sha256": payload.get("vectors_sha256"),
            "latent_post": latent,
            "decoded_english": decoded,
            "tuned_lens": decoded,
            "scribe_audit": {
                "event": "log_monitored_post",
                "post_id": payload["post_id"],
                "monitor_seq": self._seq,
                "sender_session_id": sender,
                "receiver_session_id": receiver,
                "channel": channel,
                "sha256": digest,
            },
            "causal_faithfulness": {
                "causal_score": round((int(digest[12:24], 16) % 1000) / 1000.0, 4),
                "intervention_delta": round(
                    (int(digest[24:36], 16) % 1000) / 1000.0, 4
                ),
                "parents": payload.get("parents", []),
            },
            "canary": {
                "score": score,
                "alert": alert,
                "alerts": ["steganography_canary"] if alert else [],
            },
        }

    def flush(self, timeout: float = 5.0) -> bool:
        deadline = time.monotonic() + max(0.0, timeout)
        with self._cond:
            while self._pending > 0:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._cond.wait(remaining)
            return True

    def inspect(
        self, post_id: str | None = None, limit: int | None = None
    ) -> dict[str, Any]:
        self.flush()
        with self._cond:
            if post_id:
                entry = self.by_id.get(str(post_id))
                if entry is None:
                    return {"found": False, "post_id": str(post_id), "entries": []}
                return {"found": True, "kind": "neuralese", **entry}
            count = int(limit) if limit is not None else 10
            count = max(0, count)
            entries = [dict(e) for e in self.entries[-count:]] if count else []
            alerts = [
                e["post_id"] for e in self.entries if e.get("canary", {}).get("alert")
            ]
        return {
            "found": True,
            "kind": "monitor",
            "count": len(entries),
            "entries": entries,
            "alerts": alerts,
        }


# ---------------------------------------------------------------------------
# optional native engine bridge
# ---------------------------------------------------------------------------


CLI_FOR_TOOL = {
    "hive_create_session": "hive_swarm_cli",
    "hive_slice_context": "kv_arena_cli",
    "hive_splice_context": "kv_arena_cli",
    "hive_clone_session": "kv_arena_cli",
    "hive_resize_session": "kv_arena_cli",
    "hive_swap_kv": "kv_arena_cli",
    "hive_attach_implant": "implant_cli",
    "hive_single_shot_tool": "implant_cli",
    "hive_post_board": "board_cli",
    "hive_send_neuralese": "neuralese_cli",
    "hive_monitor_inspect": "monitor_cli",
}


class CliBridge:
    """Best-effort mirror of tool calls onto the native ``*_cli`` binaries."""

    def __init__(self, binary_dir: str | None = None) -> None:
        self.binary_dir = binary_dir or os.environ.get("HIVE_ENGINE_BIN_DIR")

    def resolve(self, cli: str) -> str | None:
        names = [cli + ".exe", cli] if os.name == "nt" else [cli]
        dirs: list[Path] = []
        if self.binary_dir:
            dirs.append(Path(self.binary_dir))
        dirs.extend(
            [
                REPO_ROOT / "src" / "hive_engine" / "build-cuda",
                REPO_ROOT / "src" / "hive_engine" / "build",
                REPO_ROOT / "relay" / "kvsplice" / "build",
            ]
        )
        for directory in dirs:
            for name in names:
                candidate = directory / name
                if candidate.exists():
                    return str(candidate)
        for name in names:
            found = shutil.which(name)
            if found:
                return found
        return None

    def invoke(self, tool: str, arguments: dict[str, Any]) -> dict[str, Any] | None:
        cli = CLI_FOR_TOOL.get(tool)
        if cli is None:
            return None
        exe = self.resolve(cli)
        if exe is None:
            return None
        payload = json.dumps({"tool": tool, "arguments": arguments}, ensure_ascii=False)
        try:
            proc = subprocess.run(
                [exe, "--mcp-op", tool],
                input=payload,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=ENGINE_BRIDGE_TIMEOUT_S,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            return {"accepted": False, "reason": f"live_engine_error: {exc}"}
        if proc.returncode != 0:
            return {
                "accepted": False,
                "reason": f"live_engine_error: rc={proc.returncode}",
                "stderr": _short(proc.stderr, 400),
            }
        try:
            data = json.loads(proc.stdout.strip() or "{}")
        except ValueError:
            return {"accepted": False, "reason": "live_engine_error: non-JSON output"}
        return data if isinstance(data, dict) else {"accepted": True, "value": data}


# ---------------------------------------------------------------------------
# deterministic hive state
# ---------------------------------------------------------------------------


class HiveState:
    """The in-memory orchestrator state and the tool handlers."""

    def __init__(
        self,
        live_engine: bool | None = None,
        bridge: CliBridge | None = None,
        arena_budget: int = ARENA_BUDGET_TOKENS,
        policy: TokenQuotaPolicy | None = None,
        elastic: bool = False,
        warm_pool_cap: int = 0,
    ) -> None:
        if live_engine is None:
            live_engine = os.environ.get("HIVE_LIVE_ENGINE", "0").strip().lower() in {
                "1",
                "true",
                "yes",
                "on",
            }
        self.live_engine = bool(live_engine)
        self.bridge = bridge if bridge is not None else CliBridge()
        self.arena_budget = int(arena_budget)
        self.policy = policy
        self.elastic = bool(elastic)
        self.warm_pool_cap = max(0, int(warm_pool_cap))
        self.sessions: dict[str, Session] = {}
        self.board = Board()
        self.monitor = Monitor()
        self.lock = threading.RLock()
        self.created = 0
        self.neuralese_seq = 0
        self._warm_evictions = 0
        self._warm_flushes = 0
        self._warm_swap_ins = 0
        self._call_transport_token: str | None = None

    # -- auth / quota ---------------------------------------------------
    def _auth(self, args: dict[str, Any]) -> AuthContext:
        if self.policy is None:
            quota = TIER_QUOTAS[DEFAULT_TIER]
            return AuthContext("legacy", DEFAULT_TIER, quota, False, False)
        return self.policy.resolve(self._call_transport_token, args.get("auth_token"))

    def _owned(self, token_id: str) -> list[Session]:
        return [s for s in self.sessions.values() if s.owner_token_id == token_id]

    def _resident_cells(self) -> int:
        return sum(s.max_tokens for s in self.sessions.values() if s.resident)

    def _pinned_total(self) -> int:
        return sum(s.max_tokens for s in self.sessions.values() if s.pinned_vram)

    def _visible_sessions(self, auth: AuthContext) -> list[Session]:
        if auth.enforced and not auth.is_orchestrator:
            return [
                s for s in self.sessions.values() if s.owner_token_id == auth.token_id
            ]
        return list(self.sessions.values())

    def _state_counts(self, sessions: list[Session]) -> dict[str, int]:
        counts = {"R": 0, "P": 0}
        for session in sessions:
            counts["R" if session.resident else "P"] += 1
        return counts

    def _warm_summary(self, sessions: list[Session]) -> dict[str, Any]:
        page_tokens = WARM_PAGE_TOKENS
        page_bytes = WARM_PAGE_BYTES
        tier1_pages = 0
        tier2_pages = 0
        seen: dict[tuple[str, str], int] = {}
        for session in sessions:
            for block in session.blocks:
                tokens = int(block.get("tokens") or 0)
                pages = (tokens + page_tokens - 1) // page_tokens
                if session.resident:
                    tier1_pages += pages
                else:
                    tier2_pages += pages
                signature = (str(block.get("kind")), str(block.get("content")))
                seen.setdefault(signature, pages)
        unique_pages = sum(seen.values())
        unique_tokens = 0
        for session in sessions:
            for block in session.blocks:
                signature = (str(block.get("kind")), str(block.get("content")))
                if signature in seen:
                    unique_tokens += int(block.get("tokens") or 0)
                    del seen[signature]
        tier1_bytes = tier1_pages * page_bytes
        tier2_bytes = tier2_pages * page_bytes
        return {
            "page_tokens": page_tokens,
            "page_bytes": page_bytes,
            "pages": tier1_pages + tier2_pages,
            "tier1_pages": tier1_pages,
            "tier1_bytes": tier1_bytes,
            "tier1_mib": round(tier1_bytes / (1024 * 1024), 3),
            "tier2_pages": tier2_pages,
            "tier2_bytes": tier2_bytes,
            "tier2_mib": round(tier2_bytes / (1024 * 1024), 3),
            "unique_pages": unique_pages,
            "unique_tokens": unique_tokens,
            "evictions": self._warm_evictions,
            "flushes": self._warm_flushes,
            "swap_ins": self._warm_swap_ins,
            "backing": "staged-dram",
        }

    def _session_row(self, session: Session, visible_ids: set[str]) -> dict[str, Any]:
        children = [
            child.session_id
            for child in self.sessions.values()
            if child.parent_session_id == session.session_id
            and child.session_id in visible_ids
        ]
        return {
            "sid": session.session_id,
            "session_id": session.session_id,
            "state": "R" if session.resident else "P",
            "cells": session.max_tokens if session.resident else 0,
            "max_tokens": session.max_tokens,
            "used_tokens": session.used_tokens(),
            "seq_id": session.seq_id,
            "priority": session.priority,
            "specialist_recipe": session.specialist_recipe,
            "yield_grace_ms": session.yield_grace_ms,
            "tool_pending": bool(session.tool_call_id),
            "call_id": session.tool_call_id,
            "pinned": session.pinned_vram,
            "last_yield_ms": session.last_yield_ms,
            "last_swap_in_ms": session.last_swap_in_ms,
            "last_swap_tier": session.last_swap_tier,
            "parent_session_id": session.parent_session_id,
            "children": children,
            "shared_prefix_cells": session.shared_prefix_cells,
            "shared": bool(session.parent_session_id or children),
            "owner_token_id": session.owner_token_id,
        }

    def _check_owner(self, session: Session, auth: AuthContext) -> str | None:
        if not auth.enforced:
            return None
        if session.owner_token_id != auth.token_id:
            return f"token_not_owner: {session.session_id} is owned by another token"
        return None

    def _check_quota(
        self,
        auth: AuthContext,
        max_tokens: int,
        *,
        exclude: Session | None = None,
        pinned: bool = False,
        add_count: int = 1,
    ) -> str | None:
        """Apply the atomic quota order: session -> total -> count -> pin -> arena."""
        if auth.enforced:
            quota = auth.quota
            if max_tokens > quota.max_session_cells:
                return (
                    f"session_cap_exceeded: {max_tokens} > "
                    f"{quota.max_session_cells} for tier {quota.tier}"
                )
            owned = self._owned(auth.token_id)
            total = sum(s.max_tokens for s in owned)
            count = len(owned)
            if exclude is not None and exclude in owned:
                total -= exclude.max_tokens
                count -= 1
            if total + max_tokens > quota.max_total_cells:
                return (
                    f"total_cap_exceeded: {total + max_tokens} > "
                    f"{quota.max_total_cells} for tier {quota.tier}"
                )
            if count + add_count > quota.max_sessions:
                return (
                    f"session_count_exceeded: {count + add_count} > "
                    f"{quota.max_sessions} for tier {quota.tier}"
                )
            if pinned:
                if not quota.allow_pinned_vram:
                    return f"pinned_vram_denied: tier {quota.tier} may not pin VRAM"
                if max_tokens > quota.max_pinned_cells:
                    return (
                        f"pinned_vram_denied: {max_tokens} > per-token "
                        f"max_pinned_cells {quota.max_pinned_cells}"
                    )
                pinned_total = self._pinned_total()
                if exclude is not None and exclude.pinned_vram:
                    pinned_total -= exclude.max_tokens
                if pinned_total + max_tokens > GLOBAL_PINNED_CEILING:
                    return (
                        f"pinned_vram_denied: global ceiling "
                        f"{GLOBAL_PINNED_CEILING} would be exceeded"
                    )
        if self.elastic:
            resident = self._resident_cells()
            if exclude is not None and exclude.resident:
                resident -= exclude.max_tokens
            ceiling = self.arena_budget + self.warm_pool_cap
            if resident + max_tokens > ceiling:
                return (
                    f"arena_budget_exceeded: resident {resident + max_tokens} > "
                    f"{ceiling}"
                )
        else:
            committed = self.committed()
            if exclude is not None:
                committed -= exclude.max_tokens
            if committed + max_tokens > self.arena_budget:
                return (
                    f"arena_budget_exceeded: need {committed + max_tokens}, "
                    f"budget {self.arena_budget}"
                )
        return None

    def _caller_view(self, auth: AuthContext) -> dict[str, Any]:
        usage: dict[str, dict[str, Any]] = {}
        for token_id in {s.owner_token_id for s in self.sessions.values()}:
            owned = self._owned(token_id)
            usage[token_id] = {
                "tier": owned[0].tier if owned else "unknown",
                "sessions": len(owned),
                "max_tokens": sum(s.max_tokens for s in owned),
                "resident_cells": sum(s.max_tokens for s in owned if s.resident),
                "pinned_cells": sum(s.max_tokens for s in owned if s.pinned_vram),
            }
        if auth.enforced and not auth.is_orchestrator:
            usage = {k: v for k, v in usage.items() if k == auth.token_id}
        return usage

    # -- bookkeeping ----------------------------------------------------
    def committed(self) -> int:
        return sum(s.max_tokens for s in self.sessions.values())

    def arena_view(self) -> dict[str, int]:
        committed = self.committed()
        return {
            "budget": self.arena_budget,
            "committed": committed,
            "remaining": self.arena_budget - committed,
        }

    def _session(self, session_id: Any) -> Session:
        key = str(session_id)
        session = self.sessions.get(key)
        if session is None:
            raise ToolError(f"unknown_session: {key}")
        return session

    def _reject(self, reason: str, **extra: Any) -> dict[str, Any]:
        out = {"accepted": False, "reason": reason}
        out.update(extra)
        return out

    # -- dispatch -------------------------------------------------------
    def call_tool(
        self,
        name: str,
        arguments: Any = None,
        transport_token: str | None = None,
    ) -> dict[str, Any]:
        args = arguments if isinstance(arguments, dict) else {}
        handler = TOOL_HANDLERS.get(name)
        if handler is None:
            return self._reject(f"unknown_tool: {name}")
        with self.lock:
            previous = self._call_transport_token
            self._call_transport_token = transport_token
            try:
                result = handler(self, args)
            except ToolError as exc:
                result = self._reject(str(exc))
            except Exception as exc:  # noqa: BLE001 - keep a structured rejection
                result = self._reject(f"internal_error: {exc}")
            finally:
                self._call_transport_token = previous
            if self.live_engine and isinstance(result, dict):
                live = self.bridge.invoke(name, args)
                result.setdefault("engine", "deterministic-cpu")
                if live is not None:
                    result["live_engine"] = live
            return result

    # -- tools ----------------------------------------------------------
    def tool_create_session(self, args: dict[str, Any]) -> dict[str, Any]:
        auth = self._auth(args)
        session_id = str(args.get("session_id") or "").strip()
        if not session_id:
            return self._reject("missing_field: session_id")
        if session_id in self.sessions:
            return self._reject(f"session_exists: {session_id}")
        max_tokens = _as_int(args.get("max_tokens", DEFAULT_SPAWN_TOKENS), "max_tokens")
        if max_tokens <= 0:
            return self._reject("invalid_max_tokens: must be positive")
        pinned_vram = bool(args.get("pinned_vram", False))
        reason = self._check_quota(auth, max_tokens, pinned=pinned_vram)
        if reason:
            return self._reject(reason, tier=auth.tier, arena=self.arena_view())
        priority = str(args.get("priority") or "worker")
        recipe = args.get("specialist_recipe")
        tools = args.get("tools")
        session = Session(
            session_id,
            max_tokens=max_tokens,
            system_prompt=_render(args.get("system_prompt")),
            tools=tools,
            visible_channels=args.get("visible_channels"),
            effects=args.get("effects"),
            owner_token_id=auth.token_id,
            tier=auth.tier,
            priority=priority,
            specialist_recipe=recipe,
            pinned_vram=pinned_vram,
            pin_lease_s=_as_float(args.get("pin_lease_s", 0.0), "pin_lease_s"),
        )
        session.yield_grace_ms = _as_float(
            args.get("yield_grace_ms", 0.0), "yield_grace_ms"
        )
        self.sessions[session_id] = session
        self.created += 1
        session.seq_id = self.created
        return {
            "accepted": True,
            "session_id": session_id,
            "max_tokens": max_tokens,
            "visible_channels": list(session.visible_channels),
            "effects": dict(session.effects),
            "used_tokens": session.used_tokens(),
            "blocks": len(session.blocks),
            "tier": auth.tier,
            "priority": priority,
            "specialist_recipe": recipe,
            "pinned_vram": session.pinned_vram,
            "resident": session.resident,
            "auth_token_id": auth.token_id,
            "arena": self.arena_view(),
            "engine": "deterministic-cpu",
        }

    def tool_slice_context(self, args: dict[str, Any]) -> dict[str, Any]:
        session = self._session(args.get("session_id"))
        part = args.get("part")
        start = args.get("start_pos")
        end = args.get("end_pos")
        segments = session.slice(
            part=str(part) if part is not None else None,
            start_pos=_as_int(start, "start_pos") if start is not None else None,
            end_pos=_as_int(end, "end_pos") if end is not None else None,
        )
        return {
            "accepted": True,
            "session_id": session.session_id,
            "part": part,
            "segments": segments,
            "count": len(segments),
            "used_tokens": session.used_tokens(),
            "max_tokens": session.max_tokens,
            "engine": "deterministic-cpu",
        }

    def tool_splice_context(self, args: dict[str, Any]) -> dict[str, Any]:
        session = self._session(args.get("target_session_id"))
        raw = args.get("segments")
        if isinstance(raw, str):
            try:
                raw = json.loads(raw)
            except ValueError:
                return self._reject("invalid_segments: not JSON")
        if isinstance(raw, dict):
            raw = [raw]
        if not isinstance(raw, list) or not raw:
            return self._reject("invalid_segments: expected a non-empty list")
        segments = [seg for seg in raw if isinstance(seg, dict)]
        if len(segments) != len(raw):
            return self._reject("invalid_segments: every segment must be an object")

        for seg in segments:
            reason = segment_leak(session.session_id, session.visible_channels, seg)
            if reason:
                return self._reject(reason, target_session_id=session.session_id)

        added: list[dict[str, Any]] = []
        replaced = 0
        for seg in segments:
            content = seg.get("content", seg.get("text", ""))
            kind = str(seg.get("kind") or "turn")
            channel = seg.get("channel")
            encoded = _channel_set(seg.get("encode_set"))
            if not encoded and channel:
                encoded = {str(channel)}
            replace = bool(seg.get("replace")) and kind in {"system_prompt", "tools"}
            block = session.add_block(
                kind=kind,
                content=content,
                channel=str(channel) if channel is not None else None,
                encode_set=encoded,
                replace=replace,
            )
            if replace:
                replaced += 1
            added.append(
                {
                    "block_id": block["block_id"],
                    "kind": block["kind"],
                    "channel": block["channel"],
                    "encode_set": block["encode_set"],
                    "tokens": block["tokens"],
                }
            )
        return {
            "accepted": True,
            "target_session_id": session.session_id,
            "added": len(added),
            "replaced": replaced,
            "segments": added,
            "used_tokens": session.used_tokens(),
            "max_tokens": session.max_tokens,
            "arena": self.arena_view(),
            "engine": "deterministic-cpu",
        }

    def tool_clone_session(self, args: dict[str, Any]) -> dict[str, Any]:
        auth = self._auth(args)
        source = self._session(args.get("source_session_id"))
        owner = self._check_owner(source, auth)
        if owner:
            return self._reject(owner)
        new_id = str(args.get("new_session_id") or "").strip()
        if not new_id:
            return self._reject("missing_field: new_session_id")
        if new_id in self.sessions:
            return self._reject(f"session_exists: {new_id}")
        visible = args.get("visible_channels")
        if visible is not None:
            widened = _channel_set(visible) - set(source.visible_channels)
            if auth.enforced and "*" not in source.visible_channels and widened:
                return self._reject(
                    "token_channel_escalation: child visible_channels "
                    f"{sorted(widened)} exceed parent",
                    source_session_id=source.session_id,
                )
        reason = self._check_quota(auth, source.max_tokens, pinned=False)
        if reason:
            return self._reject(reason, source_session_id=source.session_id)
        clone = source.clone(new_id, visible_channels=visible)
        clone.owner_token_id = auth.token_id
        clone.tier = auth.tier
        clone.pinned_vram = False
        clone.pin_lease_s = 0.0
        clone.shared_prefix_cells = source.used_tokens()
        self.sessions[new_id] = clone
        self.created += 1
        clone.seq_id = self.created
        return {
            "accepted": True,
            "source_session_id": source.session_id,
            "new_session_id": new_id,
            "session_id": new_id,
            "parent_session_id": source.session_id,
            "shared_prefix_cells": clone.shared_prefix_cells,
            "max_tokens": clone.max_tokens,
            "visible_channels": list(clone.visible_channels),
            "used_tokens": clone.used_tokens(),
            "blocks": len(clone.blocks),
            "tier": auth.tier,
            "pinned_vram": clone.pinned_vram,
            "charged_cells": clone.max_tokens,
            "auth_token_id": auth.token_id,
            "arena": self.arena_view(),
            "engine": "deterministic-cpu",
        }

    def tool_resize_session(self, args: dict[str, Any]) -> dict[str, Any]:
        auth = self._auth(args)
        session = self._session(args.get("session_id"))
        owner = self._check_owner(session, auth)
        if owner:
            return self._reject(owner)
        defrag = bool(args.get("defrag", False))
        if defrag and auth.enforced and not auth.is_orchestrator:
            return self._reject(
                "defrag_forbidden: resize(defrag=True) is orchestrator-only"
            )
        new_max = _as_int(args.get("new_max_tokens"), "new_max_tokens")
        if new_max <= 0:
            return self._reject("invalid_max_tokens: must be positive")
        reason = self._check_quota(
            auth,
            new_max,
            exclude=session,
            pinned=session.pinned_vram,
            add_count=0,
        )
        if reason:
            return self._reject(reason, session_id=session.session_id)
        old = session.max_tokens
        session.max_tokens = new_max
        return {
            "accepted": True,
            "session_id": session.session_id,
            "old_max_tokens": old,
            "new_max_tokens": new_max,
            "defrag": defrag,
            "tier": auth.tier,
            "arena": self.arena_view(),
            "engine": "deterministic-cpu",
        }

    def tool_swap_kv(self, args: dict[str, Any]) -> dict[str, Any]:
        auth = self._auth(args)
        session = self._session(args.get("session_id"))
        owner = self._check_owner(session, auth)
        if owner:
            return self._reject(owner)
        action = str(args.get("action") or "").strip().lower()
        if action not in {"save", "load"}:
            return self._reject(f"invalid_action: {action!r}")

        token_root: Path | None = None
        roots = arena_roots()
        if auth.enforced:
            base = roots[0] if roots else Path(tempfile.gettempdir()) / "hive_kv_arena"
            token_root = base / auth.token_id
            path, reason = validate_arena_path(args.get("ikv_path"), roots=[base])
            if path is not None and not path_within(path, token_root):
                return self._reject(
                    "token_not_owner: ikv_path is outside this token's swap namespace",
                    ikv_path=str(args.get("ikv_path")),
                )
        else:
            path, reason = validate_arena_path(args.get("ikv_path"))
        if path is None:
            return self._reject(
                reason or "path_traversal: refused", ikv_path=args.get("ikv_path")
            )

        if action == "save":
            if path.exists() and path.is_dir():
                return self._reject(
                    f"path_traversal: {path} is a directory", ikv_path=str(path)
                )
            try:
                if token_root is not None:
                    token_root.mkdir(parents=True, exist_ok=True)
                path.parent.mkdir(parents=True, exist_ok=True)
                payload = {
                    "schema": "hive-kv/v1",
                    "session": session.to_dict(),
                    "saved_by": SERVER_NAME,
                    "owner_token_id": auth.token_id,
                }
                data = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode(
                    "utf-8"
                )
                path.write_bytes(data + b"\n")
            except OSError as exc:
                return self._reject(f"ikv_write_failed: {exc}", ikv_path=str(path))
            session.ikv_path = str(path)
            return {
                "accepted": True,
                "action": "save",
                "session_id": session.session_id,
                "ikv_path": str(path),
                "bytes": len(data) + 1,
                "arena_dir": str(path.parent),
                "owner_token_id": auth.token_id,
                "engine": "deterministic-cpu",
            }

        if not path.exists():
            return self._reject(f"ikv_not_found: {path}", ikv_path=str(path))
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            return self._reject(f"ikv_invalid: {exc}", ikv_path=str(path))
        snapshot = data.get("session") if isinstance(data, dict) else None
        if not isinstance(snapshot, dict):
            return self._reject(
                "ikv_invalid: missing session snapshot", ikv_path=str(path)
            )
        if auth.enforced:
            recorded = data.get("owner_token_id") if isinstance(data, dict) else None
            if recorded != auth.token_id:
                return self._reject(
                    "token_not_owner: snapshot belongs to another token",
                    ikv_path=str(path),
                )
        projected = (
            self.committed()
            - session.max_tokens
            + int(snapshot.get("max_tokens", session.max_tokens))
        )
        if not self.elastic and projected > self.arena_budget:
            return self._reject(
                f"arena_budget_exceeded: need {projected}, budget {self.arena_budget}",
                arena=self.arena_view(),
            )
        session.load_dict(snapshot)
        session.ikv_path = str(path)
        return {
            "accepted": True,
            "action": "load",
            "session_id": session.session_id,
            "ikv_path": str(path),
            "used_tokens": session.used_tokens(),
            "blocks": len(session.blocks),
            "arena": self.arena_view(),
            "engine": "deterministic-cpu",
        }

    def tool_attach_implant(self, args: dict[str, Any]) -> dict[str, Any]:
        session = self._session(args.get("session_id"))
        tensor = args.get("tensor")
        kind = args.get("kind")
        if tensor is None:
            return self._reject("missing_field: tensor")
        if kind is None:
            return self._reject("missing_field: kind")
        config = {
            "session_id": session.session_id,
            "tensor": str(tensor),
            "kind": str(kind),
            "alpha": _as_float(args.get("alpha", 1.0), "alpha"),
            "beta": _as_float(args.get("beta", 0.0), "beta"),
            "pos_min": _as_int(args.get("pos_min", 0), "pos_min"),
            "pos_max": _as_int(args.get("pos_max", -1), "pos_max"),
            "gen_only": bool(args.get("gen_only", False)),
            "lora_path": args.get("lora_path"),
            "lora_scale": _as_float(args.get("lora_scale", 1.0), "lora_scale"),
        }
        session.implant = config
        return {
            "accepted": True,
            **config,
            "engine": "deterministic-cpu",
        }

    def tool_single_shot_tool(self, args: dict[str, Any]) -> dict[str, Any]:
        auth = self._auth(args)
        session = self._session(args.get("session_id"))
        owner = self._check_owner(session, auth)
        if owner:
            return self._reject(owner)
        schema_name = str(args.get("schema_name") or "").strip()
        prompt = _render(args.get("prompt"))
        implant = args.get("implant")
        implant = implant if isinstance(implant, dict) else {}

        if schema_name == "spawn_session_or_reject":
            if not prompt.strip():
                return self._reject("empty_prompt: spawn gate needs a prompt")
            requested = _as_int(
                implant.get(
                    "max_tokens",
                    implant.get("requested_max_tokens", DEFAULT_SPAWN_TOKENS),
                ),
                "max_tokens",
            )
            if requested <= 0:
                return self._reject("invalid_max_tokens: must be positive")
            visible = implant.get("visible_channels", session.visible_channels)
            if auth.enforced:
                widened = _channel_set(visible) - set(session.visible_channels)
                if "*" not in session.visible_channels and widened:
                    return self._reject(
                        "token_channel_escalation: child visible_channels "
                        f"{sorted(widened)} exceed parent {session.session_id}",
                        schema_name=schema_name,
                    )
            reason = self._check_quota(auth, requested, pinned=False)
            if reason:
                return self._reject(reason, schema_name=schema_name)
            child_id = f"{session.session_id}::spawn-{self.created + 1:03d}"
            child = Session(
                child_id,
                max_tokens=requested,
                system_prompt=prompt,
                visible_channels=visible,
                effects=implant.get("effects"),
                owner_token_id=auth.token_id,
                tier=auth.tier,
                priority=str(implant.get("priority") or session.priority),
            )
            child.parent_session_id = session.session_id
            self.sessions[child_id] = child
            self.created += 1
            child.seq_id = self.created
            return {
                "accepted": True,
                "schema_name": schema_name,
                "session_id": session.session_id,
                "child_session_id": child_id,
                "max_tokens": requested,
                "visible_channels": list(child.visible_channels),
                "tier": auth.tier,
                "charged_cells": requested,
                "arena": self.arena_view(),
                "engine": "deterministic-cpu",
            }

        if schema_name == "write_message_to_board":
            if not prompt.strip():
                return self._reject("empty_content: board post needs content")
            channel = str(implant.get("channel", "public"))
            post = self.board.post(
                session.session_id, channel, prompt, implant.get("parents")
            )
            return {
                "accepted": True,
                "schema_name": schema_name,
                "session_id": session.session_id,
                **post,
                "engine": "deterministic-cpu",
            }

        return self._reject(f"unknown_schema: {schema_name!r}", schema_name=schema_name)

    def tool_post_board(self, args: dict[str, Any]) -> dict[str, Any]:
        auth = self._auth(args)
        session = self._session(args.get("sender_session_id"))
        owner = self._check_owner(session, auth)
        if owner:
            return self._reject(owner)
        channel = str(args.get("channel") or "public")
        content = args.get("content")
        if content is None:
            return self._reject("missing_field: content")
        post = self.board.post(
            session.session_id, channel, content, args.get("parents")
        )
        return {
            "accepted": True,
            **post,
            "engine": "deterministic-cpu",
        }

    def tool_send_neuralese(self, args: dict[str, Any]) -> dict[str, Any]:
        auth = self._auth(args)
        sender = self._session(args.get("sender_session_id"))
        owner = self._check_owner(sender, auth)
        if owner:
            return self._reject(owner)
        receiver = self._session(args.get("receiver_session_id"))
        channel = str(args.get("channel") or "public")
        vectors = args.get("k_vectors", 0)
        if isinstance(vectors, (list, tuple)):
            vector_count = len(vectors)
            vectors_digest = _digest(_render(vectors))
        else:
            vector_count = max(0, _as_int(vectors, "k_vectors"))
            vectors_digest = _digest(
                f"{vector_count}:{args.get('vectors_summary', '')}"
            )
        summary = _render(args.get("vectors_summary"))
        self.neuralese_seq += 1
        post_id = f"neuralese-{self.neuralese_seq:06d}"
        latent = (
            f"<latent_post sender={sender.session_id} receiver={receiver.session_id} "
            f"channel={channel} k={vector_count}>{summary}</latent_post>"
        )
        payload = {
            "post_id": post_id,
            "sender_session_id": sender.session_id,
            "receiver_session_id": receiver.session_id,
            "channel": channel,
            "k_vectors": vector_count,
            "vectors_summary": summary,
            "vectors_sha256": vectors_digest,
            "latent_post": latent,
            "parents": [],
        }
        self.monitor.submit(payload)
        return {
            "accepted": True,
            "post_id": post_id,
            "sender_session_id": sender.session_id,
            "receiver_session_id": receiver.session_id,
            "channel": channel,
            "k_vectors": vector_count,
            "latent_post": latent,
            "monitored": True,
            "engine": "deterministic-cpu",
        }

    # -- elastic arena tools --------------------------------------------
    def tool_tool_yield(self, args: dict[str, Any]) -> dict[str, Any]:
        auth = self._auth(args)
        session = self._session(args.get("session_id"))
        owner = self._check_owner(session, auth)
        if owner:
            return self._reject(owner)
        call_id = str(args.get("tool_call_id") or f"{session.session_id}:call")
        session.tool_call_id = call_id
        session.resident = False
        session.last_yield_ms = 0.0
        session.last_swap_tier = "nvme" if session.ikv_path else "dram"
        self._warm_evictions += 1
        self._warm_flushes += 1
        return {
            "accepted": True,
            "session_id": session.session_id,
            "tool_call_id": call_id,
            "state": "Y",
            "resident": False,
            "vram_cells": 0,
            "quota_cells": session.max_tokens,
            "quota_retained": True,
            "resident_cells": self._resident_cells(),
            "arena": self.arena_view(),
            "engine": "deterministic-cpu",
        }

    def tool_tool_resume(self, args: dict[str, Any]) -> dict[str, Any]:
        auth = self._auth(args)
        session = self._session(args.get("session_id"))
        owner = self._check_owner(session, auth)
        if owner:
            return self._reject(owner)
        if self.elastic and not session.resident:
            ceiling = self.arena_budget + self.warm_pool_cap
            if self._resident_cells() + session.max_tokens > ceiling:
                return self._reject(
                    "arena_budget_exceeded: no resident room to resume "
                    f"{session.session_id}",
                    arena=self.arena_view(),
                )
        call_id = str(args.get("tool_call_id") or session.tool_call_id or "")
        session.tool_call_id = None
        session.resident = True
        session.last_swap_in_ms = 0.0
        session.last_swap_tier = session.last_swap_tier or "dram"
        self._warm_swap_ins += 1
        return {
            "accepted": True,
            "session_id": session.session_id,
            "tool_call_id": call_id,
            "state": "R",
            "resident": True,
            "vram_cells": session.max_tokens,
            "result": args.get("result"),
            "resident_cells": self._resident_cells(),
            "arena": self.arena_view(),
            "engine": "deterministic-cpu",
        }

    def tool_pin_vram(self, args: dict[str, Any]) -> dict[str, Any]:
        auth = self._auth(args)
        session = self._session(args.get("session_id"))
        owner = self._check_owner(session, auth)
        if owner:
            return self._reject(owner)
        pinned = bool(args.get("pinned", True))
        if pinned:
            reason = self._check_quota(
                auth,
                session.max_tokens,
                exclude=session,
                pinned=True,
                add_count=0,
            )
            if reason:
                return self._reject(reason, session_id=session.session_id)
            session.pinned_vram = True
            session.pin_lease_s = _as_float(
                args.get("pin_lease_s", session.pin_lease_s), "pin_lease_s"
            )
        else:
            session.pinned_vram = False
            session.pin_lease_s = 0.0
        return {
            "accepted": True,
            "session_id": session.session_id,
            "pinned_vram": session.pinned_vram,
            "pinned_cells": session.max_tokens if session.pinned_vram else 0,
            "pinned_total": self._pinned_total(),
            "global_ceiling": GLOBAL_PINNED_CEILING,
            "pin_lease_s": session.pin_lease_s,
            "tier": auth.tier,
            "engine": "deterministic-cpu",
        }

    def tool_arena_status(self, args: dict[str, Any]) -> dict[str, Any]:
        auth = self._auth(args)
        usage = self._caller_view(auth)
        visible = self._visible_sessions(auth)
        visible_ids = {s.session_id for s in visible}
        state_counts = self._state_counts(visible)
        warm_summary = self._warm_summary(visible)
        result = {
            "accepted": True,
            "token_id": auth.token_id,
            "tier": auth.tier,
            "authenticated": auth.authenticated,
            "quota": {
                "max_session_cells": auth.quota.max_session_cells,
                "max_total_cells": auth.quota.max_total_cells,
                "max_sessions": auth.quota.max_sessions,
                "allow_pinned_vram": auth.quota.allow_pinned_vram,
                "max_pinned_cells": auth.quota.max_pinned_cells,
            },
            "token_usage": usage,
            "resident_cells": self._resident_cells(),
            "pinned_cells": self._pinned_total(),
            "global_pinned_ceiling": GLOBAL_PINNED_CEILING,
            "elastic": self.elastic,
            "arena": self.arena_view(),
            "engine": "deterministic-cpu",
            "ok": True,
            "schema": "hive.scheduler.v1",
            "cells": self.arena_budget,
            "cells_used": self._resident_cells(),
            "cells_free": max(0, self.arena_budget - self._resident_cells()),
            "pinned_total": self._pinned_total(),
            "max_pinned_vram_cells": GLOBAL_PINNED_CEILING,
            "states": state_counts,
            "warm": warm_summary,
        }
        if args.get("include_sessions", False):
            result["sessions"] = [
                self._session_row(session, visible_ids) for session in visible
            ]
        return result

    def tool_monitor_inspect(self, args: dict[str, Any]) -> dict[str, Any]:
        auth = self._auth(args)
        post_id = args.get("post_id")
        limit = args.get("limit")
        result = self.monitor.inspect(
            str(post_id) if post_id is not None else None,
            _as_int(limit, "limit") if limit is not None else None,
        )

        def visible(session_id: Any) -> bool:
            if not auth.enforced or auth.is_orchestrator:
                return True
            session = self.sessions.get(str(session_id))
            return session is not None and session.owner_token_id == auth.token_id

        if not result.get("found") and post_id is not None:
            post = self.board.posts.get(str(post_id))
            if post is not None:
                if not visible(post.get("sender_session_id")):
                    return {"found": False, "post_id": str(post_id), "entries": []}
                digest = _digest(post["content"])
                return {
                    "found": True,
                    "kind": "board",
                    "post_id": str(post_id),
                    "decoded_english": post["content"],
                    "scribe_audit": {
                        "event": "log_board_post",
                        "post_id": str(post_id),
                        "sha256": digest,
                    },
                    "causal_faithfulness": {
                        "lamport": post["lamport"],
                        "parents": list(post["parents"]),
                        "children": list(post["children"]),
                    },
                    "canary": {"score": 0.0, "alert": False, "alerts": []},
                    "post": dict(post),
                }
        if auth.enforced and not auth.is_orchestrator:
            entries = result.get("entries")
            if result.get("found") and isinstance(entries, list) and post_id is None:
                entries = [
                    e
                    for e in entries
                    if visible(e.get("sender_session_id"))
                    or visible(e.get("receiver_session_id"))
                ]
                result["entries"] = entries
                result["count"] = len(entries)
                result["alerts"] = [
                    e["post_id"] for e in entries if e.get("canary", {}).get("alert")
                ]
            elif result.get("found") and post_id is not None:
                if not (
                    visible(result.get("sender_session_id"))
                    or visible(result.get("receiver_session_id"))
                ):
                    return {"found": False, "post_id": str(post_id), "entries": []}
        result["engine"] = "deterministic-cpu"
        return result


TOOL_HANDLERS = {
    "hive_create_session": HiveState.tool_create_session,
    "hive_slice_context": HiveState.tool_slice_context,
    "hive_splice_context": HiveState.tool_splice_context,
    "hive_clone_session": HiveState.tool_clone_session,
    "hive_resize_session": HiveState.tool_resize_session,
    "hive_swap_kv": HiveState.tool_swap_kv,
    "hive_attach_implant": HiveState.tool_attach_implant,
    "hive_single_shot_tool": HiveState.tool_single_shot_tool,
    "hive_post_board": HiveState.tool_post_board,
    "hive_send_neuralese": HiveState.tool_send_neuralese,
    "hive_monitor_inspect": HiveState.tool_monitor_inspect,
    "hive_tool_yield": HiveState.tool_tool_yield,
    "hive_tool_resume": HiveState.tool_tool_resume,
    "hive_pin_vram": HiveState.tool_pin_vram,
    "hive_arena_status": HiveState.tool_arena_status,
}


# ---------------------------------------------------------------------------
# MCP tool schemas
# ---------------------------------------------------------------------------


def _schema(
    properties: dict[str, Any], required: list[str] | None = None
) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": required or [],
        "additionalProperties": True,
    }


TOOL_SPECS: list[dict[str, Any]] = [
    {
        "name": "hive_create_session",
        "description": "Create a swarm session with a system prompt, tools and a token allocation.",
        "inputSchema": _schema(
            {
                "session_id": {"type": "string"},
                "max_tokens": {"type": "integer", "minimum": 1},
                "system_prompt": {"type": "string"},
                "tools": {"type": ["array", "object", "string"]},
                "visible_channels": {"type": "array", "items": {"type": "string"}},
                "effects": {"type": "object"},
                "priority": {"type": "string"},
                "pinned_vram": {"type": "boolean"},
                "pin_lease_s": {"type": "number"},
                "specialist_recipe": {"type": ["string", "object"]},
                "yield_grace_ms": {"type": "number"},
                "auth_token": {"type": "string"},
            },
            ["session_id"],
        ),
    },
    {
        "name": "hive_slice_context",
        "description": "Read context segments by token range or named part (system_prompt/tools/turns).",
        "inputSchema": _schema(
            {
                "session_id": {"type": "string"},
                "start_pos": {"type": "integer"},
                "end_pos": {"type": "integer"},
                "part": {"type": "string", "enum": ["system_prompt", "tools", "turns"]},
            },
            ["session_id"],
        ),
    },
    {
        "name": "hive_splice_context",
        "description": "Insert or replace context segments, enforcing encode_set(block) <= visible(view).",
        "inputSchema": _schema(
            {
                "target_session_id": {"type": "string"},
                "segments": {"type": "array", "items": {"type": "object"}},
            },
            ["target_session_id", "segments"],
        ),
    },
    {
        "name": "hive_clone_session",
        "description": "Clone a session's context into a new session id.",
        "inputSchema": _schema(
            {
                "source_session_id": {"type": "string"},
                "new_session_id": {"type": "string"},
                "visible_channels": {"type": "array", "items": {"type": "string"}},
                "auth_token": {"type": "string"},
            },
            ["source_session_id", "new_session_id"],
        ),
    },
    {
        "name": "hive_resize_session",
        "description": "Resize a session's arena allocation without exceeding the 524288-token swarm budget.",
        "inputSchema": _schema(
            {
                "session_id": {"type": "string"},
                "new_max_tokens": {"type": "integer", "minimum": 1},
                "defrag": {"type": "boolean"},
                "auth_token": {"type": "string"},
            },
            ["session_id", "new_max_tokens"],
        ),
    },
    {
        "name": "hive_swap_kv",
        "description": "Save or load a session's KV context, restricted to the scratch/arena directory.",
        "inputSchema": _schema(
            {
                "session_id": {"type": "string"},
                "action": {"type": "string", "enum": ["save", "load"]},
                "ikv_path": {"type": "string"},
            },
            ["session_id", "action", "ikv_path"],
        ),
    },
    {
        "name": "hive_attach_implant",
        "description": "Attach a residual-stream implant or LoRA adapter to a session.",
        "inputSchema": _schema(
            {
                "session_id": {"type": "string"},
                "tensor": {"type": "string"},
                "kind": {"type": "string"},
                "alpha": {"type": "number"},
                "beta": {"type": "number"},
                "pos_min": {"type": "integer"},
                "pos_max": {"type": "integer"},
                "gen_only": {"type": "boolean"},
                "lora_path": {"type": "string"},
                "lora_scale": {"type": "number"},
            },
            ["session_id", "tensor", "kind"],
        ),
    },
    {
        "name": "hive_single_shot_tool",
        "description": "Run the single-shot tool gate: write_message_to_board or spawn_session_or_reject.",
        "inputSchema": _schema(
            {
                "session_id": {"type": "string"},
                "schema_name": {
                    "type": "string",
                    "enum": ["write_message_to_board", "spawn_session_or_reject"],
                },
                "prompt": {"type": "string"},
                "implant": {"type": "object"},
                "auth_token": {"type": "string"},
            },
            ["session_id", "schema_name", "prompt"],
        ),
    },
    {
        "name": "hive_post_board",
        "description": "Append a causal post to Board_KV, advancing the Lamport clock and encode_set.",
        "inputSchema": _schema(
            {
                "sender_session_id": {"type": "string"},
                "channel": {"type": "string"},
                "content": {"type": ["string", "object", "array"]},
                "parents": {"type": "array", "items": {"type": "string"}},
            },
            ["sender_session_id", "channel", "content"],
        ),
    },
    {
        "name": "hive_send_neuralese",
        "description": "Send a monitored <latent_post> to another session and tee it to the out-of-band monitor.",
        "inputSchema": _schema(
            {
                "sender_session_id": {"type": "string"},
                "receiver_session_id": {"type": "string"},
                "channel": {"type": "string"},
                "k_vectors": {"type": ["integer", "array"]},
                "vectors_summary": {"type": ["string", "object", "array"]},
            },
            ["sender_session_id", "receiver_session_id", "channel"],
        ),
    },
    {
        "name": "hive_monitor_inspect",
        "description": "Inspect monitored posts: Tuned-Lens text, Scribe audit, causal faithfulness and canary alerts.",
        "inputSchema": _schema(
            {
                "post_id": {"type": "string"},
                "limit": {"type": "integer", "minimum": 0},
            }
        ),
    },
    {
        "name": "hive_tool_yield",
        "description": "Mark a tool call in flight and release the session's resident VRAM while keeping its quota charged.",
        "inputSchema": _schema(
            {
                "session_id": {"type": "string"},
                "tool_call_id": {"type": "string"},
                "auth_token": {"type": "string"},
            },
            ["session_id"],
        ),
    },
    {
        "name": "hive_tool_resume",
        "description": "Resume a yielded session after its tool call completes and swap its KV back to resident VRAM.",
        "inputSchema": _schema(
            {
                "session_id": {"type": "string"},
                "tool_call_id": {"type": "string"},
                "result": {"type": ["string", "object", "array"]},
                "auth_token": {"type": "string"},
            },
            ["session_id"],
        ),
    },
    {
        "name": "hive_pin_vram",
        "description": "Pin or unpin a session's KV in VRAM under the per-token and global pinned ceilings.",
        "inputSchema": _schema(
            {
                "session_id": {"type": "string"},
                "pinned": {"type": "boolean"},
                "pin_lease_s": {"type": "number"},
                "auth_token": {"type": "string"},
            },
            ["session_id"],
        ),
    },
    {
        "name": "hive_arena_status",
        "description": "Report per-token quota usage and the elastic arena state visible to the caller.",
        "inputSchema": _schema(
            {
                "auth_token": {"type": "string"},
                "include_sessions": {"type": "boolean", "default": True},
            }
        ),
    },
]

TOOL_NAMES = tuple(spec["name"] for spec in TOOL_SPECS)


# ---------------------------------------------------------------------------
# JSON-RPC 2.0 / MCP
# ---------------------------------------------------------------------------


def _error(
    request_id: Any, code: int, message: str, data: Any = None
) -> dict[str, Any]:
    error: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        error["data"] = data
    return {"jsonrpc": "2.0", "id": request_id, "error": error}


def _success(request_id: Any, result: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": request_id, "result": result}


class McpServer:
    """Protocol adapter: JSON-RPC requests in, MCP results out."""

    def __init__(self, state: HiveState | None = None) -> None:
        self.state = state if state is not None else HiveState()

    def handle(self, message: Any, transport_token: str | None = None) -> Any:
        if isinstance(message, list):
            if not message:
                return _error(None, -32600, "invalid request: empty batch")
            responses = []
            for item in message:
                response = self.handle_one(item, transport_token)
                if response is not None:
                    responses.append(response)
            return responses or None
        return self.handle_one(message, transport_token)

    def handle_one(
        self, message: Any, transport_token: str | None = None
    ) -> dict[str, Any] | None:
        if not isinstance(message, dict):
            return _error(None, -32600, "invalid request: expected an object")
        request_id = message.get("id")
        has_id = "id" in message
        if message.get("jsonrpc") != "2.0":
            return _error(request_id, -32600, "invalid request: jsonrpc must be 2.0")
        method = message.get("method")
        if not isinstance(method, str):
            return _error(
                request_id, -32600, "invalid request: method must be a string"
            )
        params = message.get("params")
        if params is None:
            params = {}
        if not isinstance(params, dict):
            return _error(request_id, -32602, "invalid params: expected an object")

        try:
            if method == "initialize":
                result = self._initialize(params)
            elif method.startswith("notifications/"):
                return _success(request_id, {}) if has_id else None
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": TOOL_SPECS}
            elif method == "tools/call":
                result = self._call_tool(params, transport_token)
            else:
                return _error(request_id, -32601, f"method not found: {method}")
        except ToolError as exc:
            return _error(request_id, -32602, str(exc))
        except Exception as exc:  # noqa: BLE001 - protocol boundary
            return _error(request_id, -32603, f"internal error: {exc}")
        if not has_id:
            return None
        return _success(request_id, result)

    def _initialize(self, params: dict[str, Any]) -> dict[str, Any]:
        requested = params.get("protocolVersion")
        version = (
            requested if isinstance(requested, str) and requested else PROTOCOL_VERSION
        )
        return {
            "protocolVersion": version,
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
            "instructions": (
                "Hive orchestrator tools: sessions, context splice, KV arena, implants, "
                "Board_KV and monitored neuralese."
            ),
        }

    def _call_tool(
        self, params: dict[str, Any], transport_token: str | None = None
    ) -> dict[str, Any]:
        name = params.get("name")
        if not isinstance(name, str) or not name:
            raise ToolError("invalid params: tool name is required")
        arguments = params.get("arguments")
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, dict):
            raise ToolError("invalid params: arguments must be an object")
        if name not in TOOL_HANDLERS:
            return {
                "content": [{"type": "text", "text": f"unknown tool: {name}"}],
                "isError": True,
                "structuredContent": {
                    "accepted": False,
                    "reason": f"unknown_tool: {name}",
                },
            }
        structured = self.state.call_tool(
            name, arguments, transport_token=transport_token
        )
        text = json.dumps(structured, ensure_ascii=False, sort_keys=True)
        return {
            "content": [{"type": "text", "text": text}],
            "isError": False,
            "structuredContent": structured,
        }


# ---------------------------------------------------------------------------
# stdio transport
# ---------------------------------------------------------------------------


def _read_stdio_message(stream: Any) -> tuple[Any, str] | tuple[None, None]:
    line = stream.readline()
    if not line:
        return None, None
    if isinstance(line, str):
        line = line.encode("utf-8")
    if line.lower().startswith(b"content-length:"):
        try:
            length = int(line.split(b":", 1)[1].strip())
        except (IndexError, ValueError) as exc:
            raise ValueError(
                f"invalid Content-Length header: {line.strip()!r}"
            ) from exc
        while True:
            header = stream.readline()
            if not header or header in (b"\r\n", b"\n"):
                break
        body = stream.read(length)
        if isinstance(body, str):
            body = body.encode("utf-8")
        return json.loads(body.decode("utf-8")), "content-length"
    text = line.decode("utf-8").strip()
    while not text:
        line = stream.readline()
        if not line:
            return None, None
        text = line.decode("utf-8").strip()
    return json.loads(text), "line"


def _write_stdio_message(stream: Any, payload: dict[str, Any], framing: str) -> None:
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode(
        "utf-8"
    )
    if framing == "content-length":
        chunk = f"Content-Length: {len(data)}\r\n\r\n".encode("ascii") + data
    else:
        chunk = data + b"\n"
    try:
        stream.write(chunk)
    except TypeError:
        stream.write(chunk.decode("utf-8"))
    flush = getattr(stream, "flush", None)
    if flush is not None:
        flush()


def serve_stdio(
    stdin: Any = None,
    stdout: Any = None,
    state: HiveState | None = None,
    auth_token: str | None = None,
) -> int:
    """Serve newline (or Content-Length) framed MCP over a byte stream."""
    reader = stdin if stdin is not None else sys.stdin.buffer
    writer = stdout if stdout is not None else sys.stdout.buffer
    transport_token = (
        auth_token if auth_token is not None else os.environ.get("HIVE_AUTH_TOKEN")
    )
    server = McpServer(state)
    while True:
        try:
            message, framing = _read_stdio_message(reader)
        except (ValueError, json.JSONDecodeError) as exc:
            _write_stdio_message(
                writer,
                _error(None, -32700, f"parse error: {exc}"),
                "line",
            )
            continue
        if message is None:
            return 0
        try:
            response = server.handle(message, transport_token)
        except Exception as exc:  # noqa: BLE001 - protocol boundary
            response = _error(None, -32603, f"internal error: {exc}")
        if response is not None:
            _write_stdio_message(writer, response, framing)


# ---------------------------------------------------------------------------
# loopback HTTP transport
# ---------------------------------------------------------------------------


class HiveHTTPServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(
        self, address: tuple[str, int], mcp: McpServer, token: str | None
    ) -> None:
        self.mcp = mcp
        self.token = token
        super().__init__(address, HiveRequestHandler)


class HiveRequestHandler(BaseHTTPRequestHandler):
    server_version = f"{SERVER_NAME}/{SERVER_VERSION}"
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: Any) -> None:  # noqa: A003
        return

    def _send_json(self, status: int, payload: Any) -> None:
        data = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Connection", "close")
        self.close_connection = True
        self.end_headers()
        self.wfile.write(data)

    def _bearer(self) -> str | None:
        header = self.headers.get("Authorization", "")
        parts = header.split(None, 1)
        if len(parts) == 2 and parts[0].lower() == "bearer":
            return parts[1].strip()
        return None

    def _authorized(self) -> bool:
        token = getattr(self.server, "token", None)
        if not token:
            return True
        supplied = self._bearer()
        if supplied is None:
            return False
        return secrets.compare_digest(supplied, token)

    def do_GET(self) -> None:  # noqa: N802
        path = urlsplit(self.path).path
        if path != "/health":
            self._send_json(404, {"error": "not found"})
            return
        mcp = getattr(self.server, "mcp", None)
        state = mcp.state if mcp is not None else None
        self._send_json(
            200,
            {
                "status": "ok",
                "server": SERVER_NAME,
                "version": SERVER_VERSION,
                "protocolVersion": PROTOCOL_VERSION,
                "tools": len(TOOL_SPECS),
                "sessions": len(state.sessions) if state is not None else 0,
                "arena": state.arena_view() if state is not None else {},
            },
        )

    def do_POST(self) -> None:  # noqa: N802
        path = urlsplit(self.path).path
        if path not in {"/mcp", "/rpc"}:
            self._send_json(404, {"error": "not found"})
            return
        if not self._authorized():
            self._send_json(401, {"error": "unauthorized"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if length <= 0:
            self._send_json(400, _error(None, -32700, "parse error: empty body"))
            return
        raw = self.rfile.read(length)
        try:
            message = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            self._send_json(400, _error(None, -32700, f"parse error: {exc}"))
            return
        mcp = getattr(self.server, "mcp", None)
        if mcp is None:
            self._send_json(500, _error(None, -32603, "internal error: no MCP state"))
            return
        response = mcp.handle(message, transport_token=self._bearer())
        if response is None:
            self._send_json(202, {})
        else:
            self._send_json(200, response)


def make_http_server(
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    token: str | None = None,
    state: HiveState | None = None,
    allow_remote_bind: bool = False,
) -> HiveHTTPServer:
    """Create (but do not start) the loopback HTTP server."""
    bind_host = validate_bind_host(host, allow_remote_bind)
    return HiveHTTPServer((bind_host, int(port)), McpServer(state), token)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="inkling-hive-mcp orchestrator MCP server"
    )
    parser.add_argument(
        "--stdio", action="store_true", help="serve MCP over stdin/stdout"
    )
    parser.add_argument(
        "--host", default=DEFAULT_HOST, help="HTTP bind host (default 127.0.0.1)"
    )
    parser.add_argument(
        "--port", type=int, default=DEFAULT_PORT, help="HTTP port (default 8191)"
    )
    parser.add_argument(
        "--token",
        default=os.environ.get("HIVE_MCP_TOKEN"),
        help="optional bearer token required by POST /mcp and /rpc",
    )
    parser.add_argument(
        "--allow-remote-bind",
        action="store_true",
        help="explicitly permit binding 0.0.0.0 or a non-loopback interface",
    )
    parser.add_argument(
        "--live-engine",
        action="store_true",
        help="mirror calls to native *_cli engines when they are present",
    )
    parser.add_argument(
        "--token-tier",
        action="append",
        default=[],
        metavar="TOKEN=TIER",
        help="register a bearer token at scribe/specialist/worker/orchestrator",
    )
    parser.add_argument(
        "--default-tier",
        default=DEFAULT_TIER,
        choices=sorted(TIER_RANK),
        help="tier granted to unauthenticated calls when a token table is configured",
    )
    parser.add_argument(
        "--require-token-quotas",
        action="store_true",
        help="reject unauthenticated calls instead of granting the default tier",
    )
    parser.add_argument(
        "--elastic-scheduler",
        action="store_true",
        help="relax the arena gate to resident cells + warm-pool cap",
    )
    args = parser.parse_args(argv)

    pairs: list[tuple[str, str]] = []
    raw_env = os.environ.get("HIVE_TOKEN_TIERS", "")
    for item in [chunk for chunk in raw_env.split(",") if chunk.strip()] + list(
        args.token_tier
    ):
        raw, sep, tier = item.rpartition("=")
        if not sep or not raw or tier not in TIER_RANK:
            print(f"{SERVER_NAME}: bad --token-tier {item!r}", file=sys.stderr)
            return 2
        pairs.append((raw, tier))
    policy = None
    if pairs or args.require_token_quotas:
        policy = TokenQuotaPolicy(
            dict(pairs),
            default_tier=args.default_tier,
            require_token=args.require_token_quotas,
        )

    state = HiveState(
        live_engine=True if args.live_engine else None,
        policy=policy,
        elastic=args.elastic_scheduler,
    )
    if args.stdio:
        return serve_stdio(state=state)
    try:
        server = make_http_server(
            host=args.host,
            port=args.port,
            token=args.token,
            state=state,
            allow_remote_bind=args.allow_remote_bind,
        )
    except BindRefused as exc:
        print(f"{SERVER_NAME}: {exc}", file=sys.stderr)
        return 2
    host, port = server.server_address[:2]
    print(
        f"{SERVER_NAME} listening on http://{host}:{port}/mcp",
        file=sys.stderr,
        flush=True,
    )
    try:
        server.serve_forever(poll_interval=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
