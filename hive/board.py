# SPDX-License-Identifier: Apache-2.0
"""Lamport-DAG board coordinator for the M4 shared ``Board_KV``.

The coordinator is the CPU-side bookkeeping for the zero-copy board: it decides
which board posts a worker may see, allocates the disjoint virtual-position
bands that keep board tokens below the private worker contexts, and enforces
the causal happens-before DAG and the ``encode_set(post) <= visible(reader)``
leak rule.

Nothing here touches llama.cpp; the C++ engine mirrors these rules in
``src/board/`` and the benchmark drives both from ``bench/verify_m4_board_kv.py``.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Iterable, Mapping

SEQ_BOARD = 0
BOARD_POS_START = 0
BOARD_POS_END = 32768
BOARD_POS_RESERVE = 2048
PRIVATE_POS_START = 32768

__all__ = [
    "SEQ_BOARD",
    "BOARD_POS_START",
    "BOARD_POS_END",
    "BOARD_POS_RESERVE",
    "PRIVATE_POS_START",
    "BoardError",
    "BandError",
    "BoardPermissionError",
    "Post",
    "DeliveryReport",
    "VirtualBand",
    "BoardCoordinator",
]


class BoardError(RuntimeError):
    """Base error for the board coordinator."""


class BandError(BoardError):
    """A virtual-position band request does not fit."""


class BoardPermissionError(BoardError):
    """A channel ACL or the leak rule refused an operation."""


@dataclass(frozen=True)
class Post:
    """One immutable board post.

    ``encode_set`` is the set of channels whose bytes influenced the post; it
    grows monotonically along the causal DAG.  ``parents`` are the post ids the
    author had observed before posting.
    """

    post_id: int
    author: int
    channel: str
    lamport: int
    parents: tuple[int, ...]
    encode_set: frozenset[str]
    text: str
    n_tokens: int
    b0: int
    b1: int

    @property
    def band(self) -> tuple[int, int]:
        return (self.b0, self.b1)


@dataclass
class DeliveryReport:
    """Per-reader result of a delivery attempt."""

    delivered: list[int] = field(default_factory=list)
    withheld: list[int] = field(default_factory=list)
    reasons: dict[int, str] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.delivered)


class VirtualBand:
    """Monotonic allocator for the board's ``[0, BOARD_POS_END)`` band.

    A reserve keeps recent board posts outside the ``W=1024`` sliding-window
    attention of the private contexts (which start at ``PRIVATE_POS_START``).
    """

    def __init__(
        self,
        start: int = BOARD_POS_START,
        end: int = BOARD_POS_END,
        reserve: int = BOARD_POS_RESERVE,
    ) -> None:
        start, end, reserve = int(start), int(end), int(reserve)
        if start < 0 or end <= start:
            raise BandError(f"invalid board band [{start}, {end})")
        if reserve < 0 or reserve >= end - start:
            raise BandError(f"reserve {reserve} does not fit in [{start}, {end})")
        self.start = start
        self.end = end
        self.reserve = reserve
        self._limit = end - reserve
        self._next = start
        self._lock = threading.Lock()

    @property
    def next_pos(self) -> int:
        with self._lock:
            return self._next

    @property
    def remaining(self) -> int:
        with self._lock:
            return max(0, self._limit - self._next)

    def allocate(self, n_tokens: int) -> tuple[int, int]:
        n_tokens = int(n_tokens)
        if n_tokens <= 0:
            raise BandError(f"post must encode at least one token, got {n_tokens}")
        with self._lock:
            b0, b1 = self._next, self._next + n_tokens
            if b1 > self._limit:
                raise BandError(
                    f"board band exhausted: need [{b0}, {b1}) but limit is {self._limit}"
                )
            self._next = b1
        return b0, b1


def private_band(worker: int, private_len: int) -> tuple[int, int]:
    """Return the private virtual-position band for a worker sequence.

    Board posts occupy ``[0, PRIVATE_POS_START)``; every worker sequence places
    its private prompt above ``PRIVATE_POS_START``.  The private bands are
    per-sequence, so they may overlap in value without colliding.
    """

    worker, private_len = int(worker), int(private_len)
    if worker < 1:
        raise BandError("sequence 0 is the board; workers start at sequence 1")
    if private_len <= 0:
        raise BandError(f"private length must be positive, got {private_len}")
    return PRIVATE_POS_START, PRIVATE_POS_START + private_len


class BoardCoordinator:
    """Lamport clock, channel ACLs, causal DAG and leak-rule enforcement."""

    def __init__(
        self,
        n_workers: int = 4,
        channels: Mapping[str, Iterable[int]] | None = None,
        band: VirtualBand | None = None,
    ) -> None:
        n_workers = int(n_workers)
        if n_workers < 1:
            raise BoardError("n_workers must be at least 1")
        self.n_workers = n_workers
        self.band = band if band is not None else VirtualBand()
        self._clock: dict[int, int] = {SEQ_BOARD: 0}
        for w in range(1, n_workers + 1):
            self._clock[w] = 0
        self._channels: dict[str, set[int]] = {}
        self._visible: dict[int, set[str]] = {w: set() for w in range(1, n_workers + 1)}
        self._posts: list[Post] = []
        self._by_id: dict[int, Post] = {}
        self._delivered: dict[int, set[int]] = {
            w: set() for w in range(1, n_workers + 1)
        }
        self._next_id = 0
        self._lock = threading.Lock()
        if channels:
            for name, readers in channels.items():
                self.add_channel(name, readers)

    # -- channels and Lamport clocks -----------------------------------------
    def add_channel(self, name: str, readers: Iterable[int]) -> None:
        name = str(name)
        members: set[int] = set()
        for r in readers:
            r = int(r)
            if not 1 <= r <= self.n_workers:
                raise BoardError(f"worker {r} is outside 1..{self.n_workers}")
            members.add(r)
        self._channels[name] = members

    def channel_readers(self, name: str) -> frozenset[int]:
        if name not in self._channels:
            raise KeyError(name)
        return frozenset(self._channels[name])

    def subscribe(self, worker: int, channel: str) -> None:
        self._check_worker(worker)
        if channel not in self._channels:
            raise KeyError(channel)
        self._visible[worker].add(channel)

    def visible_channels(self, worker: int) -> frozenset[str]:
        self._check_worker(worker)
        return frozenset(self._visible[worker])

    def tick(self, node: int = SEQ_BOARD) -> int:
        self._check_node(node)
        with self._lock:
            self._clock[node] += 1
            return self._clock[node]

    def observe(self, node: int, remote_lamport: int) -> int:
        self._check_node(node)
        with self._lock:
            self._clock[node] = max(self._clock[node], int(remote_lamport))
            return self._clock[node]

    def lamport(self, node: int = SEQ_BOARD) -> int:
        self._check_node(node)
        return self._clock[node]

    # -- posting ------------------------------------------------------------
    def post(
        self,
        author: int,
        channel: str,
        text: str,
        n_tokens: int,
        observes: Iterable[int] = (),
    ) -> Post:
        self._check_node(author)
        if channel not in self._channels:
            raise KeyError(channel)
        if author != SEQ_BOARD and author not in self._channels[channel]:
            raise BoardPermissionError(
                f"worker {author} may not post to channel {channel!r}"
            )

        parent_ids = tuple(sorted({int(p) for p in observes}))
        encode_set: set[str] = {channel}
        remote_max = self._clock[author]
        for pid in parent_ids:
            if pid not in self._by_id:
                raise BoardError(f"unknown parent post {pid}")
            parent = self._by_id[pid]
            if not self._can_read(author, parent):
                raise BoardPermissionError(
                    f"worker {author} observed post {pid} it may not read"
                )
            encode_set |= parent.encode_set
            remote_max = max(remote_max, parent.lamport)

        b0, b1 = self.band.allocate(n_tokens)
        with self._lock:
            lamport = max(self._clock[author], remote_max) + 1
            self._clock[author] = lamport
            post_id = self._next_id
            self._next_id += 1
        post = Post(
            post_id=post_id,
            author=author,
            channel=str(channel),
            lamport=lamport,
            parents=parent_ids,
            encode_set=frozenset(encode_set),
            text=str(text),
            n_tokens=int(n_tokens),
            b0=b0,
            b1=b1,
        )
        self._posts.append(post)
        self._by_id[post_id] = post
        return post

    # -- visibility ---------------------------------------------------------
    def _can_read(self, node: int, post: Post) -> bool:
        if node == SEQ_BOARD:
            return True
        visible = self._visible.get(node, set())
        return post.channel in visible and post.encode_set <= visible

    def check_delivery(self, post: Post, reader: int) -> tuple[bool, str]:
        """Return ``(ok, reason)`` for delivering ``post`` to ``reader``."""
        self._check_worker(reader)
        visible = self._visible[reader]
        if post.channel not in visible:
            return False, "acl"
        if not post.encode_set <= visible:
            return False, "leak"
        for pid in post.parents:
            ok, reason = self.check_delivery(self._by_id[pid], reader)
            if not ok:
                return False, "causal:" + reason
        return True, "ok"

    def can_deliver(self, post: Post, reader: int) -> bool:
        return self.check_delivery(post, reader)[0]

    def visible_posts(self, reader: int) -> list[Post]:
        self._check_worker(reader)
        posts = [p for p in self._posts if self.can_deliver(p, reader)]
        posts.sort(key=lambda p: (p.lamport, p.post_id))
        return posts

    def deliver(self, reader: int, mark: bool = True) -> DeliveryReport:
        """Return the not-yet-delivered posts visible to ``reader``.

        The list is a causal (Lamport) order.  With ``mark`` the posts are
        recorded as delivered so a later call only yields newly arrived ones.
        """
        self._check_worker(reader)
        report = DeliveryReport()
        for post in self.visible_posts(reader):
            if post.post_id in self._delivered[reader]:
                continue
            report.delivered.append(post.post_id)
            if mark:
                self._delivered[reader].add(post.post_id)
        for post in self._posts:
            if post.post_id in report.delivered:
                continue
            ok, reason = self.check_delivery(post, reader)
            if not ok:
                report.withheld.append(post.post_id)
                report.reasons[post.post_id] = reason
        return report

    def causal_order(self, post_ids: Iterable[int]) -> list[int]:
        """Topologically order ids by the Lamport clock (parents first)."""
        chosen = {int(i) for i in post_ids}
        for pid in chosen:
            if pid not in self._by_id:
                raise BoardError(f"unknown post {pid}")
        ordered = sorted(
            (self._by_id[i] for i in chosen), key=lambda p: (p.lamport, p.post_id)
        )
        return [p.post_id for p in ordered]

    # -- introspection ------------------------------------------------------
    def get(self, post_id: int) -> Post:
        return self._by_id[int(post_id)]

    @property
    def posts(self) -> list[Post]:
        return list(self._posts)

    def board_tokens(self) -> int:
        return sum(p.n_tokens for p in self._posts)

    def band_used(self) -> int:
        return self.band.next_pos - self.band.start

    def _check_worker(self, worker: int) -> None:
        worker = int(worker)
        if not 1 <= worker <= self.n_workers:
            raise BoardError(f"worker {worker} is outside 1..{self.n_workers}")

    def _check_node(self, node: int) -> None:
        if int(node) != SEQ_BOARD:
            self._check_worker(node)
