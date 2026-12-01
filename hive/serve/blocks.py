# SPDX-License-Identifier: Apache-2.0
"""Block-table arithmetic (H2 design, sections 3.3 and 8.6).

A session is an ordered list of blocks, each owning a contiguous token span
``[start, end)``.  The table sits beside the host token mirror.  Everything
here is pure integer arithmetic, so the FakeEngine and the C++ engine can be
checked against the same numbers.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .protocol import CELL_ALIGN, SEAM, WINDOW


def align_up(n: int, align: int = CELL_ALIGN) -> int:
    """Round a cell count up to the cell alignment (32)."""
    if n < 0:
        raise ValueError("negative cell count")
    return -(-n // align) * align


def budget_is_aligned(budget: int) -> bool:
    return budget > 0 and budget % CELL_ALIGN == 0


def budget_warning(used: int, budget: int) -> bool:
    """True once the fill passes 90% of the budget (the ``budget`` event)."""
    return budget > 0 and used * 10 > budget * 9


def rebuild_cost(cut: int, cursor: int, window: int = WINDOW, seam: int = SEAM) -> int:
    """Tokens an edit re-decodes: the seam before ``cut`` plus the tail, capped at W.

    ``cut`` is the first edited position and ``cursor`` the fill after the
    edit.  The seam is at most ``R`` and never reaches before position 0.
    """
    if not 0 <= cut <= cursor:
        raise ValueError("cut must lie within [0, cursor]")
    return min(seam, cut) + min(cursor - cut, window)


@dataclass
class Block:
    id: str
    role: str
    start: int
    end: int
    channel: str = "public"

    @property
    def span(self) -> list[int]:
        return [self.start, self.end]

    @property
    def length(self) -> int:
        return self.end - self.start

    def as_dict(self) -> dict:
        return {
            "id": self.id,
            "role": self.role,
            "span": self.span,
            "channel": self.channel,
        }


class BlockError(ValueError):
    """A block-table edit that cannot be done (unknown id, duplicate id)."""


@dataclass
class BlockTable:
    """Ordered, gap-free, non-overlapping spans that tile ``[0, cursor)``."""

    blocks: list[Block] = field(default_factory=list)

    @property
    def cursor(self) -> int:
        return self.blocks[-1].end if self.blocks else 0

    def index(self, block_id: str) -> int:
        for i, b in enumerate(self.blocks):
            if b.id == block_id:
                return i
        raise BlockError(f"unknown block {block_id!r}")

    def get(self, block_id: str) -> Block:
        return self.blocks[self.index(block_id)]

    def has(self, block_id: str) -> bool:
        return any(b.id == block_id for b in self.blocks)

    def append(
        self, block_id: str, role: str, length: int, channel: str = "public"
    ) -> Block:
        if length < 0:
            raise BlockError("negative block length")
        if self.has(block_id):
            raise BlockError(f"duplicate block {block_id!r}")
        block = Block(block_id, role, self.cursor, self.cursor + length, channel)
        self.blocks.append(block)
        return block

    def _reflow(self, from_index: int) -> None:
        pos = self.blocks[from_index - 1].end if from_index else 0
        for b in self.blocks[from_index:]:
            n = b.length
            b.start, b.end = pos, pos + n
            pos += n

    def replace(self, block_id: str, new_length: int) -> int:
        """Resize a block in place and shift everything after it; return the first edited position."""
        i = self.index(block_id)
        b = self.blocks[i]
        b.end = b.start + new_length
        self._reflow(i + 1)
        return b.start

    def insert(
        self,
        anchor_id: str,
        block_id: str,
        role: str,
        length: int,
        after: bool,
        channel: str = "public",
    ) -> Block:
        if self.has(block_id):
            raise BlockError(f"duplicate block {block_id!r}")
        i = self.index(anchor_id) + (1 if after else 0)
        start = self.blocks[i - 1].end if i else 0
        block = Block(block_id, role, start, start + length, channel)
        self.blocks.insert(i, block)
        self._reflow(i + 1)
        return block

    def cut_at_block(self, block_id: str, inclusive: bool) -> int:
        """Truncate: ``inclusive`` keeps ``block_id`` (clone atBlock), else drops it (slice fromBlock).

        Returns the new cursor.
        """
        i = self.index(block_id)
        self.blocks = self.blocks[: i + 1 if inclusive else i]
        return self.cursor

    def cut_at_token(self, pos: int) -> int:
        """Truncate at token ``pos``: a block straddling ``pos`` is shortened, later blocks go."""
        if pos < 0 or pos > self.cursor:
            raise BlockError(f"token {pos} outside [0, {self.cursor}]")
        kept = []
        for b in self.blocks:
            if b.start >= pos:
                break
            kept.append(Block(b.id, b.role, b.start, min(b.end, pos), b.channel))
        self.blocks = kept
        return self.cursor

    def cut_position(self, block_id: str, inclusive: bool) -> int:
        b = self.get(block_id)
        return b.end if inclusive else b.start

    def copy(self) -> "BlockTable":
        return BlockTable(
            [Block(b.id, b.role, b.start, b.end, b.channel) for b in self.blocks]
        )

    def is_tiled(self) -> bool:
        pos = 0
        for b in self.blocks:
            if b.start != pos or b.end < b.start:
                return False
            pos = b.end
        return True

    def as_list(self) -> list[dict]:
        return [b.as_dict() for b in self.blocks]
