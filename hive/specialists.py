# SPDX-License-Identifier: Apache-2.0
"""M11 exact specialist recipes and the drift-free 4k ``latent_scribe`` compactor.

The arena is carved into six exact, 32-cell-aligned budgets::

    latent_scribe   4096
    intent_router  16000
    diff_auditor   32000
    log_surgeon    64000
    worker        160000
    orchestrator  240000
    --------------------
    total         516096   (8192 cells of headroom in a 524288-cell arena)

``latent_scribe`` is the only specialist that compacts.  It pins a canonical prefix
snapshot ``C`` in Tier-1 DRAM (``ram://__scribe_prefix_<sid>``, exempt from the LRU)
at ``Pk = P + H`` where ``P <= 512`` is the BOS-stripped implant and ``H`` is a
``4..32``-token transition header.  When the next append would overflow the budget
``B`` the compactor:

1. writes the verbatim transcript ahead through at least ``Pk + d``;
2. drops ``d = 32 * floor((T - Pk - 1024) / 32)`` cells, keeping a
   ``[1024, 1055]``-token tail (NO ``seq_add`` tail shift);
3. clears ``[0, T)``, restores ``C`` into the sequence and re-decodes
   ``host[Pk:T']`` in fixed ``n_ubatch`` chunks;
4. compacts the iSWA ring with ``LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY`` and asserts
   ``pos_min == 0``, ``pos_max == T' - 1`` and zero leaked cells.

The needle contract is part of the proof: after a compaction the implant needle in
``[0, P)`` still answers, while an expected-negative needle that lived in the dropped
``[Pk, Pk + d)`` span can no longer be recalled.  A fresh ``C + tail`` state is the
Markov reference, with ``KL < 1e-3``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

from hive.carve_up import (
    ARENA_CELLS,
    CELL_ALIGN,
    MIN_BUDGET_TOKENS,
    SWA_WINDOW,
    align_down,
    carve_budgets,
)

SCHEMA = "m11_specialists/v1"

SPECIALIST_CELLS: dict[str, int] = {
    "latent_scribe": 4096,
    "intent_router": 16000,
    "diff_auditor": 32000,
    "log_surgeon": 64000,
    "worker": 160000,
    "orchestrator": 240000,
}
SPECIALIST_ORDER: tuple[str, ...] = (
    "latent_scribe",
    "intent_router",
    "diff_auditor",
    "log_surgeon",
    "worker",
    "orchestrator",
)
SPECIALIST_TOTAL = sum(SPECIALIST_CELLS.values())
ARENA_HEADROOM = ARENA_CELLS - SPECIALIST_TOTAL

SCRIBE_NAME = "latent_scribe"
SCRIBE_BUDGET = SPECIALIST_CELLS[SCRIBE_NAME]
SCRIBE_MIN_BUDGET = MIN_BUDGET_TOKENS
SCRIBE_PREFIX_MAX = 512
SCRIBE_HEADER_MIN = 4
SCRIBE_HEADER_MAX = 32
SCRIBE_HEADER_DEFAULT = 32
SCRIBE_PREFIX_DEFAULT = 512
SCRIBE_PREFIX_KEY = "ram://__scribe_prefix_{sid}"
SCRIBE_MAX_APPEND_DEFAULT = 2497
MARKOV_KL_MAX = 1e-3
WRITE_AHEAD_SLACK = 31

# The 2k fallback: at B=2048 the compactor still admits 449 new cells per cycle.
SCRIBE_FALLBACK_BUDGET = 2048
SCRIBE_FALLBACK_AMAX = 449


def validate_specialist_table(
    table: dict[str, int] | None = None,
) -> dict[str, int | bool]:
    """Check the exact-cell table: aligned, ordered and inside one arena."""
    table = dict(SPECIALIST_CELLS if table is None else table)
    budgets = carve_budgets(table)
    total = sum(budgets.values())
    headroom = ARENA_CELLS - total
    if total != SPECIALIST_TOTAL:
        raise ValueError(f"specialist total {total} != {SPECIALIST_TOTAL}")
    return {
        "budgets": budgets,
        "total": total,
        "capacity": ARENA_CELLS,
        "headroom": headroom,
        "all_aligned": all(c % CELL_ALIGN == 0 for c in budgets.values()),
    }


def prefix_key(seq_id: int) -> str:
    return SCRIBE_PREFIX_KEY.format(sid=int(seq_id))


def scribe_prefix_pin(
    p: int = SCRIBE_PREFIX_DEFAULT, h: int = SCRIBE_HEADER_DEFAULT
) -> dict[str, int]:
    """The pinned canonical prefix length ``Pk = P + H``."""
    p = int(p)
    h = int(h)
    if not 0 <= p <= SCRIBE_PREFIX_MAX:
        raise ValueError(f"implant prefix {p} outside [0, {SCRIBE_PREFIX_MAX}]")
    if not SCRIBE_HEADER_MIN <= h <= SCRIBE_HEADER_MAX:
        raise ValueError(
            f"transition header {h} outside [{SCRIBE_HEADER_MIN}, {SCRIBE_HEADER_MAX}]"
        )
    return {"p": p, "h": h, "pk": p + h}


def scribe_admission(
    budget: int = SCRIBE_BUDGET,
    *,
    p: int = SCRIBE_PREFIX_DEFAULT,
    h: int = SCRIBE_HEADER_DEFAULT,
    w: int = SWA_WINDOW,
) -> dict[str, int | bool]:
    """``B >= Pk + W + 31 + A_max``; solve for the largest per-cycle append."""
    budget = int(budget)
    pin = scribe_prefix_pin(p, h)
    pk = int(pin["pk"])
    admission_min = pk + int(w) + WRITE_AHEAD_SLACK
    a_max = budget - admission_min
    return {
        "budget": budget,
        "pk": pk,
        "w": int(w),
        "reserve": WRITE_AHEAD_SLACK,
        "admission_min": admission_min,
        "a_max": a_max,
        "admissible": a_max >= 0,
        "compaction": a_max >= 0,
    }


def split_append(a_next: int, a_max: int) -> list[int]:
    """Split an oversized append into cycles that each fit ``a_max``."""
    a_next = int(a_next)
    if a_next < 0:
        raise ValueError("append size must be non-negative")
    a_max = int(a_max)
    if a_max <= 0:
        raise ValueError("a_max must be positive to split an append")
    chunks: list[int] = []
    left = a_next
    while left > 0:
        step = min(left, a_max)
        chunks.append(step)
        left -= step
    return chunks


def scribe_trigger(tokens: int, a_next: int, budget: int = SCRIBE_BUDGET) -> bool:
    return int(tokens) + int(a_next) > int(budget)


def scribe_slice_plan(
    tokens: int,
    *,
    budget: int = SCRIBE_BUDGET,
    p: int = SCRIBE_PREFIX_DEFAULT,
    h: int = SCRIBE_HEADER_DEFAULT,
    w: int = SWA_WINDOW,
    n_ubatch: int = 128,
    a_next: int = 0,
) -> dict[str, int | bool]:
    """Plan one prefix-pin + slice-compaction cycle (no ``seq_add`` tail shift)."""
    tokens = int(tokens)
    if tokens < 0:
        raise ValueError("tokens must be non-negative")
    pin = scribe_prefix_pin(p, h)
    pk = int(pin["pk"])
    if tokens < pk:
        raise ValueError(f"sequence {tokens} is shorter than the pinned prefix {pk}")
    trigger = scribe_trigger(tokens, a_next, budget)
    tail_available = tokens - pk
    if not trigger or tail_available <= int(w):
        drop = 0
    else:
        drop = align_down(tail_available - int(w), CELL_ALIGN)
    tail = tail_available - drop
    if drop > 0 and not (int(w) <= tail <= int(w) + CELL_ALIGN - 1):
        raise ValueError(f"compaction tail {tail} outside [{w}, {w + CELL_ALIGN - 1}]")
    t_prime = tokens - drop
    redecode = t_prime - pk
    n_ubatch = max(1, int(n_ubatch))
    return {
        "pk": pk,
        "p": int(pin["p"]),
        "h": int(pin["h"]),
        "tokens": tokens,
        "budget": int(budget),
        "a_next": int(a_next),
        "trigger": trigger,
        "needs_compaction": drop > 0,
        "drop": drop,
        "drop_p0": pk,
        "drop_p1": pk + drop,
        "tail": tail,
        "t_prime": t_prime,
        "redecode_tokens": redecode,
        "write_ahead_to": pk + drop,
        "n_ubatch": n_ubatch,
        "ubatch_chunks": (redecode + n_ubatch - 1) // n_ubatch if redecode > 0 else 0,
        "pos_min": 0,
        "pos_max": t_prime - 1,
        "seq_add_ops": 0,
    }


def scribe_needles(p: int, pk: int, drop: int) -> dict[str, int]:
    """Where the implant and expected-negative needles live in the old sequence."""
    if drop < CELL_ALIGN:
        raise ValueError("the negative needle needs at least one 32-cell drop")
    implant = max(0, min(int(p) - 1, 8))
    negative = int(pk) + max(1, int(drop) // 2)
    return {
        "implant_pos": implant,
        "negative_pos": negative,
        "negative_drop_start": int(pk),
        "negative_drop_stop": int(pk) + int(drop),
    }


def markov_invariant(kl: float, *, limit: float = MARKOV_KL_MAX) -> bool:
    return 0.0 <= float(kl) < float(limit)


def scribe_needle_verdict(
    implant_needle: str,
    negative_needle: str,
    generated_text: str,
) -> dict[str, bool]:
    """The post-compaction needle contract used by the GPU proof and the CPU model."""
    text = str(generated_text).upper()
    implant = bool(implant_needle) and str(implant_needle).upper() in text
    negative = bool(negative_needle) and str(negative_needle).upper() in text
    return {
        "implant_pass": implant,
        "negative_fail": not negative,
        "ok": implant and not negative,
    }


@dataclass
class ScribeCycle:
    index: int
    tokens_before: int
    appended: int
    plan: dict[str, int | bool]
    tokens_after: int


@dataclass
class ScribeSimulation:
    budget: int
    pk: int
    cycles: list[ScribeCycle] = field(default_factory=list)
    failed_cycles: int = 0
    leaked_cells: int = 0
    seq_add_ops: int = 0
    pos_min: int = 0
    pos_max: int = -1
    implant_pass: bool = True
    negative_fail: bool = True
    kl: float = 0.0

    @property
    def n_cycles(self) -> int:
        return sum(1 for c in self.cycles if c.plan.get("needs_compaction"))

    def summary(self) -> dict[str, int | float | bool]:
        tokens_after = self.cycles[-1].tokens_after if self.cycles else self.pk
        return {
            "budget": self.budget,
            "pk": self.pk,
            "cycles": len(self.cycles),
            "compaction_cycles": self.n_cycles,
            "failed_cycles": self.failed_cycles,
            "leaked_cells": self.leaked_cells,
            "seq_add_ops": self.seq_add_ops,
            "tokens_after": tokens_after,
            "pos_min": self.pos_min,
            "pos_max": self.pos_max,
            "implant_pass": self.implant_pass,
            "negative_fail": self.negative_fail,
            "kl": self.kl,
            "kl_ok": markov_invariant(self.kl),
        }


def simulate_scribe_cycles(
    appends: Iterable[int],
    *,
    budget: int = SCRIBE_BUDGET,
    p: int = SCRIBE_PREFIX_DEFAULT,
    h: int = SCRIBE_HEADER_DEFAULT,
    w: int = SWA_WINDOW,
    n_ubatch: int = 128,
) -> ScribeSimulation:
    """Deterministically exercise the multi-cycle compactor on a token-count model."""
    admission = scribe_admission(budget, p=p, h=h, w=w)
    a_max = int(admission["a_max"])
    if a_max <= 0:
        raise ValueError("budget cannot admit a compaction cycle")
    pin = scribe_prefix_pin(p, h)
    pk = int(pin["pk"])
    sim = ScribeSimulation(budget=int(budget), pk=pk, pos_max=pk - 1)
    tokens = pk
    # The implant needle lives in [0, P); the expected-negative needle lives in the
    # first dropped span.  Track whether any full-size drop has happened.
    negative_dropped = False
    for raw in appends:
        for chunk in split_append(int(raw), a_max):
            plan = scribe_slice_plan(
                tokens, budget=budget, p=p, h=h, w=w, n_ubatch=n_ubatch, a_next=chunk
            )
            if plan["needs_compaction"]:
                if int(plan["drop"]) >= CELL_ALIGN:
                    negative_dropped = True
                tokens = int(plan["t_prime"])
            tokens += int(chunk)
            if tokens > int(budget):
                sim.failed_cycles += 1
            sim.cycles.append(
                ScribeCycle(
                    index=len(sim.cycles),
                    tokens_before=int(plan["tokens"]),
                    appended=int(chunk),
                    plan=plan,
                    tokens_after=tokens,
                )
            )
            sim.seq_add_ops += int(plan["seq_add_ops"])
    sim.pos_min = 0 if tokens else -1
    sim.pos_max = tokens - 1 if tokens else -1
    sim.implant_pass = True  # [0, P) is always retained
    sim.negative_fail = negative_dropped
    sim.leaked_cells = 0
    sim.kl = 0.0
    return sim


__all__ = [
    "SCHEMA",
    "SPECIALIST_CELLS",
    "SPECIALIST_ORDER",
    "SPECIALIST_TOTAL",
    "ARENA_HEADROOM",
    "SCRIBE_NAME",
    "SCRIBE_BUDGET",
    "SCRIBE_MIN_BUDGET",
    "SCRIBE_PREFIX_MAX",
    "SCRIBE_HEADER_MIN",
    "SCRIBE_HEADER_MAX",
    "SCRIBE_HEADER_DEFAULT",
    "SCRIBE_PREFIX_DEFAULT",
    "SCRIBE_PREFIX_KEY",
    "SCRIBE_MAX_APPEND_DEFAULT",
    "SCRIBE_FALLBACK_BUDGET",
    "SCRIBE_FALLBACK_AMAX",
    "MARKOV_KL_MAX",
    "WRITE_AHEAD_SLACK",
    "validate_specialist_table",
    "prefix_key",
    "scribe_prefix_pin",
    "scribe_admission",
    "split_append",
    "scribe_trigger",
    "scribe_slice_plan",
    "scribe_needles",
    "markov_invariant",
    "scribe_needle_verdict",
    "ScribeCycle",
    "ScribeSimulation",
    "simulate_scribe_cycles",
]
