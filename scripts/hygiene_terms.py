"""Shared OSS-hygiene patterns for the acceptance-gate scripts.

Generic leak patterns (drive-letter paths, home directories, tailnet names,
private IPv4 ranges) are inline. Project-private names are NOT stored in this
public file: set ``HIVE_PRIVATE_TERMS_FILE`` to an untracked local text file with
one forbidden term per line (blank lines and ``#`` comments are ignored). When the
variable is unset, only the generic patterns run and :func:`private_terms_note`
says so; when it is set but the file is unreadable, :func:`load_private_terms`
raises ``RuntimeError``.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

ENV_VAR = "HIVE_PRIVATE_TERMS_FILE"

GENERIC_PATTERNS = [
    r"\b[A-Za-z]:[\\/](?:Users|Windows|src|dev|work|worktrees)[\\/]",
    r"\bV:[\\/]",
    r"/home/[A-Za-z0-9_.-]+/",
    r"/Users/[A-Za-z0-9_.-]+/",
    r"\.ts\.net\b",
    r"\btail[0-9a-f]{6}\b",
    r"\b10\.\d{1,3}\.\d{1,3}\.\d{1,3}\b",
    r"\b192\.168\.\d{1,3}\.\d{1,3}\b",
    r"\b172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}\b",
]


def load_private_terms() -> list[str]:
    """Terms from the file named by ``HIVE_PRIVATE_TERMS_FILE`` ([] when unset).

    Raises ``RuntimeError`` when the variable is set but the file cannot be read,
    so a typo cannot silently turn the private-term check off.
    """
    raw = os.environ.get(ENV_VAR, "").strip()
    if not raw:
        return []
    try:
        lines = Path(raw).read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise RuntimeError(f"{ENV_VAR} names an unreadable file: {exc}") from exc
    return [
        ln.strip() for ln in lines if ln.strip() and not ln.lstrip().startswith("#")
    ]


def private_terms_note() -> str | None:
    """A printable note when the private-term check is skipped, else None."""
    if load_private_terms():
        return None
    return (
        f"note: {ENV_VAR} is unset or empty; the private-term hygiene check is "
        "skipped (generic path/host/IP patterns still run)"
    )


def build_forbidden_re() -> re.Pattern[str]:
    parts = list(GENERIC_PATTERNS)
    parts.extend(re.escape(t) for t in load_private_terms())
    return re.compile("|".join(parts), re.IGNORECASE)
