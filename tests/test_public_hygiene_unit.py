# SPDX-License-Identifier: Apache-2.0
"""Pin that no tracked file carries a private path, host, persona or box name.

Generic patterns (drive-letter paths, home dirs, tailnet hosts, persona-style names,
private IPv4 ranges) are inline. Project-private names are never spelled in this public
file: the second test reads them from an untracked file named by
``HIVE_PRIVATE_TERMS_FILE`` (one term per line) and is skipped when it is unset.
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

PATTERNS = {
    "private path": re.compile(
        r"\b[A-Za-z]:[\\/](?:Users|Windows|src|dev|work|worktrees|runner)[\\/]|\bV:[\\/]"
    ),
    "tailnet host": re.compile(r"tail[0-9a-f]{6}\.ts\.net|\.ts\.net\b"),
    "persona name": re.compile(r"\b[a-z]+-[a-z]+-the-[a-z]+\b"),
    "private address": re.compile(
        r"\b(?:10\.\d+\.\d+\.\d+|192\.168\.\d+\.\d+|172\.(?:1[6-9]|2\d|3[01])\.\d+\.\d+)\b"
    ),
}


def _tracked() -> list[str]:
    if not (REPO_ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    out = subprocess.run(
        ["git", "ls-files", "-z"], cwd=REPO_ROOT, capture_output=True, check=True
    ).stdout
    return [p for p in out.decode("utf-8").split("\0") if p]


def _private_terms() -> list[str]:
    raw = os.environ.get("HIVE_PRIVATE_TERMS_FILE", "").strip()
    if not raw:
        return []
    try:
        lines = Path(raw).read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise RuntimeError(
            f"HIVE_PRIVATE_TERMS_FILE names an unreadable file: {exc}"
        ) from exc
    return [
        ln.strip() for ln in lines if ln.strip() and not ln.lstrip().startswith("#")
    ]


def _scan(patterns: dict[str, re.Pattern[str]]) -> list[str]:
    hits: list[str] = []
    for rel in _tracked():
        path = REPO_ROOT / rel
        if not path.is_file():
            continue
        data = path.read_bytes()
        if b"\0" in data[:8192]:
            continue
        for lineno, line in enumerate(data.decode("utf-8", "replace").splitlines(), 1):
            for name, rx in patterns.items():
                if rx.search(line):
                    hits.append(f"{rel}:{lineno}: {name}")
    return hits


def test_no_private_identifiers_in_tracked_files():
    hits = _scan(PATTERNS)
    assert not hits, "private identifiers in tracked files:\n" + "\n".join(hits[:50])


def test_no_private_terms_in_tracked_files():
    terms = _private_terms()
    if not terms:
        pytest.skip(
            "HIVE_PRIVATE_TERMS_FILE unset or empty: private-term check skipped"
        )
    rx = re.compile("|".join(re.escape(x) for x in terms), re.IGNORECASE)
    hits = _scan({"private term": rx})
    assert not hits, "private terms in tracked files:\n" + "\n".join(hits[:50])
