# SPDX-License-Identifier: Apache-2.0
"""Formatting for report cells whose source measurement may be missing."""

from __future__ import annotations

from typing import Any

NOT_AVAILABLE = "n/a"


def metric(source: dict[str, Any], key: str, spec: str = "") -> str:
    """Format ``source[key]`` with ``spec``; a missing measurement renders as ``n/a``, never 0."""
    value = source.get(key)
    return NOT_AVAILABLE if value is None else format(value, spec)
