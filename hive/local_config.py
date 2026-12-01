# SPDX-License-Identifier: Apache-2.0
"""Optional local path/host configuration loader.

Tracked code stays portable across machines by reading environment variables
first, then an optional untracked ``.hive-local.json`` at the repository root,
and finally a portable repo-relative fallback.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
LOCAL_CONFIG_FILE = REPO_ROOT / ".hive-local.json"


def load_local_config() -> dict[str, Any]:
    cfg_path = Path(os.environ.get("HIVE_LOCAL_CONFIG", str(LOCAL_CONFIG_FILE)))
    if not cfg_path.is_file():
        return {}
    data = json.loads(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{cfg_path}: local config must be a JSON object")
    return data


def get_str(key: str, env_var: str | None = None, default: str = "") -> str:
    if env_var:
        val = os.environ.get(env_var)
        if val:
            return val
    cfg = load_local_config()
    raw = cfg.get(key)
    if isinstance(raw, str) and raw:
        return raw
    return default


def get_path(key: str, env_var: str | None = None, default: str | Path = "") -> Path:
    val = get_str(key, env_var, "")
    if val:
        return Path(val)
    return Path(default) if str(default) else Path()
