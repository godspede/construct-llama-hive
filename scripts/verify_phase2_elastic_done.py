#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Phase-2 elastic acceptance gate for construct-llama-hive.

Checks:

1. Every M9-M13 milestone summary exists and reports ``passed: true``.
2. GPU safety: any ``peak_vram_mib`` stays at or below 22500 and any
   ``vram_free_mib`` keeps at least 2048 MiB free.
3. The warm pool reaches at least 3,000,000 unique tokens (M10
   ``pool.unique_tokens`` or M12 ``warm_tokens``).
4. ``bench/verify_m7_mcp_palimpsest.py`` and ``bench/verify_m13_elastic_mcp.py``
   both exit 0, and ``pytest tests -q`` passes.
5. ``docs/report/inkling-hive-report.html`` exists, pulls zero external
   ``http(s)`` assets, and describes the fifteen-tool MCP surface.
6. OSS hygiene: tracked files carry no private hostnames, machine paths or
   operator/persona identifiers.

``--skip-report`` is *only* for interim verification before Part 2 finishes
the report; with no flags every check is enforced and a passing
run prints ``PHASE 2 ELASTIC GOAL DONE: PASS``.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import hygiene_terms as _hygiene  # noqa: E402

RESULT_DIR = REPO_ROOT / "results" / "m13_elastic_mcp"
SCHEMA = "phase2_elastic_done/v1"
REPORT_HTML = REPO_ROOT / "docs" / "report" / "inkling-hive-report.html"
WARM_TOKEN_TARGET = 3_000_000
PEAK_VRAM_LIMIT_MIB = 22500
BENCH_TIMEOUT_S = 900
PYTEST_TIMEOUT_S = 1800
LS_FILES_TIMEOUT_S = 60
MIN_FREE_VRAM_MIB = 2048

MILESTONES = {
    "m9_staged_dram_ikv": "M9",
    "m10_wht_3m_pool": "M10",
    "m11_live_carve_up": "M11",
    "m12_tool_yield_scheduler": "M12",
    "m13_elastic_mcp": "M13",
}

# Hygiene patterns: generic ones live in scripts/hygiene_terms.py; project-private
# names come from the untracked file named by HIVE_PRIVATE_TERMS_FILE.
FORBIDDEN_RE = _hygiene.build_forbidden_re()

EXTERNAL_ASSET_RE = re.compile(
    r"""(?:src|href|url)\s*[=(]\s*["']?https?://""",
    re.IGNORECASE,
)

BINARY_SUFFIXES = {
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".ico",
    ".woff2",
    ".gguf",
    ".npz",
    ".dll",
    ".exe",
    ".bin",
}


def _load_json(path: Path) -> dict[str, Any] | None:
    """The summary dict, or None when it is missing, unreadable or not an object."""
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"warning: unreadable summary {path}: {exc}", file=sys.stderr)
        return None
    return data if isinstance(data, dict) else None


def _check_milestones() -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    for directory, label in MILESTONES.items():
        summary = _load_json(REPO_ROOT / "results" / directory / "summary.json")
        ok = bool(summary and summary.get("passed") is True)
        checks.append(
            {
                "name": f"milestone_{label}",
                "ok": ok,
                "detail": (
                    f"passed={summary.get('passed')}"
                    if summary is not None
                    else f"missing results/{directory}/summary.json"
                ),
            }
        )
    return checks


def _check_gpu_safety() -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    for directory, label in MILESTONES.items():
        summary = _load_json(REPO_ROOT / "results" / directory / "summary.json")
        if summary is None:
            checks.append(
                {
                    "name": f"gpu_safety_{label}",
                    "ok": False,
                    "detail": "summary missing",
                }
            )
            continue
        peak = summary.get("peak_vram_mib")
        free = summary.get("vram_free_mib")
        # A milestone that reported no peak never measured it: that fails.
        peak_ok = peak is not None and float(peak) <= PEAK_VRAM_LIMIT_MIB
        free_ok = free is None or float(free) >= MIN_FREE_VRAM_MIB
        if peak is None and free is None:
            detail = "no VRAM counters reported"
        else:
            detail = f"peak={peak} free={free}"
        checks.append(
            {
                "name": f"gpu_safety_{label}",
                "ok": peak_ok and free_ok,
                "detail": detail,
            }
        )
    return checks


def _check_warm_tokens() -> dict[str, Any]:
    candidates: list[tuple[str, int]] = []
    m10 = _load_json(REPO_ROOT / "results" / "m10_wht_3m_pool" / "summary.json")
    if m10:
        pool = m10.get("pool") if isinstance(m10.get("pool"), dict) else {}
        for key in ("unique_tokens", "unique_warm_tokens"):
            value = m10.get(key) or pool.get(key)
            if isinstance(value, (int, float)):
                candidates.append((f"m10.{key}", int(value)))
    m12 = _load_json(
        REPO_ROOT / "results" / "m12_tool_yield_scheduler" / "summary.json"
    )
    if m12:
        warm_stats = (
            m12.get("warm_stats") if isinstance(m12.get("warm_stats"), dict) else {}
        )
        for key in ("warm_tokens", "unique_warm_tokens", "unique_tokens"):
            value = m12.get(key) or warm_stats.get(key)
            if isinstance(value, (int, float)):
                candidates.append((f"m12.{key}", int(value)))
    best = max(candidates, key=lambda item: item[1], default=("none", 0))
    return {
        "name": "warm_pool_tokens",
        "ok": best[1] >= WARM_TOKEN_TARGET,
        "detail": f"{best[0]}={best[1]} target={WARM_TOKEN_TARGET}",
    }


def _run_command(label: str, command: list[str], timeout: int) -> dict[str, Any]:
    try:
        proc = subprocess.run(
            command,
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return {"name": label, "ok": False, "detail": f"timed out after {timeout}s"}
    except OSError as exc:
        return {"name": label, "ok": False, "detail": f"could not run: {exc}"}
    lines = [
        line
        for line in (proc.stdout + proc.stderr).strip().splitlines()
        if line.strip()
    ]
    tail = lines[-1] if lines else ""
    return {
        "name": label,
        "ok": proc.returncode == 0,
        "detail": f"rc={proc.returncode} {tail[:300]}",
    }


def _check_benches() -> list[dict[str, Any]]:
    return [
        _run_command(
            "bench_verify_m7",
            [sys.executable, str(REPO_ROOT / "bench" / "verify_m7_mcp_palimpsest.py")],
            BENCH_TIMEOUT_S,
        ),
        _run_command(
            "bench_verify_m13",
            [sys.executable, str(REPO_ROOT / "bench" / "verify_m13_elastic_mcp.py")],
            BENCH_TIMEOUT_S,
        ),
    ]


def _check_pytest() -> dict[str, Any]:
    return _run_command(
        "pytest_unit_suite",
        [sys.executable, "-m", "pytest", "tests", "-q"],
        PYTEST_TIMEOUT_S,
    )


def _check_report() -> dict[str, Any]:
    if not REPORT_HTML.is_file():
        return {
            "name": "report_artifact",
            "ok": False,
            "detail": f"missing {REPORT_HTML}",
        }
    html = REPORT_HTML.read_text(encoding="utf-8", errors="ignore")
    external = EXTERNAL_ASSET_RE.findall(html)
    tools = ("15" in html) or ("fifteen" in html.lower())
    arena = "hive_arena_status" in html
    ok = not external and tools and arena
    return {
        "name": "report_artifact",
        "ok": ok,
        "detail": (
            f"bytes={len(html)} external_assets={len(external)} "
            f"fifteen_tools={tools} hive_arena_status={arena}"
        ),
    }


def _scan_repo_hygiene() -> dict[str, Any]:
    try:
        proc = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "ls-files"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=LS_FILES_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired:
        return {
            "name": "oss_hygiene",
            "ok": False,
            "detail": f"git ls-files timed out after {LS_FILES_TIMEOUT_S}s",
        }
    except OSError as exc:
        return {"name": "oss_hygiene", "ok": False, "detail": f"git ls-files: {exc}"}
    if proc.returncode != 0:
        return {"name": "oss_hygiene", "ok": False, "detail": "git ls-files failed"}
    leaks: list[str] = []
    files = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    for rel in files:
        path = REPO_ROOT / rel
        if not path.is_file() or path.suffix.lower() in BINARY_SUFFIXES:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        if FORBIDDEN_RE.search(text):
            leaks.append(rel)
            if len(leaks) >= 10:
                break
    return {
        "name": "oss_hygiene",
        "ok": not leaks,
        "detail": (
            f"tracked_files={len(files)} leaks={leaks}"
            if leaks
            else f"tracked_files={len(files)} clean"
        ),
    }


def main(argv: list[str] | None = None) -> int:
    _note = _hygiene.private_terms_note()
    if _note:
        print(_note)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-report",
        action="store_true",
        help="interim gate before Part 2: skip the HTML report check",
    )
    args = parser.parse_args(argv)

    checks: list[dict[str, Any]] = []
    checks.extend(_check_milestones())
    checks.extend(_check_gpu_safety())
    checks.append(_check_warm_tokens())
    checks.extend(_check_benches())
    checks.append(_check_pytest())
    if args.skip_report:
        checks.append(
            {
                "name": "report_artifact",
                "ok": True,
                "detail": "skipped by --skip-report",
                "skipped": True,
            }
        )
    else:
        checks.append(_check_report())
    checks.append(_scan_repo_hygiene())

    enforced = [c for c in checks if not c.get("skipped")]
    passed = all(bool(c["ok"]) for c in enforced)
    summary = {
        "schema": SCHEMA,
        "passed": passed,
        "interim": bool(args.skip_report),
        "checks": checks,
    }
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    (RESULT_DIR / "phase2_gate.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    md_lines = [
        "# Phase-2 Elastic Acceptance Gate",
        "",
        f"schema: `{SCHEMA}`",
        f"result: **{'PASS' if passed else 'FAIL'}**"
        + (" (interim --skip-report)" if args.skip_report else ""),
        "",
        "| gate | status | detail |",
        "| --- | --- | --- |",
    ]
    for check_record in checks:
        status = (
            "SKIP"
            if check_record.get("skipped")
            else ("PASS" if check_record["ok"] else "FAIL")
        )
        md_lines.append(
            f"| {check_record['name']} | {status} | "
            f"{str(check_record['detail']).replace('|', '/')} |"
        )
    (RESULT_DIR / "phase2_gate.md").write_text(
        "\n".join(md_lines) + "\n", encoding="utf-8"
    )

    for check_record in checks:
        status = (
            "SKIP"
            if check_record.get("skipped")
            else ("PASS" if check_record["ok"] else "FAIL")
        )
        print(f"{status} {check_record['name']}: {check_record['detail']}")
    if args.skip_report:
        print(
            "PHASE 2 ELASTIC GOAL INTERIM: "
            f"{'PASS' if passed else 'FAIL'} (report checks skipped)"
        )
    else:
        print(f"PHASE 2 ELASTIC GOAL DONE: {'PASS' if passed else 'FAIL'}!")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
