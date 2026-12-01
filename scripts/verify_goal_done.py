#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""M8 master acceptance gate for construct-llama-hive + Palimpsest.

Checks:
1. All M1-M7 summary.json files exist and pass their milestone gates on real (non-synthetic) runs.
2. Full CPU unit test suite (pytest tests -q) passes.
3. Self-contained offline HTML report (docs/report/inkling-hive-report.html) exists, has zero external
   http(s) asset fetches, and includes the Palimpsest replay, 512k envelope, Board_KV, and Monitor/Canary sections.
4. OSS hygiene & Apache-2.0 license gate passes across tracked git files in construct-llama-hive
   (and sibling Palimpsest when present): LICENSE + README.md present, zero private hostnames,
   tailnet domains, operator/persona identifiers, or machine-specific paths in tracked source/report files.

Writes results/m8_paper_oss/{summary.json,summary.md} and exits 0 iff every check passes.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hive import local_config  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hygiene_terms as _hygiene  # noqa: E402

SCHEMA = "m8_paper_oss/v1"
RESULTS_DIR = REPO_ROOT / "results" / "m8_paper_oss"
REPORT_HTML = REPO_ROOT / "docs" / "report" / "inkling-hive-report.html"

# Hygiene patterns: generic ones live in scripts/hygiene_terms.py; project-private
# names come from the untracked file named by HIVE_PRIVATE_TERMS_FILE.
FORBIDDEN_RE = _hygiene.build_forbidden_re()

EXTERNAL_ASSET_RE = re.compile(
    r"""(?:src|href|url)\s*[=(]\s*["']?https?://""",
    re.IGNORECASE,
)


M_VRAM_CEILING_MIB = 22323
PYTEST_TIMEOUT_S = 180
LS_FILES_TIMEOUT_S = 30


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

    # M1
    m1 = _load_json(REPO_ROOT / "results" / "m1_swarm_max" / "summary.json")
    m1_ok = bool(
        m1
        and int(m1.get("n_ctx_opened", 0)) >= 524288
        and int(m1.get("peak_vram_mib", 99999)) <= M_VRAM_CEILING_MIB
        and float(m1.get("needle_accuracy", 0.0)) == 1.0
        and m1.get("spec_exact_match") is True
        and float(m1.get("spec_speedup", 0.0)) > 1.05
        and float(m1.get("batch4_speedup", 0.0)) > 1.5
    )
    checks.append(
        {
            "name": "m1_swarm_max",
            "ok": m1_ok,
            "detail": (
                f"ctx={m1.get('n_ctx_opened')} vram={m1.get('peak_vram_mib')}MiB "
                f"needle={m1.get('needle_accuracy')} spec={m1.get('spec_speedup', 0):.3f}x "
                f"batch4={m1.get('batch4_speedup', 0):.3f}x"
            )
            if m1
            else "missing results/m1_swarm_max/summary.json",
        }
    )

    # M2
    m2 = _load_json(REPO_ROOT / "results" / "m2_kv_arena" / "summary.json")
    m2_ok = bool(
        m2
        and int(m2.get("n_queries", 0)) >= 50
        and float(m2.get("parity", 0.0)) >= 0.98
        and float(m2.get("warm_ttft_ms", 9999.0)) <= 1000.0
        and int(m2.get("layout_tokens", 0)) >= 510000
        and m2.get("layout_ok") is True
        and m2.get("swap_ok") is True
        and int(m2.get("ops_failed", 1)) == 0
    )
    checks.append(
        {
            "name": "m2_kv_arena",
            "ok": m2_ok,
            "detail": (
                f"queries={m2.get('n_queries')} parity={m2.get('parity', 0):.4f} "
                f"warm_ttft={m2.get('warm_ttft_ms', -1):.1f}ms layout={m2.get('layout_tokens')}"
            )
            if m2
            else "missing results/m2_kv_arena/summary.json",
        }
    )

    # M3
    m3 = _load_json(REPO_ROOT / "results" / "m3_implants" / "summary.json")
    m3_checks = (m3 or {}).get("checks", {})
    m3_ok = bool(
        m3
        and m3.get("status") == "passed"
        and m3_checks
        and all(bool(v.get("passed")) for v in m3_checks.values())
    )
    checks.append(
        {
            "name": "m3_implants",
            "ok": m3_ok,
            "detail": (
                f"status={m3.get('status')} checks={sum(1 for v in m3_checks.values() if v.get('passed'))}/{len(m3_checks)} "
                f"post_detach_drift={m3.get('metrics', {}).get('post_detach_max_abs_logit_diff')}"
            )
            if m3
            else "missing results/m3_implants/summary.json",
        }
    )

    # M4
    m4 = _load_json(REPO_ROOT / "results" / "m4_board_kv" / "summary.json")
    m4_ok = bool(
        m4
        and int(m4.get("n_workers", 0)) >= 4
        and int(m4.get("private_kv_invalidated_tokens", 1)) == 0
        and float(m4.get("board_kv_solve_rate", 0.0)) >= 0.90
        and float(m4.get("board_kv_solve_rate", 0.0))
        >= float(m4.get("text_bus_solve_rate", 1.0))
        and float(m4.get("board_kv_wall_ms", 1e9))
        < float(m4.get("text_bus_wall_ms", 0.0))
        and float(m4.get("reader_dist_ms_mean", 999.0)) < 5.0
        and int(m4.get("peak_vram_mib", 99999)) <= M_VRAM_CEILING_MIB
    )
    checks.append(
        {
            "name": "m4_board_kv",
            "ok": m4_ok,
            "detail": (
                f"solve={m4.get('board_kv_solve_rate')} vs {m4.get('text_bus_solve_rate')} "
                f"dist={m4.get('reader_dist_ms_mean', -1):.2f}ms "
                f"wall={m4.get('board_kv_wall_ms', 0):.0f}<{m4.get('text_bus_wall_ms', 0):.0f}ms"
            )
            if m4
            else "missing results/m4_board_kv/summary.json",
        }
    )

    # M5
    m5 = _load_json(REPO_ROOT / "results" / "m5_neuralese" / "summary.json")
    m5_ok = bool(
        m5
        and m5.get("mode") == "gpu"
        and float(m5.get("sender_step_reduction_ratio", 0.0)) >= 4.0
        and float(m5.get("stage2_receiver_accuracy", 0.0))
        >= float(m5.get("english_receiver_accuracy", 1.0)) - 0.02
        and m5.get("lora_hot_swap_ok") is True
        and float(m5.get("lora_post_detach_max_logit_diff", 1.0)) <= 1e-4
        and int(m5.get("peak_vram_mib", 99999)) <= M_VRAM_CEILING_MIB
    )
    checks.append(
        {
            "name": "m5_neuralese",
            "ok": m5_ok,
            "detail": (
                f"mode={m5.get('mode')} ratio={m5.get('sender_step_reduction_ratio', 0):.2f}x "
                f"acc={m5.get('stage2_receiver_accuracy')} vs eng={m5.get('english_receiver_accuracy')} "
                f"drift={m5.get('lora_post_detach_max_logit_diff')}"
            )
            if m5
            else "missing results/m5_neuralese/summary.json",
        }
    )

    # M6
    m6 = _load_json(REPO_ROOT / "results" / "m6_monitor" / "summary.json")
    m6_ok = bool(
        m6
        and m6.get("synthetic") is False
        and float(
            m6.get(
                "critical_path_overhead_ms_p95", m6.get("critical_path_p95_ms", 99.0)
            )
        )
        <= 1.0
        and int(
            m6.get(
                "sender_receiver_extra_decode_steps", m6.get("decode_steps_added", 1)
            )
        )
        == 0
        and float(m6.get("reconstruction_accuracy", 0.0)) >= 0.85
        and float(m6.get("toolcall_valid_rate", 0.0)) == 1.0
        and float(m6.get("canary_auc", 0.0)) >= 0.95
    )
    checks.append(
        {
            "name": "m6_monitor",
            "ok": m6_ok,
            "detail": (
                f"synthetic={m6.get('synthetic')} recon={m6.get('reconstruction_accuracy', 0):.3f} "
                f"toolcall={m6.get('toolcall_valid_rate')} canary_auc={m6.get('canary_auc', 0):.4f}"
            )
            if m6
            else "missing results/m6_monitor/summary.json",
        }
    )

    # M7
    m7 = _load_json(REPO_ROOT / "results" / "m7_mcp_palimpsest" / "summary.json")
    m7_ok = bool(
        m7
        and m7.get("passed") is True
        and m7.get("local_sandbox", {}).get("status") == "pass"
        and m7.get("remote_sandbox", {}).get("status") == "pass"
        and m7.get("palimpsest_dotnet", {}).get("status") == "pass"
    )
    checks.append(
        {
            "name": "m7_mcp_palimpsest",
            "ok": m7_ok,
            "detail": (
                f"passed={m7.get('passed')} local={m7.get('local_sandbox', {}).get('status')} "
                f"remote={m7.get('remote_sandbox', {}).get('status')} "
                f"palimpsest={m7.get('palimpsest_dotnet', {}).get('status')}"
            )
            if m7
            else "missing results/m7_mcp_palimpsest/summary.json",
        }
    )

    return checks


def _check_pytest() -> dict[str, Any]:
    py = local_config.get_path("torch_python", "HIVE_TORCH_PYTHON", "")
    exe = str(py) if str(py) and py.is_file() else sys.executable
    try:
        proc = subprocess.run(
            [exe, "-m", "pytest", "tests", "-q"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=PYTEST_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired:
        return {
            "name": "pytest_unit_suite",
            "ok": False,
            "detail": f"timed out after {PYTEST_TIMEOUT_S}s",
        }
    except OSError as exc:
        return {
            "name": "pytest_unit_suite",
            "ok": False,
            "detail": f"could not run: {exc}",
        }
    tail = (proc.stdout + proc.stderr).strip().splitlines()
    last = tail[-1] if tail else ""
    return {
        "name": "pytest_unit_suite",
        "ok": proc.returncode == 0,
        "detail": last,
    }


def _check_report() -> dict[str, Any]:
    if not REPORT_HTML.is_file():
        return {
            "name": "report_artifact",
            "ok": False,
            "detail": f"missing {REPORT_HTML}",
        }
    html = REPORT_HTML.read_text(encoding="utf-8")
    ext_hits = EXTERNAL_ASSET_RE.findall(html)
    pii_hits = sorted({m.group(0) for m in FORBIDDEN_RE.finditer(html)})
    required_markers = [
        "Palimpsest",
        "encode_set",
        "Board_KV",
        "latent_post",
        "Canary",
        "width=device-width",
    ]
    missing = [m for m in required_markers if m not in html]
    ok = not ext_hits and not pii_hits and not missing and len(html) >= 20000
    detail = (
        f"bytes={len(html)} ext_urls={len(ext_hits)} pii={pii_hits} missing={missing}"
    )
    return {"name": "report_artifact", "ok": ok, "detail": detail}


def _scan_repo_hygiene(repo: Path, label: str) -> dict[str, Any]:
    if not repo.is_dir():
        return {
            "name": f"oss_hygiene_{label}",
            "ok": False,
            "detail": f"missing repo {repo}",
        }
    lic = repo / "LICENSE"
    rdm = repo / "README.md"
    if not lic.is_file() or "Apache License" not in lic.read_text(
        encoding="utf-8", errors="ignore"
    ):
        return {
            "name": f"oss_hygiene_{label}",
            "ok": False,
            "detail": "missing Apache-2.0 LICENSE",
        }
    if (
        not rdm.is_file()
        or len(rdm.read_text(encoding="utf-8", errors="ignore").strip()) < 200
    ):
        return {
            "name": f"oss_hygiene_{label}",
            "ok": False,
            "detail": "missing/short README.md",
        }

    try:
        proc = subprocess.run(
            ["git", "-C", str(repo), "ls-files"],
            capture_output=True,
            text=True,
            timeout=LS_FILES_TIMEOUT_S,
        )
    except (subprocess.TimeoutExpired, OSError) as exc:
        return {
            "name": f"oss_hygiene_{label}",
            "ok": False,
            "detail": f"git ls-files: {exc}",
        }
    if proc.returncode != 0:
        return {
            "name": f"oss_hygiene_{label}",
            "ok": False,
            "detail": "git ls-files failed",
        }

    leaks: list[str] = []
    files = [f.strip() for f in proc.stdout.splitlines() if f.strip()]
    for rel in files:
        p = repo / rel
        if not p.is_file():
            continue
        if p.suffix.lower() in {
            ".png",
            ".jpg",
            ".webp",
            ".ico",
            ".woff2",
            ".gguf",
            ".npz",
            ".dll",
            ".exe",
        }:
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        found = sorted({m.group(0) for m in FORBIDDEN_RE.finditer(txt)})
        if found:
            leaks.append(f"{rel}:{found}")
            if len(leaks) >= 10:
                break
    return {
        "name": f"oss_hygiene_{label}",
        "ok": len(leaks) == 0,
        "detail": f"tracked_files={len(files)} leaks={leaks}"
        if leaks
        else f"tracked_files={len(files)} clean",
    }


def main(argv: list[str] | None = None) -> int:
    import argparse

    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    _note = _hygiene.private_terms_note()
    if _note:
        print(_note)
    checks = _check_milestones()
    checks.append(_check_pytest())
    checks.append(_check_report())
    checks.append(_scan_repo_hygiene(REPO_ROOT, "hive"))

    pal_root = Path(
        os.environ.get("PALIMPSEST_ROOT")
        or str(
            local_config.get_path(
                "palimpsest_repo", default=REPO_ROOT.parent / "palimpsest-main"
            )
        )
    )
    checks.append(_scan_repo_hygiene(pal_root, "palimpsest"))

    passed = all(bool(c["ok"]) for c in checks)
    summary = {
        "schema": SCHEMA,
        "passed": passed,
        "checks": checks,
        "report_html": "docs/report/inkling-hive-report.html",
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    md_lines = [
        "# M8: Paper Benchmark Suite, Visual Monitor Artifact & Dual OSS Hygiene Gate",
        "",
        f"schema: `{SCHEMA}`",
        f"result: **{'PASS' if passed else 'FAIL'}**",
        "",
        "| gate | status | detail |",
        "| --- | --- | --- |",
    ]
    for c in checks:
        md_lines.append(
            f"| {c['name']} | {'PASS' if c['ok'] else 'FAIL'} | {c['detail']} |"
        )
    (RESULTS_DIR / "summary.md").write_text(
        "\n".join(md_lines) + "\n", encoding="utf-8"
    )

    for c in checks:
        print(f"{'PASS' if c['ok'] else 'FAIL'} {c['name']}: {c['detail']}")
    print(f"M8 GOAL DONE: {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
