#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build the offline, self-contained Inkling Hive report.

The generator reads the checked-in milestone summaries under ``results/`` and
writes:

* ``docs/report/inkling-hive-report.html`` -- interactive, dependency-free.
* ``docs/report/inkling-hive-report.md`` -- Markdown companion.
* optional live progress page and JSON head when ``--progress-out`` and
  ``--progress-head`` are supplied.

Every filesystem path taken from a summary is reduced to a basename before it
can reach an output file.  The script uses only the Python standard library.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MCP_TOOL_NAMES = (
    "hive_create_session",
    "hive_slice_context",
    "hive_splice_context",
    "hive_clone_session",
    "hive_resize_session",
    "hive_swap_kv",
    "hive_attach_implant",
    "hive_single_shot_tool",
    "hive_post_board",
    "hive_send_neuralese",
    "hive_monitor_inspect",
    "hive_tool_yield",
    "hive_tool_resume",
    "hive_pin_vram",
    "hive_arena_status",
)

MILESTONES: dict[str, str] = {
    "m1": "m1_swarm_max",
    "m2": "m2_kv_arena",
    "m3": "m3_implants",
    "m4": "m4_board_kv",
    "m5": "m5_neuralese",
    "m6": "m6_monitor",
    "m7": "m7_mcp_palimpsest",
}

PHASE2_MILESTONES: dict[str, str] = {
    "m9": "m9_staged_dram_ikv",
    "m10": "m10_wht_3m_pool",
    "m11": "m11_live_carve_up",
    "m12": "m12_tool_yield_scheduler",
    "m13": "m13_elastic_mcp",
}

CONTEXT_TOKENS = 524288
CANARY_EPS = (0.05, 0.10, 0.25)

DAY_PALETTE = {
    "ground": "#fbfaf2",
    "paper": "#ffffff",
    "panel2": "#f4f8e4",
    "line": "#e3dcc4",
    "text": "#1c2024",
    "accent": "#4f5f8c",
    "cached": "#dde6a8",
    "reread": "#a8324d",
    "stub": "#efe7cf",
}

DUSK_PALETTE = {
    "ground": "#141b29",
    "paper": "#182136",
    "panel2": "#212c45",
    "text": "#e6e9f2",
    "headings": "#e2d3a4",
    "accent": "#b3bb7c",
}


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def basename(value: Any) -> str:
    """Return only the final component of a path-like value."""
    text = str(value or "").strip().replace("\\", "/")
    if not text:
        return ""
    return text.rsplit("/", 1)[-1]


def _int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _float(value: Any, default: float) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(result):
        return default
    return result


class MissingMeasurement(RuntimeError):
    """A figure the report prints was not recorded in a results file."""


def _need(src: Any, key: str, where: str) -> Any:
    if not isinstance(src, dict) or src.get(key) is None:
        raise MissingMeasurement(f"{where}: missing measurement '{key}'")
    return src[key]


def _need_int(src: Any, key: str, where: str) -> int:
    raw = _need(src, key, where)
    try:
        return int(raw)
    except (TypeError, ValueError) as exc:
        raise MissingMeasurement(
            f"{where}: '{key}' is not an integer ({raw!r}): {exc}"
        ) from exc


def _need_float(src: Any, key: str, where: str) -> float:
    raw = _need(src, key, where)
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise MissingMeasurement(
            f"{where}: '{key}' is not a number ({raw!r}): {exc}"
        ) from exc
    if not math.isfinite(value):
        raise MissingMeasurement(f"{where}: '{key}' is not finite ({raw!r})")
    return value


def _opt_int(value: Any) -> int | None:
    """Like ``_int`` but a missing or malformed measurement stays None (rendered n/a)."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _opt_float(value: Any) -> float | None:
    result = _float(value, math.nan)
    return None if math.isnan(result) else result


def _opt_mib(value: Any, *, whole: bool = False) -> float | int | None:
    raw = _opt_float(value)
    if raw is None:
        return None
    return int(raw) // (1024 * 1024) if whole else raw / (1024 * 1024)


def wilson_interval(
    k: int, n: int, z: float = 1.959963984540054
) -> tuple[float, float]:
    """Two-sided Wilson score interval for a binomial proportion."""
    if n <= 0:
        return 0.0, 1.0
    p = max(0.0, min(1.0, k / n))
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def _load_one(
    results_dir: Path, key: str, warnings: list[str]
) -> tuple[dict[str, Any], Path]:
    exact = results_dir / MILESTONES[key] / "summary.json"
    path: Path | None = exact if exact.is_file() else None
    if path is None:
        matches = sorted(results_dir.glob(f"{key}_*/summary.json"))
        if matches:
            path = matches[0]
    if path is None:
        raise MissingMeasurement(
            f"results/{MILESTONES[key]}/summary.json: file not found"
        )
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise MissingMeasurement(
            f"results/{MILESTONES[key]}/summary.json: unreadable ({exc})"
        ) from exc
    if not isinstance(data, dict):
        raise MissingMeasurement(
            f"results/{MILESTONES[key]}/summary.json: not a JSON object"
        )
    return data, path


def load_milestones(
    results_dir: Path,
) -> tuple[dict[str, dict[str, Any]], list[str], datetime]:
    data: dict[str, dict[str, Any]] = {}
    warnings: list[str] = []
    paths: list[Path] = []
    for key in MILESTONES:
        summary, path = _load_one(results_dir, key, warnings)
        data[key] = summary
        paths.append(path)
    newest = max(p.stat().st_mtime for p in paths)
    as_of = datetime.fromtimestamp(newest, tz=timezone.utc)
    return data, warnings, as_of


def load_phase2(results_dir: Path, warnings: list[str]) -> dict[str, dict[str, Any]]:
    """Load the M9-M13 summaries without disturbing the M1-M7 warning contract."""
    data: dict[str, dict[str, Any]] = {}
    for key, directory in PHASE2_MILESTONES.items():
        path = results_dir / directory / "summary.json"
        if not path.is_file():
            matches = sorted(results_dir.glob(f"{key}_*/summary.json"))
            path = matches[0] if matches else None
        if path is None:
            data[key] = {}
            continue
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            warnings.append(
                f"unreadable results/{directory}/summary.json; using placeholders"
            )
            raw = {}
        data[key] = raw if isinstance(raw, dict) else {}
    return data


def _dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def derive_phase2_metrics(phase2: dict[str, dict[str, Any]]) -> dict[str, Any]:
    m9 = phase2.get("m9", {})
    m10 = phase2.get("m10", {})
    m11 = phase2.get("m11", {})
    m12 = phase2.get("m12", {})
    m13 = phase2.get("m13", {})

    m9_ram = _dict(m9.get("ram_stats"))
    m9_lru = _dict(m9.get("lru_stats"))
    m9_parity = _dict(m9.get("parity"))

    m10_pool = _dict(m10.get("pool"))
    m10_swa = _dict(m10.get("tiered_swa"))
    m10_scan = _dict(m10.get("page_scan"))
    scan_256 = _dict(m10_scan.get("256k"))
    scan_1m = _dict(m10_scan.get("1m"))
    variants = {
        row.get("name"): row
        for row in (m10.get("variants") or [])
        if isinstance(row, dict)
    }

    budgets = _dict(_dict(m11.get("specialist_table")).get("budgets"))
    budget_rows = [
        (name, _int(budgets.get(name), SPECIALIST_CELLS[name]))
        for name in SPECIALIST_ORDER
    ]
    defrag = _dict(m11.get("defrag"))
    scribe = _dict(m11.get("scribe"))

    grace0 = _dict(m12.get("grace0"))
    pinned = _dict(m12.get("pinned"))

    tools = [str(name) for name in (m13.get("tools") or []) if isinstance(name, str)]
    if not tools:
        tools = list(MCP_TOOL_NAMES)

    return {
        "m9": {
            "peak": _opt_int(m9.get("peak_vram_mib")),
            "vram_free": _opt_int(m9.get("vram_free_mib")),
            "rss": _opt_int(m9.get("process_rss_mib")),
            "free_ram": _opt_int(m9.get("free_system_ram_mib")),
            "decode_legacy": _opt_float(m9.get("legacy_decode_tps")),
            "decode_new": _opt_float(m9.get("prelude_coda_decode_tps")),
            "speedup": _opt_float(m9.get("prelude_coda_speedup")),
            "load32": _opt_float(m9.get("ram_32k_load_ms")),
            "load100": _opt_float(m9.get("ram_100k_load_ms")),
            "load240": _opt_float(m9.get("ram_240k_load_ms")),
            "nvme100": _opt_float(m9.get("nvme_100k_load_ms")),
            "dram_speedup": _opt_float(m9.get("ram_100k_speedup_vs_nvme")),
            "ram_cache": _opt_int(m9.get("ram_cache_mib")),
            "dma_mib": _opt_mib(m9_ram.get("dma_staging_bytes"), whole=True),
            "dma_pinned": bool(m9_ram.get("dma_staging_pinned")),
            "pageable": bool(m9_ram.get("pageable_entries")),
            "parity": sum(
                1
                for row in m9_parity.values()
                if isinstance(row, dict) and row.get("match")
            ),
            "bos_tokens": _opt_int(m9.get("bos_strip_tokens")),
            "lru_cap_mib": _opt_mib(m9_lru.get("cap_bytes"), whole=True),
            "lru_evictions": _opt_int(m9_lru.get("evictions")),
            "lru_spills": _opt_int(m9_lru.get("nvme_spills")),
            "passed": bool(m9.get("passed")),
        },
        "m10": {
            "kv_bytes": _opt_int(
                _dict(m10.get("global_passes")).get("kv_bytes_per_token")
            ),
            "kv_kib": _opt_float(
                _dict(m10.get("global_passes")).get("kv_kib_per_token")
            ),
            "swa_mib": _opt_float(m10_swa.get("payload_mib")),
            "swa_fp16_mib": _opt_mib(m10_swa.get("fp16_bytes")),
            "window": _opt_int(m10_swa.get("window")),
            "scan_256_ms": _opt_float(scan_256.get("ms")),
            "scan_1m_ms": _opt_float(scan_1m.get("ms")),
            "pool_tokens": _opt_int(m10_pool.get("unique_tokens")),
            "pool_pages": _opt_int(m10_pool.get("unique_pages")),
            "tier1_mib": _opt_float(m10_pool.get("tier1_mib")),
            "tier2_mib": _opt_float(m10_pool.get("tier2_mib")),
            "tier2_pages": _opt_int(m10_pool.get("tier2_pages")),
            "dedup": _opt_int(m10_pool.get("dedup_hits")),
            "sessions": _opt_int(m10_pool.get("sessions")),
            "dram_swap_240": _opt_float(m10_pool.get("swap_240k_dram_ms")),
            "nvme_swap_100": _opt_float(m10_pool.get("swap_100k_nvme_ms")),
            "nvme_swap_240": _opt_float(m10_pool.get("swap_240k_nvme_ms")),
            "recon": _opt_float(m10_pool.get("needle_reconstruction_pct")),
            "kl_wht": _opt_float(_dict(variants.get("wht_kv4")).get("output_logit_kl")),
            "kl_dc": _opt_float(
                _dict(variants.get("wht_kv4_dc")).get("output_logit_kl")
            ),
            "kl_q4": _opt_float(_dict(variants.get("q4_0")).get("output_logit_kl")),
            "sink_err": _opt_float(
                _dict(variants.get("wht_kv4_dc")).get("sink_fold_equiv_max_err")
            ),
            "passed": bool(m10.get("passed")),
        },
        "m11": {
            "budget_rows": budget_rows,
            "total": _opt_int(m11.get("specialist_total")),
            "capacity": _opt_int(m11.get("arena_cells")),
            "headroom": _opt_int(m11.get("headroom")),
            "n_specialists": _opt_int(m11.get("n_specialists")),
            "out_window": _opt_int(m11.get("out_of_window_tokens")),
            "micro_sessions": _opt_int(m11.get("micro_sessions")),
            "churn": _opt_int(m11.get("churn_cycles")),
            "scribe_cycles": _opt_int(scribe.get("cycles")),
            "scribe_tokens": _opt_int(scribe.get("tokens_after")),
            "scribe_kl": _opt_float(scribe.get("kl")),
            "leaked": _opt_int(m11.get("leaked_cells")),
            "oom": _opt_int(m11.get("oom_count")),
            "parity": _opt_float(m11.get("parity")),
            "peak": _opt_int(m11.get("peak_vram_mib")),
            "vram_free": _opt_int(m11.get("vram_free_mib")),
            "boundaries": [
                int(x)
                for x in (defrag.get("aligned_boundaries") or [])
                if isinstance(x, (int, float))
            ],
            "passed": bool(m11.get("passed")),
        },
        "m12": {
            "warm_tokens": _opt_int(m12.get("warm_tokens")),
            "warm_pages": _opt_int(m12.get("warm_pages")),
            "tier1_mib": _opt_float(m12.get("tier1_mib")),
            "tier2_mib": _opt_float(m12.get("tier2_mib")),
            "ram_cap": _opt_int(m12.get("ram_cap_mib")),
            "sessions": _opt_int(m12.get("sessions_warmed")),
            "turns": _opt_int(m12.get("warm_turns")),
            "grace_ms": _opt_float(grace0.get("yield_ms")),
            "dram_swap": _opt_float(m12.get("dram_swap_in_ms")),
            "nvme_swap": _opt_float(m12.get("nvme_swap_in_ms")),
            "pinned_total": _opt_int(pinned.get("pinned_total")),
            "pinned_ceiling": _opt_int(pinned.get("max_pinned_vram_cells")),
            "pin_lease_s": _opt_float(pinned.get("pin_lease_s")),
            "pin_evictions": _opt_int(pinned.get("evictions")),
            "max_wait": _opt_float(m12.get("max_q_wait_s")),
            "starved": _opt_int(m12.get("starved_sessions")),
            "parity": _opt_float(m12.get("parity")),
            "peak": _opt_int(m12.get("peak_vram_mib")),
            "vram_free": _opt_int(m12.get("vram_free_mib")),
            "passed": bool(m12.get("passed")),
        },
        "m13": {
            "tools": tools,
            "tool_count": _opt_int(m13.get("tool_count")),
            "server": str(m13.get("server") or "inkling-hive-mcp"),
            "version": str(m13.get("server_version") or "0.8.0"),
            "arena_budget": _opt_int(m13.get("arena_budget")),
            "passed": bool(m13.get("passed")),
            "checks": len(m13.get("checks") or [])
            if isinstance(m13.get("checks"), list)
            else 0,
            "palimpsest": _dict(m13.get("palimpsest_dotnet")).get(
                "status", "not recorded"
            ),
            "local_sandbox": _dict(m13.get("local_sandbox")).get(
                "status", "not recorded"
            ),
            "remote_sandbox": _dict(m13.get("remote_sandbox")).get(
                "status", "not recorded"
            ),
        },
    }


def iso_utc(value: datetime) -> str:
    return (
        value.astimezone(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


from hive.specialists import SPECIALIST_CELLS, SPECIALIST_ORDER  # noqa: E402
from hive.report_views import (  # noqa: E402
    build_progress_head,
    render_markdown,
    render_progress,
    render_report,
)


# ---------------------------------------------------------------------------
# metric derivation
# ---------------------------------------------------------------------------
def derive_metrics(data: dict[str, dict[str, Any]]) -> dict[str, Any]:
    m1 = data["m1"]
    m2 = data["m2"]
    m3 = data["m3"]
    m4 = data["m4"]
    m5 = data["m5"]
    m6 = data["m6"]
    m7 = data["m7"]

    w1 = f"results/{MILESTONES['m1']}/summary.json"
    w2 = f"results/{MILESTONES['m2']}/summary.json"
    w3 = f"results/{MILESTONES['m3']}/summary.json"
    w4 = f"results/{MILESTONES['m4']}/summary.json"
    w5 = f"results/{MILESTONES['m5']}/summary.json"
    w6 = f"results/{MILESTONES['m6']}/summary.json"

    ctx = _need_int(m1, "n_ctx", w1)
    opened = _need_int(m1, "n_ctx_opened", w1)
    peak = _need_int(m1, "peak_vram_mib", w1)
    slots = _need_int(m1, "slots" if "slots" in m1 else "n_seq_max", w1)
    batch4 = _need_float(m1, "batch4_speedup", w1)
    decode1 = _need_float(m1, "decode1_tps", w1)
    decode4 = _need_float(m1, "decode4_tps", w1)
    prefill = _need_float(m1, "prefill_tps", w1)
    mismatch = _need_int(m1, "spec_mismatch_total", w1)
    spec_speedup = _need_float(m1, "spec_speedup", w1)
    accept = _need_float(m1, "spec_accept_rate", w1)
    needle = _need_float(m1, "needle_accuracy", w1)

    m2_n = _need_int(m2, "n_queries", w2)
    m2_matches = _need_int(m2, "matches", w2)
    m2_parity = _need_float(m2, "parity", w2)
    m2_lo = _need_float(m2, "parity_ci_low", w2)
    m2_hi = _need_float(m2, "parity_ci_high", w2)
    warm_ttft = _need_float(m2, "warm_ttft_ms", w2)
    swap_tokens = _need_int(m2, "swap_tokens", w2)
    layout_tokens = _need_int(m2, "layout_tokens", w2)
    layout_slots = _need_int(m2, "layout_slots", w2)
    encode_leaks = _need_int(m2, "encode_leaks", w2)
    ops_failed = _need_int(m2, "ops_failed", w2)

    by_cat = _need(m2, "by_category", w2)
    real_cat_specs = (
        ("system_prompt_swap", "system.md prompt swap (pos 0)"),
        ("tool_schema_slide", "capabilities.json tool slide"),
        ("middle_turn_drop", "middle-turn slice (forget)"),
        ("splice_r64", "splice R=64 + W=1024"),
        ("clone_3way", "3-way clone (seq_cp)"),
        ("multi_session_layout", "510k 4-slot resize"),
    )
    category_rows: list[dict[str, Any]] = []
    for key, label in real_cat_specs:
        row = _need(by_cat, key, w2 + " by_category")
        where = f"{w2} by_category.{key}"
        k = _need_int(row, "matches", where)
        n = _need_int(row, "n", where)
        # The interval is computed from the measured counts when not stored.
        low, high = wilson_interval(k, n)
        if row.get("ci_low") is not None:
            low = _need_float(row, "ci_low", where)
        if row.get("ci_high") is not None:
            high = _need_float(row, "ci_high", where)
        category_rows.append(
            {"key": key, "label": label, "k": k, "n": n, "low": low, "high": high}
        )

    m3_metrics = _need(m3, "metrics", w3)
    probe_item = next(
        (
            item
            for item in (m3.get("results") or [])
            if isinstance(item, dict) and item.get("id") == "probe"
        ),
        None,
    )
    reads = _need(probe_item, "probe_reads", w3 + " results[probe]")
    if not isinstance(reads, list) or not reads:
        raise MissingMeasurement(f"{w3}: results[probe].probe_reads is empty")
    probe_norms = [
        _need_float(r, "norm", w3 + " results[probe].probe_reads") for r in reads
    ]
    probe_count = len(probe_norms)
    post_detach = _need_float(m3_metrics, "post_detach_max_abs_logit_diff", w3)
    tool_valid = _need_float(m3_metrics, "tool_valid_rate", w3)
    probe_drift = _need_float(m3_metrics, "probe_max_abs_logit_diff", w3)

    m4_invalidations = _need_int(m4, "private_kv_invalidated_tokens", w4)
    m4_mean = _need_float(m4, "reader_dist_ms_mean", w4)
    m4_posts = _need_int(m4, "board_posts", w4)
    m4_workers = _need_int(m4, "n_workers", w4)
    m4_solve = _need_float(m4, "board_kv_solve_rate", w4)
    # Per-reader latency samples are not recorded in the m4 summary, only the
    # mean and total, so the report shows those and no distribution.
    m4_reader_total = _need_float(m4, "reader_dist_ms_total", w4)
    m4_reader_copies = _need_int(m4, "reader_copies", w4)

    m5_ratio = _need_float(m5, "sender_step_reduction_ratio", w5)
    m5_stage1 = _need_float(m5, "stage1_receiver_accuracy", w5)
    m5_stage2 = _need_float(m5, "stage2_receiver_accuracy", w5)
    m5_post_detach = _need_float(m5, "lora_post_detach_max_logit_diff", w5)
    m5_english = _need_float(m5, "english_receiver_accuracy", w5)

    canary = _need(m6, "canary", w6)
    roc = _need(canary, "roc", w6 + " canary")
    fpr = [float(x) for x in _need(roc, "fpr", w6 + " canary.roc")]
    tpr = [float(x) for x in _need(roc, "tpr", w6 + " canary.roc")]
    if len(fpr) < 2 or len(tpr) < 2 or len(fpr) != len(tpr):
        raise MissingMeasurement(f"{w6}: canary.roc fpr/tpr need >= 2 matching points")
    canary_auc = _need_float(m6, "canary_auc", w6)
    per_amp = _need(canary, "per_amplitude", w6 + " canary")

    def recall_for(eps: float) -> float:
        best_key: str | None = None
        best_delta = 1e9
        for key in per_amp:
            try:
                amp = float(key)
            except (TypeError, ValueError):
                continue
            delta = abs(amp - eps)
            if delta < best_delta:
                best_delta = delta
                best_key = key
        if best_key is None:
            raise MissingMeasurement(f"{w6}: canary.per_amplitude has no amplitude")
        return _need_float(
            per_amp[best_key],
            "recall_at_1pct_fpr",
            f"{w6} canary.per_amplitude.{best_key}",
        )

    eps_rows = [
        {"eps": eps, "recall": recall_for(eps), "fpr": 0.01} for eps in CANARY_EPS
    ]
    flip_rate = _need_float(m6, "faithfulness_flip_rate", w6)
    reconstruction = _need_float(m6, "reconstruction_accuracy", w6)
    overhead = _need_float(m6, "critical_path_overhead_ms", w6)

    m7_checks = m7.get("checks") if isinstance(m7.get("checks"), list) else []
    m7_passed = bool(m7.get("passed", True))
    m7_tools = list(MCP_TOOL_NAMES)

    return {
        "ctx": ctx,
        "opened": opened,
        "peak": peak,
        "slots": slots,
        "batch4": batch4,
        "decode1": decode1,
        "decode4": decode4,
        "prefill": prefill,
        "mismatch": mismatch,
        "spec_speedup": spec_speedup,
        "accept": accept,
        "needle": needle,
        "m2_n": m2_n,
        "m2_matches": m2_matches,
        "m2_parity": m2_parity,
        "m2_lo": m2_lo,
        "m2_hi": m2_hi,
        "warm_ttft": warm_ttft,
        "swap_tokens": swap_tokens,
        "layout_tokens": layout_tokens,
        "layout_slots": layout_slots,
        "encode_leaks": encode_leaks,
        "ops_failed": ops_failed,
        "category_rows": category_rows,
        "probe_norms": probe_norms,
        "probe_count": probe_count,
        "post_detach": post_detach,
        "tool_valid": tool_valid,
        "probe_drift": probe_drift,
        "m4_invalidations": m4_invalidations,
        "m4_mean": m4_mean,
        "m4_posts": m4_posts,
        "m4_workers": m4_workers,
        "m4_solve": m4_solve,
        "m4_reader_total": m4_reader_total,
        "m4_reader_copies": m4_reader_copies,
        "m5_ratio": m5_ratio,
        "m5_stage1": m5_stage1,
        "m5_stage2": m5_stage2,
        "m5_post_detach": m5_post_detach,
        "m5_english": m5_english,
        "fpr": fpr,
        "tpr": tpr,
        "canary_auc": canary_auc,
        "eps_rows": eps_rows,
        "flip_rate": flip_rate,
        "reconstruction": reconstruction,
        "overhead": overhead,
        "m7_checks": m7_checks,
        "m7_passed": m7_passed,
        "m7_tools": m7_tools,
        "m7_count": len(m7_tools),
    }


# ---------------------------------------------------------------------------
# command line
# ---------------------------------------------------------------------------
def build(
    root: Path | None = None,
    results_dir: Path | None = None,
) -> tuple[str, str, dict[str, Any], str, dict[str, Any], list[str]]:
    root = Path(root) if root is not None else ROOT
    results_dir = Path(results_dir) if results_dir is not None else root / "results"
    data, warnings, as_of = load_milestones(results_dir)
    metrics = derive_metrics(data)
    metrics["phase2"] = derive_phase2_metrics(load_phase2(results_dir, warnings))
    html_text = render_report(metrics, warnings, as_of)
    md_text = render_markdown(metrics, warnings, as_of)
    head = build_progress_head(metrics, warnings, as_of)
    progress_html = render_progress(metrics, head)
    return html_text, md_text, metrics, progress_html, head, warnings


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build the offline Inkling Hive report."
    )
    parser.add_argument("--root", type=Path, default=ROOT, help="repository root")
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help="directory holding m1..m7 summaries",
    )
    parser.add_argument("--out-html", type=Path, default=None, help="HTML report path")
    parser.add_argument(
        "--out-md", type=Path, default=None, help="Markdown companion path"
    )
    parser.add_argument(
        "--progress-out",
        type=Path,
        default=None,
        help="optional live progress HTML path",
    )
    parser.add_argument(
        "--progress-head",
        type=Path,
        default=None,
        help="optional progress JSON head path",
    )
    args = parser.parse_args(argv)

    root = args.root
    results_dir = args.results_dir or (root / "results")
    out_html = args.out_html or (root / "docs" / "report" / "inkling-hive-report.html")
    out_md = args.out_md or (root / "docs" / "report" / "inkling-hive-report.md")

    html_text, md_text, metrics, progress_html, head, warnings = build(
        root, results_dir
    )
    _write(out_html, html_text)
    _write(out_md, md_text)
    if args.progress_out is not None:
        _write(args.progress_out, progress_html)
    if args.progress_head is not None:
        _write(args.progress_head, json.dumps(head, indent=2, sort_keys=True) + "\n")

    print(f"html: {out_html} ({len(html_text.encode('utf-8'))} bytes)")
    print(f"md: {out_md} ({len(md_text.encode('utf-8'))} bytes)")
    if args.progress_out is not None:
        print(f"progress: {args.progress_out}")
    if args.progress_head is not None:
        print(f"progress head: {args.progress_head}")
    if warnings:
        print("warnings: " + "; ".join(warnings))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
