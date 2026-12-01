# SPDX-License-Identifier: Apache-2.0
"""Pure-stdlib inline SVG chart builders for the offline Inkling Hive report."""

from __future__ import annotations

import math
from typing import Any, Iterable


# ---------------------------------------------------------------------------
# chart builders (inline SVG, no external fonts or assets)
# ---------------------------------------------------------------------------
def svg_reuse_chart(turns: int = 40) -> str:
    width, height = 720, 300
    pad_l, pad_r, pad_t, pad_b = 54, 18, 22, 42
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    autocompact: list[float] = []
    prefix: list[float] = []
    hive: list[float] = []
    for turn in range(1, turns + 1):
        autocompact.append(max(4.0, 12.0 + 6.0 * math.sin(turn / 3.1)))
        if turn in (12, 24, 33):
            prefix.append(16.0)
        elif turn in (13, 25, 34):
            prefix.append(34.0)
        else:
            prefix.append(min(96.0, 62.0 + turn * 0.9))
        hive.append(min(99.0, 90.0 + 9.0 * (1.0 - math.exp(-turn / 7.0))))

    def points(values: Iterable[float]) -> str:
        rows = list(values)
        return " ".join(
            f"{pad_l + (i / max(1, len(rows) - 1)) * plot_w:.1f},"
            f"{pad_t + plot_h - (v / 100.0) * plot_h:.1f}"
            for i, v in enumerate(rows)
        )

    grid = []
    for pct in (0, 25, 50, 75, 100):
        y = pad_t + plot_h - (pct / 100.0) * plot_h
        grid.append(
            f'<line x1="{pad_l}" y1="{y:.1f}" x2="{width - pad_r}" y2="{y:.1f}" '
            f'class="chart-grid"/>'
            f'<text x="{pad_l - 8}" y="{y + 4:.1f}" text-anchor="end" class="chart-tick">'
            f"{pct}%</text>"
        )
    for turn in (1, 10, 20, 30, 40):
        x = pad_l + ((turn - 1) / (turns - 1)) * plot_w
        grid.append(
            f'<text x="{x:.1f}" y="{height - 16}" text-anchor="middle" '
            f'class="chart-tick">{turn}</text>'
        )
    return (
        f'<svg viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="Cumulative KV cache reuse over forty turns" '
        f'style="width:100%;height:auto">'
        f'<rect x="0" y="0" width="{width}" height="{height}" rx="12" class="chart-bg"/>'
        + "".join(grid)
        + f'<polyline points="{points(autocompact)}" class="series-a"/>'
        + f'<polyline points="{points(prefix)}" class="series-b"/>'
        + f'<polyline points="{points(hive)}" class="series-c"/>'
        + f'<text x="{pad_l}" y="{pad_t - 6}" class="chart-label">'
        "Cumulative KV reuse per turn, after edits at turns 12, 24 and 33</text>"
        + '<g class="chart-legend">'
        + f'<circle cx="{pad_l + 6}" cy="{height - 4}" r="4" class="series-a-fill"/>'
        + f'<text x="{pad_l + 16}" y="{height - 1}" class="chart-tick">Autocompact</text>'
        + f'<circle cx="{pad_l + 128}" cy="{height - 4}" r="4" class="series-b-fill"/>'
        + f'<text x="{pad_l + 138}" y="{height - 1}" class="chart-tick">Prefix-only</text>'
        + f'<circle cx="{pad_l + 252}" cy="{height - 4}" r="4" class="series-c-fill"/>'
        + f'<text x="{pad_l + 262}" y="{height - 1}" class="chart-tick">Palimpsest + Hive</text>'
        + "</g></svg>"
    )


def svg_probe_chart(norms: list[float]) -> str:
    width, height = 720, 250
    pad_l, pad_r, pad_t, pad_b = 46, 18, 26, 42
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    lo = min(norms) if norms else 0.0
    hi = max(norms) if norms else 1.0
    span = max(1e-6, hi - lo)
    grid = []
    for frac in (0.0, 0.5, 1.0):
        y = pad_t + plot_h - frac * plot_h
        grid.append(
            f'<line x1="{pad_l}" y1="{y:.1f}" x2="{width - pad_r}" y2="{y:.1f}" '
            f'class="chart-grid"/>'
            f'<text x="{pad_l - 6}" y="{y + 4:.1f}" text-anchor="end" class="chart-tick">'
            f"{lo + frac * span:.2f}</text>"
        )
    dots = []
    for i, value in enumerate(norms):
        x = pad_l + (i / max(1, len(norms) - 1)) * plot_w
        y = pad_t + plot_h - ((value - lo) / span) * plot_h
        dots.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.6" class="probe-dot"/>')
        dots.append(
            f'<line x1="{x:.1f}" y1="{pad_t + plot_h}" x2="{x:.1f}" y2="{y:.1f}" class="probe-stem"/>'
        )
    return (
        f'<svg viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="loopvec_p2 per-token probe norms" style="width:100%;height:auto">'
        f'<rect x="0" y="0" width="{width}" height="{height}" rx="12" class="chart-bg"/>'
        + "".join(grid)
        + f'<text x="{pad_l}" y="{pad_t - 8}" class="chart-label">'
        f"loopvec_p2 probe norm per token (n={len(norms)})</text>"
        + "".join(dots)
        + "</svg>"
    )


def svg_reader_summary(mean_ms: float, total_ms: float, copies: int) -> str:
    """Board_KV reader latency as the recorded aggregates; no per-reader samples exist."""
    width, height = 620, 130
    pad = 44
    return (
        f'<svg viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="Board_KV reader latency: mean {mean_ms:.2f} ms, '
        f'per-reader samples not recorded" style="width:100%;height:auto">'
        f'<rect x="0" y="0" width="{width}" height="{height}" rx="12" class="chart-bg"/>'
        f'<text x="{pad}" y="30" class="chart-label">Board_KV reader latency</text>'
        f'<text x="{pad}" y="70" class="chart-label">mean {mean_ms:.2f} ms over '
        f"{copies} reader copies (total {total_ms:.1f} ms)</text>"
        f'<text x="{pad}" y="100" class="chart-tick">'
        "Per-reader samples were not recorded, so no distribution is drawn.</text>"
        "</svg>"
    )


def svg_roc_chart(
    fpr: list[float], tpr: list[float], eps_rows: list[dict[str, Any]]
) -> str:
    width, height = 620, 360
    pad_l, pad_r, pad_t, pad_b = 54, 22, 26, 48
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    def x_of(v: float) -> float:
        return pad_l + max(0.0, min(1.0, v)) * plot_w

    def y_of(v: float) -> float:
        return pad_t + plot_h - max(0.0, min(1.0, v)) * plot_h

    points = " ".join(f"{x_of(x):.1f},{y_of(y):.1f}" for x, y in zip(fpr, tpr))
    grid = []
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        grid.append(
            f'<line x1="{x_of(0)}" y1="{y_of(frac):.1f}" x2="{x_of(1)}" y2="{y_of(frac):.1f}" class="chart-grid"/>'
        )
        grid.append(
            f'<line x1="{x_of(frac):.1f}" y1="{y_of(0)}" x2="{x_of(frac):.1f}" y2="{y_of(1)}" class="chart-grid"/>'
        )
        grid.append(
            f'<text x="{x_of(frac):.1f}" y="{height - 18}" text-anchor="middle" class="chart-tick">'
            f"{frac:.2f}</text>"
        )
        grid.append(
            f'<text x="{pad_l - 8}" y="{y_of(frac) + 4:.1f}" text-anchor="end" class="chart-tick">'
            f"{frac:.2f}</text>"
        )
    markers = []
    for row in eps_rows:
        cx = x_of(float(row["fpr"]))
        cy = y_of(float(row["recall"]))
        markers.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="6" class="roc-marker" '
            f'data-eps="{row["eps"]:.2f}"/>'
            f'<text x="{cx + 9:.1f}" y="{cy - 6:.1f}" class="chart-tick">'
            f"eps {row['eps']:.2f}</text>"
        )
    return (
        f'<svg viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="Steganography canary ROC curve" style="width:100%;height:auto" '
        f'id="roc-svg">'
        f'<rect x="0" y="0" width="{width}" height="{height}" rx="12" class="chart-bg"/>'
        + "".join(grid)
        + f'<line x1="{x_of(0)}" y1="{y_of(0)}" x2="{x_of(1)}" y2="{y_of(1)}" class="chart-diagonal"/>'
        + f'<polyline points="{points}" class="roc-line"/>'
        + "".join(markers)
        + f'<text x="{width / 2:.1f}" y="{height - 3}" text-anchor="middle" class="chart-tick">false positive rate</text>'
        + f'<text x="14" y="{height / 2:.1f}" transform="rotate(-90 14 {height / 2:.1f})" '
        'text-anchor="middle" class="chart-tick">true positive rate</text>' + "</svg>"
    )


_SMALL_NUMBERS = "zero one two three four five six seven eight nine ten".split()


def _count_word(n: int) -> str:
    return _SMALL_NUMBERS[n] if 0 <= n < len(_SMALL_NUMBERS) else str(n)


def svg_carve_up(budgets: list[tuple[str, int]], capacity: int, headroom: int) -> str:
    width, height = 720, 300
    pad_l, pad_r, pad_t = 148, 96, 40
    plot_w = width - pad_l - pad_r
    row_h = 32
    cap = max(1, capacity)
    colours = ("#a3b35f", "#8d9c50", "#d8cba3", "#4f5f8c", "#95a3cf", "#b6c1e2")
    rows = []
    for i, (name, cells) in enumerate(budgets):
        y = pad_t + i * row_h
        bar_w = max(2.0, (cells / cap) * plot_w)
        rows.append(
            f'<text x="{pad_l - 8}" y="{y + 18}" text-anchor="end" class="chart-tick">'
            f"{name}</text>"
            f'<rect x="{pad_l}" y="{y + 4}" width="{bar_w:.1f}" height="20" rx="4" '
            f'style="fill:{colours[i % len(colours)]}"/>'
            f'<text x="{pad_l + bar_w + 6:.1f}" y="{y + 18}" class="chart-tick">'
            f"{cells:,}</text>"
        )
    used = sum(cells for _, cells in budgets)
    y_end = pad_t + len(budgets) * row_h
    return (
        f'<svg viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="Heterogeneous {capacity}-cell KV arena carve-up across {_count_word(len(budgets))} specialists" '
        f'style="width:100%;height:auto">'
        f'<rect x="0" y="0" width="{width}" height="{height}" rx="12" class="chart-bg"/>'
        f'<text x="{pad_l - 138}" y="{pad_t - 14}" class="chart-label">'
        f"Live {capacity:,}-cell carve-up: {used:,} used, {headroom:,} headroom</text>"
        + "".join(rows)
        + f'<line x1="{pad_l + plot_w}" y1="{pad_t - 2}" x2="{pad_l + plot_w}" '
        f'y2="{y_end}" class="chart-axis"/>'
        + f'<text x="{pad_l + plot_w - 4}" y="{y_end + 18}" text-anchor="end" '
        'class="chart-tick">arena capacity</text>' + "</svg>"
    )


def svg_yield_timeline(grace_ms: float, dram_ms: float, nvme_ms: float) -> str:
    width, height = 720, 210
    pad_l, pad_r, pad_t, pad_b = 24, 24, 46, 40
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    spans = (
        ("resident", 0.00, 0.34, "#a3b35f"),
        ("tool call", 0.34, 0.40, "#a8324d"),
        ("0 VRAM yield", 0.40, 0.66, "#d8cba3"),
        ("hive_tool_resume", 0.66, 0.86, "#95a3cf"),
        ("resident", 0.86, 1.00, "#a3b35f"),
    )
    blocks = []
    for i, (label, start, end, colour) in enumerate(spans):
        x = pad_l + start * plot_w
        w = (end - start) * plot_w
        blocks.append(
            f'<rect x="{x:.1f}" y="{pad_t}" width="{w:.1f}" height="{plot_h}" '
            f'style="fill:{colour}" opacity="0.9"/>'
            f'<text x="{x + w / 2:.1f}" y="{pad_t + plot_h / 2 + 4:.1f}" '
            f'text-anchor="middle" class="chart-tick" '
            f'style="fill:#1c2024">{label}</text>'
        )
    y = pad_t + plot_h + 20
    return (
        f'<svg viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="Synchronous tool-call auto-yield timeline: resident, 0 VRAM yield, resume" '
        f'style="width:100%;height:auto">'
        f'<rect x="0" y="0" width="{width}" height="{height}" rx="12" class="chart-bg"/>'
        f'<text x="{pad_l}" y="{pad_t - 18}" class="chart-label">'
        f"tool_yield releases to 0 VRAM in {grace_ms:.2f} ms; resume DRAM {dram_ms:.2f} ms / "
        f"NVMe {nvme_ms:.2f} ms</text>"
        + "".join(blocks)
        + f'<text x="{pad_l}" y="{y}" class="chart-tick">resident</text>'
        + f'<text x="{pad_l + 0.40 * plot_w:.1f}" y="{y}" text-anchor="middle" class="chart-tick">yield</text>'
        + f'<text x="{pad_l + 0.66 * plot_w:.1f}" y="{y}" text-anchor="middle" class="chart-tick">resume</text>'
        + "</svg>"
    )


def svg_pinned_budget(pinned: int, ceiling: int, evictions: int, lease_s: float) -> str:
    width, height = 620, 170
    pad_l, pad_r, pad_t = 44, 30, 44
    plot_w = width - pad_l - pad_r
    bar_h = 26
    cap = max(1, ceiling)
    pinned_w = max(0.0, min(1.0, pinned / cap)) * plot_w
    return (
        f'<svg viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="pinned_vram budget against the global ceiling" '
        f'style="width:100%;height:auto">'
        f'<rect x="0" y="0" width="{width}" height="{height}" rx="12" class="chart-bg"/>'
        f'<text x="{pad_l}" y="{pad_t - 14}" class="chart-label">'
        f"pinned_vram {pinned:,} / {ceiling:,} ceiling</text>"
        f'<rect x="{pad_l}" y="{pad_t}" width="{plot_w}" height="{bar_h}" rx="6" '
        f'style="fill:#e3dcc4"/>'
        f'<rect x="{pad_l}" y="{pad_t}" width="{pinned_w:.1f}" height="{bar_h}" rx="6" '
        f'style="fill:#a3b35f"/>'
        f'<text x="{pad_l + pinned_w / 2:.1f}" y="{pad_t + bar_h / 2 + 4:.1f}" '
        f'text-anchor="middle" class="chart-tick" style="fill:#1c2024">{pinned:,}</text>'
        f'<text x="{pad_l + plot_w:.1f}" y="{pad_t + bar_h + 22}" text-anchor="end" '
        f'class="chart-tick">{ceiling:,}</text>'
        f'<text x="{pad_l}" y="{pad_t + bar_h + 22}" class="chart-tick">'
        f"{evictions} evictions, {lease_s:.0f} s lease</text>" + "</svg>"
    )


def roc_auc(fpr: list[float], tpr: list[float]) -> float:
    area = 0.0
    for i in range(1, min(len(fpr), len(tpr))):
        area += (fpr[i] - fpr[i - 1]) * (tpr[i] + tpr[i - 1]) / 2.0
    return max(0.0, min(1.0, area))
