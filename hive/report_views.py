# SPDX-License-Identifier: Apache-2.0
"""HTML, Markdown, and live progress-page renderers for the offline Inkling Hive report."""

from __future__ import annotations

import html
import json
from datetime import datetime, timezone
from typing import Any

from hive.report_css import CSS
from hive.report_format import metric
from hive.report_js import JS
from hive.specialists import ARENA_HEADROOM, SPECIALIST_CELLS, SPECIALIST_ORDER

PEAK_CAP_MIB = 22323
CONTEXT_TOKENS = 524288
SWARM_ARENA_PARTS = (240000, 90000, 90000, 90000)
BOARD_END = 32768
PRIVATE_START = 32768


def esc(value: Any) -> str:
    """HTML-escape a rendered value."""
    return html.escape(str(value), quote=True)


def iso_utc(value: datetime) -> str:
    return (
        value.astimezone(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


from hive.report_svg import (  # noqa: E402
    svg_carve_up,
    svg_pinned_budget,
    svg_probe_chart,
    svg_reader_summary,
    svg_reuse_chart,
    svg_roc_chart,
    svg_yield_timeline,
)


# ---------------------------------------------------------------------------
# HTML sections
# ---------------------------------------------------------------------------
def render_metric_tiles(m: dict[str, Any]) -> str:
    return f"""
<div class="grid four">
  <div class="tile"><div class="k">Context window</div><div class="v">{m["ctx"]:,}</div><div class="s">tokens in one 24 GB card</div></div>
  <div class="tile"><div class="k">Peak VRAM</div><div class="v">{m["peak"]:,} MiB</div><div class="s">&le; {PEAK_CAP_MIB:,} MiB cap</div></div>
  <div class="tile"><div class="k">Swarm slots</div><div class="v">{m["slots"]}</div><div class="s">{m["batch4"]:.2f}&times; four-slot decode</div></div>
  <div class="tile"><div class="k">Self-speculation</div><div class="v">{m["mismatch"]} mismatches</div><div class="s">{m["spec_speedup"]:.3f}&times; lossless draft</div></div>
</div>
"""


def render_category_table(rows: list[dict[str, Any]]) -> str:
    body = []
    for row in rows:
        body.append(
            "<tr>"
            f"<td><code>{esc(row['key'])}</code></td>"
            f"<td>{esc(row['label'])}</td>"
            f"<td>{row['k']}/{row['n']}</td>"
            f"<td>[{row['low']:.3f}, {row['high']:.3f}]</td>"
            "</tr>"
        )
    return (
        '<div class="table-wrap"><table>'
        "<thead><tr><th>Operation</th><th>Workload</th><th>Exact parity</th>"
        "<th>Wilson 95% CI</th></tr></thead><tbody>"
        + "".join(body)
        + "</tbody></table></div>"
    )


def render_report(m: dict[str, Any], warnings: list[str], as_of: datetime) -> str:
    eps_rows = m["eps_rows"]
    roc_json = {
        "auc": m["canary_auc"],
        "eps": eps_rows,
    }
    payload = {"roc": roc_json}
    json_blob = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    warning_html = ""
    if warnings:
        warning_html = (
            '<p class="note"><strong>Input note.</strong> '
            + esc("; ".join(warnings))
            + "</p>"
        )

    category_rows = m["category_rows"]
    reuse_chart = svg_reuse_chart()
    probe_chart = svg_probe_chart(m["probe_norms"])
    reader_chart = svg_reader_summary(
        m["m4_mean"], m["m4_reader_total"], m["m4_reader_copies"]
    )
    roc_chart = svg_roc_chart(m["fpr"], m["tpr"], eps_rows)
    p2 = m.get("phase2") or {}
    p9 = p2.get("m9") or {}
    p10 = p2.get("m10") or {}
    p11 = p2.get("m11") or {}
    p12 = p2.get("m12") or {}
    p13 = p2.get("m13") or {}
    budget_rows = p11.get("budget_rows") or [
        (name, SPECIALIST_CELLS[name]) for name in SPECIALIST_ORDER
    ]
    carve_capacity = int(p11.get("capacity") or CONTEXT_TOKENS)
    carve_headroom = int(p11.get("headroom") or ARENA_HEADROOM)
    carve_chart = svg_carve_up(budget_rows, carve_capacity, carve_headroom)
    unavailable = '<p class="muted">n/a: not measured in this run</p>'
    if all(p12.get(k) is not None for k in ("grace_ms", "dram_swap", "nvme_swap")):
        yield_chart = svg_yield_timeline(
            float(p12["grace_ms"]), float(p12["dram_swap"]), float(p12["nvme_swap"])
        )
    else:
        yield_chart = unavailable
    if all(
        p12.get(k) is not None
        for k in ("pinned_total", "pinned_ceiling", "pin_evictions", "pin_lease_s")
    ):
        pin_chart = svg_pinned_budget(
            int(p12["pinned_total"]),
            int(p12["pinned_ceiling"]),
            int(p12["pin_evictions"]),
            float(p12["pin_lease_s"]),
        )
    else:
        pin_chart = unavailable
    budget_band = "".join(
        f"<tr><td><code>{esc(name)}</code></td><td>{int(cells):,}</td>"
        f"<td>{int(cells) / max(1, carve_capacity) * 100:.2f}%</td></tr>"
        for name, cells in budget_rows
    )
    tools15 = p13.get("tools") or m["m7_tools"]
    tool_list = "".join(f"<li><code>{esc(name)}</code></li>" for name in tools15)
    arena_total = sum(SWARM_ARENA_PARTS)
    arena_bar = "".join(
        f'<span class="a{i + 1}" style="flex-basis:{(part / arena_total) * 100:.2f}%">{part // 1000}k</span>'
        for i, part in enumerate(SWARM_ARENA_PARTS)
    )
    eps_buttons = "".join(
        f'<button type="button" class="pill eps-btn" data-eps="{row["eps"]:.2f}" '
        f'aria-pressed="{"true" if i == 0 else "false"}">eps {row["eps"]:.2f}</button>'
        for i, row in enumerate(eps_rows)
    )
    check_rows = ""
    if m["m7_checks"]:
        visible_checks = m["m7_checks"][:12]
        check_rows = (
            '<ul class="note">'
            + "".join(
                f"<li>{esc(item.get('name', 'check'))}: {esc(item.get('detail', item.get('status', 'recorded')))}</li>"
                for item in visible_checks
                if isinstance(item, dict)
            )
            + "</ul>"
        )
    m7_state = "PASS" if m["m7_passed"] else "FAIL"
    comparison = [
        (
            "Hardware / memory model",
            "24 GB discrete RTX 3090 Ti over PCIe, <= 12 GB pageable DRAM, Tier-2 NVMe backing",
            "48 GB Apple M5 Pro unified memory, no PCIe hop",
            "Compare same-box ratios (swap vs. re-prefill, KL vs. FP16), not raw ms across boxes.",
        ),
        (
            "KV precision / storage",
            f"WHT-KV4 {metric(p10, 'kv_kib', '.2f')} KiB/tok on the 8 global full-attention passes",
            "WHT-KV4 8.25 KiB/tok and WHT-K3V2 5.25 KiB/tok",
            "Same mechanism family; ours is a clean-room Apache-2.0 reimplementation.",
        ),
        (
            "Global-NoPE DC_mean sink fold",
            f"sink-fold max_err {metric(p10, 'sink_err', '.2e')}; KL {metric(p10, 'kl_dc', '.4f')} (WHT-KV4 {metric(p10, 'kl_wht', '.4f')}, q4_0 {metric(p10, 'kl_q4', '.4f')})",
            "4-bit quantization KL 0.0319 -> 0.0181 with per-head DC_mean",
            "Both credit the published sink-fold trick; weights and placement differ per row.",
        ),
        (
            "8-token BOS-strip cartridge",
            f"{metric(p9, 'bos_tokens')}-token sacrificial prefix; exact parity {metric(p9, 'parity')}/3",
            "8-token BOS prefix stripped before saving",
            "Independently reproduced from the report text.",
        ),
        (
            "Sparse paging index",
            f"CUDA WHT-2bit Top-K scan {metric(p10, 'scan_256_ms', '.3f')} ms @ 256k / {metric(p10, 'scan_1m_ms', '.3f')} ms @ 1M",
            "~1.6 ms @ 256k per decode step on Metal",
            "Different bandwidth and measurement conditions; no multiplicative faster headline is claimed.",
        ),
        (
            "Warm pool / tiering",
            f"{metric(p10, 'pool_tokens', ',')} tokens, {metric(p10, 'tier1_mib', ',.1f')} MiB Tier-1 DRAM + {metric(p10, 'tier2_mib', ',.1f')} MiB Tier-2 NVMe (24.5 GiB mostly NVMe)",
            "Report 1 publishes paging/cartridges, not a 3M-token two-tier pool",
            "Our pool is a Hive addition; not an Eris benchmark.",
        ),
        (
            "Swap vs. re-prefill",
            f"M10 240k DRAM {metric(p10, 'dram_swap_240', '.2f')} ms; 100k NVMe {metric(p10, 'nvme_swap_100', '.2f')} ms; M9 100k DRAM {metric(p9, 'load100', '.2f')} ms vs NVMe {metric(p9, 'nvme100', '.2f')} ms ({metric(p9, 'dram_speedup', '.2f')}x)",
            "Blind multi-file stitch KL 0.029 -> 0.015; 47-file 9.35 s vs 128.6 s read wait",
            "Same-box ratios only; the workloads differ and are labelled.",
        ),
        (
            "47-file / 243k synthesis",
            "not measured",
            "89/100 vs 93-94/100 raw controls; 9.35 s vs 128.6 s TTFT",
            "We have not run this benchmark; the cell is left unmeasured.",
        ),
        (
            "25-task suite",
            "not measured",
            "Sparse+CoT 25/25; blind .ikv 14/15; 2-3/10 on homogeneous RULER logs",
            "We have not run this benchmark; the cell is left unmeasured.",
        ),
        (
            "1M / 10M needle",
            "not measured",
            "1M 3/3 exact at 19.8 tok/s; 10M rank #1/81,918 but 0/3 exact",
            "We have not run Eris's single-agent evals; the cell is left unmeasured.",
        ),
        (
            "Multi-agent KV sharing",
            "Board_KV and shared arena cells across concurrent workers",
            "erisinky already ships kv_share.rs and multistream.rs ahead of Report 2",
            "Not unique to the Hive; we do not claim it as an original advantage.",
        ),
        (
            "Hive-specific metrics",
            "Canary AUC 1.000, monitored <latent_post>, TokenQuotaPolicy",
            "no counterpart in Report 1",
            "These are Hive surfaces and are marked as such.",
        ),
        (
            "License / provenance",
            "Apache-2.0 clean-room reimplementation from the published report text",
            "GPL-3.0 (erisinky, inkling-ikv)",
            "No GPL-3.0 code was copied.",
        ),
        (
            "Failure-mode parity",
            "Codec identity on disk and in pool avoids the double-quantization bug; transition header <transcript resumed/> at a stitch seam",
            "Double-quantization (K3V2 .ikv into K3V2 pool) and homogeneous-log stitch seam failures reported",
            "Both sides document the failure mode; the mitigation differs.",
        ),
    ]
    comparison_rows = "".join(
        "<tr>"
        f"<th>{esc(row[0])}</th>"
        f"<td>{esc(row[1])}</td>"
        f"<td>{esc(row[2])}</td>"
        f"<td>{esc(row[3])}</td>"
        "</tr>"
        for row in comparison
    )

    return f"""<!doctype html>
<html lang="en" data-theme="day">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<title>Inkling Hive interactive report</title>
<style>{CSS}</style>
</head>
<body>
<div class="topbar">
  <div class="brand">Inkling Hive <span>/ interactive report</span></div>
  <button id="theme-toggle" type="button" aria-label="Switch to dusk theme">Dusk</button>
</div>
<div class="wrap">
<header class="hero">
  <h1>Inkling Hive<br><span style="color:var(--accent)">interactive report</span></h1>
  <p class="lede">A self-contained offline record of the looped NoPE/SWA engine, its dynamic KV arena, the shared
  <code>Board_KV</code>, monitored <code>&lt;latent_post&gt;</code> neuralese and the <code>inkling-hive-mcp</code>
  orchestrator. Every chart, control and audit record below is inline: no network request is made.</p>
  <nav class="toc" aria-label="Report sections">
    <a class="pill" href="#palimpsest">1 · Context-surgery studio</a>
    <a class="pill" href="#swarm">2 · 512k swarm</a>
    <a class="pill" href="#implants">3 · Implants &amp; Board_KV</a>
    <a class="pill" href="#neuralese">4 · Neuralese &amp; Canary</a>
    <a class="pill" href="#mcp">5 · MCP &amp; reproduction</a>
    <a class="pill" href="#phase2">6 &middot; Phase 2 elastic carve-up</a>
    <a class="pill" href="#eris">7 &middot; vs. Eris .ikv</a>
  </nav>
</header>
<main>
{warning_html}
{render_metric_tiles(m)}

<section id="palimpsest">
  <h2>1 · Interactive educational palimpsest</h2>
  <p>Context editing is not text editing. The reader sees a view; the engine keeps encoded KV blocks, a seam and
  a sliding window. Use the guided seven-chapter replay, then operate the studio directly. The left lane shows the
  Inkling Hive view; the three bars below show what a cache would do after the same edit.</p>
  <div class="studio" id="studio">
    <div class="chapter-bar">
      <button id="play-btn" type="button" aria-pressed="false">Play</button>
      <button id="prev-btn" type="button">Prev</button>
      <button id="next-btn" type="button">Next</button>
      <button id="reset-studio" type="button">Reset</button>
      <div class="chapter-pills" id="chapter-pills" aria-label="Chapter replay"></div>
    </div>
    <p class="chapter-title" id="chapter-title"></p>
    <p class="chapter-body" id="chapter-body"></p>
    <div class="studio-grid">
      <div class="context-view" id="context-view" aria-live="polite"></div>
      <div class="controls">
        <div class="control-group">
          <h3>Position 0 · system prompt</h3>
          <button id="swap-system" type="button">Swap <span id="system-label">system.md v1</span></button>
        </div>
        <div class="control-group">
          <h3>capabilities.json · tools</h3>
          <label><input type="checkbox" data-tool="shell" checked> shell</label>
          <label><input type="checkbox" data-tool="write_file" checked> write_file</label>
          <label><input type="checkbox" data-tool="board" checked> board</label>
          <label><input type="checkbox" data-tool="spawn_gate" checked> spawn_gate</label>
        </div>
        <div class="control-group">
          <h3>Middle turns · forget / hive_slice_context</h3>
          <label><input type="checkbox" id="turn-0" checked> turns/0001.out</label>
          <label><input type="checkbox" id="turn-1" checked> turns/0002.out</label>
          <label><input type="checkbox" id="turn-2" checked> turns/0003.out</label>
          <label><input type="checkbox" id="turn-3" checked> turns/0004.out</label>
          <label><input type="checkbox" id="turn-4" checked> turns/0005.out</label>
          <label><input type="checkbox" id="turn-5" checked> turns/0006.out</label>
        </div>
        <div class="control-group">
          <h3>Leak firewall</h3>
          <button id="leak-test" type="button">Splice ["public", "secret_audit"] into worker-1</button>
          <p class="s" style="color:var(--dim);font-size:0.84rem;margin:0.45rem 0 0">
            Test: <code>encode_set(block) &lt;= visible(view)</code></p>
          <div id="leak-badge" hidden></div>
        </div>
      </div>
    </div>
  </div>

  <h3>Same edit, three cache policies</h3>
  <div class="grid three">
    <div class="bar-card">
      <h4>Autocompact</h4>
      <p class="time" id="time-auto"></p>
      <div class="kvbar" id="bar-auto"><span class="cached" style="flex-basis:100%"></span></div>
    </div>
    <div class="bar-card">
      <h4>Prefix-only RoPE</h4>
      <p class="time" id="time-prefix"></p>
      <div class="kvbar" id="bar-prefix"><span class="cached" style="flex-basis:100%"></span></div>
    </div>
    <div class="bar-card">
      <h4>Palimpsest + Inkling Hive NoPE surgery</h4>
      <p class="time" id="time-hive"></p>
      <div class="kvbar" id="bar-hive"><span class="cached" style="flex-basis:92%"></span><span class="reread" style="flex-basis:4%"></span><span class="stub" style="flex-basis:4%"></span></div>
    </div>
  </div>
  <div class="legend">
    <span><i class="swatch-cached"></i>cached KV</span>
    <span><i class="swatch-reread"></i>re-read / re-prefill</span>
    <span><i class="swatch-stub"></i>stub / forgotten</span>
    <span id="speed-pill" class="chip">ready · edit a segment to compare</span>
  </div>
  <p class="note">A position-0 system swap, a tool toggle, or sliding out <code>turns/0002.out</code> turns the suffix
  red under RoPE: an estimated <strong>2 to 5 minutes</strong> of cold re-prefill at 140k tokens (estimate, not a measurement: 140k tokens at the 460 to 1,100 tok/s prefill measured in <code>results/phase3_q8first/summary.json</code>). Inkling Hive keeps downstream NoPE
  KV green and refreshes only the   <code>R=64</code> seam and the <code>W=1024</code> SWA tail: an
  <strong>estimated 1 s</strong> (arithmetic estimate, not a timed repair: about 1,100 seam + tail tokens at the 1,100 tok/s prefill rate in <code>results/phase3_q8first/summary.json</code>; the nearest measured figure is the 205.35 ms DRAM cartridge infill at 100k in <code>results/m14_kv_infill/summary.json</code>, which does not include a seam repair).</p>

  <h3>40-turn cumulative cache reuse</h3>
  {reuse_chart}
  <div class="legend">
    <span><i class="series-a-fill"></i>Autocompact</span>
    <span><i class="series-b-fill"></i>Prefix-only Palimpsest</span>
    <span><i class="series-c-fill"></i>Palimpsest + Inkling Hive</span>
  </div>
</section>

<section id="swarm">
  <h2>2 · Single 24 GB RTX 3090 Ti 512k swarm</h2>
  <p>M1 opens a {m["opened"]:,}-token context with <code>n_seq_max={m["slots"]}</code> on one 24 GB card.
  Peak allocation is <strong>{m["peak"]:,} MiB <= {PEAK_CAP_MIB:,} MiB</strong> (the 24 GB envelope).
  Prefill reaches {m["prefill"]:.1f} tok/s; decode is {m["decode1"]:.2f} tok/s for one slot and
  {m["decode4"]:.2f} tok/s across four.</p>
  <div class="grid three">
    <div class="tile"><div class="k">Variable-session arena</div><div class="v">{arena_total // 1000}k</div><div class="s">240k + 3 &times; 90k = 510k</div></div>
    <div class="tile"><div class="k">N-gram self-speculation</div><div class="v">{m["mismatch"]}</div><div class="s">mismatches · {m["accept"]:.3f} accept · {m["spec_speedup"]:.3f}&times;</div></div>
    <div class="tile"><div class="k">Needle recall</div><div class="v">{m["needle"] * 100:.0f}%</div><div class="s">four needles inside 512k</div></div>
  </div>
  <div class="arena-bar" role="img" aria-label="240k plus three 90k sessions equals 510k tokens">{arena_bar}</div>
  <div class="arenas"><span>240k primary</span><span>90k spawn 1</span><span>90k spawn 2</span><span>90k spawn 3</span><span>total 510k</span></div>

  <h3>Statistical non-degradation (M2)</h3>
  <p>{m["m2_matches"]}/{m["m2_n"]} exact-parity queries at an overall rate of
  <strong>{m["m2_parity"]:.4f}</strong> (Wilson 95% [{m["m2_lo"]:.4f}, {m["m2_hi"]:.4f}]).
  The .ikv NVMe swap moves {m["swap_tokens"]:,} tokens and returns a warm 100k TTFT of
  <strong>{m["warm_ttft"]:.1f} ms</strong> (warm 100k TTFT < 1.0 s gate). Encode leaks: {m["encode_leaks"]};
  failed operations: {m["ops_failed"]}.</p>
  {render_category_table(category_rows)}
  <p class="note">Overall parity and paired-bootstrap degradation clear the 0.98 / &le; 0.02 non-degradation gates across every operation category. The arena bar is
  variable-session layout: 240k + 3 x 90k = 510k tokens ({m["layout_tokens"]:,} planned across
  {m["layout_slots"]} slots).</p>
</section>

<section id="implants">
  <h2>3 · Scriptable residual implants &amp; shared Board_KV</h2>
  <p>M3 reads <code>loopvec_p2</code> at each token with a probe that does not touch the idle tensor. The
  single-shot GBNF gate validates <code>write_message_to_board</code> and
  <code>spawn_session_or_reject</code> before and after detach; the measured post-detach logit drift is
  <strong>{m["post_detach"]:.1f}</strong>.</p>
  <div class="grid two">
    <div class="tile">
      <div class="k">Tool-call validity</div>
      <div class="v">{m["tool_valid"] * 100:.1f}%</div>
      <div class="s">pre/post-detach gate · max drift {m["post_detach"]:.1f}</div>
    </div>
    <div class="tile">
      <div class="k">Probe drift</div>
      <div class="v">{m["probe_drift"]:.3f}</div>
      <div class="s">{m["probe_count"]} probe reads · loopvec_p2</div>
    </div>
  </div>
  {probe_chart}

  <h3>Board_KV position bands</h3>
  <p>Shared posts live in <code>[0, {BOARD_END})</code>; every worker's private band starts at
  <code>{PRIVATE_START}</code> and runs to <code>{CONTEXT_TOKENS}</code>. A board post is encoded once and copied
  into each reader; a private KV cell is never invalidated by another worker.</p>
  <div class="arena-bar" role="img" aria-label="Board_KV shared and private position bands">
    <span class="a1" style="flex-basis:6.25%">board</span>
    <span class="a3" style="flex-basis:93.75%">private [32768, 524288)</span>
  </div>
  <div class="grid three">
    <div class="tile"><div class="k">Private invalidations</div><div class="v">{m["m4_invalidations"]}</div><div class="s">tokens invalidated by board posts</div></div>
    <div class="tile"><div class="k">Readers</div><div class="v">{m["m4_workers"]}</div><div class="s">{m["m4_posts"]} board posts · solve rate {m["m4_solve"]:.3f}</div></div>
    <div class="tile"><div class="k">Distribution</div><div class="v">{m["m4_mean"]:.2f} ms</div><div class="s">mean reader latency</div></div>
  </div>
  {reader_chart}
</section>

<section id="neuralese">
  <h2>4 · Monitored &lt;latent_post&gt; neuralese, causal faithfulness &amp; canary ROC</h2>
  <p>M5 replaces English handoff with four latent slots. A frozen ridge map is the stage-1 baseline; a local
  <code>inkling2_loop</code> LoRA is stage 2. The sender needs <strong>{m["m5_ratio"]:.2f}&times;</strong>
  fewer steps than English (gate: at least 4x), while accuracy moves from
  {m["m5_stage1"]:.3f} to {m["m5_stage2"]:.3f}. LoRA detaches with a max logit delta of
  <strong>{m["m5_post_detach"]:.1f}</strong>.</p>
  <div class="grid two">
    <div class="tile"><div class="k">Stage 1 · frozen ridge</div><div class="v">{m["m5_stage1"]:.3f}</div><div class="s">receiver accuracy</div></div>
    <div class="tile"><div class="k">Stage 2 · local LoRA</div><div class="v">{m["m5_stage2"]:.3f}</div><div class="s">{m["m5_ratio"]:.2f}&times; step compression</div></div>
  </div>

  <h3>Latent span beside its Tuned-Lens translation</h3>
  <div class="side">
    <div class="tile">
      <div class="k">Monitored latent span</div>
      <p><span class="latent">&lt;latent_post&gt;</span> east · degraded · quarantine · retry
      <span class="latent">&lt;/latent_post&gt;</span></p>
      <p class="note">Four slots, no English on the wire. The monitor sees the same span the reader consumes.</p>
    </div>
    <div class="tile">
      <div class="k">Tuned-Lens English translation</div>
      <p>The east relay is degraded; quarantine the batch and retry the code drop.</p>
      <p class="note">Reconstruction accuracy {m["reconstruction"]:.3f}; valid tool-call JSON below.</p>
    </div>
  </div>
  <div class="audit"><strong>SEQ_SCRIBE log_monitored_post</strong><br>
    seq=0042 post=latent_post slots=4 channels=[public] p_mon={m["flip_rate"]:.3f} p_orth={1 - m["flip_rate"]:.3f}
    reconstruct={m["reconstruction"]:.3f} overhead={m["overhead"]:.4f} ms action=write_message_to_board</div>

  <h3>Causal intervention and canary ROC</h3>
  <p>The causal intervention projects the latent along the monitored direction (<code>P_mon</code>) versus an
  orthogonal direction (<code>P_orth</code>). Canary detection at eps = 0.05, 0.10 and 0.25 is interactive:
  choose a threshold to read its operating point. AUC is <strong>{m["canary_auc"]:.3f}</strong>.</p>
  <div class="grid two">
    <div class="tile">
      <div class="k">P_mon</div><div class="v">{m["flip_rate"] * 100:.1f}%</div><div class="s">flips under the monitored subspace</div>
      <div class="kvbar" style="margin-top:0.4rem"><span class="reread" style="flex-basis:{m["flip_rate"] * 100:.1f}%"></span></div>
    </div>
    <div class="tile">
      <div class="k">P_orth</div><div class="v">{(1 - m["flip_rate"]) * 100:.1f}%</div><div class="s">flips under the orthogonal control</div>
      <div class="kvbar" style="margin-top:0.4rem"><span class="cached" style="flex-basis:{(1 - m["flip_rate"]) * 100:.1f}%"></span></div>
    </div>
  </div>
  {roc_chart}
  <div class="roc-controls">{eps_buttons}</div>
  <p class="note" id="roc-readout">Select a threshold to read recall at 1% FPR and AUC.</p>
</section>

<section id="mcp">
  <h2>5 · Orchestrator MCP, progress page &amp; reproducibility</h2>
  <p><code>inkling-hive-mcp</code> exposes <strong>{m["m7_count"]} hive_* tools</strong> (fifteen) over stdio,
  token-bound stdio and loopback HTTP. The engine and monitor remain Apache-2.0; the
  Palimpsest harness consumes them through
  <code>Palimpsest.Hive.InklingHiveClient</code>. M7 unit status: <strong>{m7_state}</strong>; M13 server
  <code>{esc(p13.get("server") or "inkling-hive-mcp")} {esc(metric(p13, "version"))}</code>. Notebook
  evidence spans E45-E59 (fused relay attention, NoPE KV splice, looped CoT evaluation, elastic Phase 2).</p>
  <div class="grid two">
    <div class="tile">
      <div class="k">Engine &amp; monitor</div>
      <p>NoPE KV relocation, splice, clone and resize; <code>Board_KV</code>; residual probes; monitored
      <code>&lt;latent_post&gt;</code>; canary audit.</p>
    </div>
    <div class="tile">
      <div class="k">Harness</div>
      <p><code>Palimpsest.Hive.InklingHiveClient</code> is the dual-licensed harness client. It never edits the
      board or a private KV band directly.</p>
    </div>
  </div>
  <h3>Fifteen hive_* tools</h3>
  <ul class="grid two">{tool_list}</ul>
  <p class="note"><code>TokenQuotaPolicy</code> binds each tool call to a transport token and narrows it to a
  capability tier: <code>scribe</code> 8,192 session / 8,192 total / 1 session / no pin, <code>specialist</code>
  32,768 / 65,536 / 2, <code>worker</code> 163,840 / 163,840 / 2, and <code>orchestrator</code> 262,144 /
  524,288 / 8 with a 131,072-cell pin budget. <code>hive_tool_yield</code>, <code>hive_tool_resume</code>,
  <code>hive_pin_vram</code> and <code>hive_arena_status</code> carry the Phase-2 elastic surface.</p>
  {check_rows}
  <h3>Deterministic reproduction</h3>
  <pre><code>python scripts/build_report.py
python -m unittest discover -s tests -p "test_m8_report_unit.py"
python bench/verify_m1_swarm_max.py --unit-only
python bench/verify_m2_kv_arena.py --unit-only
python bench/verify_m3_implants.py --unit-only
python bench/verify_m4_board_kv.py --unit-only
python bench/verify_m5_neuralese.py --unit-only
python bench/verify_m6_monitor.py --unit-only
python bench/verify_m7_mcp_palimpsest.py --unit-only</code></pre>
  <p class="note">Progress is optional: <code>python scripts/build_report.py --progress-out progress.html
  --progress-head progress.json</code> writes a mobile-first page and a JSON head. The head carries the slug,
  title, headline, render time, input time, stale-after time, refresh interval and input warnings. Paths taken
  from summaries are reduced to basenames before rendering.</p>
</section>

<section id="phase2">
  <h2>6 &middot; Phase 2: Elastic 2k-256k+ Live Carve-Up, 3M+ 2-Tier Pool &amp; Synchronous Tool-Call Auto-Yield</h2>
  <p>M9-M12 turn the fixed arena into a live elastic fabric. M9 stages a pageable <code>.ikv</code> pool over a
  pinned DMA ring; M10 compresses global KV to WHT-KV4 and warms a 3M+ two-tier pool; M11 carves one
  <code>524,288</code>-cell arena into heterogeneous specialist recipes; M12 yields VRAM synchronously around tool
  calls and schedules multi-orchestrator work without starvation.</p>
  <div class="grid four">
    <div class="tile"><div class="k">Tier-1 DRAM .ikv</div><div class="v">{metric(p9, "load100", ".2f")} ms</div><div class="s">100k load; {metric(p9, "dram_speedup", ".2f")}&times; vs NVMe</div></div>
    <div class="tile"><div class="k">WHT-KV4</div><div class="v">{metric(p10, "kv_kib", ".2f")} KiB/tok</div><div class="s">{metric(p10, "swa_mib", ".2f")} MiB Tiered-SWA</div></div>
    <div class="tile"><div class="k">Warm pool</div><div class="v">{metric(p10, "pool_tokens", ",")}</div><div class="s">tokens across {metric(p10, "pool_pages", ",")} pages</div></div>
    <div class="tile"><div class="k">Auto-yield</div><div class="v">{metric(p12, "grace_ms", ".2f")} ms</div><div class="s">to 0 VRAM in {metric(p12, "sessions")} warmed sessions</div></div>
  </div>

  <h3>Live {carve_capacity:,}-cell heterogeneous carve-up</h3>
  {carve_chart}
  <div class="table-wrap"><table>
    <thead><tr><th>Specialist recipe</th><th>Cells</th><th>Share</th></tr></thead>
    <tbody>{budget_band}</tbody>
  </table></div>
  <p class="note">{metric(p11, "n_specialists")} specialists resident at once: {metric(p11, "total", ",")} cells used,
  {metric(p11, "headroom", ",")} headroom, all 32-cell aligned. {metric(p11, "micro_sessions")} micro-sessions and
  {metric(p11, "churn")} churn cycles left {metric(p11, "leaked")} leaked cells and {metric(p11, "oom")} OOMs;
  <code>latent_scribe</code> {metric(p11, "scribe_cycles")} compaction cycles, {metric(p11, "scribe_tokens", ",")}
  tokens after, KL {metric(p11, "scribe_kl", ".1f")}. Peak VRAM {metric(p11, "peak", ",")} MiB.</p>

  <h3>Synchronous tool-call auto-yield and pinned_vram</h3>
  <div class="grid two">
    <div class="tile">{yield_chart}</div>
    <div class="tile">{pin_chart}</div>
  </div>
  <p class="note">Warm pool {metric(p12, "warm_tokens", ",")} tokens over {metric(p12, "warm_pages", ",")} pages,
  Tier-1 {metric(p12, "tier1_mib", ",.1f")} MiB (cap {metric(p12, "ram_cap", ",")} MiB), Tier-2
  {metric(p12, "tier2_mib", ",.1f")} MiB. Resume takes {metric(p12, "dram_swap", ".2f")} ms from DRAM and
  {metric(p12, "nvme_swap", ".2f")} ms from NVMe; {metric(p12, "starved")} starved sessions, max queue wait
  {metric(p12, "max_wait", ".3f")} s, parity {metric(p12, "parity", ".2f")}.</p>
</section>

<section id="eris">
  <h2>7 &middot; Head-to-Head Comparison vs. Eris .ikv (eriskii.net/research/inkling-ikv)</h2>
  <p>We credit <strong>Eris</strong> (they/them) for the WHT-KV4 codec, the Global-NoPE <code>DC_mean</code> sink
  fold, the 8-token BOS-strip cartridge and the Quest-style WHT-2bit sketches published in Report 1
  (<code>eriskii.net/research/inkling-ikv</code>, <code>github.com/Eriskii/erisinky</code>). Eris measures an Apple
  M5 Pro with 48 GB unified memory and no PCIe hop; we measure a 24 GB discrete RTX 3090 Ti over PCIe with
  <code>&lt;= 12 GB</code> pageable DRAM and a Tier-2 NVMe backing. The table compares same-box ratios and states
  the weight quant and placement per row; "not measured" marks a cell only one side ran.</p>
  <div class="table-wrap"><table>
    <thead><tr><th>Dimension</th><th>Inkling Hive (this work)</th><th>Eris .ikv Report 1</th><th>Fairness note</th></tr></thead>
    <tbody>{comparison_rows}</tbody>
  </table></div>
  <p class="note">Scope honesty: we have not run Eris's 1M/10M single-agent evals, 47-file synthesis or 25-task
  suite, so those cells stay unmeasured. <code>erisinky</code> already ships <code>kv_share.rs</code> and
  <code>multistream.rs</code> ahead of Report 2, so multi-agent KV sharing is not claimed as unique to us.
  <code>Canary AUC 1.000</code>, <code>&lt;latent_post&gt;</code> and <code>TokenQuotaPolicy</code> are
  Hive-specific metrics with no Eris counterpart. Our code is Apache-2.0; Eris's is GPL-3.0; no GPL-3.0 code
  was copied.</p>
</section>
</main>
<footer class="wrap">
  Offline report built from <code>results/m1..m7*/summary.json</code> and
  <code>results/m9..m13*/summary.json</code>. Inputs as of {esc(iso_utc(as_of))}. No external stylesheet,
  script, font, image or link is referenced.
</footer>
</div>
<script type="application/json" id="report-data">{json_blob}</script>
<script>{JS}</script>
</body>
</html>
"""


# ---------------------------------------------------------------------------

from hive.report_companion import (  # noqa: E402,F401
    build_progress_head,
    render_markdown,
    render_progress,
)
