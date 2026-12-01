# SPDX-License-Identifier: Apache-2.0
"""Markdown companion and live progress-page renderers for the offline Inkling Hive report."""

from __future__ import annotations

import html
from datetime import datetime, timedelta, timezone
from typing import Any

from hive.report_css import PROGRESS_CSS
from hive.report_format import metric
from hive.report_js import PROGRESS_JS
from hive.specialists import SPECIALIST_CELLS, SPECIALIST_ORDER

PEAK_CAP_MIB = 22323
CONTEXT_TOKENS = 524288
BOARD_END = 32768
PRIVATE_START = 32768


def esc(value: Any) -> str:
    return html.escape(str(value), quote=True)


def iso_utc(value: datetime) -> str:
    return (
        value.astimezone(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


# Markdown companion
# ---------------------------------------------------------------------------
def render_markdown(m: dict[str, Any], warnings: list[str], as_of: datetime) -> str:
    rows = "\n".join(
        f"| {row['key']} | {row['label']} | {row['k']}/{row['n']} | [{row['low']:.3f}, {row['high']:.3f}] |"
        for row in m["category_rows"]
    )
    warning_block = ""
    if warnings:
        warning_block = "\n**Input note.** " + "; ".join(warnings) + "\n"
    p2 = m.get("phase2") or {}
    p9 = p2.get("m9") or {}
    p10 = p2.get("m10") or {}
    p11 = p2.get("m11") or {}
    p12 = p2.get("m12") or {}
    budget_rows = p11.get("budget_rows") or [
        (name, SPECIALIST_CELLS[name]) for name in SPECIALIST_ORDER
    ]
    budget_md = "\n".join(
        f"| `{name}` | {int(cells):,} |" for name, cells in budget_rows
    )
    comparison_rows = [
        (
            "Hardware",
            "24 GB RTX 3090 Ti over PCIe, <= 12 GB pageable DRAM, Tier-2 NVMe",
            "48 GB Apple M5 Pro unified memory, no PCIe hop",
            "same-box ratios only",
        ),
        (
            "KV precision",
            f"WHT-KV4 {metric(p10, 'kv_kib', '.2f')} KiB/tok",
            "WHT-KV4 8.25 KiB/tok, WHT-K3V2 5.25 KiB/tok",
            "clean-room Apache-2.0",
        ),
        (
            "DC_mean sink fold",
            f"max_err {metric(p10, 'sink_err', '.2e')}",
            "4-bit KL 0.0319 -> 0.0181",
            "both credit the published trick",
        ),
        (
            "BOS strip",
            f"{metric(p9, 'bos_tokens')} tokens, parity {metric(p9, 'parity')}/3",
            "8-token prefix stripped",
            "independently reproduced",
        ),
        (
            "Sparse scan",
            f"CUDA {metric(p10, 'scan_256_ms', '.3f')} ms @ 256k / {metric(p10, 'scan_1m_ms', '.3f')} ms @ 1M",
            "~1.6 ms @ 256k per step on Metal",
            "different bandwidth; no faster headline",
        ),
        (
            "Warm pool",
            f"{metric(p10, 'pool_tokens', ',')} tokens, two tiers",
            "no 3M-token pool published",
            "Hive addition, not an Eris benchmark",
        ),
        (
            "Swap vs. re-prefill",
            f"M10 240k DRAM {metric(p10, 'dram_swap_240', '.2f')} ms; 100k NVMe {metric(p10, 'nvme_swap_100', '.2f')} ms",
            "stitch KL 0.029 -> 0.015; 9.35 s vs 128.6 s read wait",
            "workloads differ and are labelled",
        ),
        (
            "47-file synthesis",
            "not measured",
            "89/100 vs 93-94/100 raw",
            "not run by us",
        ),
        (
            "25-task suite",
            "not measured",
            "Sparse+CoT 25/25; blind .ikv 14/15",
            "not run by us",
        ),
        (
            "1M / 10M needle",
            "not measured",
            "1M 3/3; 10M rank #1 but 0/3 exact",
            "not run by us",
        ),
        (
            "Multi-agent KV sharing",
            "Board_KV and shared arena cells",
            "erisinky ships kv_share.rs and multistream.rs",
            "not unique to the Hive",
        ),
        (
            "Hive-specific metrics",
            "Canary AUC 1.000, <latent_post>, TokenQuotaPolicy",
            "no counterpart",
            "marked Hive-specific",
        ),
        ("License", "Apache-2.0 clean-room", "GPL-3.0", "no GPL-3.0 code copied"),
        (
            "Failure modes",
            "codec identity on disk and in pool; <transcript resumed/> seam header",
            "double-quantization and homogeneous-log stitch failures",
            "mitigation differs",
        ),
    ]
    comparison_md = "\n".join(
        f"| {row[0]} | {row[1]} | {row[2]} | {row[3]} |" for row in comparison_rows
    )
    return f"""# Inkling Hive interactive report

Offline companion to `docs/report/inkling-hive-report.html`. Inputs as of {iso_utc(as_of)}.
{warning_block}
## 1. Interactive context-surgery studio

The HTML report carries a seven-chapter guided replay (Play, Pause, Prev, Next and chapter pills) and a live
context-surgery studio. The reader can swap `system.md` v1/v2 at position 0, toggle `capabilities.json` tools
(`shell`, `write_file`, `board`, `spawn_gate`), slide `turns/0001..0006` in and out with `forget` /
`hive_slice_context`, and splice a `["public", "secret_audit"]` block into `worker-1`.

The leak firewall enforces `encode_set(block) <= visible(view)`. A violation becomes
`HiveLeakException` / `leak_invariant_violation` before any KV write: **0 cells touched**.

Three cache policies are compared side by side:

| policy | after a position-0 or middle-turn edit |
| --- | --- |
| Autocompact | full re-read; an estimated 2 to 5 minutes of cold re-prefill at 140k tokens (estimate: 140k tokens at the 460 to 1,100 tok/s prefill measured in `results/phase3_q8first/summary.json`) |
| Prefix-only RoPE | untouched head cached, suffix red, same estimated 2 to 5 minutes |
| Palimpsest + Inkling Hive NoPE | downstream KV cached; only `R=64` seam + `W=1024` SWA tail refreshed, estimated about 1 s (arithmetic estimate: 64 + 1024 tokens at 1,100 tok/s prefill; not a timed repair) |

A 40-turn cumulative cache-reuse SVG chart shows edits at turns 12, 24 and 33.

## 2. 512k swarm and statistical non-degradation

- Context: **{m["ctx"]:,}** tokens (`n_ctx_opened={m["opened"]:,}`), {m["slots"]} slots.
- Peak VRAM: **{m["peak"]:,} MiB** against the **{PEAK_CAP_MIB:,} MiB** cap.
- Variable-session arena: **240k + 3 x 90k = 510k** tokens across {m["layout_slots"]} slots.
- Prefill {m["prefill"]:.2f} tok/s; decode {m["decode1"]:.2f} tok/s (1 slot) and {m["decode4"]:.2f} tok/s (4 slots, {m["batch4"]:.2f}x).
- Lossless n-gram self-speculation: **{m["mismatch"]} mismatches**, {m["spec_speedup"]:.4f}x, accept rate {m["accept"]:.4f}.
- .ikv NVMe swap: {m["swap_tokens"]:,} tokens, warm 100k TTFT **{m["warm_ttft"]:.1f} ms** (< 1.0 s).
- M2 exact parity: {m["m2_matches"]}/{m["m2_n"]} = **{m["m2_parity"]:.4f}** (Wilson 95% [{m["m2_lo"]:.4f}, {m["m2_hi"]:.4f}]).

| operation | workload | exact parity | Wilson 95% CI |
| --- | --- | --- | --- |
{rows}

## 3. Residual implants and Board_KV

- `loopvec_p2` probes: {m["probe_count"]} reads, max logit drift {m["probe_drift"]:.4f}.
- GBNF single-shot gate for `write_message_to_board` and `spawn_session_or_reject`: valid rate
  **{m["tool_valid"] * 100:.1f}%**, pre/post-detach drift **{m["post_detach"]:.1f}**.
- Shared `Board_KV` band `[0, {BOARD_END})`, private bands `[{PRIVATE_START}, {CONTEXT_TOKENS})`.
- Private KV invalidations from board posts: **{m["m4_invalidations"]}**.
- Reader distribution mean **{m["m4_mean"]:.2f} ms** (per-reader samples not recorded), {m["m4_workers"]} workers and
  {m["m4_posts"]} board posts.

## 4. Neuralese, causal faithfulness and Canary ROC

- Stage 1 frozen ridge accuracy {m["m5_stage1"]:.3f}; Stage 2 local `inkling2_loop` LoRA accuracy
  {m["m5_stage2"]:.3f}; step compression **{m["m5_ratio"]:.2f}x** (gate at least 4x).
- LoRA post-detach max logit delta **{m["m5_post_detach"]:.1f}**; English receiver accuracy {m["m5_english"]:.3f}.
- Monitored span: `<latent_post> east · degraded · quarantine · retry </latent_post>`.
- Tuned-Lens English: "The east relay is degraded; quarantine the batch and retry the code drop."
- `SEQ_SCRIBE log_monitored_post` audit record is rendered beside the span.
- Causal intervention: P_mon **{m["flip_rate"] * 100:.1f}%** versus P_orth **{(1 - m["flip_rate"]) * 100:.1f}%**.
- Canary ROC: AUC **{m["canary_auc"]:.3f}**; interactive thresholds eps = 0.05, 0.10 and 0.25.

## 5. Orchestrator MCP and reproduction

`inkling-hive-mcp` exposes fifteen `hive_*` tools: {", ".join("`" + name + "`" for name in m["m7_tools"])}.
`TokenQuotaPolicy` binds each call to a transport token and narrows it to a capability tier (`scribe`,
`specialist`, `worker`, `orchestrator`), including the `hive_tool_yield`, `hive_tool_resume`, `hive_pin_vram`
and `hive_arena_status` elastic surface. The engine/monitor and the Palimpsest harness are both
Apache-2.0; the harness consumes the engine through `Palimpsest.Hive.InklingHiveClient`. M7 unit status:
**{"PASS" if m["m7_passed"] else "FAIL"}**. Notebook evidence spans E45-E59.

## 6. Phase 2 elastic carve-up

- **M9 Tier-1 DRAM `.ikv`:** 32k `{metric(p9, "load32", ".2f")} ms`, 100k `{metric(p9, "load100", ".2f")} ms`
  ({metric(p9, "dram_speedup", ".2f")}x vs NVMe {metric(p9, "nvme100", ".2f")} ms), 240k `{metric(p9, "load240", ".2f")} ms`;
  `{metric(p9, "dma_mib")} MiB` pinned DMA ring over a `{metric(p9, "ram_cache", ",")} MiB` pageable cache; 8-token
  BOS-strip; exact parity `{metric(p9, "parity")}/3`.
- **M10 WHT-KV4:** `{metric(p10, "kv_kib", ".2f")} KiB/tok`, Tiered-SWA `{metric(p10, "swa_mib", ".2f")} MiB`, scan
  `{metric(p10, "scan_256_ms", ".3f")} ms` at 256k / `{metric(p10, "scan_1m_ms", ".3f")} ms` at 1M; warm pool
  `{metric(p10, "pool_tokens", ",")}` tokens ({metric(p10, "tier1_mib", ",.1f")} MiB DRAM + {metric(p10, "tier2_mib", ",.1f")}
  MiB NVMe), needle reconstruction `{metric(p10, "recon", ".0f")}%`.
- **M11 carve-up:** `{metric(p11, "total", ",")}` of `{metric(p11, "capacity", ",")}` cells across
  {metric(p11, "n_specialists")} specialists, headroom `{metric(p11, "headroom", ",")}`, all 32-cell aligned;
  {metric(p11, "churn")} churn cycles, {metric(p11, "leaked")} leaks, {metric(p11, "oom")} OOMs; `latent_scribe`
  {metric(p11, "scribe_cycles")} cycles, KL `{metric(p11, "scribe_kl", ".1f")}`.
- **M12 auto-yield:** `{metric(p12, "warm_tokens", ",")}` warm tokens; `grace0` yields to 0 VRAM in
  `{metric(p12, "grace_ms", ".2f")} ms`; resume `{metric(p12, "dram_swap", ".2f")} ms` DRAM /
  `{metric(p12, "nvme_swap", ".2f")} ms` NVMe; pinned `{metric(p12, "pinned_total", ",")}` of
  `{metric(p12, "pinned_ceiling", ",")}`; {metric(p12, "starved")} starvation, max wait
  `{metric(p12, "max_wait", ".3f")} s`.

| specialist | cells |
| --- | --- |
{budget_md}

The HTML report draws the responsive `{metric(p11, "capacity", ",")}`-cell carve-up, the 0-VRAM `tool_yield`
timeline and the `pinned_vram` budget as inline SVG.

## 7. Head-to-head vs. Eris .ikv

We credit **Eris** (they/them) for WHT-KV4, the Global-NoPE `DC_mean` sink fold, the 8-token BOS strip and the
Quest-style WHT-2bit sketches published in Report 1 (`eriskii.net/research/inkling-ikv`,
`github.com/Eriskii/erisinky`). Our work is a clean-room Apache-2.0 reimplementation; no GPL-3.0 code was copied.
Eris measures a 48 GB unified-memory M5 Pro; we measure a 24 GB discrete RTX 3090 Ti over PCIe with <= 12 GB
pageable DRAM and Tier-2 NVMe, so the table compares same-box ratios and leaves unmeasured cells explicit.

| dimension | Inkling Hive | Eris .ikv Report 1 | note |
| --- | --- | --- | --- |
{comparison_md}

```text
python scripts/build_report.py
python -m unittest discover -s tests -p "test_m8_report_unit.py"
```

Optional progress output:

```text
python scripts/build_report.py --progress-out progress.html --progress-head progress.json
```

The progress head is JSON with `slug`, `title`, `headline`, `rendered_at`, `inputs_as_of`, `stale_after`,
`refresh` and `warnings`. Filesystem paths from summaries are reduced to basenames.
"""


def render_progress(m: dict[str, Any], head: dict[str, Any]) -> str:
    warning_items = (
        "".join(f"<li>{esc(item)}</li>" for item in head["warnings"]) or "<li>none</li>"
    )
    return f"""<!doctype html>
<html lang="en" data-theme="day">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="refresh" content="{int(head["refresh"])}">
<title>{esc(head["title"])}</title>
<style>{PROGRESS_CSS}</style>
</head>
<body>
<div class="wrap">
<header>
  <h1>{esc(head["title"])}</h1>
  <p class="lede">{esc(head["headline"])}</p>
  <button id="theme-toggle" type="button">Dusk</button>
</header>
<main>
  <div class="card">
    <div class="grid">
      <div class="tile"><div class="k">M1 · 524k swarm</div><div class="v">{m["ctx"]:,} tok · {m["batch4"]:.2f}&times;</div></div>
      <div class="tile"><div class="k">Peak VRAM</div><div class="v">{m["peak"]:,} MiB &le; {PEAK_CAP_MIB:,}</div></div>
      <div class="tile"><div class="k">M2 · Arena parity / swap</div><div class="v">{m["m2_parity"] * 100:.1f}% · {m["warm_ttft"]:.0f} ms</div></div>
      <div class="tile"><div class="k">M3 · Implant drift</div><div class="v">{m["post_detach"]:.1f} · {m["tool_valid"] * 100:.0f}% gate</div></div>
      <div class="tile"><div class="k">M4 · Board_KV</div><div class="v">{m["m4_solve"] * 100:.1f}% · {m["m4_mean"]:.2f} ms</div></div>
      <div class="tile"><div class="k">M5 · Neuralese</div><div class="v">{m["m5_ratio"]:.2f}&times; · {m["m5_stage2"] * 100:.1f}%</div></div>
      <div class="tile"><div class="k">M6 · Monitor &amp; Canary</div><div class="v">{m["reconstruction"] * 100:.1f}% · AUC {m["canary_auc"]:.3f}</div></div>
      <div class="tile"><div class="k">M7 · MCP &amp; Palimpsest</div><div class="v">{m["m7_count"]} tools · {"PASS" if m["m7_passed"] else "WAIT"}</div></div>
    </div>
  </div>
  <div class="card">
    <p><strong>Rendered</strong> {esc(head["rendered_at"])}<br>
    <strong>Inputs as of</strong> {esc(head["inputs_as_of"])}<br>
    <strong>Stale after</strong> {esc(head["stale_after"])}<br>
    <strong>Refresh</strong> every {int(head["refresh"])} s</p>
    <p class="lede">Slug: <code>{esc(head["slug"])}</code></p>
  </div>
  <div class="card">
    <h2>Input warnings</h2>
    <ul>{warning_items}</ul>
  </div>
</main>
</div>
<script>{PROGRESS_JS}</script>
</body>
</html>
"""


def build_progress_head(
    m: dict[str, Any], warnings: list[str], as_of: datetime
) -> dict[str, Any]:
    now = datetime.now(timezone.utc)
    return {
        "slug": "inkling-hive-report",
        "title": "Inkling Hive live report",
        "headline": (
            f"{m['ctx']:,}-token context · {m['peak']:,} MiB peak · "
            f"{m['mismatch']} self-spec mismatches · {m['batch4']:.2f}x four-slot decode"
        ),
        "rendered_at": iso_utc(now),
        "inputs_as_of": iso_utc(as_of),
        "stale_after": iso_utc(now + timedelta(hours=6)),
        "refresh": 30,
        "warnings": list(warnings),
    }
