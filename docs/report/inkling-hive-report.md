# Inkling Hive interactive report

Offline companion to `docs/report/inkling-hive-report.html`. Inputs as of 2026-11-30T13:58:48Z.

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

- Context: **524,288** tokens (`n_ctx_opened=524,288`), 4 slots.
- Peak VRAM: **22,039 MiB** against the **22,323 MiB** cap.
- Variable-session arena: **240k + 3 x 90k = 510k** tokens across 4 slots.
- Prefill 487.48 tok/s; decode 30.34 tok/s (1 slot) and 71.28 tok/s (4 slots, 2.35x).
- Lossless n-gram self-speculation: **0 mismatches**, 1.1654x, accept rate 0.8235.
- .ikv NVMe swap: 100,000 tokens, warm 100k TTFT **608.4 ms** (< 1.0 s).
- M2 exact parity: 58/58 = **1.0000** (Wilson 95% [0.9379, 1.0000]).

| operation | workload | exact parity | Wilson 95% CI |
| --- | --- | --- | --- |
| system_prompt_swap | system.md prompt swap (pos 0) | 10/10 | [0.722, 1.000] |
| tool_schema_slide | capabilities.json tool slide | 10/10 | [0.722, 1.000] |
| middle_turn_drop | middle-turn slice (forget) | 10/10 | [0.722, 1.000] |
| splice_r64 | splice R=64 + W=1024 | 12/12 | [0.758, 1.000] |
| clone_3way | 3-way clone (seq_cp) | 12/12 | [0.758, 1.000] |
| multi_session_layout | 510k 4-slot resize | 4/4 | [0.510, 1.000] |

## 3. Residual implants and Board_KV

- `loopvec_p2` probes: 29 reads, max logit drift 0.0000.
- GBNF single-shot gate for `write_message_to_board` and `spawn_session_or_reject`: valid rate
  **100.0%**, pre/post-detach drift **0.0**.
- Shared `Board_KV` band `[0, 32768)`, private bands `[32768, 524288)`.
- Private KV invalidations from board posts: **0**.
- Reader distribution mean **3.01 ms** (per-reader samples not recorded), 4 workers and
  96 board posts.

## 4. Neuralese, causal faithfulness and Canary ROC

- Stage 1 frozen ridge accuracy 1.000; Stage 2 local `inkling2_loop` LoRA accuracy
  1.000; step compression **7.23x** (gate at least 4x).
- LoRA post-detach max logit delta **0.0**; English receiver accuracy 1.000.
- Monitored span: `<latent_post> east · degraded · quarantine · retry </latent_post>`.
- Tuned-Lens English: "The east relay is degraded; quarantine the batch and retry the code drop."
- `SEQ_SCRIBE log_monitored_post` audit record is rendered beside the span.
- Causal intervention: P_mon **100.0%** versus P_orth **0.0%**.
- Canary ROC: AUC **1.000**; interactive thresholds eps = 0.05, 0.10 and 0.25.

## 5. Orchestrator MCP and reproduction

`inkling-hive-mcp` exposes fifteen `hive_*` tools: `hive_create_session`, `hive_slice_context`, `hive_splice_context`, `hive_clone_session`, `hive_resize_session`, `hive_swap_kv`, `hive_attach_implant`, `hive_single_shot_tool`, `hive_post_board`, `hive_send_neuralese`, `hive_monitor_inspect`, `hive_tool_yield`, `hive_tool_resume`, `hive_pin_vram`, `hive_arena_status`.
`TokenQuotaPolicy` binds each call to a transport token and narrows it to a capability tier (`scribe`,
`specialist`, `worker`, `orchestrator`), including the `hive_tool_yield`, `hive_tool_resume`, `hive_pin_vram`
and `hive_arena_status` elastic surface. The engine/monitor and the Palimpsest harness are both
Apache-2.0; the harness consumes the engine through `Palimpsest.Hive.InklingHiveClient`. M7 unit status:
**PASS**. Notebook evidence spans E45-E59.

## 6. Phase 2 elastic carve-up

- **M9 Tier-1 DRAM `.ikv`:** 32k `21.62 ms`, 100k `67.79 ms`
  (10.35x vs NVMe 701.63 ms), 240k `173.47 ms`;
  `256 MiB` pinned DMA ring over a `6,144 MiB` pageable cache; 8-token
  BOS-strip; exact parity `3/3`.
- **M10 WHT-KV4:** `8.25 KiB/tok`, Tiered-SWA `26.25 MiB`, scan
  `0.352 ms` at 256k / `1.353 ms` at 1M; warm pool
  `3,121,472` tokens (6,143.2 MiB DRAM + 19,005.4
  MiB NVMe), needle reconstruction `100%`.
- **M11 carve-up:** `516,096` of `524,288` cells across
  6 specialists, headroom `8,192`, all 32-cell aligned;
  60 churn cycles, 0 leaks, 0 OOMs; `latent_scribe`
  4 cycles, KL `0.0`.
- **M12 auto-yield:** `3,128,192` warm tokens; `grace0` yields to 0 VRAM in
  `25.93 ms`; resume `6.84 ms` DRAM /
  `63.57 ms` NVMe; pinned `240,000` of
  `262,144`; 0 starvation, max wait
  `2.000 s`.

| specialist | cells |
| --- | --- |
| `latent_scribe` | 4,096 |
| `intent_router` | 16,000 |
| `diff_auditor` | 32,000 |
| `log_surgeon` | 64,000 |
| `worker` | 160,000 |
| `orchestrator` | 240,000 |

The HTML report draws the responsive `524,288`-cell carve-up, the 0-VRAM `tool_yield`
timeline and the `pinned_vram` budget as inline SVG.

## 7. Head-to-head vs. Eris .ikv

We credit **Eris** (they/them) for WHT-KV4, the Global-NoPE `DC_mean` sink fold, the 8-token BOS strip and the
Quest-style WHT-2bit sketches published in Report 1 (`eriskii.net/research/inkling-ikv`,
`github.com/Eriskii/erisinky`). Our work is a clean-room Apache-2.0 reimplementation; no GPL-3.0 code was copied.
Eris measures a 48 GB unified-memory M5 Pro; we measure a 24 GB discrete RTX 3090 Ti over PCIe with <= 12 GB
pageable DRAM and Tier-2 NVMe, so the table compares same-box ratios and leaves unmeasured cells explicit.

| dimension | Inkling Hive | Eris .ikv Report 1 | note |
| --- | --- | --- | --- |
| Hardware | 24 GB RTX 3090 Ti over PCIe, <= 12 GB pageable DRAM, Tier-2 NVMe | 48 GB Apple M5 Pro unified memory, no PCIe hop | same-box ratios only |
| KV precision | WHT-KV4 8.25 KiB/tok | WHT-KV4 8.25 KiB/tok, WHT-K3V2 5.25 KiB/tok | clean-room Apache-2.0 |
| DC_mean sink fold | max_err 5.11e-15 | 4-bit KL 0.0319 -> 0.0181 | both credit the published trick |
| BOS strip | 8 tokens, parity 3/3 | 8-token prefix stripped | independently reproduced |
| Sparse scan | CUDA 0.352 ms @ 256k / 1.353 ms @ 1M | ~1.6 ms @ 256k per step on Metal | different bandwidth; no faster headline |
| Warm pool | 3,121,472 tokens, two tiers | no 3M-token pool published | Hive addition, not an Eris benchmark |
| Swap vs. re-prefill | M10 240k DRAM 1.13 ms; 100k NVMe 292.42 ms | stitch KL 0.029 -> 0.015; 9.35 s vs 128.6 s read wait | workloads differ and are labelled |
| 47-file synthesis | not measured | 89/100 vs 93-94/100 raw | not run by us |
| 25-task suite | not measured | Sparse+CoT 25/25; blind .ikv 14/15 | not run by us |
| 1M / 10M needle | not measured | 1M 3/3; 10M rank #1 but 0/3 exact | not run by us |
| Multi-agent KV sharing | Board_KV and shared arena cells | erisinky ships kv_share.rs and multistream.rs | not unique to the Hive |
| Hive-specific metrics | Canary AUC 1.000, <latent_post>, TokenQuotaPolicy | no counterpart | marked Hive-specific |
| License | Apache-2.0 clean-room | GPL-3.0 | no GPL-3.0 code copied |
| Failure modes | codec identity on disk and in pool; <transcript resumed/> seam header | double-quantization and homogeneous-log stitch failures | mitigation differs |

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
