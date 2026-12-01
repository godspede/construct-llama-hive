# Architecture & Engine Guide

This document summarizes the model geometry `construct-llama-hive` exploits, the seven C++/CUDA engines under `src/`, the Python orchestrator and MCP surface under `hive/`, and the looped-core experiments under `relay/`.

---

## Target Model Geometry (`Inkling-2-Mini-IQ4_NL`)

`construct-llama-hive` is measured on `Inkling-2-Mini-IQ4_NL`, each result in its own run:

- **Parameters:** 26.4B total / 3.8B active routed Mixture-of-Experts (128 experts, top-8 routing).
- **Looped hybrid depth:** 24 stored layers arranged as a 6-layer **Prelude** (`[0..5]`), a 12-layer **Core** (`[6..17]`) executed **3 times** per token, and a 6-layer **Coda** (`[18..23]`) — 48 layer passes total.
- **Hybrid attention & recurrence:**
  - **40 local sliding-window attention (SWA) passes** (`W = 1024` tokens) plus 4-token `shortconv` recurrent state.
  - **8 Global-NoPE attention passes** (no rotary position embeddings).
- **Per-layer quantization asymmetry (`IQ4_NL` GGUF):** MoE expert tensors in `blk.00..19` are quantized to `IQ4_NL` (`546.8 MiB/layer`), while Coda layers `blk.20..23` are `Q8_0` (`1,032.8 MiB/layer`, `1.89x` larger).

Why this geometry matters for systems engineering:

1. **Compact long-range KV state:** Only the 8 Global-NoPE passes retain tokens beyond `W = 1024`. With `WHT-KV4` quantization, long-range state shrinks to `8.25 KiB/tok`, while the 40 inner/outer SWA tail passes compress to `26.25 MiB` fixed per session (`Tiered-SWA`).
2. **Position-independent KV reuse:** Because the global passes use NoPE, prefix blocks, shared boards, and mid-context document cartridges can be moved or spliced without RoPE phase invalidation — only a small seam (`R = 64`) and the local `W = 1024` tail need refresh.
3. **Cold-MoE placement:** Prelude and Coda layers run once per token, whereas Core layers run three times per token (and offloading Core layers causes `ggml_backend_sched` to re-stage compute buffers back onto the GPU). Offloading `Q8_0` Coda layers `[20..23]` first frees `4,131 MiB (4.03 GiB)` in four single-pass layers while keeping the 3x-looped Core entirely on-GPU.

---

## C++/CUDA Engines (`src/`)

Every directory under `src/` contains a standalone `CMakeLists.txt` linking against a local `llama.cpp` checkout (`-DLLAMA_SRC=... -DLLAMA_BUILD_DIR=...`) and a Windows CUDA convenience wrapper (`build.cmd`).

| Directory | Engine Role |
|---|---|
| `src/kv_arena/` | Elastic 524k–786k KV arena, `Q8_0`-first Coda cold-MoE placement, 3-way overlapped pinned DMA staging ring (over pageable DRAM to avoid Windows WDDM UVA inflation), M14 mid-context KV infill, and BOS-strip cartridges. |
| `src/hive_engine/` | Single-GPU multi-slot swarm harness and lossless n-gram self-speculation. |
| `src/ikv_wht/` | Clean-room Apache-2.0 `WHT-KV4` codec (`8.25 KiB/tok`), Global-NoPE `DC_mean` sink folding, Tiered-SWA (`26.25 MiB`), and CUDA `WHT-2bit` Top-K page scanner. |
| `src/implants/` | Zero-idle-overhead `cb_eval` (`!ask` fast path; decode with hooks attached measured 51.9 tok/s stock vs 38.2 tok/s with 6 hooks, `results/phase3_coda_implants/summary.json`) runtime residual probes, Coda steering hooks (`0.0` post-detach logit drift, `0` idle GPU tensor reads), and GBNF single-shot tool gates. |
| `src/board/` | Lamport-DAG `Board_KV` shared-memory fan-out engine using disjoint virtual position bands (`[0, 32768)` shared board vs `[32768, 524288)` private workers). |
| `src/neuralese/` | Continuous `<latent_post>` residual sender/receiver bridge and hot-swappable receiver LoRA support. |
| `src/monitor/` | Out-of-band Tuned-Lens monitor, `SEQ_SCRIBE` auditor, and Mahalanobis off-subspace steganography canary. |

---

## Python Orchestrator & MCP Surface (`hive/`)

### Core Modules

- `hive/mcp_server.py` — Stdlib-only JSON-RPC 2.0 MCP server (`serverInfo.name = "inkling-hive-mcp"`, protocol `2024-11-05`).
- `hive/scheduler.py`, `hive/arena.py`, `hive/carve_up.py`, `hive/specialists.py` — Elastic admission scheduler, variable-budget carve-up, zero-VRAM tool-call auto-yield, grace debounce, and pinned VRAM leases.
- `hive/wht_pool.py`, `hive/ikv_wht.py` — Two-tier DRAM + NVMe warm context store and `WHT-KV4` planning/codec logic mirrored in C++.
- `hive/board.py`, `hive/implants.py`, `hive/neuralese.py`, `hive/monitor.py` — High-level wrappers and deterministic CPU models for board posts, implants, neuralese, and monitoring.
- `hive/local_config.py` — Portable path/environment configuration loader (env vars override optional `.hive-local.json`, falling back to repo-relative defaults).
- `hive/report_*.py` — Self-contained offline HTML/Markdown report generator (`scripts/build_report.py`).

### MCP Server

`python -m hive.mcp_server` runs with zero third-party packages on Python 3.11+. By default it executes against a deterministic in-memory state machine (suitable for fast orchestrator tests and Palimpsest integration). Passing `--live-engine` (or setting `HIVE_LIVE_ENGINE=1`) mirrors tool calls to locally compiled `*_cli` binaries when present.

**Transports & CLI Flags:**

| Flag | Default | Description |
|---|---|---|
| `--stdio` | off | Serve newline-delimited / `Content-Length`-framed JSON-RPC over stdin/stdout |
| `--host` | `127.0.0.1` | Loopback HTTP bind address (`POST /mcp`, `POST /rpc`, `GET /health`) |
| `--port` | `8191` | HTTP port |
| `--allow-remote-bind` | off | Explicitly permit binding a non-loopback address |
| `--token` | `$HIVE_MCP_TOKEN` | Optional bearer token for HTTP requests |
| `--token-tier TOKEN=TIER` | none | Register bearer tokens at `scribe`, `specialist`, `worker`, or `orchestrator` (repeatable; also via `HIVE_TOKEN_TIERS`) |
| `--default-tier` | `scribe` | Tier assigned to unauthenticated calls when a token table is active |
| `--require-token-quotas` | off | Reject unauthenticated calls instead of applying `--default-tier` |
| `--elastic-scheduler` | off | Relax the hard resident arena cap to resident cells + warm-pool capacity |
| `--live-engine` | off | Mirror calls to native `*_cli` binaries when available |

**Capability Quota Tiers (`TokenQuotaPolicy`):**

| Tier | Max Session Cells | Max Total Cells | Max Sessions | Pinned VRAM | Max Pinned Cells |
|---|---:|---:|---:|---|---:|
| `scribe` | 8,192 | 8,192 | 1 | No | 0 |
| `specialist` | 32,768 | 65,536 | 2 | No | 0 |
| `worker` | 163,840 | 163,840 | 2 | No | 0 |
| `orchestrator` | 262,144 | 524,288 | 8 | Yes | 131,072 |

**Exposed MCP Tools (15):**

- **Session & Context Lifecycle:** `hive_create_session`, `hive_slice_context`, `hive_splice_context`, `hive_clone_session`, `hive_resize_session`, `hive_swap_kv`
- **Elastic Scheduling & Residency:** `hive_tool_yield`, `hive_tool_resume`, `hive_pin_vram`, `hive_arena_status`
- **Implants & Tool Gates:** `hive_attach_implant`, `hive_single_shot_tool`
- **Shared Board & Monitored Neuralese:** `hive_post_board`, `hive_send_neuralese`, `hive_monitor_inspect`

---

## Looped-Core Relay Suite (`relay/`)

`relay/` holds a parallel line of mechanistic experiments investigating Inkling-2-Mini's 3x-looped Core:

- **Relay LoRA experiments** (`relay/train.py`, `relay/evals.py`, `relay/parity.py`): testing whether an adapter placed only on extra middle passes (`3..N-1`) can make additional Core loops useful without altering stock 3-loop behavior.
- **`llama.cpp` patches** (`relay/llamacpp-relay.patch`, `relay/fa_patch.diff`): patches for loop-pass control and Flash Attention support.
- **Batched serving & placement benchmarks** (`relay/swarm_bench.py`, `relay/fa_bench.py`): concurrency sweeps, determinism checks, expert offload comparisons, and NVMe slot parking benchmarks.