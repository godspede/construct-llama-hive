# Benchmarks & Reproduction Guide

Every result cited in `README.md` is backed by checked-in JSON outputs under `results/` collected on a single **NVIDIA RTX 3090 Ti (24 GB VRAM)** under a desktop-safe ceiling (`<= 22,500 MiB (21.97 GiB)` peak VRAM, keeping `>= 2 GiB` free for the desktop compositor).

---

## Whitepapers

All figures in the Inkling Hive whitepapers are checked against the checked-in `results/` JSONs. Later additions:

- Phase-3 `Q8_0`-first Coda cold-MoE ordering and profiling
- CI workflows, GPU-optional test skips, and the public-hygiene test (`tests/test_public_hygiene_unit.py`)

| Paper | Scope | Verified Results | Script & Checked-In Artifact |
|---|---|---|---|
| **Part 1** | `WHT-KV4` Codec & 3.12M Warm Pool (`M9–M10`, `E56`) | `8.25 KiB/tok` Global-NoPE (`1.64x` lower attention MSE and `5.58x` lower logit KL than `Q4_0` in `M10`; `2.66x` lower Layer-21 MSE in `E56`); `26.25 MiB` Tiered-SWA (`7.16x` smaller than padded `Q4_0`); `1.353 ms` 1M-token CUDA `WHT-2bit` scan (`rank=1`); `3,121,472` unique warm tokens in `M10` (`3,128,192` in `M12` across `<= 12 GiB` DRAM + NVMe); DRAM swap `21.62 ms` (32k) / `67.79 ms` (100k) / `173.47 ms` (240k) with `100%` exact token parity | `bench/verify_m9_staged_dram_ikv.py`, `bench/verify_m10_wht_3m_pool.py`, `results/m9_staged_dram_ikv/summary.json`, `results/m10_wht_3m_pool/summary.json`, `results/e56_wht_sparse/summary.json` |
| **Part 2** | Elastic Carve-Up & Zero-VRAM Tool Yield (`M11–M13`) | Variable `2k–256k` live carve-up (`516,096 / 524,288` cells across 6 specialists, `60` churn cycles, `0` leaks, `1.0` needle parity); synchronous tool calls auto-yield to `0` VRAM (`25.93 ms` yield, `6.84 ms` DRAM / `63.57 ms` NVMe resume); `pinned_vram` enforces `262,144`-cell ceiling with `0` evictions; 15-tool `TokenQuotaPolicy` MCP server verified over HTTP + stdio | `bench/verify_m11_live_carve_up.py`, `bench/verify_m12_tool_yield_scheduler.py`, `bench/verify_m13_elastic_mcp.py`, `results/m11_live_carve_up/summary.json`, `results/m12_tool_yield_scheduler/summary.json`, `results/m13_elastic_mcp/summary.json` |
| **Part 3** | Monitored `<latent_post>` Neuralese (`M5–M6`) | `7.23x` fewer sender steps (`28.92 -> 4`, `3.04x` CLI wall speedup); `100%` receiver accuracy with `0.0` post-detach LoRA logit drift; causal `P_mon` ablation flips live GPU receiver `172/172` vs `1/172` on norm-matched `P_orth` control; unprojected `loopvec_p2` Mahalanobis canary ROC AUC `0.501 -> 0.971` across perturbation amplitudes `0.005–0.350` (`AUC 1.000` on clean projected baseline; `0.027 ms` p95 tee overhead, `0` extra decode steps) | `bench/verify_m5_neuralese.py`, `bench/verify_m6_monitor.py`, `bench/verify_m6_live_gpu_controls.py`, `results/m5_neuralese/summary.json`, `results/m6_monitor/summary.json`, `results/m6_monitor/live_gpu_controls.json` |
| **Part 2** | `Board_KV` Shared-Memory Swarms (`M4`) | Disjoint virtual position bands (`[0, 32768)` shared board vs `[32768, 524288)` private workers): `48/48` solve across all 3 arms (`21,410 MiB` peak VRAM, `0` private KV tokens invalidated); `3.01 ms` mean zero-copy `seq_cp` distribution (`8.67x` wall speedup vs BOS-fixed `text_bus`, `1.68x` wall / `91.2x` distribution speedup vs `text_bus_append`) | `bench/verify_m4_board_kv.py`, `results/m4_board_kv/summary.json` |
| **Part 2** | Systems Traps at `524k` (`traps_ab`) | Matched-flags A/B: `n_batch` `kq_mask` (`512 -> 128`, `-350 MiB` VRAM); WDDM pinned UVA -> pageable DRAM + 256 MiB ring (`-795 MiB` VRAM); unpinned pageable vs 3-way pinned DMA ring (`27.94 -> 21.72 ms`, `1.29x`); Prelude+Coda vs legacy Core offload (`27.27 -> 32.06 tok/s`, `1.18x`); batched LRU warm-store eviction (`84,836 -> 10.71 ms`, `7,924x`); disarmed `cb_eval` (`0` idle reads); pre-commit scratch sizing (`103.34 -> 70.25 ms`) | `bench/verify_systems_traps_ab.py`, `results/traps_ab/summary.json` |
| **Part 2** | Mid-Context KV Infill (`M14`) | Inject pre-encoded Global-NoPE document cartridges behind a live `W=1024` iSWA + `shortconv` tail: **`70.25 ms`** at 32k (`1,599x`) and **`205.35 ms`** at 100k (`1,709x`) from DRAM (`271.70 ms` / `693.09 ms` from NVMe); `100%` needle recall (`doc`, `prior`, `tail`), `0.0` tail degradation | `bench/verify_m14_kv_infill.py`, `results/m14_kv_infill/summary.json` |

---

## Foundation Milestones (`M1–M3`, `M7–M8`)

| Milestone | Verified Results | Checked-In Artifact |
|---|---|---|
| **M1: 524k Swarm Envelope** | `524,288` unified KV context across 4 slots (`22,039 MiB` peak VRAM), `4/4` needle hits (`1.0`), `2.35x` batch-4 decode speedup (`30.34 -> 71.28 tok/s`), `1.17x` lossless n-gram self-speculation (`0` mismatches) | `results/m1_swarm_max/summary.json` |
| **M2: KV Arena & Context Surgery** | `58/58` (`1.0`) parity across system-prompt swaps, tool-schema slides, middle-turn drops, `R=64` splices, 3-way clones, and 510k multi-session layouts; `0` leak violations; `608.4 ms` warm 100k TTFT | `results/m2_kv_arena/summary.json` |
| **M3: Residual Implants** | `17/17` checks passing (`18,488 MiB` peak VRAM); `0` idle GPU tensor reads/writes; `0.0` max absolute logit drift after detach | `results/m3_implants/summary.json` |
| **M7: MCP + Palimpsest Integration** | Local HTTP/stdio MCP + remote sandbox + Palimpsest .NET integration checks passing (Palimpsest is a separate project, unlinked, not yet public) | `results/m7_mcp_palimpsest/summary.json` |
| **M8: Report & OSS Gate** | Self-contained offline HTML report (`0` external network assets) and dual-repo OSS hygiene checks passing | `results/m8_paper_oss/summary.json` |

---

## Phase-3 Results

| Experiment | Verified Results | Script & Checked-In Artifact |
|---|---|---|
| **`Q8_0`-First Coda Offload (`524k` & `786k`)** | In `Inkling-2-Mini-IQ4_NL.gguf`, Coda layers `[20..23]` are `Q8_0` (`1,032.8 MiB/layer` vs `546.8 MiB` `IQ4_NL`). Offloading only `[20..23]` (`cold=4`) with `n_batch=512` at `524k` lifts prefill **`266.4 -> 1,100.0 tok/s` (`4.13x`)** and decode **`28.97 -> 36.40 tok/s` (`1.26x`)** at `21,805 MiB` peak VRAM (`2,505 MiB` free). `cold=6` reaches `1,004.2 tok/s` prefill / `35.30 tok/s` decode (`20,713 MiB`). `cold=12` (`n_batch=256`) opens **`786,432` active context** at `459.9 tok/s` prefill / `28.74 tok/s` decode (`20,597 MiB` peak VRAM, needle PASS). | `bench/verify_q8first_coda_offload.py`, `results/phase3_q8first/summary.json` |
| **Toggleable `</think>` Coda Voice Implants** | Benign voice/register steering (`pirate`, `victorian`, `noir`, `terse`) extracted over 50 contrastive trajectories. `loopvec_p2` alone produces `0` pirate markers even at `alpha=0.75` while preserving factual keywords; steering Coda `l_out-18..23` after cloning a shared neutral `<think>` KV cache swaps voices in `1.54–2.26 ms` (`1.29–1.80 ms` stock baseline) with `0.0` post-detach logit drift and `0` idle tensor reads. | `results/phase3_coda_implants/summary.json` |

---

## Reproducing GPU Benchmarks

### 1. Build the C++/CUDA Targets

Every `src/*/` directory has a `CMakeLists.txt` that links against a prebuilt `llama.cpp` checkout (`-DLLAMA_SRC=...`, `-DLLAMA_BUILD_DIR=...`, `-DGGML_CUDA=ON`).

On **Windows** (with Visual Studio Build Tools and CUDA Toolkit installed), set `LLAMA_SRC` and `LLAMA_BUILD_DIR` in your shell and run the convenience wrappers (edit the VS/CUDA paths inside `build.cmd` if your toolchain versions differ, or invoke `cmake` directly):

```bat
set LLAMA_SRC=C:\path\to\llama.cpp
set LLAMA_BUILD_DIR=C:\path\to\llama.cpp\build

src\hive_engine\build.cmd cuda
src\kv_arena\build.cmd cuda
src\ikv_wht\build.cmd cuda
src\implants\build.cmd cuda
src\board\build.cmd cuda
src\neuralese\build.cmd cuda
src\monitor\build.cmd cuda
```

On **Linux**, configure and build each target directly with `cmake`:

```bash
cmake -S src/kv_arena -B build/kv_arena/build-cuda \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_SRC=/path/to/llama.cpp \
  -DLLAMA_BUILD_DIR=/path/to/llama.cpp/build \
  -DGGML_CUDA=ON
cmake --build build/kv_arena/build-cuda -j
```

Repeat for `hive_engine`, `ikv_wht`, `implants`, `board`, `neuralese`, and `monitor`.

### 2. Configure Local Paths for Python Harnesses

Create an untracked `.hive-local.json` at the repository root (or export the corresponding environment variables read by `hive/local_config.py`):

```json
{
  "model_path": "/path/to/Inkling-2-Mini-IQ4_NL.gguf",
  "scratch_root": "./build",
  "llama_dll_dir": "/path/to/llama.cpp/build/bin"
}
```

Supported environment overrides include `HIVE_MODEL_PATH`, `HIVE_SCRATCH_ROOT`, `HIVE_LLAMA_DLL_DIR`, `HIVE_KV_ARENA_CLI`, `HIVE_SWARM_CLI`, `HIVE_IKV_WHT_CLI`, `HIVE_IMPLANT_CLI`, `HIVE_BOARD_CLI`, `HIVE_NEURALESE_CLI`, and `HIVE_TORCH_PYTHON`. The `relay/` scripts also read `HIVE_GPU_LOCK` (the GPU lock file; default `build/gpu.lock`), `RELAY_ROOT` (relay data, results and logs; default `$HIVE_SCRATCH_ROOT/relay`) and `RELAY_SERVER_EXE` (the relay-patched `llama-server`; default `$RELAY_ROOT/build/bin/llama-server.exe`). Docstrings in `relay/` write `<HIVE_SCRATCH_ROOT>` for the scratch directory.

### 3. Run the GPU Verifiers

```bash
python bench/verify_m9_staged_dram_ikv.py
python bench/verify_m10_wht_3m_pool.py
python bench/verify_m11_live_carve_up.py
python bench/verify_m12_tool_yield_scheduler.py
python bench/verify_m13_elastic_mcp.py
python bench/verify_m14_kv_infill.py --mode gpu
python bench/verify_q8first_coda_offload.py
python bench/verify_systems_traps_ab.py
```

### 4. Acceptance-Gate Scripts

Two repository-level gate scripts validate checked-in `results/` summaries alongside unit tests, report integrity, and OSS hygiene:

- `python scripts/verify_goal_done.py` — validates M1–M7 summaries, runs `pytest tests -q`, checks `docs/report/inkling-hive-report.html`, and scans both this repo and, only if you have one, a sibling checkout of Palimpsest (a separate project that is not yet public; skipped when absent). Rewrites `results/m8_paper_oss/summary.{json,md}`.
- `python scripts/verify_phase2_elastic_done.py` — validates M9–M13 summaries, VRAM limits, 3M+ warm-pool targets, `docs/report/inkling-hive-report.html`, OSS hygiene, `pytest tests -q`, and invokes `bench/verify_m7_mcp_palimpsest.py` and `bench/verify_m13_elastic_mcp.py`. Rewrites `results/m13_elastic_mcp/phase2_gate.{json,md}`.