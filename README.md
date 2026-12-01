# Construct Llama Hive (`construct-llama-hive`)

**Multi-agent KV-cache engine, warm context pool, shared-memory board, monitored latent messaging, and residual-stream hooks over [`llama.cpp`](https://github.com/ggml-org/llama.cpp) on a single 24 GB GPU**

`construct-llama-hive` is an Apache-2.0 research and systems engine built in C++/CUDA and Python. It is measured on the looped hybrid Mixture-of-Experts model `Inkling-2-Mini-IQ4_NL` (26.4B total / 3.8B active parameters); each component is measured alone, not as one integrated end-to-end run. Because Inkling pairs a 1,024-token sliding-window attention stack with just 8 position-independent Global-NoPE attention passes, long-range context compresses to a few kilobytes per token and can be sliced, shared, parked in host RAM/NVMe, or spliced across agents without full re-prefill.

## Quickstart

### 1. Run the CPU Unit Test Suite (No GPU or Model Weights Required)

Requires Python 3.11+ (CI runs 3.12), `pytest`, and `numpy`:

```bash
python -m pip install pytest numpy
python -m pytest -q tests
```

Tests that require CUDA binaries, a local GGUF model, a live server, or `torch` skip automatically when absent.

### 2. Start the 15-Tool MCP Server

`hive.mcp_server` uses the Python standard library only (Python 3.11+) and defaults to a fast deterministic in-memory engine:

```bash
# Loopback HTTP (POST /mcp, POST /rpc, GET /health)
python -m hive.mcp_server --host 127.0.0.1 --port 8191 --elastic-scheduler

# Or stdio JSON-RPC
python -m hive.mcp_server --stdio --elastic-scheduler
```

Pass `--live-engine` (or set `HIVE_LIVE_ENGINE=1`) to mirror tool calls to locally built native `*_cli` binaries. See [docs/architecture.md](docs/architecture.md#mcp-server) for all flags and token quota tiers.

### 3. Build C++/CUDA Engines & Run GPU Benchmarks (Optional)

Each engine under `src/*/` ships a standard `CMakeLists.txt` (accepting `-DLLAMA_SRC=...`, `-DLLAMA_BUILD_DIR=...`, and `-DGGML_CUDA=ON`) plus a Windows CUDA convenience script (`build.cmd`).

1. Point the C++ build at a local `llama.cpp` checkout and build directory via environment variables:
   - `LLAMA_SRC` — path to your `llama.cpp` source tree
   - `LLAMA_BUILD_DIR` — path to your built `llama.cpp` directory
2. Configure Python benchmark paths with an untracked `.hive-local.json` at the repo root (or set `HIVE_MODEL_PATH` and `HIVE_SCRATCH_ROOT`):

```json
{
  "model_path": "/path/to/Inkling-2-Mini-IQ4_NL.gguf",
  "scratch_root": "./build"
}
```

Full CMake/Windows build commands, GPU verifier scripts (`bench/verify_*.py`), and acceptance-gate caveats (`scripts/verify_goal_done.py`, `scripts/verify_phase2_elastic_done.py`) are documented in [docs/benchmarks.md](docs/benchmarks.md#reproducing-gpu-benchmarks).

### 4. View the Offline Interactive Report

Open `docs/report/inkling-hive-report.html` in any browser (100% self-contained, zero external network requests), or read its Markdown companion at [docs/report/inkling-hive-report.md](docs/report/inkling-hive-report.md).

### 5. Live Rademacher WHT-128 Parity & Long-Context `fattn-vec` `B=1` Benchmarks

These two results come from a bit-exact logit parity check and a long-context `B=1` decode benchmark against the shipped `Inkling-2-Mini-IQ4_NL.gguf`. The parity and envelope harness binaries that produced them are **not part of this repository**, so this section gives the method and settings, not commands you can run here.

- **Build:** apply `patches/0001` through `patches/0005` to `ggml-cuda` and `llama` as described in [patches/README.md](patches/README.md).
- **Settings:** `GGML_CUDA_GRAPH_OPT=1`, `GGML_CUDA_GRAPH_CHUNK_SIZE=0`, `GGML_CUDA_INKLING_EXACT_ATTNRES=1`, `INKLING_KV_TYPE_SWA=f16`, `INKLING_LIVE_WHT_KV=global`, `INKLING_LIVE_WHT_RADEMACHER=1`, `INKLING_FATTN_VEC_GQA3=1` and `INKLING_FATTN_VEC_GQA3_MAX_B=1`. These variables are documented in `patches/README.md`. The KV types are `q4_0` for the global cache (K and V) and `f16` for the sliding-window cache.
- **Parity scope:** 10 fixed prompts × 16 greedy steps, with the logits compared against a stock FP16 KV reference.
- **Long-context benchmark:** `B=1` decode at 124k tokens in a 131072-token context, after filling a 1×128k cartridge, with `INKLING_FATTN_VEC_GQA3=1` compared against `0`.
- **Results:** [results/rademacher_live_wht128/summary.json](results/rademacher_live_wht128/summary.json) and [results/fattn_vec_gqa3_longctx/summary.json](results/fattn_vec_gqa3_longctx/summary.json).


---

The whitepaper "Inkling 2 Mini: 92.6 tok/s, 448k Live, 3.12M Warm on an RTX 3090 Ti" is at https://famelos.com/inkling-hive/. Its source and data are in [docs/whitepapers/papers/inkling-hive-complete/](docs/whitepapers/papers/inkling-hive-complete/). An [earlier paper](docs/whitepapers/papers/wht-kv4-3m-warm-pool-cuda/) covers the warm pool.

Reproducing: figures are checked against the checked-in `results/` JSONs. Each published paper's numbers live in `docs/whitepapers/papers/*/data.json`, with a `source` file and `key` per measured value, and `node docs/whitepapers/build.mjs` (Node 22) fails if a cited source file is missing. See [docs/benchmarks.md](docs/benchmarks.md) for the full evidence map.

---

## Core Capabilities

- **Elastic KV Arena & Warm Pool:** Runs 524k–786k active GPU context within the desktop-safe VRAM ceiling, backed by a 2-tier pageable DRAM + NVMe warm store (measured restores use `Q4_0` cartridges; the `WHT-KV4` codec is measured separately). Idle sessions auto-yield their VRAM during synchronous tool calls and resume in milliseconds.
- **Context Surgery & Mid-Context KV Infill:** Edit system prompts, drop middle turns, or inject pre-encoded Global-NoPE document cartridges behind a live sliding-window tail, far faster than cold re-prefill.
- **Zero-Copy Shared-Memory Swarms (`Board_KV`):** Workers read a shared virtual position band (`[0, 32768)`) via zero-copy `seq_cp` without invalidating their private context bands (`[32768, 524288)`).
- **Monitored Latent Messaging ("Neuralese"):** Agents exchange compact continuous residual vectors (`<latent_post>`) in fewer sender steps, while an out-of-band Tuned-Lens auditor and Mahalanobis canary inspect messages with zero added decode steps.
- **Zero-Idle-Overhead Residual Implants:** Runtime `cb_eval` probes, Coda voice/register steering hooks (live `</think>` swap over a shared neutral reasoning cache), and GBNF single-shot tool gates with no post-detach logit drift and no idle GPU tensor reads. Zero idle overhead is not zero active cost: with hooks attached, decode measured 51.9 tok/s stock vs 38.2 tok/s for the 6-hook `pirate_coda6` variant (other hooked variants in that run: 48.2-51.1 tok/s; single runs) (`results/phase3_coda_implants/summary.json`).
- **15-Tool Orchestrator MCP Server:** Dependency-free Python JSON-RPC server (`stdio` and loopback HTTP) with per-token capability tiers (`scribe`, `specialist`, `worker`, `orchestrator`), running a fast in-memory state machine by default or mirroring calls to the native C++ engines with `--live-engine`.

Palimpsest, a separate coding-agent harness (unlinked here, not yet public), uses the Hive as its KV backend for live arena visualization, residency tracking, and zero-copy review councils.

---

## Headline Results (Single RTX 3090 Ti, 24 GB VRAM, `<= 22,500 MiB (21.97 GiB)` Desktop-Safe)

| Area | Key Verified Results | Reference |
|---|---|---|
| **Warm Pool & Codec** | `8.25 KiB/tok` Global-NoPE (`WHT-KV4`), `26.25 MiB` Tiered-SWA (`7.16x` smaller), `1.353 ms` 1M-token CUDA page scan (`rank=1`), `3.12M` synthetic-page warm tokens across DRAM + NVMe (`21.6 ms` 32k / `67.8 ms` 100k / `173.5 ms` 240k DRAM swap) | [M9–M10](docs/benchmarks.md#whitepapers) |
| **Elastic Scheduling & Tool Yield** | Live `2k–256k` carve-up (`516k/524k` across 6 specialists, `60` churn cycles / `0` leaks); auto-yield to `0` VRAM (`25.9 ms` yield, `6.8 ms` DRAM / `63.6 ms` NVMe resume); `0` pinned evictions | In the whitepaper · M11–M13; [tables](docs/benchmarks.md#whitepapers) |
| **Monitored Neuralese** | `7.23x` fewer sender steps (`3.04x` wall speedup); causal `P_mon` ablation flips receiver `172/172` vs `1/172` on `P_orth` control; unprojected Mahalanobis canary ROC `0.501 -> 0.971` (`AUC 1.000` on clean projected baseline) | M5–M6; [tables](docs/benchmarks.md#whitepapers) |
| **`Board_KV` Swarms** | `48/48` solve across all 3 arms; `3.01 ms` zero-copy distribution (`8.67x` wall speedup vs full-re-prefill `text_bus`, `1.68x` wall / `91.2x` distribution speedup vs `text_bus_append`) | In the whitepaper · M4; [tables](docs/benchmarks.md#whitepapers) |
| **Systems Traps A/B** | Matched-flags GPU/host A/B: `kq_mask` (`-350 MiB`), pageable DRAM vs WDDM UVA (`-795 MiB`), 3-way pinned DMA ring (`1.29x`), Prelude+Coda vs Core offload (`27.27 -> 32.06 tok/s`), batched LRU (`7,924x`) | In the whitepaper · traps_ab; [tables](docs/benchmarks.md#whitepapers) |
| **Mid-Context KV Infill** | Inject Global-NoPE cartridges behind a live `W=1024` tail in `70.25 ms` at 32k (`1,599x`) and `205.35 ms` at 100k (`1,709x`) from DRAM; `100%` needle recall, `0.0` tail degradation | In the whitepaper · M14; [tables](docs/benchmarks.md#whitepapers) |
| **Phase-3 `Q8_0`-First Offload & Coda Implants** | Offloading only 4 `Q8_0` Coda layers (`[20..23]`) + `n_batch=512` reaches `1,100 tok/s` prefill (`4.13x`) and `36.4 tok/s` decode (`1.26x`) at `524k` (`21,805 MiB (21.3 GiB)`); `786k` active context at `460 tok/s` prefill (`20,597 MiB (20.1 GiB)`); `~1.3–2.7 ms` live `</think>` voice swap (`0.0` post-detach drift) | [Phase-3](docs/benchmarks.md#phase-3-results) |
| **Live Rademacher WHT-128 & `fattn-vec` GQA-3 (`patches/0004`-`0005`)** | Shipped `IQ4_NL`, bit-exact (`GGML_CUDA_INKLING_EXACT_ATTNRES=1`, `cold=0` all-GPU): `SWA=f16` + `Global=q4_0` with live Rademacher WHT-128 reaches `KL 2.35e-3` and `160/160` exact greedy tokens vs stock FP16 (`results/rademacher_live_wht128/summary.json`); `fattn-vec` GQA-3 + 32x mask hoist + warp `-inf` skip decodes at `67.72 tok/s` at 65k (`1.54x`), `64.00 tok/s` at 124k (`2.03x`), `64.62 tok/s` at `4x32k` 90% fill `B=1` (`2.07x`), `53.36 tok/s` at 241k (`2.60x`), and `43.87 tok/s` at 416k (`3.31x`, `438,272` cells max all-GPU, `290 MiB` free), with `B=1` parity `KL 0.0000` (`160/160` short-ctx, `64/64` long-depth hoist+skip) and `<=1.05e-3` (`64/64` greedy tokens identical) for GQA-3 across 65k–416k | [Rademacher](results/rademacher_live_wht128/summary.md) · [fattn-vec](results/fattn_vec_gqa3_longctx/summary.md) |

Each row comes from a single checked-in run per configuration (one `summary.json`); no row reports variance across repeated runs. The `3.12M` pool holds synthetic pages of `WHT-KV4` size, not prefilled model cache; the `21.6`–`173.5 ms` swaps restore real `Q4_0` sessions.

Terms: **Global-NoPE**, the model's 8 global attention passes, which use no rotary position embedding; **Prelude / Core / Coda**, its 6 entry layers, 12 middle layers run 3 times per token, and 6 exit layers; **Tiered-SWA**, the fixed-size store for the sliding-window (`W=1024`) attention tail; **M*n* / E*n***, the project's numbered verifier runs (M9 is the session-restore run, M10 the warm-pool and codec run; the whitepaper covers M11–M13: elastic carve-up and tool yield).

Full per-milestone tables (including M1–M3, M7–M8) and exact checked-in `results/` JSON paths live in [docs/benchmarks.md](docs/benchmarks.md).


---

## Repository Layout

| Directory | Contents |
|---|---|
| `src/` | 7 C++/CUDA engines over `llama.cpp`: `kv_arena`, `hive_engine`, `ikv_wht`, `implants`, `board`, `neuralese`, `monitor` |
| `hive/` | Python orchestrator, elastic scheduler, warm-store planner, 15-tool MCP server (`hive/mcp_server.py`), and report builder |
| `bench/` | End-to-end GPU and integration verification harnesses (`verify_m1_*` through `verify_m14_*`, `verify_systems_traps_ab.py`, `verify_q8first_coda_offload.py`) |
| `tests/` | Deterministic CPU unit test suite, GPU-gated integration tests, and public-release hygiene check (`test_public_hygiene_unit.py`) |
| `results/` | Checked-in JSON and Markdown benchmark summaries backing the whitepapers and interactive report |
| `scripts/` | Acceptance gates (`verify_goal_done.py`, `verify_phase2_elastic_done.py`) and report generator (`build_report.py`) |
| `docs/` | Architecture guide ([docs/architecture.md](docs/architecture.md)), benchmark index ([docs/benchmarks.md](docs/benchmarks.md)), and offline interactive report (`docs/report/`) |
| `relay/` | Looped-core relay LoRA experiments (`train.py`, `evals.py`, `parity.py`), `llama.cpp` patches (`llamacpp-relay.patch`, `fa_patch.diff`), and batched serving benchmarks (`swarm_bench.py`, `fa_bench.py`). The `LOOPCD_*` switches implement the hidden-state variant of Liu et al., *Decoding Looped Transformers Better for (Almost) Free* (arXiv:2610.02185); we found no gain on Inkling 2 Mini: on a held-out 200 SimpleQA questions at fixed w=0.2, wrong answers went 62 to 57 (McNemar p=0.47) and right 6 to 5, and decode slowed about 4% ([`results/loopcd_heldout/`](results/loopcd_heldout/)). |

Names: the repository is `construct-llama-hive` and its Python package is `hive`. The MCP server reports itself on the wire as `inkling-hive-mcp` and the generated report is `inkling-hive-report.html`; both carry the name of the Inkling model the Hive is measured on. Environment overrides use the `HIVE_` prefix (`HIVE_*_CLI` for each engine binary).

---

## Documentation

- **[Architecture & Engine Guide](docs/architecture.md)** — Inkling-2-Mini's looped hybrid MoE layout, the 7 C++/CUDA engines, the 15-tool MCP API, and `relay/`
- **[Benchmarks & Reproduction](docs/benchmarks.md)** — Full M1–M14 + Phase-3 results table, whitepaper-to-results mapping, and GPU build/run instructions
- **[Offline Report (Markdown)](docs/report/inkling-hive-report.md)** — Companion to the interactive HTML report (`docs/report/inkling-hive-report.html`)
- **[Contributing](CONTRIBUTING.md)** · **[Security](SECURITY.md)** · **[Code of Conduct](CODE_OF_CONDUCT.md)**

---

## Contributing

Contributions are not accepted yet. See [CONTRIBUTING.md](CONTRIBUTING.md) for how bug reports will work once issues open.

## Attribution & License

- **Authorship:** the code and text in this repository were written largely by AI agents (Claude Opus 5.5 and Gemini 4 Neon) under the author's direction and review.
- **Apache License 2.0** — see [LICENSE](LICENSE) and [NOTICE](NOTICE).
- Built on **[llama.cpp](https://github.com/ggml-org/llama.cpp)** (MIT).
- Model: **Inkling 2 Mini**, published by the `thinkingmachines` organization on Hugging Face ([model card](https://huggingface.co/thinkingmachines/Inkling-2-Mini), Apache-2.0 per that card); the GGUF used here is `Inkling-2-Mini-IQ4_NL` from [ggml-org/Inkling-2-Mini-GGUF](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF), a quantization of that model.
- **`WHT-KV4` / `.ikv` credit:** We credit **Eris** for the `WHT-KV4` (`8.25 KiB/tok`) transform, Global-NoPE `DC_mean` sink folding, 8-token BOS-strip cartridge format, and Quest-style `WHT-2bit` page sketches published in [Report 1 (`eriskii.net/research/inkling-ikv`)](https://eriskii.net/research/inkling-ikv) (`erisinky`, GPL-3.0). `src/ikv_wht/` and `hive/ikv_wht.py` are an Apache-2.0 reimplementation written from the published report text, not from Eris's code (that is all "clean-room" means here); no GPL-3.0 code was copied.
Forged on [construct/famelos](https://famelos.com/)
