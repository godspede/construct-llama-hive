# Patch 0005 (`fattn-vec` GQA-3 + 32x Mask Hoist + Warp `-inf` Skip)

- **Model:** `Inkling-2-Mini-IQ4_NL.gguf` (shipped, `cold=0` all-GPU, `n_batch=512`)
- **GPU:** RTX 3090 Ti (24 GB, `sm_86`, 24,563 MiB total)
- **KV & Mode:** `SWA=f16`, `Global=q4_0` + Rademacher live WHT-128 (`0004`), `GGML_CUDA_INKLING_EXACT_ATTNRES=1`, `B=1` (`INKLING_FATTN_VEC_GQA3_MAX_B=1`)
- **Stock reference:** stock `fattn-vec` inside the same `0001-0004` patched build
- **Speedup basis:** all speedup ratios below are computed from `per_stream_tps` (`1000 / ms_per_step_mean`), matching the whitepaper's derived entries.

## Long-Context `B=1` Decode (Shipped `IQ4_NL`, `EXACT_ATTNRES=1`, 48 CUDA-graph steps)

| Context (Allocated cells / Filled depth) | Stock `fattn-vec` | Hoist+skip (`GQA3=0`) | Patch 0005 (`GQA3=1`) | Hoist+skip vs stock | `GQA3=1` vs stock | Free VRAM (serve) | Long-depth `B=1` parity (`GQA3=0` / `GQA3=1` vs 0004) |
|---|---:|---:|---:|---:|---:|---:|---|
| 131,072 cells / 65,760 tok | 43.87 t/s (22.67 ms) | 65.48 t/s (15.24 ms) | **67.72 t/s** (14.32 ms) | 1.49x | **1.54x** | 4,491 MiB | `0.00e+00` (16/16) / `0.00e+00` (16/16) |
| 131,072 cells / 124,742 tok | 31.61 t/s (31.61 ms) | 56.91 t/s (17.55 ms) | **64.00 t/s** (15.62 ms) | 1.80x | **2.03x** | 4,475 MiB | `0.00e+00` (16/16) / `1.05e-03` (16/16) |
| 131,072 cells / 4 x 32k (90% full, B=1) | 31.22 t/s (31.28 ms) | 62.00 t/s (15.17 ms) | **64.62 t/s** (14.47 ms) | 1.99x | **2.07x** | 3,986 MiB | short-ctx 10x16: `0.00e+00` (160/160) |
| 262,144 cells / 241,396 tok | 20.49 t/s (48.79 ms) | 45.09 t/s (22.10 ms) | **53.36 t/s** (18.54 ms) | 2.20x | **2.60x** | 2,686 MiB | `0.00e+00` (16/16) / `6.09e-04` (16/16) |
| **438,272 cells (max all-GPU) / 416,582 tok** | 13.25 t/s (75.37 ms) | 34.29 t/s (29.18 ms) | **43.87 t/s** (22.86 ms) | 2.59x | **3.31x** | 290 MiB | `0.00e+00` (16/16) / `2.05e-04` (16/16) |

## Short-Context `B=1` Parity (10 prompts x 16 greedy tokens, `kl_parity_cli`)

- `opt_a3_rad_gqa3` vs `0004` (`a3_rad`, stock `fattn-vec`): `KL = 0.0000e+00`, `max_abs_dl = 0.0000e+00`, `160/160` greedy tokens (`10/10` exact).
- `opt_a3_rad_gqa1` (`GQA3=0`, hoist+skip) vs `0004`: `KL = 0.0000e+00`, `max_abs_dl = 0.0000e+00`, `160/160` greedy tokens (`10/10` exact).
- `opt_a3_rad_gqa3` vs stock FP16 KV: `KL = 2.3477e-03`, `160/160` greedy tokens (`10/10` exact).

## Max All-GPU Single-Stream Context Details

- Binary-searched largest multiple of 4,096 cells fitting 100% on GPU (`cold=0`, shipped `IQ4_NL`, `SWA=f16`, `Global=q4_0 + Rademacher WHT-128`, `n_batch=512`, `free_mib >= 256` guard): **438,272 cells** (next step `442,368` dropped to `228 MiB` free; `458,752` dropped to `12 MiB`; `524,288` hit `0 MiB` / WDDM spill).
- Filled to **416,582 tokens** (95.1% full): `free_mib` was **239 MiB** after continuous fill and **281–290 MiB** during steady-state 48-step CUDA-graph serving (`replay = 48/48`).

## Long-Depth Parity Note

- Hoist+skip (`GQA3=0`) is strictly bit-exact (`KL = 0.0000e+00`, `max_abs_dl = 0.0000e+00`, `64/64` greedy tokens identical) across all four long depths (`65,647`, `124,629`, `241,283`, `416,469`).
- `GQA3=1` is bit-exact at short context (`160/160`) and `65,647` tokens (`0.0000e+00`), and shows small split-K FP16 partial-sum drift (`KL = 2.05e-04` to `1.05e-03`) with **`64/64` greedy tokens identical** across `65k`, `124k`, `241k`, and `416k` because `GQA_MODE` changes `ntiles_dst` (`24 -> 8`) and therefore the `launch_fattn` split-K `parallel_blocks` partition at deep `n_kv`.
