# Live Rademacher-Signed WHT-128 KV Rotation

Measured on one RTX 3090 Ti (24 GB, `sm_86`) with the shipped `Inkling-2-Mini-IQ4_NL.gguf` in bit-exact mode (`GGML_CUDA_INKLING_EXACT_ATTNRES=1`, `INKLING_LIVE_WHT_RADEMACHER=1`), against stock FP16 KV on the fixed 10-prompt x 16-token `kl_parity_cli` suite.

Patch: `patches/0004-rademacher-live-wht128.patch` (atop `0001`-`0003`).

| Arm | SWA KV | Global KV | Live WHT | Top-1 | Exact 16-tok | Tokens | Mean KL | Max KL | Max `|dL|` |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| `a3_swa_f16_base_q4_0_wht_global_rad` | `f16` | `q4_0` | `global` (`D H D`) | 10/10 | 10/10 | 160/160 | `2.348e-03` | `8.015e-03` | `2.119` |
| `a5_all_q4_0_wht_all_rad` | `q4_0` | `q4_0` | `all` (`D H D`) | 10/10 | 8/10 | 137/160 | `4.523e-03` | `2.064e-02` | `2.936` |
| `f16_wht_all_rad` | `f16` | `f16` | `all` (`D H D`) | 10/10 | 9/10 | 151/160 | `3.666e-03` | `2.101e-02` | `1.831` |

Unsigned Sylvester `H` has an all-ones row 0 that concentrates any non-zero channel mean by `sqrt(128) = 11.31x` into coordinate 0, inflating `Q4_0` block-0 scale. The self-inverse Rademacher transform `T(x) = D H D x` (compile-time SplitMix64 signs matching `ikv_wht::rademacher_signs(0)`) removes the DC spike with register-only sign flips and zero extra VRAM or memory bandwidth.
