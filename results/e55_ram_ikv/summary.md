# E55 Summary — Prelude+Coda Offload, Pinned-DRAM `.ikv` Cache & BOS-Strip Cartridges

- **Status:** `FAIL` (`peak_vram_mib = 22647`)
- **524k Cold MoE Placement (`12` layers):** `[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]` (`25.94 tok/s`) -> `[0, 1, 2, 3, 4, 5, 18, 19, 20, 21, 22, 23]` (`32.04 tok/s`, **`1.2349x` decode**, **`0.8525x` prefill**)
- **`32k` Pinned-DRAM `.ikv` Swap (`32417` tok):** save `22.32 ms`, load **`16.84 ms`**, warm TTFT **`16.96 ms`** (`exact_match=False`)
- **`100k` Pinned-DRAM vs NVMe `.ikv` Swap (`100056` tok):** NVMe load `582.18 ms` -> Pinned-DRAM load **`48.24 ms`** (**`12.07x` faster**)
- **`8`-Token BOS-Strip Cartridge (`5327` tok):** `bos_strip_needle_hit = True` (`OBSIDIAN
Question: What is the primary calibration code`)
