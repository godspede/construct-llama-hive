# M12 Summary - Tool-Call VRAM Auto-Yield, Grace Debounce & Queue

- **Status:** `PASS` (`gpu`)
- **Warm tokens:** `3128192` unique over `20` sessions; Tier-1 `12287.9 MiB` <= `12288` MiB, Tier-2 `25047` pages (`12914.9 MiB`)
- **Grace:** `0 ms` -> `Y` / `0` cells / `25.93 ms`; `75 ms` short-tool `0` swap bytes, long-tool `Y`, contention `Y`
- **Swap-in:** DRAM `6.84 ms`, NVMe `63.57 ms`
- **Queue:** `0` starved, max wait `2.000 s`, parity `1.0`
- **pinned_vram:** evictions `0`, lease expired `True`

## Gates

- [x] **warm_tokens** - 3128192 >= 3120000 unique warm tokens
- [x] **warm_tier1_cap** - 12287.9 MiB <= 12288 MiB
- [x] **warm_tier2_present** - tier2_pages=25047 (NVMe .ikv spill)
- [x] **grace0_immediate_yield** - state=Y cells=0 yield_ms=25.93 < 100.0
- [x] **grace75_debounce_short_tool** - short tool<20.0ms -> state=R swap_bytes=0
- [x] **grace75_auto_yield_long_tool** - long tool>75.0ms -> state=Y cells=0
- [x] **grace75_contention_yield** - contention -> state=Y cells=0
- [x] **dram_swap_in** - 6.84 ms < 200.0 ms
- [x] **nvme_swap_in** - 63.57 ms < 800.0 ms
- [x] **pinned_vram_ceiling** - ceiling_enforced=True pinned_total=240000 <= 262144
- [x] **pinned_vram_zero_evictions** - pinned evictions=0 <= 0
- [x] **pin_lease_expiry** - pin_lease_s=300.0 -> yieldable=True
- [x] **starvation_free** - starved_sessions=0 <= 0, max_q_wait_s=2.000
- [x] **parity** - 1.0 >= 1.0
- [x] **cells_partition** - 480000 + 44288 == 524288
- [x] **peak_vram_mib** - 17291 <= 22500 MiB
- [x] **vram_free_mib** - 7019 >= 2048 MiB
- [x] **process_rss_mib** - 10699 <= 12288 MiB
