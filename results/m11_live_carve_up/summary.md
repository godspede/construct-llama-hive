# M11 Summary - Live Heterogeneous 2k-256k+ Arena Carve-Up

- **Status:** `PASS` (`gpu`)
- **Specialists:** `516096` / `524288` cells (headroom `8192`), parity `1.0`
- **Out-of-window tokens:** `2626` (>= 1350 outside W=1024)
- **Burst/churn:** `12` micro-sessions; `60` churn cycles; leaked `0`, OOM `0`
- **latent_scribe:** `4` compaction cycles; pos `[0, 1591]`; KL `0.0`
- **GPU:** peak `19191` MiB, free `5119` MiB, RSS `11621` MiB

## Gates

- [x] **specialist_total** - 516096 == 516096 <= 524288
- [x] **specialist_headroom** - headroom 8192 == 8192
- [x] **specialist_alignment** - all 32-cell aligned=True
- [x] **specialist_count** - 6 >= 6
- [x] **simultaneous_resident** - resident=True
- [x] **resident_cells** - 516096 == 516096
- [x] **cells_partition** - 516096 + 8192 == 524288
- [x] **specialist_parity** - 1.0 >= 1.0
- [x] **out_of_window_tokens** - 2626 >= 1350
- [x] **micro_sessions** - 12 >= 12
- [x] **churn_cycles** - 60 >= 60
- [x] **leaked_cells** - 0 <= 0
- [x] **failed_ops** - 0 <= 0
- [x] **oom_count** - 0 <= 0
- [x] **parity** - 1.0 >= 1.0
- [x] **seq_add_ops** - no seq_add tail shift: 0
- [x] **scribe_compaction** - cycles=4 pos=[0,1591] tail=1592 kl=0.0 implant=True negative_fail=True
- [x] **cold_moe_configs** - configs=[(12, 9), (14, 14)] vram_ok=True
- [x] **peak_vram_mib** - 19191 <= 22500 MiB
- [x] **vram_free_mib** - 5119 >= 2048 MiB
- [x] **process_rss_mib** - 11621 <= 12288 MiB
