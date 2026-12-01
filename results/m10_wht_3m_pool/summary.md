# M10: WHT-KV4 8.25 KiB/token, DC_mean + Lloyd-Max, 26.25 MiB Tiered-SWA, 3M+ Two-Tier Warm Pool

schema: `m10_wht_3m_pool/v1`
result: **PASS**

| gate | status | detail |
| --- | --- | --- |
| global_wht_kv4_8_25_kib | PASS | 8448 B/tok (8.25 KiB/tok, need 8.25) |
| tiered_swa_26_25_mib | PASS | 27525120 B = 26.25 MiB (need 26.25) |
| page_scan_1m_rank1_fast | PASS | cuda=True 1.353 ms < 2.0 ranks={'10': 1, '50': 1, '90': 1} |
| dc_mean_beats_plain_wht_kv4 | PASS | mse 0.00208727->0.00188731, kl 0.00154->0.00188 |
| dc_mean_top1_and_kl | PASS | top1=True kl=0.00188 < 0.1 |
| dc_mean_sink_fold_exact | PASS | max_err=5.11e-15 < 1e-05 |
| combined_top1_and_kl | PASS | top1=True kl=0.00186 |
| combined_sink_fold_exact | PASS | max_err=5.11e-15 |
| pool_unique_tokens | PASS | 3121472 >= 3120000 |
| tier1_ram_cap | PASS | 6143.2 MiB <= 6656 MiB |
| process_rss_mib | PASS | 8194 <= 12288 MiB |
| free_system_ram_mib | PASS | 13591 >= 6144 MiB |
| vram_used_mib | PASS | 21829 <= 22500 MiB |
| vram_free_mib | PASS | 22893 >= 2048 MiB |
| swap_240k_dram_ms | PASS | 1.13 <= 200.0 ms |
| swap_100k_nvme_ms | PASS | 292.42 <= 400.0 ms |
| swap_240k_nvme_ms | PASS | 752.69 <= 800.0 ms |
| needle_page_reconstruction | PASS | 100.0% (need 100%) |
| page_dedup | PASS | unique_pages=48773 dedup_hits=240 |
| tier2_nvme_present | PASS | tier2_pages=36859 |
