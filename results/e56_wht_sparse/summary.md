# E56: WHT-KV4 + DC_mean Sink Folding, Tiered SWA, and CUDA WHT-2bit Sparse Pager

schema: `e56_wht_sparse_proof/v1`
result: **FAIL**

| gate | status | detail |
| --- | --- | --- |
| global_wht_kv4_8_25_kib | PASS | 8448 B/tok (8.25 KiB/tok vs 9.00 KiB Q4_0 / 32.00 KiB FP16) |
| tiered_swa_26_25_mib | PASS | 26.25 MiB vs 160.0 MiB FP16 (6.10x) / 188.0 MiB padded Q4_0 (7.16x) |
| page_scan_256k_rank1_fast | PASS | cuda=True 0.351 ms ranks={'10': 1, '50': 1, '90': 1} |
| page_scan_1m_rank1_fast | PASS | cuda=True 1.360 ms ranks={'10': 1, '50': 1, '90': 1} |
| capture_sink_and_tokens | PASS | n_tokens=1993 have_sink=True |
| dc_mean_improves_over_plain_wht_kv4 | FAIL | attn_mse 0.000388->0.000361, logit_kl 0.14458->0.31466 |
| wht_kv4_dc_high_fidelity | FAIL | cos=0.99973 mse=0.000361<q4_0(0.000960) logit_kl=0.31466 (q4_0=0.07852) top1_match=False |
| tiered_swa_high_fidelity | PASS | cos=0.99351 logit_kl=0.14097 top1_match=True |
| vram_within_cap | PASS | post_run_vram_mib=1923 <= 22323 |
