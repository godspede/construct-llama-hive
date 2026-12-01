# M8: Paper Benchmark Suite, Visual Monitor Artifact & Dual OSS Hygiene Gate

schema: `m8_paper_oss/v1`
result: **PASS**

| gate | status | detail |
| --- | --- | --- |
| m1_swarm_max | PASS | ctx=524288 vram=22039MiB needle=1.0 spec=1.165x batch4=2.349x |
| m2_kv_arena | PASS | queries=58 parity=1.0000 warm_ttft=608.4ms layout=510000 |
| m3_implants | PASS | status=passed checks=17/17 post_detach_drift=0.0 |
| m4_board_kv | PASS | solve=1.0 vs 0.2916666666666667 dist=2.64ms wall=71167<688290ms |
| m5_neuralese | PASS | mode=gpu ratio=7.23x acc=1.0 vs eng=1.0 drift=0.0 |
| m6_monitor | PASS | synthetic=False recon=1.000 toolcall=1.0 canary_auc=1.0000 |
| m7_mcp_palimpsest | PASS | passed=True local=pass remote=pass palimpsest=pass |
| pytest_unit_suite | PASS | 281 passed, 45 subtests passed in 23.71s |
| report_artifact | PASS | bytes=66848 ext_urls=0 pii=[] missing=[] |
| oss_hygiene_hive | PASS | tracked_files=169 clean |
| oss_hygiene_palimpsest | PASS | tracked_files=1551 clean |
