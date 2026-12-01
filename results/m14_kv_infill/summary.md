# M14: Async Global-NoPE KV-Infill Bypass

schema: `m14_kv_infill/v1`
mode: `gpu`
result: **PASS**

| gate | result | detail |
| --- | --- | --- |
| scenarios | PASS | 4 cartridges (32k/100k x dram/nvme) |
| speedup | PASS | 32000@dram=1598.5x, 32000@nvme=413.3x, 100000@dram=1708.7x, 100000@nvme=506.3x |
| recall | PASS | 32000@dram=1.00, 32000@nvme=1.00, 100000@dram=1.00, 100000@nvme=1.00 |
| tail | PASS | tail_degradation=0.0 |
| cross_session_zero_prefill | PASS | session_b_recall=1.0, tail=True |
| latency_bands | PASS | 32000@dram=70.3ms, 32000@nvme=271.7ms, 100000@dram=205.3ms, 100000@nvme=693.1ms |
| vram | PASS | peak=18142 MiB, free=6168 MiB, rss=10941 MiB |

| doc | tier | doc_tokens | bytes | dma_ms | total_ms | baseline_ms | speedup | doc_recall | tail_recall |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32k_dram | dram | 32900 | 354635644 | 22.79 | 70.25 | 112302.2 | 1598.5x | 1.00 | 1.00 |
| 32k_nvme | nvme | 32900 | 354767292 | 224.12 | 271.70 | 112302.2 | 413.3x | 1.00 | 1.00 |
| 100k_dram | dram | 100130 | 975034084 | 76.31 | 205.35 | 350879.1 | 1708.7x | 1.00 | 1.00 |
| 100k_nvme | nvme | 100130 | 975434652 | 579.30 | 693.09 | 350879.1 | 506.3x | 1.00 | 1.00 |

- header_recall: 1.0
- bare_seam_recall: 1.0
- cross_session_zero_prefill: True
- vram: peak=18142 MiB, free=6168 MiB, rss=10941 MiB
