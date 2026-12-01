# M2: 256k-512k Dynamic KV Arena

schema: `m2_kv_arena/v1`

| gate | result | detail |
| --- | --- | --- |
| n_queries | PASS | 58 >= 50 |
| parity | PASS | 1.0000 >= 0.98 |
| degradation_ci | PASS | paired-bootstrap upper 0.0000 <= 0.02 |
| categories | PASS | all required categories present |
| swap_tokens | PASS | 100000 >= 100000 |
| warm_ttft_ms | PASS | 608.4 ms <= 1000.0 ms |
| layout_tokens | PASS | 510000 >= 510000 |
| layout_slots | PASS | 4 >= 4 |
| layout_ok | PASS | True is True |
| swap_ok | PASS | True is True |
| encode_leaks | PASS | 0 == 0 |
| seam_r | PASS | 64 == 64 |
| ops_failed | PASS | 0 == 0 |

## Parity

- queries: 58 (matches 58)
- exact parity: 1.0 (Wilson 95% [0.9379, 1.0000])
- paired degradation: 0.0 (95% [0.0000, 0.0000])
- categories: clone_3way, middle_turn_drop, multi_session_layout, splice_r64, system_prompt_swap, tool_schema_slide

## NVMe swap

- tokens: 100000
- save: 922.3706000047969 ms; load: 608.3186999967438 ms
- warm 1-token TTFT: 608.3673999964958 ms

## Multi-session layout

- slots: 4; tokens: 510000
- active-slot queries ok: True

## Engine

- ops failed: 0; encode leaks: 0
