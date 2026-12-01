# M1: Seed Hive & Max Out Swarm Engine

schema: `m1_swarm_max/v1`

| gate | result | detail |
| --- | --- | --- |
| n_ctx | PASS | 524288 >= 524288 |
| peak_vram_mib | PASS | 22039 <= 22323 |
| needle_accuracy | PASS | 1.0000 == 1.0 |
| spec_exact_match | PASS | True is True |
| spec_speedup | PASS | 1.1654 > 1.05 |
| batch4_speedup | PASS | 2.3492 > 1.5 |

## Envelope

- context opened: 524288 (requested 524288), n_seq_max 4
- slots: 4, swa_full=False, kv_unified=True, KV q4_0/q4_0
- prompt tokens per slot: [6574, 6575, 6574, 6575]
- prefill: 487.48499249979244 tok/s
- decode 1 slot: 30.342224258234534 tok/s; 4 slots aggregate: 71.27959230750749 tok/s (2.3491881050270407x)
- needle accuracy: 1.0 ([True, True, True, True])
- peak VRAM: 22039 MiB

## Self-spec

- N-gram order: 3, draft K: 6, n_gen: 96
- exact greedy match: True (mismatches 0)
- draft acceptance: 0.8235294117647058
- wall speedup: 1.165396206031952x
- trim failures: 0
