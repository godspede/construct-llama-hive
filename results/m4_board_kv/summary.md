# M4: Shared Lamport-DAG Board_KV

schema: `m4_board_kv/v1`

| gate | result | detail |
| --- | --- | --- |
| n_workers | PASS | 4 >= 4 |
| private_kv_invalidated_tokens | PASS | 0 == 0 |
| board_kv_solve_rate_vs_text_bus | PASS | 1.0000 >= 1.0000 |
| board_kv_solve_rate | PASS | 1.0000 >= 0.9 |
| board_kv_wall_ms | PASS | 101633.26 < 881191.88 |
| reader_dist_ms_mean | PASS | 3.0076 < 5.0 |
| peak_vram_mib | PASS | 21410 <= 22323 |

## Board_KV (zero-copy)

- workers: 4, tasks: 12, board posts: 96
- context: 524288 (requested 524288), n_seq_max 5, KV q4_0/q4_0, swa_full=False
- board band: [0, 32768) reserve 2048; private start 32768
- board tokens encoded once: 2352; total: 14676
- reader copies: 384 (recurrent saves 48, restores 48)
- private KV invalidated tokens: 0
- distribution mean: 3.007576822919115 ms
- solve rate: 1.0 (48/48)
- wall: 101633.26249999955 ms

## Text bus (prefix-reencode baseline, BOS-fixed)

- tokens encoded: 205392
- solve rate: 1.0 (48/48)
- wall: 881191.875299999 ms

## Text bus (append-only baseline, 0 private re-encoding)

- tokens encoded: 23100
- solve rate: 1.0 (48/48)
- wall: 170987.85950000456 ms

- peak VRAM: 21410 MiB
