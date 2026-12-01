# kvsplice summary



## Gate (K=1, splice path against full prefill)

- gate-T512: PASS; identical tokens True, max |logit diff| 0 over 32 steps
- gate-T2048: PASS; identical tokens True, max |logit diff| 0 over 32 steps

## Relocation (next-token logits after a probe question, against the reference: same filler kept in cache)

| p | variant | n | mean KL | top-1 agree | mean max abs logit diff |
|---|---|---|---|---|---|
| 512 | alone_at_p | 8 | 6.237e-05 | 100% | 11.6 |
| 512 | no_prefix_at_0 | 8 | 0.0003324 | 100% | 14.8 |
| 512 | shifted_from_0 | 8 | 5.879e-05 | 100% | 11.5 |
| 512 | unrelated_filler | 8 | 4.319e-07 | 100% | 3.53 |
| 2048 | alone_at_p | 8 | 0.000112 | 100% | 13.1 |
| 2048 | no_prefix_at_0 | 8 | 0.0003392 | 100% | 15.7 |
| 2048 | shifted_from_0 | 8 | 0.000112 | 100% | 12.9 |
| 2048 | unrelated_filler | 8 | 1.073e-05 | 100% | 4.51 |
| 8192 | alone_at_p | 8 | 2.477e-05 | 100% | 10.4 |
| 8192 | no_prefix_at_0 | 8 | 4.467e-05 | 100% | 13.7 |
| 8192 | shifted_from_0 | 8 | 2.449e-05 | 100% | 10.4 |
| 8192 | unrelated_filler | 8 | 5.904e-06 | 100% | 4.83 |
| 16384 | alone_at_p | 4 | 7.364e-05 | 100% | 13.8 |
| 16384 | no_prefix_at_0 | 4 | 9.636e-05 | 100% | 16.6 |
| 16384 | shifted_from_0 | 4 | 6.259e-05 | 100% | 13.5 |
| 16384 | unrelated_filler | 4 | 7.793e-07 | 100% | 4.21 |
| 32768 | alone_at_p | 4 | 3.807e-05 | 100% | 10.8 |
| 32768 | no_prefix_at_0 | 4 | 4.999e-05 | 100% | 15.1 |
| 32768 | shifted_from_0 | 4 | 3.212e-05 | 100% | 11.7 |
| 32768 | unrelated_filler | 4 | 1.197e-05 | 100% | 5.61 |

## Splicing QA (exact answer, greedy, first-token agreement and KL against full prefill)

| K | T | R | n | acc full | acc splice | top-1 agree | mean KL | acc by target doc (full/splice) |
|---|---|---|---|---|---|---|---|---|

## Cross-Doc Multi-Hop Splicing (two-hop alias -> record across distinct docs, split by src < dst vs src > dst)

| K | T | R | order | n | acc full | acc splice | top-1 agree | mean KL |
|---|---|---|---|---|---|---|---|---|
| 2 | 512 | 0 | src < dst | 4 | 50% | 50% | 75% | 2.559 |
| 2 | 512 | 0 | src > dst | 5 | 60% | 0% | 0% | 4.617 |
| 2 | 512 | 64 | src < dst | 4 | 50% | 25% | 50% | 3.256 |
| 2 | 512 | 64 | src > dst | 5 | 60% | 20% | 20% | 5.049 |
| 2 | 512 | 256 | src < dst | 4 | 50% | 100% | 100% | 0.1236 |
| 2 | 512 | 256 | src > dst | 5 | 60% | 40% | 60% | 3.045 |

## Timing (wall seconds)

| id | tokens | R | full | splice (docs read now) | splice (docs cached) | speedup now | speedup cached |
|---|---|---|---|---|---|---|---|
