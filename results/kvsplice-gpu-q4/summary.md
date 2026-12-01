# kvsplice summary

GPU run. Peak VRAM 21408 MiB.

## Gate (K=1, splice path against full prefill)

- gate-T512: PASS; identical tokens True, max |logit diff| 0 over 32 steps
- gate-T2048: PASS; identical tokens True, max |logit diff| 0 over 32 steps

## Relocation (next-token logits after a probe question, against the reference: same filler kept in cache)

| p | variant | n | mean KL | top-1 agree | mean max abs logit diff |
|---|---|---|---|---|---|

## Splicing QA (exact answer, greedy, first-token agreement and KL against full prefill)

| K | T | R | n | acc full | acc splice | top-1 agree | mean KL | acc by target doc (full/splice) |
|---|---|---|---|---|---|---|---|---|

## Cross-Doc Multi-Hop Splicing (two-hop alias -> record across distinct docs, split by src < dst vs src > dst)

| K | T | R | order | n | acc full | acc splice | top-1 agree | mean KL |
|---|---|---|---|---|---|---|---|---|
| 2 | 512 | 0 | src < dst | 10 | 20% | 10% | 20% | 3.642 |
| 2 | 512 | 0 | src > dst | 10 | 10% | 0% | 0% | 5.267 |
| 2 | 512 | 64 | src < dst | 10 | 20% | 20% | 30% | 4.136 |
| 2 | 512 | 64 | src > dst | 10 | 10% | 10% | 10% | 5.093 |
| 2 | 512 | 256 | src < dst | 10 | 20% | 70% | 70% | 1.887 |
| 2 | 512 | 256 | src > dst | 10 | 10% | 30% | 40% | 4.196 |
| 2 | 2048 | 0 | src < dst | 10 | 40% | 0% | 10% | 3.673 |
| 2 | 2048 | 0 | src > dst | 10 | 40% | 0% | 10% | 4.565 |
| 2 | 2048 | 64 | src < dst | 10 | 40% | 20% | 20% | 3.505 |
| 2 | 2048 | 64 | src > dst | 10 | 40% | 0% | 0% | 4.439 |
| 2 | 2048 | 256 | src < dst | 10 | 40% | 30% | 30% | 3.182 |
| 2 | 2048 | 256 | src > dst | 10 | 40% | 0% | 0% | 4.465 |
| 4 | 512 | 0 | src < dst | 10 | 10% | 20% | 10% | 3.778 |
| 4 | 512 | 0 | src > dst | 10 | 20% | 0% | 0% | 3.979 |
| 4 | 512 | 64 | src < dst | 10 | 10% | 10% | 20% | 3.325 |
| 4 | 512 | 64 | src > dst | 10 | 20% | 20% | 20% | 2.731 |
| 4 | 512 | 256 | src < dst | 10 | 10% | 40% | 50% | 2.183 |
| 4 | 512 | 256 | src > dst | 10 | 20% | 30% | 30% | 2.358 |
| 4 | 2048 | 0 | src < dst | 10 | 20% | 0% | 0% | 3.155 |
| 4 | 2048 | 0 | src > dst | 10 | 0% | 10% | 10% | 2.66 |
| 4 | 2048 | 64 | src < dst | 10 | 20% | 0% | 0% | 3.506 |
| 4 | 2048 | 64 | src > dst | 10 | 0% | 10% | 20% | 2.613 |
| 4 | 2048 | 256 | src < dst | 10 | 20% | 0% | 0% | 3.307 |
| 4 | 2048 | 256 | src > dst | 10 | 0% | 10% | 10% | 2.852 |

## Timing (wall seconds)

| id | tokens | R | full | splice (docs read now) | splice (docs cached) | speedup now | speedup cached |
|---|---|---|---|---|---|---|---|
| t-4k | 4433 | 0 | 2.7 | 2.6 | 0.1 | 1.04x | 33.68x |
| t-4k | 4433 | 64 | 2.7 | 2.9 | 0.4 | 0.93x | 6.93x |
| t-4k | 4433 | 256 | 2.7 | 3.2 | 0.7 | 0.84x | 3.81x |
| t-16k | 17566 | 0 | 11.2 | 11.4 | 0.1 | 0.99x | 113.80x |
| t-16k | 17566 | 64 | 11.2 | 11.7 | 0.4 | 0.96x | 25.36x |
| t-16k | 17566 | 256 | 11.2 | 12.2 | 0.9 | 0.92x | 12.53x |
| t-32k | 35430 | 0 | 28.3 | 28.5 | 0.1 | 1.00x | 261.49x |
| t-32k | 35430 | 64 | 28.3 | 28.9 | 0.5 | 0.98x | 52.46x |
| t-32k | 35430 | 256 | 28.3 | 29.5 | 1.2 | 0.96x | 24.10x |
