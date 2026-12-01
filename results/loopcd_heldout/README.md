# LoopCD held-out confirm

The hidden-state LoopCD variant (`LOOPCD_W`; Liu et al., *Decoding Looped Transformers Better for (Almost) Free*, arXiv:2610.02185) against stock decoding on Inkling 2 Mini, on 200 SimpleQA questions held out from the weight sweep (seed 20261125, disjoint from the sweep's questions).

- Arms: `c_w0` (w=0, stock) and `c_w02` (w=0.2, the sweep's best). One slot (`np=1`), 16k context, 2,500-token cap; deterministic, so each paired difference comes from w alone.
- Each record is one question: `idx` (row in OpenAI's public SimpleQA test set), the model's final `content`, `finish`, and token counts. The `.meta.json` files carry wall time, throughput and peak VRAM.
- Regrade: `python results/loopcd_heldout/grade.py simple_qa_test_set.csv`, with the CSV from https://openaipublic.blob.core.windows.net/simple-evals/simple_qa_test_set.csv (sha256 `feee3f7e7db3617e94e8fcf1977b756ec420ef8568f4e0fcbbe0e92e9d5fc032`).

| Arm | Correct | Incorrect | Abstain | Truncated | tok/s |
|---|---|---|---|---|---|
| `c_w0` | 6 | 62 | 76 | 56 | 50.6 |
| `c_w02` | 5 | 57 | 87 | 51 | 48.8 |

Paired exact McNemar, `c_w02` against `c_w0`: incorrect +13/−18 (p=0.473), correct +2/−3 (p=1.000), truncated +17/−22 (p=0.522). No measurable gain; decode is about 4% slower.
