# Relay adapter: research notes (design state before the first GPU run)

> **Superseded (2026-11-30):** a historical snapshot written before the first GPU run. GPU runs have since been made (see `results/loopcd_heldout/` and the README); the claims below about runs not yet made are out of date. The `lora/` harness and the sibling `loopaccel` checkout it names are still not in this repository.

Design and CPU-side status of the relay adapter. The pre-registered bars are stated in the code that applies them (`evals.py`, `parity.py`, `screen.py`, `panel_sweep.py`). No GPU run has happened yet.

## What needs the unshipped LoRA harness

The LoRA harness (`loop_lora`, `hf_harness`, under `lora/`) is not in this tree. `relay/relay.py`, `relay/train.py`, `relay/evals.py`, `relay/parity.py` and `relay/test_relay.py` import it, so they cannot run here. `relay/test_relay.py` skips at collection through `pytest.importorskip`. The other relay tests run without it.

The reasoning panel's graders come from a sibling `loopaccel` checkout (`../loopaccel/sweep/panel.py`), which is not shipped either. `relay/panel_reason.py`, `relay/panel_sweep.py` and `relay/swarm_bench.py` load it, and `relay/test_swarm.py` and `relay/test_panel.py` skip without it.

## Design

- A rank-8 LoRA on the core's attention, on for passes 3..N-1 only (never at N = 3).
- The experiment is stage 2: answer-only arithmetic chains at N = 4, zero-init, against a zero-init control on pass 2 of a 3-loop run, 3 seeds, plus the trained relay with the wire on. Stage 1 is a 64-step KL safety probe that nothing depends on.

## Findings from the design work

- Feeding a middle trip pass 2's message makes it pass 2 exactly, so 4 loops equal 3.
- A message is a mix of exactly 2 states, so any message-matching loss asks for the same thing and can at best return stock 3. An earlier estimate of "about 3 items" (E16) is wrong: it is 2 (model code and loopmsg's `info.json`). Usefulness can therefore only come from a task loss tested against controls.
- Pass-index bug in `lora/loop_lora.py`: the pass index came from a module hook, which gradient checkpointing does not rerun in backward. On the fast training path the `pass1/2/3` arms raise CheckpointError and the `alpha` arm gets wrong gradients once alpha leaves 1. Any trainer needs this fix before it trains those arms.

## How to rerun, cheapest first

1. Smoke (about 5 min).
2. `evals.py chains` with no adapter (about 10 min): the depth dial and the only zero-training preview of usefulness.
3. `puzzle` and `preview` on loopmsg's replayed transcripts (about 20 min, no generation).

First decision point at 0.25 h. GPU estimates (not measured; the smoke replaces them): through stage 2 seed 0, 2.9 h; all three seeds, 6.1 h; patch, parity and screens for a winner, 3-4 h more.

Tests: `python -m pytest -p no:cacheprovider relay -q` from the repository root.

## Verified on CPU

On the tiny model (2-state message bank, full-attention core layer):

- N = 3 equals stock bit for bit against the model before attach, cache path included.
- The gate fails for an adapter that runs at 3 loops, and a dead adapter is refused.
- The adapter fires only on passes 3..N-1; the wire equals stock 3, in chains too.
- Checkpointed gradients equal plain ones, and resume reproduces a run.
- `--fake` runs puzzle, preview, two stage-2 arms and chains with the verdict end to end.
- With the real tokenizer, 78 of loopmsg's 99 replayed transcripts rebuild with the dump's exact prompt and reply lengths.

## Not verified

Anything on the real model or GPU: memory and speed, `data.py transcripts`, `screen.py run`, and the server path of `parity.py` (only its parsing, scoring and gate are tested, on made-up replies).

## Not implemented

- Training code for the flag offset (48 vectors).
- The llama.cpp patch exists as `relay/llamacpp-relay.patch` (see `NOTES-panel.md`). It is needed only for the parity gate and the 120-question screen of an adapter that has already won stage 2.

## Expected failure modes

- The dial is flat (S2-0 stops it).
- The relay ties the control (fine-tuning).
- The relay keeps its accuracy with the wire on (fine-tuning, firmly).
- The smoke peaks over 21.5 GiB at 640 tokens: lower `BASE_TOKENS` or `MAX_LEN`.
- llama.cpp and transformers disagree with an adapter loaded (gate G3 stops the screen).

## Open uncertainties

- Whether a middle trip can do real work at all. The only target that can be stated exactly is the no-op, and stage 2's depth task is a guess at where an extra serial step could pay.
- The wire-on control is one-sided: a drop there may be plain mismatch.
- Every time estimate.
