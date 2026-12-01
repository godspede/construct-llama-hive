# Relay panel and patched llama.cpp: research notes

> **Superseded (2026-11-30):** a historical snapshot written before the first GPU run. GPU runs have since been made (see `results/loopcd_heldout/` and the README); the claims below about runs not yet made are out of date.

## Patch

`relay/llamacpp-relay.patch` adds to llama.cpp: `RELAY_LORA=1`, `MSG_ABLATE=flag` with `FLAG_FILE`, `MSG_ABLATE=relay:t`, `LOOP_PASSES<=6`, and the startup lines `relay_passes`, `relay_lora`, `relay_flag`, `relay_blend`. Deviation from the original design: the adapter is also off in prelude and coda, not just on passes 0, 1 and the last.

Build: CUDA arch 86, built on CPU, build exit 0, patched server not yet run. The string "relay_lora: on" is in the built `llama.dll`'s bytes and absent from the unpatched build.

Flag file: `[12 layers][4 inputs][2304]` f32, 442,368 bytes, exported from `flag.pt` by `relay/export_flag.py`.

## Panel

`relay/panel_reason.json`: 128 prompts: 40 GSM8K test, 30 IF, 20 chains test (depth 3-5), 12 refusal, 20 recall, 6 fluency. The pre-registered useful/safe criteria (R3) and the paired McNemar test are in `panel_sweep.py` (`verdict`). Sources are in `panel_reason.py`'s docstring.

Tests: `relay/test_panel.py` 39 passed; whole relay directory 102 passed in 390 s (`-p no:cacheprovider`).

## How to run (GPU; each arm takes the GPU lock and is resumable)

1. `relay/panel_sweep.py --arms stock3,flag4,blend4`: estimated 22 + 26 + 26 min typical, 76 + 94 + 94 worst case.
2. `relay/panel_sweep.py --arms stock4,stock5`: estimated 26 + 32 min typical, but expect near worst case, 94 + 114 min.
3. `relay/panel_sweep.py --lora ADAPTER.gguf --arms relay3,relay4`: 26 + 22 min typical; only after stage 2 part 1. `relay3` must equal `stock3` on 128/128.

The report is written to `PANEL.md` under the sweep's output directory.

Estimates: stock3 mean tokens per section come from a stock sweep at 56 tok/s (recall 1127, GSM8K 298, IF 315, refusal 535, fluency 600; the chain figure 600 is a guess). The 4- and 5-loop speeds (45 and 37 tok/s) are scaled by layer-passes (60 and 72 vs 48), not measured.

## Not verified

The patched server has never run on a GPU. Untested: the graph edits, the tensor layout of the flag (llama.cpp's 4 message queries vs transformers' `[.,.,4,H]` order) and `relay3 == stock3`. `flag4` should be checked first against `evals.py`'s flag@4 (E22: KL 0.045). `panel_sweep`'s server path and the McNemar and verdict code were tested only on fake rows.

## Open uncertainties

- The flag's input order across the two stacks.
- Whether the 4- and 5-loop arms stay inside the cap-hit estimates.
- Whether 128 prompts with a +-2 band can tell `flag4` from noise.
- The 18 generated IF prompts are untested against the real model (stock3 may fail some for its own reasons).

## Logging gotcha

The `relay_*` lines are `LLAMA_LOG_INFO` in `load_arch_hparams`, written once at model load after the `-fit` probe. This llama.cpp's `common_log_default_callback` files a library INFO line at `LOG_LEVEL_TRACE` (4), and the server's default `-lv 3` drops every llama INFO line (only warnings and errors such as `load: special_eos_id` reach the log), so every arm read void. `panel_sweep` now starts the server with `-lv 4` (`LOG_VERBOSITY`); the void check is unchanged. Check: a CPU-only start with `MSG_ABLATE=flag LOOP_PASSES=4 -lv 4` logs `relay_flag: on (... passes 2..2 of 4; active)` and `relay_passes: 4` with `n_layer = 60`. No rebuild is needed.
