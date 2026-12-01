# M3 residual implants verification

- status: **passed**
- model: `Inkling-2-Mini-IQ4_NL.gguf`
- cli: `implant_cli.exe`
- tensor: `loopvec_p2`
- n_embd: 2304

## Checks

| check | result | detail |
|---|---|---|
| info | PASS | {'id': 'info', 'meta': {}, 'mode': 'info', 'n_embd': 2304, 'n_vocab': 200058, 'ok': True, 'wall_s': 6.430000212276354e-05} |
| peak_vram_budget | PASS | {'peak_vram_mib': 18488, 'budget_mib': 22323} |
| idle_zero_tensor_io | PASS | {'tensor_get_calls': 0, 'tensor_set_calls': 0} |
| probe_readout | PASS | {'probe_count': 29, 'first': [{'dot': -6.398286593685401, 'norm': 263.02949189239837, 'pos': 0, 'seq_id': 0, 'tensor': 'loopvec_p2'}, {'dot': -1.6053447098201408, 'norm': 203.67601641219107, 'pos': 1, 'seq_id': 0, 'te... |
| probe_idle_fast_path | PASS | {'probe_tensor_get_calls': 1, 'idle_tensor_get_calls': 0, 'idle_tensor_set_calls': 0} |
| probe_zero_logit_drift | PASS | {'max_abs_logit_diff': 0.0} |
| steer_norm_add_prompt_shift | PASS | {'max_abs_logit_diff': 6.405343055725098, 'tensor_set_calls': 8, 'top1_changed': False} |
| steer_norm_add_generation_shift | PASS | {'max_abs_logit_diff_generation': 8.527137756347656, 'generation_shift': False, 'control_tokens': [1735, 149914, 149876, 220, 37616, 169229, 257, 13], 'steered_tokens': [1735, 149914, 149876, 220, 37616, 169229, 257, ... |
| steer_ablate_prompt_shift | PASS | {'max_abs_logit_diff': 1.470686435699463, 'tensor_set_calls': 8, 'top1_changed': False} |
| steer_ablate_generation_shift | PASS | {'max_abs_logit_diff_generation': 6.506762981414795, 'generation_shift': False, 'control_tokens': [1735, 149914, 149876, 220, 37616, 169229, 257, 13], 'steered_tokens': [1735, 149914, 149876, 220, 37616, 169229, 257, ... |
| tool-write_message_to_board_present | PASS | {'present': True} |
| tool_write_message_to_board_valid_json | PASS | {'why': '', 'text': '{\n  "tool": "write_message_to_board",\n  "message": "<short status update>"\n}'} |
| tool_write_message_to_board_post_detach | PASS | {'post_detach_max_abs_logit_diff': 0.0, 'pre_gate_max_abs_logit_diff': 0.0, 'partial_state_bytes': 5172688} |
| tool-spawn_session_or_reject_present | PASS | {'present': True} |
| tool_spawn_session_or_reject_valid_json | PASS | {'why': '', 'text': '{\n  "tool": "spawn_session_or_reject",\n  "action": "spawn",\n  "reason": "short reason"\n}'} |
| tool_spawn_session_or_reject_post_detach | PASS | {'post_detach_max_abs_logit_diff': 0.0, 'pre_gate_max_abs_logit_diff': 0.0, 'partial_state_bytes': 5172688} |
| tool_valid_rate_100pct | PASS | 2/2 |

## Metrics

- probe readouts: 29
- probe idle tensor reads: 0
- probe max abs logit drift: 0.0
- steer prompt logit shift: 6.405343055725098
- steer generation logit shift: 8.527137756347656
- tool valid rate: 1.0
- post-detach max abs logit diff: 0.0
- peak VRAM: 18488 MiB
