# M5: Continuous <latent_post> Neuralese

schema: `m5_neuralese/v1`
mode: `gpu`

| gate | result | detail |
| --- | --- | --- |
| sender_step_reduction_ratio | PASS | 7.229 >= 4.0 |
| stage2_non_inferior | PASS | 1.0000 >= 1.0000 - 0.02 |
| stage2_absolute | PASS | 1.0000 >= 0.9 |
| lora_hot_swap_ok | PASS | True is True |
| lora_post_detach_max_logit_diff | PASS | 0.0 == 0.0 |
| peak_vram_mib | PASS | 19739 <= 22323 |

## Metrics

- sender steps: K=4 vs English 28.916666666666668 (7.229166666666667x fewer)
- English receiver accuracy: 1.0
- Stage 1 projector accuracy: 1.0
- Stage 2 projector accuracy: 1.0
- LoRA hot swap: True; post-detach max logit diff: 0.0
- peak VRAM: 19739 MiB

Artifacts: `receiver_lora.gguf`, `latent_dataset.npz`, `summary.json`.
