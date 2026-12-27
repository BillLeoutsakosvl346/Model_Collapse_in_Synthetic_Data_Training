# Does sampling change the effect of added synthetic data?

Keep all 100,000 original real pairs. On the exact 100,000 extra prompts used in [greedy augmentation](../smollm2_sgd_greedy_augmentation/README.md), sample one continuation per prompt. Compare against the earlier greedy answers and the [matched real answers](../smollm2_sgd_real_augmentation/README.md). Only the source of the additional continuations changes across these three 200,000-pair conditions.

## Training and evaluation

1. Begin with the original pretrained SmolLM2-135M checkpoint. At the start of each subsequent cycle use this run’s own previous terminal checkpoint.
2. Provide BOS and each new 64-token prompt. Draw 64 new tokens sequentially from the model distribution at temperature 1, with top-k disabled, top-p 1, one beam, repetition penalty 1 and the same fixed-length constraint. The coordinator removes the extra real answers from the temporary disk before this condition starts.
3. Use a separate deterministic sampling stream per batch, keyed by seed 42, checkpoint, generation, prompt hash, purpose, offset and batch size. Restore the training RNG after generation. Freeze all 10,000 answers before training.
4. Append those pairs to 10,000 original real pairs and use the same seeded shuffle, loss mask and constant-rate SGD as the [all-real control](../smollm2_sgd_real_augmentation/README.md). Train once on each of ten fresh chunks. This gives 1,570 updates and 12.8 million scored targets.

The primary outcome is final held-out real continuation perplexity. Compare the full trajectory and the source-specific loss, gradient and held-out update measurements. A smaller conditional penalty from the synthetic gradient would support the idea that greedy decoding reinforces the model’s preferred answers. Sampling can still reinforce errors. A single trajectory cannot establish a general effect.

The 256-prompt **output probe stays greedy** at all eleven evaluations. This allows comparison of diversity and repetition with the other conditions without changing the decoding method at measurement time. The 128-pair real update probe, complete validation and test collections and five secondary collections are also unchanged.

## Execution

The [offline input checks](../../docs/validation/2026-12-21_sgd-augmentation-controls-inputs.json) cover every prompt. The [GPU smoke configuration](smoke.yaml) uses two cycles of 400 real and 400 sampled pairs, including one interrupted step and replay. The [paired launcher](../smollm2_sgd_real_augmentation/README.md#execution) schedules this condition automatically after the real control for both acceptance and [full training](full.yaml). Submit the pair only once. The temporary Pod exports verified small measurements and discards models and generated training pools.

```powershell
python -m model_collapse status RUN_ID
python -m model_collapse fetch RUN_ID --metadata-only
python -m model_collapse validate RUN_ID
python -m model_collapse report RUN_ID
```
