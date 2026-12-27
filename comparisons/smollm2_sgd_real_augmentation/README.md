# Does more real data help at the same training budget?

The [greedy augmentation experiment](../smollm2_sgd_greedy_augmentation/README.md) kept all 100,000 original real pairs and added 100,000 greedy answers to separate prompts. This control uses the **same 200,000 prompts** and supplies the original 64-token FineWeb-Edu answer for each one. The [sampling experiment](../smollm2_sgd_sampling_augmentation/README.md) changes how the extra answers are generated.

| Condition | Original real pairs | Extra real pairs | Extra generated pairs | SGD updates |
| --- | ---: | ---: | ---: | ---: |
| Earlier real-only reference | 100,000 | 0 | 0 | 790 |
| Earlier greedy augmentation | 100,000 | 0 | 100,000 | 1,570 |
| Extra real | 100,000 | 100,000 | 0 | 1,570 |
| Extra sampled | 100,000 | 0 | 100,000 | 1,570 |

## What stays fixed

Each run independently starts at pretrained SmolLM2-135M. For each of ten fresh cycles, concatenate 10,000 original and 10,000 additional rows, then shuffle once with the historical cycle seed. The two sources are interleaved. Only the 64 continuation tokens contribute to loss. Each input starts with BOS and a visible 64-token prompt.

Each cycle has 156 updates of 128 examples and a final update of 32. Training uses microbatches of 32 and FP32 SGD at a constant 0.01 with TF32 disabled, no momentum, weight decay, clipping or schedule. Seed 42 and the terminal weights and training RNG carry forward within each condition. Each run scores 12.8 million training targets.

## Frozen data

The [answer builder](../../model_collapse/science/augmentation_targets.py) reads only the needed part of the pinned FineWeb-Edu sample-10BT shard. It uses the original document, identity hash and non-overlapping 128-token window offset. Every 64-token prefix must match the saved prompt byte for byte before the next 64 tokens can enter the answer bank. We reuse the original full-document exclusions against training and evaluation. No new document selection takes place.

The extra real answers live in the ignored local directory `data/smollm2_augmentation_answers_v1`. Rebuilding needs the two retained banks, the pinned tokenizer and the published source shard. The [input checks](../../docs/validation/2026-12-21_sgd-augmentation-controls-inputs.json) compare all ten full prompt arrays to the [completed greedy run](../../reports/20261219T195320Z-full-aug50-5a15e6/report.md). With the recovered measurement archives in place, run these checks without renting compute.

```powershell
python -m model_collapse.science.augmentation_targets
python -m scripts.data.check_augmentation_controls
```

## Outcomes and interpretation

The primary comparison is final real test perplexity against greedy augmentation at equal updates, with the entire ten-cycle trajectory reported. Also compare against the earlier 100,000 real pairs to see whether doubling real data helped under this recipe. That comparison changes update count. Each run uses one seed.

Record complete held-out NLL and perplexity, secondary evaluations, training losses, 128-pair per-update probe effects and 256-prompt greedy output statistics including entropy, distinct-n and repetition. All 20,000 training rows per cycle are real. The synthetic gradient is zero and its alignment is undefined. The fixed output probe still generates text for evaluation.

## Execution

The [smoke test](smoke.yaml) uses two cycles of 400 original plus 400 extra real pairs. It includes a controlled interrupted step and replay. The same Pod then tests the sampled condition. The [full run](full.yaml) requires acceptance of this exact sequence and a fresh credit check.

The two commands below submit the whole sequence once. The real run owns the Pod. After it exports all measurements and discards its model and extra answers, the sampled run starts from pretrained weights. Use either run ID for status and its own results. Automatic cleanup removes the temporary disk. There is no permanent checkpoint backup or post-disposal resume.

```powershell
python -m model_collapse.cloud.augmentation_pair smoke
python -m model_collapse.cloud.augmentation_pair full
python -m model_collapse status RUN_ID
python -m model_collapse fetch RUN_ID --metadata-only
python -m model_collapse validate RUN_ID
python -m model_collapse report RUN_ID
```
