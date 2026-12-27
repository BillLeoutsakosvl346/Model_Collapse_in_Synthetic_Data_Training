# Which synthetic answers improve the model, and why does greedy training deteriorate?

Research backlog, 27 December 2026. All training below is proposed. No launch or spending is scheduled.

## What we can already check

The [individual-answer study](../../reports/20261225T215215Z-full-utility-ec62f6/report.md) measured the effect of filling one slot alongside 64 real and 63 synthetic examples. The earlier question was “Did the answer help relative to leaving the slot empty?” The next question is “Will training on those answers alone beat the untouched model?”

For example, consider prompt 641 at the original pretrained SmolLM2-135M checkpoint (M0). Lower real-text negative log-likelihood (NLL) is better.

| One temporary step | Real NLL | Change from M0, millionths of a nat/token |
|---|---:|---:|
| Untouched M0 | 2.937460 | 0 |
| Other 127 examples alone | 2.937496 | +35.47 |
| Same 127 plus answer A | 2.937437 | −23.72 |
| Same 127 plus answer B | 2.937464 | +3.48 |

Both answers helped relative to the empty slot. Only A took the whole batch below the starting loss. Neither answer has yet been trained on alone.

This exploratory count uses **all 1,024 prompts and all 128 audit documents**. It differs from the original 512-prompt confirmation analysis. In the [saved individual records](../../reports/20261225T215215Z-full-utility-ec62f6/generated/1798276053/individual.csv), keep checkpoint 0 and classify by `blank − filled` against the recorded numerical floor. Of 2,048 answers, 984 helped, 1,020 hurt and 44 were unresolved. Of the 984, 32 had `filled > start + resolution_floor`. All 32 shared batch background 10. They show that partial correction can occur, but cannot estimate how often it happens in new batches. The floor measures arithmetic precision, not statistical confidence.

## A. Can selected examples improve real predictions?

- [ ] **A1. Train only on the helpful examples.** Start each arm independently from M0. Compare untouched M0, one pass over the 984 helpful synthetic answers and one pass over 984 randomly chosen answers from the original pool. Use no real training targets in either update arm. Match token count, batch sizes, shuffling policy and learning rate. This is a small test of whether individual benefits survive eight consecutive updates. Record the curve after every step. Random draws may overlap the selected set.
- [ ] **A2. Hold the prompts fixed.** For 471 prompts one answer helped and the other hurt. Train separate M0 copies on the helpful, harmful and randomly chosen answers for these same prompts in identical order. As a sensitivity check, 174 prompts also agree on which answer helped and which hurt in each 64-document half separately. This isolates answer choice from topic selection. Try multiple paired shuffles to check order sensitivity.
- [ ] **A3. Separate correction from standalone benefit.** From M0, compare one isolated candidate step at its original 1/128 weight with its marginal effect in several independently drawn batches. Include real-only, synthetic-only and mixed backgrounds. Track which signs reverse. Repeat at M1 after 79 real-only steps, using the same candidates.
- [ ] **A4. Test a score available before the update.** Compare random choice, the original gradient dot product and a variant that measures the real reference gradient after the other 127 examples’ temporary update. Keep the candidate gradient at the starting weights. Vary reference size separately. Use fresh prompts and a larger independent real evaluation panel. Compare win rate and mean NLL gain against both random choice and an empty slot.
- [ ] **A5. Test sustained improvement.** If a prospective rule transfers to fresh data at both checkpoints, compare 100,000 real pairs alone with the same 100,000 plus 50,000 random or 50,000 selected synthetic answers. Match prompts, compute and order across the two augmented arms. Report their extra work relative to the real-only control. The historical [real-only test perplexity](../../reports/20261222_sgd-augmentation-comparison/report.md) was 17.726. Use fresh matched controls for the new comparison.

**Decision for A1.** Lower independent NLL than M0 means absolute improvement. Lower NLL than random indicates a selection advantage. Beating random while losing to M0 means less damage. If both comparisons are favourable, repeat on fresh prompts before claiming transfer. A1–A3 use measured outcomes to select examples, so even a win would leave A4 open.

**Separation and recovery.** Both old audit panels are now selection data. Regenerate M0 answers from recorded prompts and seeds and require exact token hashes before using their labels. The original bulk arrays and trained weights were discarded. If hashes differ, rebuild labels in a new study. Freeze a new evaluation collection disjoint from all scoring, selection and training documents. Use paired document intervals, report training seeds separately, and keep the final test set out of development.

## B. What do the weights do during collapse?

The [previous SGD comparison](../../reports/20261114T001352Z-full-completion64-mixtures/report.md) recorded step lengths and probe losses. [Measured paths](../../reports/20261114T001352Z-full-completion64-mixtures/generated/update-paths-20261227/weight_path.png) and [beneficial versus harmful updates](../../reports/20261114T001352Z-full-completion64-mixtures/generated/update-paths-20261227/steps_help_hurt.png) show why step size alone is insufficient. We need new measurements for the missing angles.

Collect B1–B4 together in one instrumented comparison of **0%, 99% and 100% synthetic targets**. Use ten fresh chunks, greedy generation from each arm’s previous checkpoint, one pass per chunk, FP32 SGD at 0.01, seed 42, 128 examples per update and the historical 16-example tail. Preserve the [original protocol](../../comparisons/smollm2_sgd_greedy_effects/README.md).

- [ ] **B1. Agreement with real data.** At the same weights measure the cosine and dot product of the actual update gradient with a fixed, separate real reference gradient. Record the synthetic component separately where present. Compare predicted and actual changes on different real documents. Never train on either reference or evaluation gradients.
- [ ] **B2. Agreement over time.** Compare consecutive gradients and each cycle’s mean gradient with the preceding cycle. Separate within-cycle and generation-boundary changes. Check whether persistent direction predicts later deterioration.
- [ ] **B3. Net displacement.** Measure the straight-line distance from M0 divided by the cumulative length of all steps. A value near one indicates nearly straight motion. A small value can reflect turns, reversals or high-dimensional noise. Compare against the real-only arm.
- [ ] **B4. Location in the network.** Break down alignment and relative displacement by embedding, attention, feedforward and normalisation weights, from early to late layers. Count shared weights once. Report zero-norm angles as undefined.
- [ ] **B5. Early warning.** Test whether signals appear before the real loss rises. Compare predictions against simply extrapolating recent loss. Freeze the rule before testing on separate runs or seeds.

## Execution order

Start with A1 and A2. Use A3 and A4 to explain the result. B1–B4 share a separate training pass per arm. A5 and B5 require independent evidence before scaling. Retain the usual real-text NLL, perplexity and output diversity measures, small per-step records, hashes and plots. Compute angles during training and discard bulk tensors under the [retention policy](../artifact-retention.md).
