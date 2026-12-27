# Does adding 100,000 greedy completions improve SmolLM2?

**Real-only training gave the lowest test perplexity.** Keeping all the real data and adding the same number of generated examples raised final perplexity by 5.00% relative to the real-only control. The two 50% mixtures finished 0.027 perplexity points apart. The ordering of those two arms changed during training.

![Test perplexity by cycle](figures/test_perplexity.png)

## What changed

The [experiment](../../comparisons/smollm2_sgd_greedy_augmentation/README.md) reused the 100,000 original real prompt and continuation pairs. Each cycle, the entering checkpoint completed 10,000 fresh, separate 64-token prompts greedily. Training began only after freezing these 64-token continuations. We shuffled the 20,000 pairs together and scored only the continuations. The recipe used SmolLM2-135M, seed 42, FP32 and plain SGD at 0.01.

**Table 1.** Final corpus perplexity on the same real evaluation pairs. Lower is better. The common pretrained checkpoint scored 18.215 on validation and 17.958 on test.

| Training set | Real | Generated | Updates | Validation | Test |
|---|---:|---:|---:|---:|---:|
| Real only | 100,000 | 0 | 790 | 17.998 | **17.726** |
| 50% replacement | 50,000 | 50,000 | 790 | 18.877 | 18.586 |
| 50% augmentation | 100,000 | 100,000 | 1,570 | 18.916 | 18.613 |

The augmented run peaked at 19.299 in cycle 2. It recovered to 18.460 in cycle 9, then ended at 18.613. It trailed the real-only control at every measured cycle. At equal update count, the smaller [128-pair validation probe](figures/matched_steps.png) also favored real-only training. At update 790 its perplexity was 18.114 for real-only, 18.924 for replacement and 19.042 for augmentation. These are separate from the full test scores.

## What the two sources did

At each update we scored the combined step and two temporary steps from the same weights on the fixed real probe. Each source kept its original batch weight. Removing a source left the denominator unchanged.

- Including the synthetic component increased probe NLL relative to the real component alone on **1,570 of 1,570 updates**. Including the real component reduced probe NLL relative to the synthetic component alone on all 1,570.
- The [gradients](figures/gradients.png) had negative cosine similarity throughout, averaging −0.773. Their lengths and directions alone cannot tell us whether the step helped predictions.
- Real targets contributed 82.9% of [token-weighted training loss](figures/loss.png) in cycle 1 and 93.8% in cycle 10. The synthetic answers became easier for the model to predict. Loss share does not measure held-out benefit.

![Conditional validation effects](figures/effects.png)

These are individual step comparisons along one trajectory. Their conditional effects can interact. Summing them cannot recover how a separately trained real-only model would have evolved.

## Output quality and limits

**Table 2.** Greedy completions on the same 256 validation prompts at cycle 10. Distinct-2 pools token pairs. Repetition measures the mean share of repeated four-token phrases within each continuation.

| Condition | Pooled entropy (nats) | Distinct-2 | Repeated four-grams |
|---|---:|---:|---:|
| Real only | 5.959 | 41.0% | 31.2% |
| Replacement | 6.052 | 38.0% | 46.3% |
| Augmentation | 6.027 | 34.9% | 51.2% |

The two mixed runs had similar test perplexity, yet augmentation produced [more repetition](figures/mean_within_repeated_4gram_rate.png) and [less variety in adjacent token pairs](figures/distinct_2.png). A plausible explanation is that greedy targets keep reinforcing familiar continuations even on new prompts. This pattern is consistent with the immediate effects on real predictions.

The experiment rules out losing half the original real examples as a necessary condition for the observed deterioration. It leaves the extra prompts, extra updates and generated targets intertwined. One seed with historical controls cannot establish a universal effect or a reliable difference between the two 50% conditions.

## Evidence and cost

All eleven measurement archives were recovered and checked against their seals. The 1,570 updates covered 12.8 million scored target tokens. Runpod billed 3 h 50 min 29 s for the full job and $2.26 including validation and temporary disk. No Pods or network volumes remained. Trained weights and optimizer states were deliberately discarded.

[Completion receipt](../../docs/validation/2026-12-21_sgd-augmentation-completion.json) · [Cycle comparison](records/comparison.csv) · [All cycle metrics](records/metrics.csv) · [Source contributions](records/source_summary.csv) · [Per-update measurements](records/per_update.csv) · [Secondary evaluations](records/secondary.csv)
