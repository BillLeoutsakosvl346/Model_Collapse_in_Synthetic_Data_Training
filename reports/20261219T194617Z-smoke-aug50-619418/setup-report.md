# Additional greedy completions · GPU validation

**Passed on 19 December 2026.** The two-cycle smoke test verifies the training and disposal workflow. Its held-out samples are too small for the research comparison. Use the ten-cycle experiment for that question.

The [protocol](../../comparisons/smollm2_sgd_greedy_augmentation/README.md) keeps the original real training pairs and adds an equal count of disjoint prompts with newly generated targets. An independent reviewer checked all 112 indexed bank files and found zero exact matches for the 100,000 new prompts across saved training, primary and secondary evaluation arrays. The [bank summary](../../comparisons/smollm2_sgd_greedy_augmentation/data_summary.json) records 12,574 source documents and per-cycle identities. The finite overlap checks cannot establish novelty with respect to pretraining.

## What passed

- 192 focused offline tests passed. A post-code review identified failure modes in Pod ownership, ambiguous provisioning, budget accounting and reporting without local files. The launcher now records pending creation before a provider request, checks live mounts before deletion and gates acceptance on combined validation usage. The archive retains the abandoned journal and the report reads the verified baseline config.
- The GPU used FP32 SmolLM2-135M on an RTX PRO 4000 Blackwell, Torch 2.8.0+cu128 and Transformers 4.37.2. Both cycles trained on 400 original real and 400 additional generated pairs. The model generated all 400 targets before each training stage. The second generator was the first updated checkpoint.
- Each cycle had six 128-pair updates and one 32-pair update. Both terminal reloads matched their selected tensor hashes. SGD remained at 0.01 with no optimizer history or scheduler. The direct continuation-loss check had zero observed difference at baseline and both endpoints.
- The maximum relative gradient reconstruction error was 3.57 × 10⁻⁷ or less. All 14 accepted updates preserved RNG and model mode, and the combined shadow update matched the actual one. The injected interruption at step 8 produced one additional physical update. Its four held-out scores matched after replay within 10⁻⁶ NLL. Only the completed attempt contributes to the plots.
- After closing setup SSH the supervisor and watchdog continued independently. Three private archives totaling 156,110 bytes passed retrieval and integrity checks. Reanalysis used no model checkpoint, optimizer state or generated training arrays. The disposable Pod was confirmed absent via the Runpod API with no network volume attached.

The creation-to-verified-absence interval was 357.12 seconds, giving a conservative upper estimate of $0.064. Provider billing was still settling when the acceptance record was written.

## Forecast for one full experiment

| Measured quantity | Value |
|---|---:|
| Full training step with diagnostics | 4.54 s |
| Greedy generation | 1,565 new tokens/s |
| Primary evaluation | 18,089 scored tokens/s |
| Secondary evaluation | 29,502 scored tokens/s |
| Longest stage export | 33.90 s |
| Central estimate | 4.01 h, $2.28 GPU |
| Padded estimate at the guard rate | 6.09 h, $3.90 |

The [two-cycle diagnostics](validation/effects.png), [measurements](validation/metrics.csv), [source contributions](validation/source_summary.csv) and [per-update records](validation/per_update.csv) are validation evidence. These figures are intentionally separate from the historical full-data controls.
