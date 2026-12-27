# SmolLM2 best-of-ten GPU validation

**Validation passed.** The two-cycle check on an RTX PRO 4000 Blackwell covered generation, selection, training, replay, evaluation, private export and automatic deletion. It cannot answer whether selection improves full-run perplexity.

[Method](../../comparisons/smollm2_sgd_best_of_ten_augmentation/README.md) · [Acceptance record](../../docs/validation/2026-12-22_sgd-best-of-ten-acceptance.json) · [Metrics](generated/analysis-1797933838858022800/metrics.csv) · [Selection data](generated/analysis-1797933838858022800/selection.csv) · [Per-update measurements](generated/analysis-1797933838858022800/per_update.csv)

## What selecting the highest grade did

Each cycle used 400 disjoint additional prompts, ten draws per prompt, and 400 original real pairs. Compare 400 first draws with 400 winners on the same prompts. The first draw for cycle 1 matched the historical sampling smoke exactly. Cycle 2 used this run’s own terminal checkpoint.

| Cycle | Mean grade, first → selected | Within-answer repeated token four-grams | Pooled distinct-2 | Word entropy, bits |
| --- | ---: | ---: | ---: | ---: |
| 1 | 63.42 → 91.58 | 0.873% → 0.193% | 77.40% → 75.00% | 10.18 → 9.82 |
| 2 | 70.88 → 95.31 | 0.561% → 0.320% | 75.97% → 74.18% | 10.07 → 9.84 |

Repetition within individual answers fell. Across answers, selection also reduced the variety of token pairs and shifted word frequencies toward a more concentrated distribution. Common adjacent word pairs receive high grades, which could favour familiar phrasing. Compare [within-answer repetition](generated/analysis-1797933838858022800/candidate_mean_within_repeated_4gram_rate.png) with [pooled word entropy](generated/analysis-1797933838858022800/candidate_word_entropy_bits.png). Only the full comparison can measure the downstream difference against the earlier single-draw run.

## Checks

- All 24 focused tests passed. A fresh reviewer checked the scorer, control matching, held-out isolation and cloud safeguards. The integer 20% veto threshold, independent rescore, model and tokenizer preflight, billing coverage, and cross-stage identities were checked after review. The final implementation reproduced all 1,000 pilot scores and 100 winners.
- An independent calculation verified 8,000 GPU candidate scores and 800 winning rows. The two cycles rejected 38 and 19 candidates. There were 53 and 77 first-place ties resolved by draw order and no all-veto fallbacks.
- Each cycle used seven updates at SGD 0.01 including a 32-example tail. The interrupted eighth update replayed once. This gives 14 accepted updates and 15 physical updates. Maximum relative gradient reconstruction error was 5.07 × 10⁻⁷. Both terminal checkpoints reloaded and matched.
- All three private measurement bundles were restored and verified. The Pod was removed. No paid volumes were allocated. Checkpoints, losing candidates and bulk training arrays were discarded. Guarded validation cost was at most $0.141 for 791.4 seconds from creation through confirmed deletion.

## Launch estimate

Projecting from 260 generation batches to 31,300 gives 14.77 hours of generation. Training and diagnostics add 1.98 hours, with evaluation, scoring, exports and setup bringing the total to 17.76 hours, about $10.17 including temporary disk. The initial admission check requires 26.81 hours with the 50% margin and 600 seconds of added buffers. That exceeds the 23-hour deadline. Launch was withheld at this check.
