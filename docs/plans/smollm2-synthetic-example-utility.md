# Phase 1 — Which synthetic continuations help the model predict real text?

**Proposed plan.** Approval covers implementation, one independent post-code review, a short Runpod acceptance test and automatic launch of this diagnostic after all gates pass. Planning changes no spending limits and starts no compute. The larger augmentation experiment is a separate decision.

## 1. Question and success criterion

Can a score computed before an SGD update identify synthetic continuations that make a small model better at predicting other real documents? Measure each candidate's contribution to a realistic batch, then test whether the same ranking works after some real-data training.

The [previous split-probe analysis](../../reports/20261224_sgd-augmentation-transfer/transfer.csv) found a weak association between synthetic training loss and benefit at the batch level. It cannot identify which examples helped. The longer-term target is to beat the 100,000-real-pair control (test perplexity 17.726). This phase evaluates immediate effects only.

## 2. Freeze inputs and separate scoring from evaluation

Use a dedicated diagnostic under `comparisons/smollm2_synthetic_example_utility/` with smoke and full configurations. Reuse the [sampling protocol](../../comparisons/smollm2_sgd_sampling_augmentation/README.md), the existing grader, continuation masks, SGD arithmetic and temporary cloud lifecycle. Verify published and local bank manifests, source rows, normalized document identities and exact 64-token passage separation before provisioning.

- Student M0 is `HuggingFaceTB/SmolLM2-135M` at `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`. Teacher is [SmolLM2-1.7B base](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B/tree/effd688a12921b4cc83e3312b6feb579f70f9c71) at `effd688a12921b4cc83e3312b6feb579f70f9c71`. Both tokenizer.json files matched SHA-256 `9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c` at planning. Recheck hashes, token IDs and special tokens before scoring. Run the teacher locally on the temporary GPU. It grades the same tokens, without generating or editing data.
- Use the existing additional FineWeb-Edu prompt bank. Draw 1,024 prompts from 1,024 distinct documents in chunk 1, using seeded selection without replacement. Each prompt gets two independent, reproducibly seeded draws from M0. Keep all 2,048 including ties, duplicates and grader vetoes. Use 64 prompt tokens, 64 generated tokens, temperature 1, top-p 1, top-k disabled, one beam and the earlier fixed-length constraints. No authentic extra answers enter the scoring path.
- Use original real training chunk 2 for 1,024 background pairs and chunk 3 for a frozen 1,024-document scoring reference. Reserve 128 different documents from chunk 10 as the real audit panel, one pair each. Report both predeclared 64-document halves and the full panel. Exclude these documents from the grader, reference, model adaptation and update batches. The historical grader fits on chunks 1–8 and calibrates on chunk 9. Leave formal validation, test and the historical validation probe untouched.
- M0 is the primary checkpoint. For a robustness check construct M1 from M0 with one real-only pass on original chunk 1, using the existing shuffle and 79 SGD updates. Verify the replay against historical cycle-1 training evidence where available. Repeat every candidate measurement from this same M1, keeping M0-generated candidates frozen to isolate changes in their usefulness. Label M1 as a new real-only replay and distinguish it from a later recursive model.
- Use seed 42, FP32 with TF32 disabled, plain SGD at 0.01, microbatch 32 and effective batch 128. No momentum, clipping, regularization or schedule. Inputs include BOS and prompt for attention. Only 64 continuation tokens contribute to loss. Disable dropout and preserve RNG state. Hash the inputs, split assignments, draws, mask policy, configuration and source before analysis.

## 3. Measure one example at a time

Build 16 fixed backgrounds of 64 real pairs and 64 synthetic prompt slots. Randomly preassign one of the two draws as the background answer in each slot before computing scores. For each slot keep the other 127 examples fixed, including 64 real and 63 synthetic. From identical starting weights evaluate three temporary updates.

1. Leave the slot empty by masking only its loss. Retain the full denominator of 128 × 64 scored positions.
2. Fill it with answer A at normal strength.
3. Fill it with answer B at the same strength.

Every candidate therefore competes with a blank and another answer to the same prompt. Restore the checkpoint after each intervention. No diagnostic step feeds the next one. Use the ordinary training path to compute the full background update, then cache sums where useful. Check an independent subset against direct masked backward passes for all three variants, including realistic rounding error. Keep scratch tensors bounded and never update from audit gradients.

For candidate i, let gᵢ be its gradient of mean continuation NLL. Let θ₋ᵢ be the temporary weights after the other 127 terms, each divided by 128. Measure

```text
θᵢ = θ₋ᵢ − (0.01 / 128) gᵢ
benefitᵢ = NLL_audit(θ₋ᵢ) − NLL_audit(θᵢ)
```

All training gradients in that calculation are evaluated at the same starting checkpoint. Positive benefit means better predictions on real text. Compare A and B directly on the same audit documents. Measure a numerical floor with identical-answer and zero-gradient controls, repeatability checks and direct-versus-cached calculations. Aggregate unrounded token losses in FP64. Flag unresolved differences and preserve raw values. Do not inflate the step size or count weak effects as confirmed wins.

## 4. Every candidate has its own record

Require exactly 2,048 candidate identities and 4,096 unique candidate/checkpoint records. Save a joinable CSV or Parquet table, schema, compact per-document loss arrays and a small set of readable paired examples. Include both helpful and harmful cases plus disagreements between scores and measured benefit.

| Field group | Measurements retained for each candidate |
| --- | --- |
| Provenance | Candidate, prompt, source-document and sibling IDs, source offset, seed, draw, input/target hashes, generator, checkpoint, reference, background and slot, attempt ID |
| Learning difficulty | Student mean continuation NLL and perplexity before, after the blank update and after inclusion, loss change attributable to inclusion, weighted loss term and share of the filled batch, token count |
| Teacher | Teacher conditional NLL/perplexity, mean log probability and teacher advantage in nats per token (student NLL minus teacher NLL) |
| Text | Original 0–100 grade, word order, lexical diversity, prompt overlap, copying and repetition penalties, all veto flags, word and sentence lengths with boundary flags, token/word entropy, distinct-1/2/3, repeated four-grams, exact duplicates and newline share |
| Gradients | Raw and batch-weighted L2 norm, SGD displacement, dot product and cosine with the separate real reference gradient, predicted first-order benefit (0.01 / 128 times the dot product), layer summaries and undefined-cosine flags |
| Actual effect | Audit NLL and perplexity at the starting, blank and filled states, paired per-document NLL differences, mean benefit, uncertainty and numerical-resolution flags, difference versus sibling |

Keep predictions available before training separate from diagnostic labels such as the after-update loss. Save sentence-length statistics as fragment-sensitive measurements because 64 tokens can cut a sentence. Corpus-level statistics remain in separate aggregate tables. Verify exact row coverage, both checkpoint identities, finite results, explicit missing-value reasons and checksums before declaring success. Keep small measurements and examples only. Discard weights, full gradients, optimizer state and bulk generated arrays after verified export.

## 5. Decide whether a filter is worth testing

Preassign 512 prompts to exploration and 512 to confirmation, keeping siblings together and balancing backgrounds. Inspect exploratory data only until the score definitions, ranking directions and decision rule are frozen. Use disjoint background blocks for confirmation. The primary predeclared score is the gradient dot product. Compare the existing text grade, teacher likelihood, teacher advantage, student loss and gradient norm. Probe extreme difficulty and nonlinear patterns on the exploratory half. No fitting to audit results from confirmation prompts or to formal validation/test data.

- For each score, compare the chosen answer's gain with the average of both answers, which is the expected gain of random choice. Resolve score ties by averaging. Test whether the chosen examples also improve on the empty slot.
- Report rank correlations, mean benefit by score decile, the best-ranked half against random retention at equal count, within-prompt wins and unresolved cases. Show ranking consistency and effect sizes at M0 and M1. Identify similarities among helpful or harmful examples without claiming universal quality.
- Report uncertainty using paired resampling of background blocks and audit documents, preserving sibling pairs. State the small number of independent backgrounds and the shared audit panel. Report exploratory comparisons separately. Use the first audit half for exploration and the second for confirmation, then the combined panel descriptively.
- Advance a single rule only if it beats random selection on confirmation data, improves on the blank on average and retains the direction at M1. Report inconclusive results when uncertainty or measurement noise prevents a decision. A future matched selected-versus-random augmentation experiment is required to establish improvement over 17.726.

Produce square plots of score against gain, predicted versus measured gain, winner versus random and blank, and M0 versus M1. Include example pairs, endpoint tables, timings, peak memory, costs and a concise recommendation.

## 6. Review, test and launch after approval

1. Implement the diagnostic and targeted offline tests. Cover document separation, fixed seeds, original masks and denominator, zero and duplicate cases, exact source placement, dot-product sign, independent scratch tensors, checkpoint/RNG isolation, teacher token identity, replayable shards, complete exports and budget/ownership safeguards. Use controlled synthetic tensors to check expected effects without forcing a sign on real data.
2. Get one fresh subagent to review the finished code for scientific validity, leakage, numerical sensitivity, individual attribution, recovery and disposal. Resolve findings, rerun affected tests and freeze source/configuration identities.
3. Run a small production-path GPU smoke test on 16 disjoint prompts with two draws each at M0 and after one real SGD step. Include the same full batch denominator, 64 real rows, other synthetic fillers, the 128-document panel and both models. Check all 64 records, a direct independent calculation, noise controls, detached progress, private result export and confirmed deletion. Use distinct smoke documents and exclude smoke outputs from the main analysis. Block launch on missing metrics, contamination or inadequate precision.
4. Refresh the forecast using measured sampling, teacher scoring, backward passes, audit forwards and export. After acceptance and admission pass, launch the full diagnostic automatically. Verify the supervisor, independent watchdog, durable export and advancing candidate measurements across disconnected SSH sessions before telling the user the laptop can close.
5. On completion, validate receipts and tables, retrieve measurements, generate the report and confirm no task-owned Pod or disk remains. No further augmentation training starts under this plan.

**Proposed spending limits.** Use one RTX PRO 4000 Blackwell at the historical $0.57/hour or less, rechecking live capacity, prices, existing credit, setup headroom and the ledger first. Allow $4 total including a $2 reserve. Cap all smoke attempts together at $0.20 and 15 paid minutes, with a combined three-hour paid deadline across all phases, also subject to the tighter cost limits. Keep cumulative $134 and historical setup $6.10 unchanged. No credit purchases, persistent volumes or paid backup. Require forecast with padding to fit before launch. Export checksummed results incrementally to existing private storage. Protect shutdown from Pod creation, terminate only the verified task-owned Pod on completion or failure, and bound independent cleanup retries to one hour. No weights survive the job.
