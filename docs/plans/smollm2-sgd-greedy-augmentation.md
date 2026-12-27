# Does adding 100,000 greedy completions improve SmolLM2?

**Planning record, 19 December 2026.** One new experiment. Execution includes a post-code review, a short GPU acceptance test and automatic launch after all gates pass. No sampling, order sweep, learning-rate search or historical reruns.

## 1. Research question and comparisons

Keep all 100,000 original real training pairs. Supply 100,000 additional model-generated continuations on disjoint real prompts. Does the resulting model predict unseen real continuations better than the existing real-only model?

| Condition | Real targets | Generated targets | SGD updates | Cycle-10 test perplexity |
|---|---:|---:|---:|---:|
| [Real-only control](../../reports/20261114T001352Z-full-completion64-mixtures/report.md) | 100,000 | 0 | 790 | 17.726 |
| [50% replacement control](../../reports/20261114T150912Z-full-completion64-mixtures/report.md) | 50,000 | 50,000 | 790 | 18.586 |
| New 50% augmentation | 100,000 | 100,000 | 1,570 | To measure |

Primary outcome is terminal token-weighted test NLL and its exponential, corpus perplexity, relative to the real-only control. Report the entire trajectory. Use the same frozen evaluation arrays, verify the pretrained baseline and confirm matching scientific settings before joining records. Distinguish conditions by training policy and source counts, never fraction alone. Compare by cycle and by actual optimizer update on the shared range. Only the new run and real-only control have equal cumulative real exposure at each cycle.

This tests the combined effect of extra prompts, generated targets and additional optimization. The single seed, larger final batches, different update counts and historical controls limit causal claims. A single mixed run cannot establish an optimal ordering. A small difference does not establish a reproducible gain.

## 2. Prepare inputs on CPU

- Add a named one-arm comparison under `comparisons/smollm2_sgd_greedy_augmentation/` with full and smoke configurations, methodology and a distinct acceptance identity. Reuse the [SGD recipe](../../comparisons/smollm2_sgd_greedy_mixtures/README.md), shared completion coordinator and training engine.
- Verify the original local SmolLM2 FineWeb-Edu bank against its pinned manifest and file index. Preserve its ten original chunks, all real continuations, held-out assignments, evaluation arrays, secondary corpora and probe identities. Upload only verified inputs needed for the run. Do not rely on deleted Runpod buckets.
- Build a separate deterministic collection of ten disjoint prompt chunks from the pinned FineWeb-Edu sample-10BT stream and tokenizer. Use the original within-document 128-token window convention, retaining only the first 64 tokens as generation input. Never expose the corresponding real answers to generation or training.
- Exclude all original training and held-out documents, including secondary evaluations. Apply document ID, normalized URL, normalized text and sliding 64-token passage checks. Enforce separation across new chunks and unique prompts. Use seed 42 and record source revision, shard order, offsets, selections, exclusions and hashes. Inspect paired examples, verify zero prohibited overlap and freeze both input manifests before renting compute.

## 3. Train once on each mixed chunk

1. Start from the identical pinned pretrained SmolLM2-135M base. Evaluate it at cycle zero. Use the verified historical constant learning rate of 0.01. No calibration weights or smoke weights enter full training.
2. Before each cycle, generate 10,000 completions using that cycle's entering checkpoint, beginning with the pretrained model. Use greedy decoding, exactly 64 new tokens, repetition penalty 1.0 and the original length constraints. Freeze and verify all targets before changing weights.
3. Join the new prompt/target pairs with that cycle's original 10,000 real pairs. Retain aligned labels, row identities, generator and initializer hashes. Apply the engine's seeded shuffle exactly once. Every row appears once per cycle. The 50/50 ratio is exact across the cycle. Individual batches can vary.
4. Use BOS plus 64 visible prompt tokens plus 64 continuation tokens. Score only the continuation. Preserve plain SGD, FP32 with TF32 disabled, no momentum, decay, clipping or scheduler, microbatch 32 and effective batch 128. Carry weights and training RNG. Evaluate and retain the terminal epoch only until its dependent work completes.
5. Verify 156 full updates and one 32-example tail per cycle, normalized by the actual scored tokens. Ten cycles give 1,570 updates, 100,000 generated training continuations and 12.8 million scored target exposures. Derive scheduling, accounting, stage validation and forecasts from assembled rows separately from original bank size.

## 4. Preserve all prior measurements

- Record all eleven baseline/terminal evaluations. Keep validation/test token-weighted NLL and perplexity, median and P95 example NLL, optimization and post-epoch training loss, and separate secondary evaluations on FineWeb-Edu, WikiText-103, C4, PG-19 and AG News.
- On the original 256-prompt greedy probe retain decoded examples and bounded token arrays, pooled and within-output entropy, distinct-n, repeated four-grams, duplicate and newline statistics. Preserve the previous metric definitions and denominators.
- For each update retain counts, token denominators, mean and weighted source losses, shares, combined and component gradient norms globally and per layer, cosine alignment, cancellation, reconstruction error, update size, learning rate, source schedule and timing. Keep actual combined SGD authoritative.
- Score unchanged, real-component, synthetic-component and combined states on the same 128 held-out validation pairs from identical starting weights. Keep per-example NLL arrays, perplexities, conditional effects, interactions, symmetric allocations, numerical flags and document-bootstrap inputs. No evaluation gradients or RNG changes enter training.
- Export attempt-aware journals and verified summaries. Report token-weighted and mean-batch shares separately, and distinguish full updates from tails. Preserve throughput, peak memory, costs, configuration, environment, hashes and lineage. Produce CSV/JSON and square plots from exported records alone, including historical trajectories and source effects. Check the export against the prior report schemas.

## 5. Enforce disposal before paid execution

Follow the [artifact policy](../artifact-retention.md). Use one temporary Pod with container disk only. Explicitly disable persistent mounts, paid backup volumes and checkpoint uploads. Verify the actual mount layout and available working space. Do not deploy the legacy retention path.

- Establish a private, verified free destination for small results. Prove a round trip and checksum before provisioning. Allowlist files. Never export weights, model caches, optimizer states or full generated training arrays.
- Verify each checkpoint and measure all model-dependent statistics while it exists. Keep only the current and in-flight states needed for handoff or a bounded local replay. Incrementally export measurements, verify a fresh read against their hashes, then discard obsolete weights, targets and temporary state. Preserve result manifests, model hashes and disposal receipts.
- Establish detached supervision, an independent watchdog and bounded deletion protection before lengthy setup. Bind cleanup to the exact run, launch and Pod with an explicit empty volume association. Cover success, bootstrap errors, worker loss, export failure and budget exhaustion. Terminate the Pod on completion. Verify disappearance externally and close ledger intervals. Retry transient cleanup errors for at most one hour after compute stops. Do not rely on a process inside a stopped Pod to confirm deletion.
- Treat incomplete exports as incomplete runs. Preserve verified partial results if recovery fails. Never leave paid disks awaiting manual retrieval. After Pod loss or disposal, weight-based resume and arbitrary new checkpoint analyses are unavailable. Keep existing private state, original data and historical evidence intact.

## 6. Review, smoke and launch gates

1. Run focused offline checks for deterministic document exclusion, exact counts, row alignment and shuffle, conditional-loss arithmetic, unchanged probes, carry-over, component reconstruction, shadow equality, RNG isolation, the 32-row tail, corrupt inputs, failure cleanup, results-only replay and historical compatibility. Test simulated process, export and provider failures. Verify reporting in an empty workspace containing only exported evidence and historical reference measurements.
2. Obtain an independent **post-code** subagent review of data separation, source attribution, checkpoint lineage, budget guards and teardown. Resolve material findings and rerun affected checks. Freeze source, configuration, bank, probes and retention policy for acceptance.
3. On one matching RTX PRO 4000 Blackwell, run two successive smoke cycles of 400 real plus 400 generated pairs each. Use production batch sizes, 128 validation/test pairs, the unchanged 128-pair update probe and 32 generated probe prompts. Verify 14 completed updates including two 32-pair tails. Inject one training interruption after the first update of cycle two. Verify step 8 replays once and report 15 physical updates if successful.
4. Verify changing weights, finite losses, checkpoint reload, second-cycle generation from the first checkpoint, all journal rows and probe arrays, identical shadow/actual updates, continued progress across SSH disconnection, durable results recovery, plots without weights and provider-confirmed Pod deletion. Acceptance fails if data, metrics or teardown checks fail.
5. Refresh the forecast with measured generation, full-batch training including diagnostics, evaluation and export rates. Automatically launch the single full arm after acceptance, funding and cleanup checks pass. Verify the new Pod, deadline, watchdog, real training progress and first durable results before reporting laptop independence. Save the ID and status/fetch/report commands. Verify final result inventory and provider deletion separately before claiming completion.

## 7. Spending and duration

Proposed execution limits are **$8 total including a $2 reserve**, with a combined **$0.20 and 15 paid minutes** for all smoke attempts inside that allocation. Respect the existing $130 cumulative and $6.10 setup ceilings. No top-ups or payment changes. Reconcile stale local storage intervals against provider evidence without rewriting original receipts or double-counting debits. Require verified headroom, exact hardware, matching image, private capacity and independent cleanup before spending.

The [historical benchmark](../validation/2026-11-14_sgd-mixtures-setup.json) scaled to this workload gives about 4.2 hours before margins and 6.6 hours with the previous safety margin and overhead. At the planning rate of $0.57/hour that is roughly $2.37–$3.75 GPU cost before smoke and temporary disk charges. Recheck live price, capacity and credit at execution. Do not extend caps silently.
