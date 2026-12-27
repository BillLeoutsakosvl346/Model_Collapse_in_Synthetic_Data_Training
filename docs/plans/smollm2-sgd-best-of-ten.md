# Does best-of-ten selection improve synthetic augmentation?

**Proposed experiment, pending approval.** Run one new condition. Approval covers implementation, independent review, a short acceptance run and automatic full launch after all gates pass, including the limits below. Planning creates no resources and changes no authorizations.

## 1. Decide what would count as an improvement

The primary comparison is final test continuation NLL and corpus perplexity against [the sampled augmentation control](../../comparisons/smollm2_sgd_sampling_augmentation/README.md), `20261221T103239Z-full-augsample-0d3c53`. Use the saved unrounded metrics and check model, data, order, masks, training settings and evaluation hashes before comparison. Report every cycle and the paired change in NLL on identical test documents where those records are available. Any document-bootstrap interval describes evaluation sampling only.

| Historical control | Final test perplexity | Question |
|---|---:|---|
| 100k real + 100k sampled | 17.739 | Does selection help over a random draw? |
| 100k real | 17.726 | Does the extra training improve the starting recipe? |
| 100k real + 100k real | 17.700 | How does it compare with adding genuine text? |
| 100k real + 100k greedy | 18.613 | How does it compare with greedy generation? |

Freeze the rule before the smoke test. Never tune it on held-out outcomes. One seed gives a descriptive comparison. Extra generation costs compute. Later-cycle models and generated answers can diverge from the historical run.

## 2. Implement one matched condition

- Add `comparisons/smollm2_sgd_best_of_ten_augmentation/` with full and smoke configurations and methodology. Extend the single-run augmentation path, sampling, scoring, analysis, measurement export and disposable launcher. Preserve earlier configurations, receipts, results and unrelated local work.
- Start the full run from the exact pinned pretrained SmolLM2-135M base. Verify the original FineWeb-Edu bank, the separate additional prompt bank and all ten chunk hashes. Exclude the extra prompts' genuine answers from the deployment. Keep the validation, test and probe sets isolated from scoring, selection and training.
- In each cycle generate ten 64-token answers per additional prompt from that cycle's entering checkpoint. Use BOS plus the original 64 prompt tokens, temperature 1, top-k disabled, top-p 1, one beam and repetition penalty 1. Keep generation batches of 32. Use the original sampling stream for draw 1 and distinct deterministic streams for draws 2–10. Restore training RNG around generation. Verify first-cycle draw 1 against the saved historical token digest in the historical row order. Investigate any discrepancy before treating the first draw as an exact replay. Subsequent cycles use this arm's own checkpoint.
- Process small prompt shards. Score all ten answers, preserve original token IDs and row order, and seal the chosen targets before training. Keep compact selection records and discard losing text after measurements and replay checks. Save or deterministically regenerate only incomplete shards while the Pod is active. Reject mismatched hashes on reuse.
- Append the 10,000 selected examples to 10,000 original real pairs each cycle. Shuffle identically to the sampled control. Train only on the 64 continuation tokens with prompt attention active. Preserve seed 42, FP32 with TF32 disabled, plain SGD at constant 0.01, microbatch 32, effective batch 128, the final 32-example update, no momentum, weight decay, schedule or clipping. Carry the weights, global step and training RNG across ten fresh cycles. Select terminal weights each time.
- Totals are 1,000,000 candidates, 100,000 selected continuations, 100,000 original real pairs, 12.8 million scored training targets and 1,570 updates. The fixed greedy output probe is separate.

## 3. Freeze and audit the deterministic grader

Promote the local pilot's revised scorer to a versioned, tested module. Fit reference statistics once on the same first 80,000 original real training answers and calibrate percentiles and overlap on the next 10,000 training pairs. This uses training-distribution statistics from later chunks at cycle 1. Document that side information. Hash the reference, tokenizer, normalization, thresholds, tie policy and code. Neither additional true answers nor validation/test text may contribute.

- Use the pilot's Unicode normalization, case folding and word rules. Award up to 40 points for observed adjacent word pairs, 40 for lexical diversity near the real distribution, and 20 for capped topic overlap using inverse-frequency word weights.
- Preserve the pilot's exact copy and repetition penalties. Remove the topic bonus for a copied four-word span. Deduct ten points for each extra copied word through seven, and ten per repeated four-word phrase up to 30. Veto eight-word prompt copies, four consecutive identical words, eight consecutive identical non-space characters, and a duplicate four-word fraction of at least 20%.
- Rank eligible draws by score rounded to eight decimals. Break ties in draw order. If all ten fail, use draw 1 as a logged fallback to maintain prompt coverage and the exact fixed generation budget. Report those cases separately, including their contribution to the selected pool. Keep the highest score per prompt, with no global top-decile filter or secondary diversity objective.

## 4. Collect measurements at three levels

**Candidates and selected training data.** Save per-cycle pre/post means, quantiles, histograms, score components, penalties, veto reasons, tie and fallback counts, selected draw indices and hashes. Track prompt copying, duplication, number of words, lexical diversity, word and token entropy, distinct-1/2/3, pooled and within-answer repeated four-grams and newline concentration. Compare winners, first draws and real text at equal sample or word counts to avoid the tenfold pool-size bias. Keep small, predetermined same-prompt examples of first, highest and lowest scores with explanations. Save aggregation statistics before discarding raw pools.

**Training and backpropagation.** Preserve all 1,570 update journals with source counts, losses, weighted loss contributions and shares, source and combined gradient norms, per-layer norms, alignment, cancellation, reconstruction error, update size and LR. Keep NLL and perplexity before, after each isolated source and after the authoritative combined update on the same real 128-pair probe. Include conditional effects, interactions and per-example losses. Report tail batches separately.

**Model performance.** At baseline and every cycle retain validation/test NLL, perplexity and example-loss distribution, five secondary evaluations, optimization and post-epoch loss where applicable, the unchanged 256-prompt greedy output probe, its pooled and within-output entropy, distinct-1/2/3, repeated four-grams, duplicates, newlines and examples. Record generation/scoring throughput, training and evaluation times, peak memory, exports, cost and lineage. Produce square comparison plots, per-cycle CSV/JSON, endpoint tables and a brief interpretation. Check explicitly whether improving grader scores accompanies falling corpus diversity or poorer real-text performance.

## 5. Verify before launch

1. Run focused CPU tests for pilot score parity, all rejection and tie cases, sampling determinism, independence, one winner per prompt, target placement, training RNG isolation, loss masks and source weighting. Check interrupted shards, corruption, stage seals, metrics completeness, historical compatibility, budget limits, results-only exports and cleanup ownership.
2. Obtain one fresh post-implementation subagent review of scientific comparability, leakage, selection, diagnostics, recovery, cost and deletion. Address material issues, rerun affected tests and freeze source and protocol hashes.
3. Use a disposable Runpod smoke Pod. Run two successive cycles of 400 real and 400 additional prompts each, generating 8,000 candidates total. Train 14 logical updates including both 32-example tails. Use the fixed 128-pair update probe, 128 validation and test pairs and 32 generated probe prompts. Verify scores and winners independently, changed and reloaded checkpoints, correct second-cycle generator and initializer, finite metrics, source reconstruction and one bounded replay. Verify detached progress, incremental private export, independent shutdown and provider-confirmed removal. No full control reruns.
4. Recalculate wall time using generation of one million answers, scoring, training, evaluations, export, bootstrap and shutdown. Test the funding gate, long generation heartbeats and an experiment-specific deadline. Require the exact accepted code, configuration and grader hashes for full launch.

## 6. Compute, spending and disposal

Target one NVIDIA RTX PRO 4000 Blackwell, 24 GB, EU-RO-1, CUDA host 13.2 and the same pinned PyTorch image. The planning catalog showed low stock at $0.57/hour. The prior sampled run spent 4,192 seconds generating 100k answers and 13,342 seconds overall. Scaling generation alone gives about 14.2 hours before extra scoring overhead. Plan for 14–16 hours or about $8–10. This is a forecast.

Propose **$17 maximum for this experiment** including all attempts and a $2 reserve. Keep the historical setup ceiling at $6.10 and cap all smoke attempts together at $0.20 and 15 paid minutes. The ledger currently records about $116.61 cumulative and $5.19 setup. The current $130 ceiling leaves about $11.39 after reserve. For this plan, propose a cumulative ceiling of **$134** to accommodate the conservative padded deadline if required. Record authorization only after approval. Keep the existing 50% forecast margin and $0.64/hour guard. Scope the longer deadline to this condition, capped at 23 hours and further limited by available funding. Preserve prior nine-hour limits. If measured runtime including padding and shutdown cannot fit, refuse the full launch and report the gap. Recheck credit, stock, price, storage, ownership, deadlines and private measurement access before each paid phase. Never buy credits or change payment settings.

Use only a temporary 20 GB container disk per active Pod. No network volume or paid backup. Start independent shutdown protection at provisioning. Export checksummed small results to existing free private storage at baseline and after each cycle and verify them before releasing dependent artifacts. Keep checkpoints and training state only while necessary. Discard candidate pools, selected token arrays and models after their last use. On success, failure, timeout or budget stop, terminate the task-owned Pod, independently retry transient cleanup for at most one hour, verify deletion and close the ledger. Preserve unrelated resources. Post-deletion checkpoint replay and arbitrary rescoring are unavailable.

## 7. Automatic full launch after acceptance

The planned commands are

```powershell
$comparison = "comparisons/smollm2_sgd_best_of_ten_augmentation"
python -m model_collapse smoke --config "$comparison/smoke.yaml"
python -m model_collapse launch --config "$comparison/full.yaml" --generations 10
```

After all checks pass, start the full run once. Verify the remote supervisor, independent watchdog, deadline, baseline export and advancing candidate shards across SSH disconnection. Report generation progress separately from the first optimizer update. Confirm when the laptop can close, give the run ID, measured estimate, status/fetch/report commands and cleanup policy. On completion, verify the eleven small result bundles and deletion receipts before describing coverage.
