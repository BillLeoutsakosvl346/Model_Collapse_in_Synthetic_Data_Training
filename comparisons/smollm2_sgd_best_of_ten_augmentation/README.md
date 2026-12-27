# Does selecting one of ten sampled continuations improve training?

The primary comparison uses the [single-draw experiment](../smollm2_sgd_sampling_augmentation/README.md) with final test perplexity 17.739. Both conditions keep the original 100,000 real pairs and add 100,000 completions on the same separate prompts. Here we pay for ten draws per prompt, grade all ten, and train on one. The [plan](../../docs/plans/smollm2-sgd-best-of-ten.md) and [authorization](../../docs/validation/2026-12-22_sgd-best-of-ten-authorization.json) specify the comparisons and limits.

## How a cycle works

1. Start from SmolLM2-135M at cycle 1 and this run’s previous terminal weights thereafter. Sample ten continuations of 64 tokens per new 64-token prompt at temperature 1, top-p 1, top-k disabled, one beam and repetition penalty 1. Draw 1 shares the historical sampling stream. The other nine draws have separate seeds. The worker verifies draw 1 against the earlier cycle-1 token hashes. After cycle 1 the entering weights can differ.
2. Select the highest eligible grade for each prompt. Keep the token IDs in their original row. Freeze the 10,000 selected targets before training. The additional genuine continuations stay outside the deployment.
3. Append the new pairs to 10,000 original FineWeb-Edu pairs. Shuffle as in the control. Use FP32 plain SGD at 0.01, seed 42, microbatch 32 and effective batch 128. BOS and the prompt remain visible and only the continuation contributes loss. Train once on each of ten fresh chunks. Each cycle has 156 full updates and one 32-pair update.

## What the grader can detect

The [scoring code](../../model_collapse/science/continuation_grader.py) fits word statistics on 80,000 original real training answers and calibrates the distributions on the next 10,000 real training pairs. The grader sees aggregate training statistics from later cycles in advance. No held-out text is used for grading.

| Component | Points | Meaning |
| --- | ---: | --- |
| Local word order | 40 | Fraction of adjacent word pairs seen at least twice in the reference, with full credit at the reference median |
| Lexical diversity | 40 | Unique word fraction close to the training distribution, with full credit between its quartiles |
| Topic overlap | 20 | Shared words weighted by their rarity in training, with a cap to limit the reward for copying |

The score cannot verify facts or semantic relevance. A copied four-word span removes the topic bonus and longer spans cost ten points per additional word. Duplicate four-word phrases cost ten points each up to 30. A copy of eight words, a four-word loop of the same word, eight identical non-space characters in a row or at least 20% repeated four-word phrases vetoes the draw. Earliest eligible draw wins a tie to eight decimal places. If all ten fail, retain draw 1 and count it as a fallback.

## Evidence and limits

- Compare held-out real test NLL and perplexity at cycle 10 and across the full trajectory. Use paired document resampling on the shared test set. This describes one seed.
- Compare first draws and winners at equal sample size. Retain scores, veto flags, penalties, examples, word and token diversity, repetition, copying, source-specific losses, gradient geometry and effects on the fixed 128-pair real probe. Keep the 256-prompt output probe greedy across conditions.
- The [GPU check](smoke.yaml) uses two cycles of 400 real pairs and 400 additional prompts, an independent rescore of 8,000 draws, 14 scheduled updates and one interrupted step replay. The [full run](full.yaml) has 1,570 updates and one million draws.
- The temporary Pod exports checksummed measurements at baseline and after each cycle. Candidate pools, trained weights and optimizer states expire after use. Once the Pod is deleted, full checkpoint replay and arbitrary rescoring are unavailable.

Use the registered run ID to check progress and then retrieve the measurements.

```powershell
python -m model_collapse status RUN_ID
python -m model_collapse fetch RUN_ID --metadata-only
python -m model_collapse validate RUN_ID
python -m model_collapse report RUN_ID
```
