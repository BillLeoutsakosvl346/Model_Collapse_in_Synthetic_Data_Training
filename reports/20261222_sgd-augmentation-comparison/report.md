# Does adding 100,000 examples help SmolLM2?

Adding sampled answers nearly matched the original real-only run. Adding greedy answers made predictions on held-out text substantially worse. The lowest final perplexity came from the extra real answers.

![Four runs and a closer view of the three low-perplexity trajectories](records/test-perplexity.png)

**Table 1.** Lower perplexity means better prediction of real continuations. Each model began at 17.958 test perplexity. All scores use the same 467,392 test target tokens.

| Training set | Updates | Validation | Test |
|---|---:|---:|---:|
| 100k real | 790 | 17.998 | 17.726 |
| 100k real + 100k real | 1,570 | 17.974 | 17.700 |
| 100k real + 100k sampled | 1,570 | 18.005 | 17.739 |
| 100k real + 100k greedy | 1,570 | 18.916 | 18.613 |

The three larger runs shared the same initial weights, 200,000 prompts, minibatch order and ten fresh chunks. Each started independently from SmolLM2-135M. The extra targets came from FineWeb-Edu or from each run’s own entering checkpoint. Sampling used temperature 1 and no top-k or top-p truncation. Greedy generation always chose the highest-probability eligible token. Training scored the 64 continuation tokens with FP32 SGD at a constant 0.01.

## What changed during training

The extra-real run scored best in every trained cycle. The sampled and original real-only runs crossed several times and ended 0.013 perplexity points apart. Sampling reduced the final penalty of greedy augmentation by 0.874 points. With one seed, these results give no clear evidence of improvement from sampled augmentation over 100k real alone. The smaller control also takes fewer steps.

On the fixed 128-pair real validation probe we compared each actual step with a temporary step from the same weights that left out the synthetic gradient while keeping the denominator fixed. The mean extra NLL per step was +0.013415 for greedy and +0.000050 for sampling. The real and synthetic gradients had mean cosine similarities of −0.773 and −0.004 respectively. These are local effects along different training paths. They cannot be added to reconstruct an alternative trajectory.

One possible explanation is that greedy targets keep rewarding the model's favorite token, even where real text has many plausible alternatives. Sampling sometimes rewards less likely words. This can reduce the systematic push toward overconfidence. A small average effect can still include helpful and harmful individual updates.

## Evidence

See the [cycle scores](records/comparison.csv), [verified run and billing records](../../docs/validation/2026-12-22_sgd-augmentation-pair-completion.json) and [prior greedy analysis](../20261219T195320Z-full-aug50-5a15e6/report.md). Rebuild the figure from the verified exports with `python -m scripts.analysis.augmentation_controls NEW_OUTPUT_DIRECTORY`. The two new runs retained measurement archives only.
