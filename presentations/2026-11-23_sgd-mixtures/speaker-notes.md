# Speaker notes

## 1. Detecting and Mitigating Model Collapse in Iterative Synthetic Data Training Pipelines for Language Models

Speaking time  0:18

Language models increasingly supply text for training other language models. I studied what happens when that process repeats. I’ll follow one model through ten rounds and ask how much difference human-written text makes.

**Measurement and scope**

The title is transcribed verbatim from the first paragraph of the project proposal. The submitted planning form gives the same short title.

**Sources**

- docs/project/Project_Proposal.docx, opening paragraph
- Submitted project planning form, project title

## 2. AI labs already reuse text and generate more

Speaking time  0:53

In 2024, Ilya Sutskever described the web as having reached peak data for training. Where do you get more examples once you have worked through the text you collected? One option is to read some of it again. Hugging Face trained the larger member of the SmolLM2 family on the equivalent of about two passes over its collection. Another option is to make more examples. The Qwen team used earlier models to write trillions of tokens for Qwen3, including textbooks and practice questions. That is synthetic training text. My project asks what happens when the same model repeatedly supplies its own training examples. Can it still predict what people write?

**Measurement and scope**

Sutskever gave the peak-data assessment in his NeurIPS 2024 Test of Time talk, around 8:20–9:00. Ben Allal et al., §4, report 11 trillion training tokens for SmolLM2-1.7B and approximately two epochs over their collected datasets. Its mixture changes across stages, so individual sources receive different amounts of reuse. This measures exposure to one team’s collection. The Qwen3 report, §3.1, describes 36 trillion total pretraining tokens, including trillions synthesised by the Qwen2.5 family. It reports machine-assisted extraction of existing documents separately. For context on newer web material, Russell et al. report that a detector labelled 31.1% of tokens in their August 2026 FineWeb-filtered crawl sample as AI-generated. That estimate applies to the sampled text and includes detector uncertainty. Published stock estimates depend on access, filtering and assumptions about useful repetition. Industry use of generated text and reuse of selected collections are already documented.

**Sources**

- https://www.youtube.com/watch?v=WQQdd6qGxNs&t=500s
- https://arxiv.org/html/2502.02737
- https://arxiv.org/html/2505.09388v1#S3.SS1
- https://arxiv.org/abs/2609.40295
- https://proceedings.mlr.press/v235/villalobos24a.html

## 3. We change who writes the ending

Speaking time  1:01

When it rained, Maya opened her … What word did you expect? The original author might have written umbrella. A model could equally continue with bag. We start with five copies of SmolLM2-135M, which already learnt from some synthetic text during its original training. Here the percentages describe what we feed it next. At fifty percent, five thousand out of ten thousand fresh passages keep their original ending. For the other five thousand, this run’s current model writes an ending. We train on those endings and use the updated model to write the next round’s examples. We do that ten times. Each round ends with the same unseen human passages. Lower perplexity means the model placed more probability on the words the writers actually used. First, the run that keeps every original ending.

**Measurement and scope**

Both quoted endings are constructed illustrations. Ben Allal et al., §6, describe a 2-trillion-token pretraining run for SmolLM2-135M that incorporates Cosmopedia, a collection of model-generated material. The larger 1.7B model supplied the two-pass example on the preceding slide. The 0% label on the next graph means all 10,000 new target continuations in each experimental cycle are original FineWeb-Edu text. All five arms use the same ten fresh chunks, 64-token openings and 64 scored continuation tokens. Within each arm, the preceding checkpoint supplies greedy continuations and initialises the next round of training. The generated shares are 0%, 50%, 80%, 99% and 100%. Stochastic gradient descent (SGD) adjusts the model after each small group of examples. We use one epoch per round, a fixed learning rate of 0.01, seed 42 and FP32. The complete real test has 7,303 pairs and 467,392 scored tokens. Perplexity is exp(mean token negative log-likelihood). ‘Human’ identifies the original FineWeb-Edu continuation. Individual authorship is unlabelled.

**Sources**

- comparisons/smollm2_sgd_greedy_effects/full.yaml
- comparisons/smollm2_sgd_greedy_mixtures/full.yaml
- reports/20261114T150912Z-full-completion64-mixtures/generated/source-effects-20261114-v2/test_trajectory.csv
- https://arxiv.org/html/2502.02737

## 4. Human-only training stays near 18

Speaking time  0:37

Start with the reference run in green. Cycle zero is the pretrained model. The left panel leaves room for the largest result we will see. The right panel enlarges the narrow band from 16 to 26. Both show exactly the same data. With all the endings written by people, the line stays near 18 for ten cycles. That gives us a reference for what happens with this optimiser, data schedule and learning rate.

**Measurement and scope**

The new line is 0% synthetic. Both plots use raw perplexity and fixed linear scales throughout the build. All curves use cycles 0–10. The full range is 0–1,500 and the close-up covers 16–26. Segments outside the close-up are clipped. Each curve is one training seed.

**Sources**

- reports/20261114T150912Z-full-completion64-mixtures/generated/source-effects-20261114-v2/test_trajectory.csv
- comparisons/smollm2_sgd_greedy_effects/full.yaml
- comparisons/smollm2_sgd_greedy_mixtures/full.yaml

## 5. Fully synthetic training reaches 1,409

Speaking time  0:36

Now add the opposite extreme in rust. The prompts are still human-written, but every training target comes from the model trained in the previous round. These models find the same held-out human endings much harder to predict. By cycle ten the perplexity is 1,408.61. The green line hardly moves on this scale. What would happen if we restored just a small amount of original text?

**Measurement and scope**

The new line is 100% synthetic. Both plots use raw perplexity and fixed linear scales throughout the build. All curves use cycles 0–10. The full range is 0–1,500 and the close-up covers 16–26. Segments outside the close-up are clipped. Each curve is one training seed.

**Sources**

- reports/20261114T150912Z-full-completion64-mixtures/generated/source-effects-20261114-v2/test_trajectory.csv
- comparisons/smollm2_sgd_greedy_effects/full.yaml
- comparisons/smollm2_sgd_greedy_mixtures/full.yaml

## 6. Even 1% human text changes the trajectory

Speaking time  0:45

The purple line adds one human ending per hundred examples. That small change brings the final value down from about fourteen hundred to one hundred and sixty-four. It still oscillates and ends over nine times the starting perplexity. So the change is substantial and incomplete. The score tells us that real-text prediction deteriorated. The generated outputs later in the talk give us another way to look at that deterioration.

**Measurement and scope**

The new line is 99% synthetic. Both plots use raw perplexity and fixed linear scales throughout the build. All curves use cycles 0–10. The full range is 0–1,500 and the close-up covers 16–26. Segments outside the close-up are clipped. Each curve is one training seed.

**Sources**

- reports/20261114T150912Z-full-completion64-mixtures/generated/source-effects-20261114-v2/test_trajectory.csv
- comparisons/smollm2_sgd_greedy_effects/full.yaml
- comparisons/smollm2_sgd_greedy_mixtures/full.yaml

## 7. At 80% synthetic, the peak is 24.17

Speaking time  0:30

At eighty percent generated endings, look to the right-hand panel. The ochre line peaks at 24.17 at cycle two, rebounds briefly later on and ends at 19.71. That transient peak would be hard to see on the full-scale plot. The last point is still above the green human-only run. With more human examples, the trajectory changed shape as well as size.

**Measurement and scope**

The new line is 80% synthetic. Both plots use raw perplexity and fixed linear scales throughout the build. All curves use cycles 0–10. The full range is 0–1,500 and the close-up covers 16–26. Segments outside the close-up are clipped. Each curve is one training seed.

**Sources**

- reports/20261114T150912Z-full-completion64-mixtures/generated/source-effects-20261114-v2/test_trajectory.csv
- comparisons/smollm2_sgd_greedy_effects/full.yaml
- comparisons/smollm2_sgd_greedy_mixtures/full.yaml

## 8. A 50/50 mix finishes close to its start

Speaking time  0:38

Finally add the blue line, with half of the endings generated. It finishes at 18.59, much closer to its starting point than the 99 percent mixture. The green and blue lines are almost indistinguishable on the full scale. The enlarged view shows the small difference. To understand why 50 and 99 percent give such different results, we can open up the training loss and look at which kinds of endings were hard to predict.

**Measurement and scope**

The new line is 50% synthetic. Both plots use raw perplexity and fixed linear scales throughout the build. All curves use cycles 0–10. The full range is 0–1,500 and the close-up covers 16–26. Segments outside the close-up are clipped. Each curve is one training seed.

**Sources**

- reports/20261114T150912Z-full-completion64-mixtures/generated/source-effects-20261114-v2/test_trajectory.csv
- comparisons/smollm2_sgd_greedy_effects/full.yaml
- comparisons/smollm2_sgd_greedy_mixtures/full.yaml

## 9. The model learns its own endings easily

Speaking time  0:58

Now look at the targets the model actually trained on. Green is the average loss on human endings. The dashed rust line is the average on generated endings. Both panels use the same scale. In the 99 percent mixture, the generated loss falls to 0.06 nats per token while the human loss rises to 5.33. In the equal mixture, the final losses are 0.21 and 2.92. The model comes to predict its own writing easily. How much of the total training loss is left for the human examples to contribute?

**Measurement and scope**

These are source-conditioned per-token negative log-likelihoods across each training cycle. The denominator for each curve is the number of scored tokens from that source. Dividing the report’s corpus-weighted source contribution by its source token fraction recovers the source-conditioned mean. There are 64 scored tokens per example. All 20 pairs of means are cross-checked against independently reconstructed per-token losses.

**Sources**

- reports/20261114T150912Z-full-completion64-mixtures/generated/source-effects-20261114-v2/cycle_source_summary.csv
- presentations/2026-11-17_research-story/data/sgd_diagnostics.csv

## 10. A few human examples carry much of the loss

Speaking time  0:46

This time I preserve each source’s weight in a training batch. In the 99 percent synthetic run the real share grows from 6.5 percent of the loss in cycle one to 49.1 percent in cycle ten. In the fifty-fifty run it reaches 93.3 percent. This measures how the training objective is divided. Estimating which update helped on held-out text requires a separate intervention. The next question is what these trained models actually write.

**Measurement and scope**

Real share of mean batch loss = sum of batch-weighted real loss components divided by the sum of total batch losses. All 79 steps receive equal weight: 78 full batches of 128 and one of 16. Pooling the scored tokens across the entire cycle instead produces 47.46% at 99% synthetic. Loss magnitude, gradient norm and beneficial held-out influence are distinct.

**Sources**

- reports/20261114T150912Z-full-completion64-mixtures/generated/source-effects-20261114-v2/cycle_source_summary.csv
- https://docs.google.com/document/d/1L5MvYS4gLw8jF7-F4Guoxl-6RAEAUFoDsvFFKo0nnGA/edit

## 11. The 50/50 model repeats itself more often

Speaking time  0:50

Perplexity was close to its starting point in the equal mix. Its writing still changed. To measure this, slide a four-token window across each answer and count a repeat whenever that sequence already appeared earlier in the same answer. With the pretrained model, 33.2 percent of windows repeat. By cycle ten the figure is 31.2 percent for all-human training, 46.3 percent for fifty-fifty and 58.8 percent for the 99 percent synthetic model. These are the same prompts and the same greedy decoding rule at every checkpoint.

**Measurement and scope**

Fixed set of 256 validation prompts, one 64-token greedy continuation per prompt. Each answer has 61 four-token windows. Its excess repeat rate is (61 − unique four-gram types in that answer) / 61. The graph averages this quantity over the answers. The held-out perplexity score uses a separate real test set. Three representative measured runs are shown.

**Sources**

- reports/20261114T150912Z-full-completion64-mixtures/generated/source-effects-20261114-v2/output_metrics.csv
- reports/20261114T150912Z-full-completion64-mixtures/generated/source-effects-20261114-v2/test_trajectory.csv
- comparisons/smollm2_sgd_greedy_effects/full.yaml
- comparisons/smollm2_sgd_greedy_mixtures/full.yaml
- https://docs.google.com/document/d/1L5MvYS4gLw8jF7-F4Guoxl-6RAEAUFoDsvFFKo0nnGA/edit

## 12. Entropy tells a different story at two scales

Speaking time  0:48

Entropy measures how spread out the frequencies of the observed tokens are. I can compute it once on all the generated tokens pooled together, or compute it separately inside each answer and average. Look at the 50 percent pair of bars. The pooled measure rises by 0.16 nats, even as the average answer’s entropy falls by 0.13. The vocabulary can therefore look more varied in aggregate while the writing inside an individual answer becomes more concentrated. At 99 and 100 percent, both measures are below their starting values.

**Measurement and scope**

Empirical unigram Shannon entropy uses natural logarithms and frequencies of the emitted tokens. Pooled entropy uses 16,384 tokens. Within-answer entropy averages 256 separate empirical entropies over 64-token outputs. Pretrained levels are 5.8922 pooled and 3.0568 mean within. This is distinct from the entropy of the model’s predictive probability distribution. Reported values reflect a fixed model tokenizer and greedy decoder.

**Sources**

- reports/20261114T150912Z-full-completion64-mixtures/generated/source-effects-20261114-v2/output_metrics.csv
- https://docs.google.com/document/d/1L5MvYS4gLw8jF7-F4Guoxl-6RAEAUFoDsvFFKo0nnGA/edit

## 13. The most synthetic runs reuse short sequences

Speaking time  0:41

Finally, take adjacent pairs or triples of tokens within each generated answer. Pool the occurrences across answers and divide the number of distinct sequences by the total number observed. Higher values mean more distinct sequences per occurrence. The two most synthetic runs finish very close together, at about 27 percent for pairs and 36 percent for triples. Yet their real-test perplexities were 164 and 1,409. These two measures capture different aspects of the change. Distinctness complements the evidence about loops inside an answer.

**Measurement and scope**

Distinct-2 and distinct-3 pool types over answers while forming windows within answer boundaries only. Denominators are 256 × 63 for bigrams and 256 × 62 for trigrams. Categories are the five recorded mixture settings at cycle 10. The underlying 99%/100% differences are small and do not imply strictly monotonic changes.

**Sources**

- reports/20261114T150912Z-full-completion64-mixtures/generated/source-effects-20261114-v2/output_metrics.csv
- reports/20261114T150912Z-full-completion64-mixtures/generated/source-effects-20261114-v2/test_trajectory.csv
- https://docs.google.com/document/d/1L5MvYS4gLw8jF7-F4Guoxl-6RAEAUFoDsvFFKo0nnGA/edit

## 14. What the 50/50 model reveals

Speaking time  0:39

The equal mix is the result I would remember. Over ten cycles it kept real-test prediction close to its starting value, but it produced many more repeated phrases. Looking at only one score would miss that change. The fully synthetic run deteriorated much more sharply on real text, and adding just one percent human endings made a substantial difference in this experiment. With one model, one seed and ten cycles, the next test is whether the equal-mixture pattern recurs with other seeds and persists for longer.

**Measurement and scope**

Start and end numbers on this slide refer to the pretrained and cycle-10 mixed50 checkpoints. The full-test and output metrics were computed on different held-out prompt sets. Results do not establish a generally safe fraction or permanent stability.

**Sources**

- reports/20261114T150912Z-full-completion64-mixtures/generated/source-effects-20261114-v2/test_trajectory.csv
- reports/20261114T150912Z-full-completion64-mixtures/generated/source-effects-20261114-v2/output_metrics.csv
- comparisons/smollm2_sgd_greedy_mixtures/full.yaml
- https://docs.google.com/document/d/1WyQia9SBCOtT9_X4X56BpTihz-X9q9LWZFVapFEB4uk/edit
