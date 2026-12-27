# Speaker notes

## 1. Detecting and Mitigating Model Collapse in Iterative Synthetic Data Training Pipelines for Language Models

Speaking time 0:15

Language models increasingly supply text for training other language models. I studied what happens when that process repeats. I’ll follow one model through ten rounds and ask how much difference human-written text makes.

**Evidence and method**

The title is transcribed verbatim from the first paragraph of the project proposal. The submitted planning form gives the same short title.

**Sources**

- docs/project/Project_Proposal.docx, opening paragraph
- Submitted project planning form, project title

## 2. Why train on synthetic text?

Speaking time 0:33

In 2024, Ilya Sutskever put the problem simply. We have but one internet. As training runs grow, finding enough fresh text written by people gets harder. A language model offers another source. We can give it the opening of a passage and ask it to finish. That ending is synthetic text. Now imagine using those endings to train the next model. Which parts of human writing might it start to miss?

**Evidence and method**

Sutskever expressed this assessment in his 2024 NeurIPS Test of Time talk. Villalobos et al. estimate the stock of publicly available human-generated text under stated scaling and access assumptions. For discussion, OpenAI sought data partnerships, Anthropic’s Dario Amodei described a potential constraint and expected other sources to help, and Google DeepMind generated training examples in proof-based geometry. These examples illustrate different pressures on access and supply.

**Sources**

- Sutskever, NeurIPS Test of Time talk, December 2024 (8:20–9:00) — https://www.youtube.com/watch?v=WQQdd6qGxNs&t=500s
- Villalobos et al., Will we run out of data?, ICML 2024 — https://proceedings.mlr.press/v235/villalobos24a.html
- OpenAI Data Partnerships, November 2023 — https://openai.com/index/data-partnerships/
- Dario Amodei, Dwarkesh Podcast, August 2023 (6:12 and 10:06) — https://www.dwarkesh.com/p/dario-amodei
- Google DeepMind, AlphaGeometry, January 2024 — https://deepmind.google/blog/alphageometry-an-olympiad-level-ai-system-for-geometry/
- Silver and Sutton, Welcome to the Era of Experience, 2025, p. 1 — https://storage.googleapis.com/deepmind-media/Era-of-Experience%20/The%20Era%20of%20Experience%20Paper.pdf

## 3. What is model collapse?

Speaking time 0:39

Imagine five of these hundred descriptions mention the ferry. If a model writes a batch that only mentions the road, the next model gets no ferry examples. Over generations, omissions like this can build up. We look for several signs together. Do the model’s endings repeat the same pairs or triples of tokens more often? Distinct-2 and Distinct-3 fall when that happens. Does the model find real text harder to predict? Perplexity rises when it gives the actual next tokens lower probabilities.

**Evidence and method**

Model collapse has no universally accepted diagnostic metric or cutoff. Errors, biases and omissions can carry forward across generations of training. The ferry counts illustrate how a rare feature of the original distribution could disappear. We infer trends from comparisons across checkpoints and with the all-original training run. For output diversity, the model writes 64-token endings for the same 256 prompts. The Distinct-2 and Distinct-3 scores count different token pairs and triples across those endings, divided by their respective numbers of positions. The experiment also counts repeated four-token phrases within each ending. For predictive performance, we measure perplexity on the original endings of the same 7,303 held-out web passages. A drop in output diversity and a rise in perplexity can differ in size or appear at different times. These tests measure phrase variety and next-token prediction. A direct test of rare-feature loss would also track the frequencies or probabilities of prespecified rare features.

**Sources**

- Shumailov et al., Nature 2024 — https://doi.org/10.1038/s41586-024-07566-y
- Li et al., A Diversity-Promoting Objective Function for Neural Conversation Models, NAACL 2016 — https://aclanthology.org/N16-1014/
- reports/20261114T150912Z-full-completion64-mixtures/generated/source-effects-20261114-v2/test_trajectory.csv
- reports/20261114T150912Z-full-completion64-mixtures/generated/source-effects-20261114-v2/output_metrics.csv
- https://docs.google.com/document/d/1L5MvYS4gLw8jF7-F4Guoxl-6RAEAUFoDsvFFKo0nnGA/edit
- model_collapse/science/metrics.py

## 4. Who writes the second half of each passage?

Speaking time 0:49

We use Hugging Face’s pretrained SmolLM2, a small language model, and English web passages from FineWeb-Edu. A token is a word or part of a word. Each opening is 64 tokens. Here is the end of one: a railway line ran to Warcop from Appleby but, no longer used, is … The recorded ending says derelict. The model wrote now a railway station. Both are actual excerpts. Real means we keep the next 64 tokens on the web page. Synthetic means this run’s model supplies 64 new tokens from that same opening. At fifty percent, five thousand endings come from each source. Let’s follow the model’s first few choices in that railway example.

**Evidence and method**

The example is zero-based row 9 of the actual cycle-3 99%-synthetic training input. The cycle-2 checkpoint wrote the generated ending. The two branches show alternative targets for the same opening; the run trained on only its assigned ending. The excerpts are shortened verbatim. The archived example records token IDs, selection and file hashes. The bank uses the sample-10BT configuration of FineWeb-Edu. Original means sourced from the web corpus; individual human authorship is unverified. SmolLM2-135M is an open-weight causal language model and its original pretraining included synthetic material. Each arm saw the same ten fresh sets of 10,000 rows. The generated fraction was 0%, 50%, 80%, 99% or 100%. Greedy decoding chose the highest-probability token at each step. We trained one epoch per cycle on the 64-token endings with constant-rate SGD (0.01), FP32 and seed 42. The opening supplies context on every row.

**Sources**

- Hugging Face, FineWeb-Edu dataset card — https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu
- Hugging Face, SmolLM2-135M model card — https://huggingface.co/HuggingFaceTB/SmolLM2-135M
- Ben Allal et al., SmolLM2, §6 on small models — https://arxiv.org/html/2502.02737#S6
- comparisons/smollm2_sgd_greedy_effects/full.yaml
- comparisons/smollm2_sgd_greedy_mixtures/full.yaml
- data/paired_example.json (this edition)
- code/example.py (matched-array verification)

## 5. How does the model choose its next token?

Speaking time 1:01

Look at the last words of the railway opening. SmolLM2 is a transformer. It reads all 64 tokens and assigns a probability to each possible next token. The bars show example probabilities. “Now”, “still” and “part” could all continue this sentence. Greedy decoding picks the most likely token. In the recorded run that was “now”. We add it to the opening and ask again. The next choice was “a”, then “railway”. We repeat until the model has written 64 tokens. Each cycle, five copies get the same ten thousand fresh openings and generate different shares of endings. Each copy trains once on its mix, at a fixed learning rate of 0.01. The updated model writes the next cycle’s endings. How well can it still predict original text?

**Evidence and method**

Every run continues the same Hugging Face SmolLM2-135M pretrained checkpoint. Each cycle uses a fresh set of 10,000 matched FineWeb-Edu rows shared across runs. Each 64-token opening supplies context. A row has exactly one 64-token target, original or generated by that run’s own preceding checkpoint using greedy decoding before any SGD updates begin. Only ending tokens enter the mean negative log-likelihood. Plain constant-rate SGD uses a learning rate of 0.01, seed 42, FP32 and microbatches of 32. Each cycle includes 78 full effective batches of 128 and one of 16, giving 790 updates per run. The updated weights initialise the next cycle. We evaluate the common pretrained checkpoint at cycle 0 and the trained checkpoints at cycles 1–10. The decoder uses one beam and no sampling, with repetition penalty 1.0. At each step it appends the highest-probability eligible next token and recomputes the distribution for the longer sequence. The archived railway continuation starts with the tokens “ now”, “ a” and “ railway”. Its generation archive stores selected tokens. The four bar heights and the two named alternatives illustrate a possible distribution. “All others” combines the remaining vocabulary. Each named choice, including its leading space, is one token under the saved tokenizer. We use the same greedy procedure to generate 64-token endings for 256 fixed validation openings, one from each of 256 documents. Test perplexity uses a separate collection of original endings.

**Sources**

- comparisons/smollm2_sgd_greedy_effects/full.yaml
- comparisons/smollm2_sgd_greedy_mixtures/full.yaml
- runs/20261114T001352Z-full-completion64-mixtures/config.json
- runs/20261114T150912Z-full-completion64-mixtures/config.json
- data/smollm2_completion64_v2/manifest.json
- model_collapse/workflow/completion.py
- model_collapse/completion_data.py
- data/paired_example.json
- model_collapse/science/decoding.py
- Hugging Face, SmolLM2-135M model card — https://huggingface.co/HuggingFaceTB/SmolLM2-135M
- reports/20261114T150912Z-full-completion64-mixtures/generated/source-effects-20261114-v2/test_trajectory.csv
- reports/20261114T150912Z-full-completion64-mixtures/generated/source-effects-20261114-v2/cycle_source_summary.csv
- reports/20261114T150912Z-full-completion64-mixtures/generated/source-effects-20261114-v2/output_metrics.csv

## 6. How well does the model predict real endings?

Speaking time 0:51

We set aside one thousand FineWeb-Edu documents. Seventeen were too short for a 128-token passage. The other 983 gave us 7,303 passages. We show the model the first 64 tokens and score the original ending one token at a time. We record the probability it gave the token the writer used. Then we give it that token and ask about the next one. Perplexity combines those probabilities across the whole test. If the model gave every actual next token a one-in-four chance, its perplexity would be four. A lower score means it predicted the original endings better. Every point on the next graph uses this same test.

**Evidence and method**

For each original test pair s, let x_s be its 64-token prompt and y_s,t its t-th real ending token. For j enumerating all (s,t), p_j = Pθ(y_s,t | x_s, y_s,1, …, y_s,t−1). N = 7,303 × 64 = 467,392. PPL = exp[−(1/N) Σ_j ln p_j]. The mean is token-weighted and the context restarts with each passage. The model receives the actual preceding tokens at test time. Prompt and special start tokens are unscored. The saved FineWeb-Edu test split contains 1,000 documents. We tokenized each independently, took consecutive non-overlapping blocks of 128 tokens and left out any shorter remainder. Seventeen documents had fewer than 128 tokens. The 983 contributing documents supply the 7,303 passages in the full test. The 256 fixed validation openings measure generated writing. A separate set of 128 validation pairs measures the effects of individual SGD updates. The learning-rate calibration used 1,024 validation pairs to compare candidate rates. These passages were held out of the ten experimental training cycles. Possible overlap with the model’s earlier pretraining is unknown. All five runs use the same tokenizer.

**Sources**

- Hugging Face, Perplexity of fixed-length models — https://huggingface.co/docs/transformers/perplexity
- reports/20261114T150912Z-full-completion64-mixtures/generated/source-effects-20261114-v2/test_trajectory.csv
- comparisons/smollm2_sgd_greedy_effects/full.yaml
- comparisons/smollm2_sgd_greedy_mixtures/full.yaml
- data/corpus_bank/cross_corpus_v1/fineweb_edu/test/manifest.json
- data/smollm2_completion64_v2/test/manifest.json
- model_collapse/science/completion_bank_v2.py
- model_collapse/completion_data.py
- runs/20261114T001352Z-full-completion64-mixtures/calibration/selection.json

## 7. With original endings, perplexity stays near 18

Speaking time 0:33

The green line keeps every original ending. Cycle zero is the pretrained model. Both plots show the same results: the left fits the largest score we will see, and the right magnifies the band from 16 to 26. The vertical axis measures perplexity and lower is better. With original endings the score starts at 17.96 and finishes at 17.73.

**Evidence and method**

The new line is 0% synthetic. Both plots use raw perplexity and fixed linear scales throughout the build. All curves use cycles 0–10. The full range is 0–1,500 and the close-up covers 16–26. Segments outside the close-up are clipped. Each curve is one training seed.

**Sources**

- reports/20261114T150912Z-full-completion64-mixtures/generated/source-effects-20261114-v2/test_trajectory.csv
- comparisons/smollm2_sgd_greedy_effects/full.yaml
- comparisons/smollm2_sgd_greedy_mixtures/full.yaml

## 8. At 100% synthetic, perplexity reaches 1,409

Speaking time 0:23

Now the model writes every ending. The openings stay exactly the same. The rust line reaches 1,409 after ten cycles. The model assigns much less probability to what the original authors wrote. What difference would one original ending in each hundred make?

**Evidence and method**

The new line is 100% synthetic. Both plots use raw perplexity and fixed linear scales throughout the build. All curves use cycles 0–10. The full range is 0–1,500 and the close-up covers 16–26. Segments outside the close-up are clipped. Each curve is one training seed.

**Sources**

- reports/20261114T150912Z-full-completion64-mixtures/generated/source-effects-20261114-v2/test_trajectory.csv
- comparisons/smollm2_sgd_greedy_effects/full.yaml
- comparisons/smollm2_sgd_greedy_mixtures/full.yaml

## 9. Even 1% original endings changes the result

Speaking time 0:26

The purple line answers that question. With one original ending in a hundred, final perplexity comes down from 1,409 in the fully synthetic case to 164. It still ends more than nine times above the starting score. A small amount of original writing made a large difference here.

**Evidence and method**

The new line is 99% synthetic. Both plots use raw perplexity and fixed linear scales throughout the build. All curves use cycles 0–10. The full range is 0–1,500 and the close-up covers 16–26. Segments outside the close-up are clipped. Each curve is one training seed.

**Sources**

- reports/20261114T150912Z-full-completion64-mixtures/generated/source-effects-20261114-v2/test_trajectory.csv
- comparisons/smollm2_sgd_greedy_effects/full.yaml
- comparisons/smollm2_sgd_greedy_mixtures/full.yaml

## 10. At 80% synthetic, the peak is 24.17

Speaking time 0:20

At eighty percent synthetic, look at the enlarged plot on the right. The ochre line reaches 24.17 in cycle two, then comes back down. It ends at 19.71, a little above the all-original run.

**Evidence and method**

The new line is 80% synthetic. Both plots use raw perplexity and fixed linear scales throughout the build. All curves use cycles 0–10. The full range is 0–1,500 and the close-up covers 16–26. Segments outside the close-up are clipped. Each curve is one training seed.

**Sources**

- reports/20261114T150912Z-full-completion64-mixtures/generated/source-effects-20261114-v2/test_trajectory.csv
- comparisons/smollm2_sgd_greedy_effects/full.yaml
- comparisons/smollm2_sgd_greedy_mixtures/full.yaml

## 11. A 50/50 mix finishes close to its start

Speaking time 0:26

Now add the fifty-fifty mix in blue. Its final value is 18.59, close to the starting 17.96. The enlarged plot shows the remaining gap to training on original endings. Why is the equal mix so different from the 99 percent run? Let’s look at the endings each model found hard to predict.

**Evidence and method**

The new line is 50% synthetic. Both plots use raw perplexity and fixed linear scales throughout the build. All curves use cycles 0–10. The full range is 0–1,500 and the close-up covers 16–26. Segments outside the close-up are clipped. Each curve is one training seed.

**Sources**

- reports/20261114T150912Z-full-completion64-mixtures/generated/source-effects-20261114-v2/test_trajectory.csv
- comparisons/smollm2_sgd_greedy_effects/full.yaml
- comparisons/smollm2_sgd_greedy_mixtures/full.yaml

## 12. Where does the training loss come from?

Speaking time 0:42

Each bar is one training cycle. Green is loss on real endings, and rust is loss on endings the model wrote. On the left, only one ending in a hundred is real. Those endings account for 26 percent of the loss across training and 49 percent in the last cycle. In the equal mix, the real half contributes 90 percent across training and 93 percent in the last cycle. The model found its own endings easier to predict. What did it actually write when we gave it fresh openings?

**Evidence and method**

For each SGD update, the real and synthetic loss components use the same denominator, all scored ending tokens in that batch. A source’s percentage is 100 times the sum of its components divided by the sum of both components over the stated period. The cycle bars and the Cycle 10 column use 79 updates. The All 10 cycles column uses all 790 updates in that run, so cycles with larger total loss contribute more. Real and synthetic percentages add to 100% in each period. The 99% synthetic run used 100 real and 9,900 synthetic endings per cycle. The 50% run used 5,000 of each. All endings have 64 scored tokens. These shares describe the training objective. The separate intervention experiments measure the effect of a source on held-out performance. If each token across cycle 10 receives equal weight, the alternative real share for the 99% run is 47.46%. The slide follows the training-step calculation throughout.

**Sources**

- reports/20261114T150912Z-full-completion64-mixtures/generated/source-effects-20261114-v2/cycle_source_summary.csv
- reports/20261114T150912Z-full-completion64-mixtures/generated/source-effects-20261114-v2/per_update.csv
- comparisons/smollm2_sgd_greedy_effects/full.yaml
- comparisons/smollm2_sgd_greedy_mixtures/full.yaml
- https://docs.google.com/document/d/1L5MvYS4gLw8jF7-F4Guoxl-6RAEAUFoDsvFFKo0nnGA/edit

## 13. How many different phrases does the model write?

Speaking time 0:55

What do the models write when we let them choose every token? We give each version the same 256 openings from a separate validation set and let it write its endings by greedy decoding. Imagine this six-token ending: go home go home go home. Read two tokens and slide across by one. There are five pair positions, and only two different pairs, go home and home go. Distinct-2 is two fifths. For triples there are two different types in four positions, giving one half. For the measured bars, we pool the counts across all 256 endings and form groups inside each ending. At 99 and 100 percent synthetic, about 27 percent of pairs and 36 percent of triples are distinct. Could a collection look varied even when individual endings narrow?

**Evidence and method**

The six illustrated words stand for six tokens and form one invented ending. At each measured checkpoint, the generator produces 256 greedy 64-token endings from fixed validation prompts. The cycle-ten Distinct-n score is the number of different n-token sequences across all outputs divided by the total number of n-token positions. Sequences stay inside a single ending. Actual denominators are 256 × 63 = 16,128 pairs and 256 × 62 = 15,872 triples. The common pretrained values are 39.2% and 55.4%. At cycle ten, 99%/100% synthetic give 27.3%/27.6% pairs and 35.7%/35.7% triples to one decimal place. A repeated group counts once among the different types and once per occurrence in the denominator.

**Sources**

- reports/20261114T150912Z-full-completion64-mixtures/generated/source-effects-20261114-v2/output_metrics.csv
- model_collapse/science/metrics.py
- comparisons/smollm2_sgd_greedy_effects/full.yaml
- comparisons/smollm2_sgd_greedy_mixtures/full.yaml
- https://docs.google.com/document/d/1L5MvYS4gLw8jF7-F4Guoxl-6RAEAUFoDsvFFKo0nnGA/edit

## 14. Can a collection of repetitive endings look varied?

Speaking time 0:53

Imagine one ending says go twice and another says home twice. Across the two endings, go and home are equally common. Inside either ending, only one token appears. That is the distinction these plots measure. On the left we count the tokens from all 256 endings together. On the right we measure each ending first and average its score. Follow the blue line in each plot. Each dot is a training checkpoint, and zero is where the model started. By cycle ten, pooled entropy has risen by 0.16 nats, while entropy inside an ending has fallen by 0.13 on average. Do individual endings also repeat longer phrases?

**Evidence and method**

For each checkpoint, the model greedily generates a 64-token ending for each of the same 256 held-out validation openings. Both measures use empirical Shannon entropy H = −Σ p ln p, where p is the observed frequency of a token divided by the number of tokens counted. Pooling uses all 16,384 emitted tokens. The within-ending score is the arithmetic mean of the 256 entropies calculated from 64 tokens each. Treat each word in the toy example as one token. Its pooled score is ln(2) = 0.693 nats and each ending scores zero. Both plots show change from the shared pretrained checkpoint. The absolute starting scores are 5.8922 nats pooled and 3.0568 nats within. A negative point means the score fell from its own starting value. At 50% synthetic, the final scores are 6.0523 and 2.9281 nats. Token entropy measures frequency diversity. The next slide measures phrase repetition directly.

**Sources**

- reports/20261114T150912Z-full-completion64-mixtures/generated/source-effects-20261114-v2/output_metrics.csv
- model_collapse/science/metrics.py
- comparisons/smollm2_sgd_greedy_effects/full.yaml
- comparisons/smollm2_sgd_greedy_mixtures/full.yaml
- https://docs.google.com/document/d/1L5MvYS4gLw8jF7-F4Guoxl-6RAEAUFoDsvFFKo0nnGA/edit

## 15. How often does a four-token phrase repeat?

Speaking time 0:46

Read the six tokens on the left in groups of four, moving one place at a time. Only the third group repeats the first, so one of three counts. A 64-token ending has 61 such positions. In the equal mixture, repeats rose from about 20 to 28 per ending, while test perplexity went from 17.96 to 18.59. Prediction on real text changed relatively little even as the model’s own writing became more repetitive. So far, every synthetic ending has replaced a real one. What if we kept all the originals?

**Evidence and method**

The repeated-four-gram rate for one ending is (61 minus the number of different four-token sequences in that ending) divided by 61. We average over 256 fixed validation openings. First occurrences are excluded and overlapping windows count. The denominator is windows, separate from the fraction of endings containing any repeat. The chart shows the 0%, 50% and 99% synthetic runs, tagged by their generated share of training endings. At cycle ten the rates are 31.2%, 46.3% and 58.8%. Multiplying the 50/50 rates by 61 gives the average repeated-window counts, about 20.3 at the common starting checkpoint and 28.3 at cycle ten. The complete held-out test and generated-output probe use different passages. One model, one seed and ten cycles do not establish a universal mixture threshold or permanent stability.

**Sources**

- reports/20261114T150912Z-full-completion64-mixtures/generated/source-effects-20261114-v2/output_metrics.csv
- reports/20261114T150912Z-full-completion64-mixtures/generated/source-effects-20261114-v2/test_trajectory.csv
- model_collapse/science/metrics.py
- https://docs.google.com/document/d/1L5MvYS4gLw8jF7-F4Guoxl-6RAEAUFoDsvFFKo0nnGA/edit
- comparisons/smollm2_sgd_greedy_mixtures/full.yaml
- https://docs.google.com/document/d/1WyQia9SBCOtT9_X4X56BpTihz-X9q9LWZFVapFEB4uk/edit

## 16. Which synthetic endings are worth adding?

Speaking time 0:28

I’d keep all hundred real endings and add twenty synthetic ones. Would a rewrite of a real ending teach the model more than a fresh continuation? I’d test whether sentence length and repetition tell us which examples help. Then I’d compare picking the highest scores with saving some places for rare phrases, like the ferry example from the start.

**Evidence and method**

Add examples. Keep all 10,000 original FineWeb-Edu training pairs per cycle and add 2,000 model-written alternatives. That is 20 extra per 100 originals, or one sixth of the combined set. Compare with training once on the originals and with training on the originals plus 2,000 repeated original pairs from the same openings. The second control matches student updates and target-token exposure. Track generation cost separately. Use the same initial SmolLM2-135M and SGD settings, and repeat across matched seeds.

Generate endings. Give the same frozen generator the same training openings and decoding settings. In one condition it sees just the opening. In the other it also sees the real ending and is asked to restate its facts. The student always sees the original 64-token opening and trains on 64 ending tokens. Audit a sample for factual changes and for whether the rewrite follows naturally from the opening. WRAP and the FinePhrase study motivate this comparison.

Score endings. Every ending has 64 tokens. Use a fixed sentence splitter and ignore sentence fragments at the two edges. A first rule could award one point if mean words per complete sentence falls in the middle 80% of original training endings, and one if the fraction of repeated four-token phrases is at or below their 90th percentile. Flag endings with no complete sentence and award no length point. Break ties with a fixed seed. Freeze the rule on a development split. Train matched short runs on equal-size batches from each score band. Check how much each batch reduces loss on separate real validation text. FineWeb tested deterministic text filters on web data. Their usefulness for these generated endings is an empirical question.

Select a set. From a common candidate pool, compare random selection, the highest individual scores, and selection by score with places reserved for rare phrases found in original training text. Match the number of selected endings and student updates. Define rarity using only original training counts. Agree the rules on validation data before testing. Compare overall perplexity on the same 7,303 held-out real passages, loss on their rare tokens, and repeated phrases in endings from the 256 fixed writing prompts. QuRating motivates the score comparison. Jiao and Xiong motivate testing the composition of the selected set.

**Sources**

- docs/project/Project_Proposal.docx (research questions, evaluation and mitigation)
- https://docs.google.com/document/d/1WyQia9SBCOtT9_X4X56BpTihz-X9q9LWZFVapFEB4uk/edit
- comparisons/smollm2_sgd_greedy_mixtures/full.yaml
- reports/20261114T150912Z-full-completion64-mixtures/generated/source-effects-20261114-v2/test_trajectory.csv
- reports/20261114T150912Z-full-completion64-mixtures/generated/source-effects-20261114-v2/output_metrics.csv
- Gerstgrasser et al., Is Model Collapse Inevitable? Breaking the Curse of Recursion by Accumulating Real and Synthetic Data (2024) — https://arxiv.org/abs/2404.01413
- Maini et al., Rephrasing the Web (ACL 2024) — https://aclanthology.org/2024.acl-long.757/
- Niklaus et al., How Can We Synthesize High-Quality Pretraining Data? (2026 preprint) — https://arxiv.org/abs/2604.13977
- Penedo et al., The FineWeb Datasets, section 3.6 on heuristic filters (NeurIPS 2024) — https://arxiv.org/html/2406.17557#S3.SS6
- Wettig et al., QuRating (ICML 2024) — https://proceedings.mlr.press/v235/wettig24a.html
- Jiao and Xiong, Effective Synthetic Data Curation Requires Group-Level Signals (2026 preprint) — https://arxiv.org/abs/2610.00779
