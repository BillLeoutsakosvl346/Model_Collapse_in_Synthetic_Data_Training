# Speaker notes

Nine main slides, 9 minutes 34 seconds including reading pauses.

## 1. When models write their training data

*0:00–0:33*

On the right is a language model finishing a real passage about a regulatory meeting. It gets stuck repeating an agency name. We used the first prompt in a fixed set, so anyone can find the same passage. It is an illustration. The model behind it actually performed quite well on our aggregate prediction test. That puzzle motivates my question. If a model writes the text its successor learns from, which choices help it keep predicting real text?

**Method and interpretation**

The quote is a contiguous excerpt with a marked truncation from validation probe 0. M10 was trained on pure-sampled targets and displayed with the common five-beam probe decoder. The example backup shows two conditions on this prompt. The full prompt and four conditions are preserved in data/sample_excerpts.json. The empirical question concerns small language models under controlled recursive fine-tuning.

**Sources**

- reports/20261110T234038Z-full-completion64-decoding/generated/decoding-20261111/examples.json
- data/sample_excerpts.json
- https://docs.google.com/document/d/1WyQia9SBCOtT9_X4X56BpTihz-X9q9LWZFVapFEB4uk/edit
- Shumailov et al., Nature 631, 755–759 (2024). https://doi.org/10.1038/s41586-024-07566-y

## 2. Learning from the next 64 tokens

*0:33–1:36*

Synthetic targets let us make a continuation for a prompt without acquiring a new human answer. In a recursive experiment, the current model writes some or all of the answers that will train the next one. Over generations, this feedback can make the model lose features of the original text distribution. That is what we mean by model collapse. Here every example starts with 64 real tokens. The following 64 tokens either come from the document or from the previous checkpoint on that exact prompt. We train only on those continuation positions. In the main fresh-data experiments, each cycle brings ten thousand new prompts and one epoch of training. We then ask the model to predict the original continuations of a fixed, separate real test set. We take the exponential of its mean token loss. Higher perplexity means the real tokens became more surprising.

**Method and interpretation**

The input is BOS, 64 prompt tokens and 64 continuation tokens. Attention spans the full input. The loss mask selects positions 65–128 inclusive. Fixed evaluation uses 7,151 OPT pairs or 7,303 SmolLM2 pairs with 64 scored targets per pair. Across models the documents are matched by assignment but the token windows differ. Each mixture keeps selected continuations at their original rows and uses its own preceding checkpoint. The repeated-prompt controls explicitly reuse cycle one's chunk. The earlier full-text pilot had a different context and scoring contract.

**Sources**

- docs/methodology.md
- docs/metrics.md
- model_collapse/completion_mixing.py
- https://docs.google.com/document/d/1WyQia9SBCOtT9_X4X56BpTihz-X9q9LWZFVapFEB4uk/edit
- https://docs.google.com/document/d/1L5MvYS4gLw8jF7-F4Guoxl-6RAEAUFoDsvFFKo0nnGA/edit

## 3. Generated targets worsened real-text prediction

*1:36–2:51*

The first alternative explanation is ordinary overfitting. Our early WikiText experiment showed why that matters. Repeatedly training on real text alone raised test perplexity from about 34 to 85. Here we can disentangle two factors. Read across the first row. With fresh prompts, keeping the original continuations gave a final score of 28. For synthetic targets, beam search keeps five candidate sequences at each step and returns its highest-scoring continuation. Training on those continuations gave 342. Now read down the real column. On the repeated data, training loss kept falling while the real test worsened slightly after cycle two. That is a recognizable overfitting signature. Repeating the synthetic prompts actually reduced the final damage compared with fresh prompts. Prompt reuse alone cannot account for the large recursive effect here.

**Method and interpretation**

All four OPT trajectories share the initial checkpoint, continuation-only objective, number of updates and teacher-forced full-test scope. Fresh and repeated controls match tensor-for-tensor after epoch one within each target source. Repeated synthetic means regenerating targets from the preceding model on the same prompts. It does not mean freezing one synthetic corpus for ten cycles. On repeated real data the fixed training NLL falls from 3.29332 at cycle 2 to 3.14322 at cycle 10. The fixed test remains better than the original M0 in that arm. WikiText used a different repeated-block protocol. A rise in test perplexity alone has multiple possible causes.

**Sources**

- reports/20261108T173505Z-full-completion64/analysis/four-condition/metrics.csv
- data/early_controls.csv
- reports/20261102T154833Z-full-continued/report.md
- https://docs.google.com/document/d/1WyQia9SBCOtT9_X4X56BpTihz-X9q9LWZFVapFEB4uk/edit

## 4. Sampling made self-training less damaging

*2:51–4:03*

The second experiment changes only how OPT writes its targets. Greedy decoding always takes the highest-probability token. Pure sampling draws from the model’s predicted distribution at each position. Both runs use the same hardware, prompts and training settings. The plot follows all ten cycles. Greedy training finishes at 391 perplexity. Sampling finishes at 32, about nine percent above the start. On the right we can look at the material the models actually learned from in the final cycle. About 53 percent of four-token windows repeat inside a greedy continuation, against three percent for sampling. Recall our opening quote. It came from the sampling-trained model when we asked it to use five beams for display. How we generate training text and how we display a checkpoint are separate choices.

**Method and interpretation**

These two arms both used RTX PRO 4500, persistent AdamW and a global cosine schedule. Pure sampling used temperature 1 with no top-k or top-p truncation. At fixed output length the repetition rate counts surplus occurrences of four-grams within each continuation divided by its 61 windows, then averages across 10,000 D10 training rows written by M9. Test likelihood is teacher-forced on real targets after M10 training. Under the common five-beam M10 output probe, greedy-trained and sampling-trained repetition is 52.23% and 39.61%, respectively. The historical five-beam training arm ended at 342.01 on RTX PRO 4000. The repetition contrast characterizes the training labels; its causal mediation was not separately tested.

**Sources**

- reports/20261110T234038Z-full-completion64-decoding/generated/decoding-20261111/metrics.csv
- reports/20261110T234038Z-full-completion64-decoding/generated/decoding-20261111/training_target_statistics.json
- data/sample_excerpts.json
- https://docs.google.com/document/d/1WyQia9SBCOtT9_X4X56BpTihz-X9q9LWZFVapFEB4uk/edit

## 5. Real targets reduced drift in both models

*4:03–5:19*

We can also change how often we keep the real continuation. Here the synthetic rows use five-beam generation. The horizontal groups are seven tested percentages, spaced as categories so you can read the three nearest to one hundred. The vertical scale is final test perplexity divided by each model’s own starting value. One means unchanged. Both models rank the fractions in the same order. Compare the 99 percent group with the 100 percent group. With entirely synthetic targets, OPT ends near twelve times its starting perplexity and SmolLM2 near seventeen times. Keeping just one real continuation in a hundred brings those ratios down to 2.83 and 3.25. That is a large reduction, and substantial deterioration remains. What can give so few real rows that much leverage?

**Method and interpretation**

The shared fractions are 0, 50, 80, 95, 99, 99.9 and 100 percent. OPT also has measured 20, 85 and 90 percent settings. The complete OPT experiment includes more than the seven settings shown in the cross-model comparison. Within-model normalization avoids comparing absolute PPL across tokenizers. OPT starts at 29.176318 on 7,151 pairs. SmolLM2 AdamW starts at 17.967920 on 7,303 native pairs. OPT's highest-fraction arms span two GPU classes; the full SmolLM2 sweep used one hardware class. The sample is one seed per condition, and the global cosine step size fell from 5e-6 to 1e-6. Ordered endpoints do not establish an unmeasured threshold or long-run stability.

**Sources**

- reports/20261111_fineweb_fraction_audit
- reports/20261111T210854Z-full-completion64-mixtures/report.md
- data/mixtures_decoders.csv
- https://docs.google.com/document/d/1WyQia9SBCOtT9_X4X56BpTihz-X9q9LWZFVapFEB4uk/edit

## 6. Real targets supplied nearly half the mean batch loss

*5:19–6:22*

To investigate that question we switched to a setting where we could measure the contribution of each training source during the actual update. This is SmolLM2 with greedy targets and plain stochastic gradient descent, or SGD, at a constant rate. Consider the 99 percent synthetic run. Each epoch has a hundred real rows and ninety-nine hundred generated ones. The real row share stays at one percent. Their share of the training loss starts at 6.5 percent and reaches 49.1 percent. By the final cycle a real target costs 5.33 nats per token, whereas the model’s own targets cost about 0.06. The real answers remain surprising. Loss measures that surprise. To find out whether it helps prediction, we have to intervene on the update.

**Method and interpretation**

Cycle share = mean over updates of the real loss term divided by the sum of the mean real and synthetic terms. It is a ratio of means, neither the mean of the update shares nor a gradient norm. Equal weight per update gives 49.0877%. Pooling all scored tokens gives 47.4622%; each full batch has 128 rows and the final batch 16. A denominator is 64 tokens per row. In this recipe complete-test PPL starts at 17.95798 and ends at 17.73 with all real, 164.41 with 99% synthetic and 1,408.61 with all synthetic. This FP32, no-momentum, no-weight-decay, unclipped SGD run at LR 0.01 also changes decoder, precision and schedule relative to historical AdamW. It is a different experiment.

**Sources**

- reports/20261114T001352Z-full-completion64-mixtures/report.md
- reports/20261114T001352Z-full-completion64-mixtures/generated/loss-shares-20261114/cycle_loss_shares.csv
- data/sgd_diagnostics.csv
- docs/metrics.md

## 7. Including real targets improved the next step

*6:22–7:24*

At each observed set of weights we make temporary versions of the next SGD step. One uses both components, one keeps only the real component and one keeps only the synthetic component. We retain the original denominator, so an individual real row has the same coefficient in each comparison. For the top number, compare the mixed step with the synthetic-only step. Adding the real part lowered loss on the fixed real probe in every one of the 563 updates that actually contained a real row. For the lower number, compare the mixed step with the real-only step. Adding the synthetic part raised probe loss in 778 of 790 updates. These counts tell us about single decisions at the weights training actually reached.

**Method and interpretation**

Each source gradient is the sum of its token gradients divided by all scored tokens in the effective batch. The vectors add before their norms are taken. Probe NLL is a nonlinear function of the changed weights. Thus the two conditional effects need not add to the total change from leaving the weights untouched. Numerical resolution is 1e-6 NLL. The other 227 updates contain no real rows and are excluded from the real-inclusion denominator. Reusing one probe and training trajectory makes these counts descriptive, with no independent-training-replicate confidence claim. The probe is separate from the 7,303-pair complete test.

**Sources**

- reports/20261114T001352Z-full-completion64-mixtures/report.md
- data/sgd_diagnostics.csv
- docs/metrics.md
- https://docs.google.com/document/d/1WyQia9SBCOtT9_X4X56BpTihz-X9q9LWZFVapFEB4uk/edit

## 8. Removing real targets changed the whole epoch

*7:24–8:48*

A temporary step does not show what happens once different updates have carried the model to different weights. So we restored three identical copies of the checkpoint entering cycle ten. We froze the same ten thousand training rows and kept the batch order. One copy used both sources, one omitted the real terms, and one omitted the synthetic terms. Crucially, we kept the original scale of every retained row. Each copy then recomputed its own gradients. Follow the lines from their common starting score of 221 on the small validation probe. Retaining real terms alone brought it down to 56. With both it reached 170. Without the real terms it finished at 325. The last drop in the middle line deserves attention. One real row landed in a batch of only sixteen. The full test gave the same endpoint ordering, and the two earlier checkpoints did too.

**Method and interpretation**

The M9 fork is a one-epoch conditional intervention within the historical 99% run. Every branch inherits the original 100 real and 9,900 synthetic row schedule. Zero the omitted numerator but keep the original effective-batch denominator; advances without a retained source have zero parameter update. Targets stay frozen throughout the fork. The 79 positions are 78 batches of 128 and one of 16. Step 78 on the mixed branch is 216.64 PPL; the tail reaches 170.45. The rounded one-decimal label 170.5 uses the raw unrounded number. Complete-test endpoints use 7,303 pairs and are 55.65, 164.41, 309.00 for real, both and synthetic. Both-source replay passed the historical tolerances. It is a numerical replay to tolerance, not a bitwise claim. The three independently evolving losses cannot be added or averaged to predict combined training.

**Sources**

- reports/20261116T195118Z-epoch-ablation/generated/verified-20261116/per_update.csv
- reports/20261116T195118Z-epoch-ablation/generated/verified-20261116/endpoints.csv
- data/sgd_epoch_paths.csv
- model_collapse/science/epoch_ablation.py

## 9. The decoder and the real targets both mattered

*8:48–9:34*

The two experiments point to two decisions an engineer actually controls. With all synthetic OPT targets, changing how the targets were written changed the real-test outcome. In the separate greedy SGD setting, retaining real examples repeatedly corrected predictions on held-out text. One percent real still left substantial deterioration. These are ten-cycle trajectories from one seed. The next experiment I would run is a matched batch-weighting control. I would vary the shuffle seed and compare the current short final update with one that gives each row the weight of a full-batch row. That would test whether the size of the late correction survives changes in order and weighting.

**Method and interpretation**

Future experiment only. Keep model, decoder, data allocation, SGD rate and the 99% mixture fixed, pair orders across tail policies, evaluate the same complete test and fixed probe, and examine between-order variability. Independent training seeds and longer horizons remain necessary for broader claims. The effect of the real targets under pure sampling, the relative role of the optimizer itself and the causal contribution of specific repeated phrases remain unresolved.

**Sources**

- reports/20261110T234038Z-full-completion64-decoding/generated/decoding-20261111/metrics.csv
- reports/20261114T001352Z-full-completion64-mixtures/report.md
- reports/20261116T195118Z-epoch-ablation/generated/verified-20261116/endpoints.csv
- https://docs.google.com/document/d/1WyQia9SBCOtT9_X4X56BpTihz-X9q9LWZFVapFEB4uk/edit

## B1. The starting weights changed the WikiText result

*Discussion*

In a reset experiment the training targets can still carry a previous model’s history. The new student may start from original pretrained weights, the same real-trained model, or the preceding checkpoint. The largest terminal deterioration in this comparison occurred when continued weights retained epoch five every cycle. The WikiText real-only arm shows how perplexity and output repetition can move in different directions.

**Method and interpretation**

Entries in the fixed-S₀ and continued pairs use a matched beginning under each named selection policy. The original pretrained-reset run is historical and separate. For Week 1, primary histories show best-validation selections of epochs 3, 1, 1, 1, 3, 2, 3, 1, 3, 2, 1 from G0 to G10. Week 2 continued and fixed-S₀ synthetic stages selected epoch 1. Distinguish five executed epochs from the selected epoch. WikiText optimisers restart each cycle. The repeated real-only reference uses final epoch five; with continued weights, the measured 0%, 20%, 50%, 100% synthetic endpoints were 84.56, 72.06, 62.71, 107.37. This finite real-pool ordering differs from the matched fresh-data sweep.

**Sources**

- reports/20261020T211121Z-full/consistency_audit.json
- reports/20261027T211852Z-full-reset-s0/report.md
- reports/20261030T180755Z-full-paired-final5/report.md
- reports/20261102T154833Z-full-continued/report.md
- evidence/early_controls.md

## B2. Repeated real text showed ordinary overfitting

*Discussion*

The constant-rate repeated-real arm makes the direction of ordinary overfitting clear. Prediction on the exact real training chunk improves throughout the run. After its early minimum, real-test perplexity rises and eventually exceeds the pretrained baseline.

**Method and interpretation**

Independent OPT run from pretrained weights, persistent AdamW, one fixed chunk, twenty terminal epochs and 1,580 updates at a constant 5e-6. Initial NLL on the fixed training chunk was 3.41101 and final 2.72309. The historical cosine repeated-real condition also differs in run length and hardware. The two protocols do not isolate the schedule's causal effect.

**Sources**

- reports/20261110T151528Z-full-completion64/analysis/constant-real20/summary.json
- data/early_controls.csv
- evidence/early_controls.md

## B3. The 99% SmolLM2 mixture was still drifting

*Discussion*

Lower fractions can look indistinguishable when an all-synthetic trajectory sets the scale. This enlarged view separates them and shows the continued rise at 99% synthetic under this training recipe. The OPT 99% trajectory oscillated near 83 later in training, so the two time courses were not identical.

**Method and interpretation**

The axis spans approximately 15–62 real-test perplexity. It includes all checkpoints for each of the five listed arms. The two omitted curves have much higher endpoints. No interpolation across mixture settings is implied. A decaying rate, one seed and a ten-cycle window limit extrapolation.

**Sources**

- reports/20261111T210854Z-full-completion64-mixtures/report.md
- data/mixtures_decoders.csv

## B4. Pooled diversity can hide repetition within an output

*Discussion*

A pool can use a broader vocabulary while individual answers fall into loops. Here the observed token entropy across all outputs rose, while entropy within an answer fell. Pooled distinct-n and within-answer repeated four-grams answer different questions as well.

**Method and interpretation**

Empirical entropy is computed from observed token frequencies, in nats. This is distinct from predictive entropy of the model's logits. Pooled distinct-n counts unique n-gram types divided by the total n-gram windows, after forming windows only within each sequence. Mean within-output repetition counts extra occurrences beyond the first in each 61-window output. No interpretation of semantic quality follows solely from these measures. All entries use the historical RTX PRO 4000 beam-trained arm's own M0 and M10 probe.

**Sources**

- reports/20261110T234038Z-full-completion64-decoding/generated/decoding-20261111/metrics.csv
- data/mixtures_decoders.csv
- docs/metrics.md
- https://docs.google.com/document/d/1L5MvYS4gLw8jF7-F4Guoxl-6RAEAUFoDsvFFKo0nnGA/edit

## B5. Two checkpoints finish the same prompt

*Discussion*

These are short prefixes of the answers to the first preselected probe prompt, including the leading comma that connects to the prompt. It is possible to find a repetitive continuation even in the sampling-trained checkpoint. The aggregate target-set repetition and the full real test quantify different aspects of its behavior.

**Method and interpretation**

The selection rule was fixed probe index 0, one of the first two examples saved in the decoder report. OPT M10 in both cases. The passage is model output on a regulatory topic and is not a verified account of the event. Original punctuation is retained inside the excerpts. Numeric repetition evidence uses all 256 probe outputs or all 10,000 training rows in the explicitly named scope.

**Sources**

- data/sample_excerpts.json
- reports/20261110T234038Z-full-completion64-decoding/generated/decoding-20261111/examples.json
- reports/20261110T234038Z-full-completion64-decoding/generated/decoding-20261111/analysis_manifest.json

## B6. Gradient direction and held-out benefit can differ

*Discussion*

A gradient has a direction and a length. The model adds the source-weighted vectors, and their lengths need not add. This explains how a source can change the direction of a step without supplying a corresponding share of its norm. The effect on held-out predictions still has to be evaluated.

**Method and interpretation**

The real, synthetic and combined mean per-step norms are 0.297, 0.485 and 0.534. Mean norm under a perpendicular reference is 0.608. Across ten cycles 538 of 563 SGD steps containing both sources had a negative cosine. Historical SmolLM2 five-beam AdamW diagnostic before cycle 5 used a different full-source gradient and a separate 1,024-pair validation probe. Its cosine was +0.6395. Synthetic-only increased probe NLL by 0.001818 while the mixed step decreased NLL by 0.001022. A saved optimizer state, precision, training decoder and schedule differ from the SGD comparison. Conditional effects in any one probe need not sum because loss is nonlinear in weights.

**Sources**

- reports/20261113T183849Z-gradient-diagnostic/report.md
- data/sgd_adam_checkpoints.csv
- data/sgd_diagnostics.csv
- docs/metrics.md

## B7. Lower SGD mixtures overshot, then partly recovered

*Discussion*

Real examples supplied 93.3 percent of the mean batch loss at a 50/50 mixture and 87.5 percent when the real fraction was twenty percent at cycle ten. The step-by-step source effects remained sizable even when test performance changed relatively little.

**Method and interpretation**

The 0%, 50% and 80% synthetic arms end at 17.73, 18.59 and 19.71 from 17.96. The axes here show only 17–25 PPL to resolve the lower-fraction curves. The 50% and 80% runs were executed in a separate campaign, with the same scientific recipe, bank and verified relevant implementation. Their real and synthetic conditional effects have opposing signs on the fixed 128-pair probe. These are finite trajectories.

**Sources**

- reports/20261114T150912Z-full-completion64-mixtures/report.md
- data/sgd_diagnostics.csv

## B8. The complete test agreed across all three forks

*Discussion*

Each fork begins from the historical combined model immediately before the named cycle. The real-only branch gives the lowest complete-test perplexity at all three endpoints, the synthetic-only branch the highest. Inspecting a full independent test helps check that the small fixed validation probe gave a consistent ordering.

**Method and interpretation**

Cycles 3, 6 and 10 begin at M2, M5 and M9. The three starting checkpoints are cases from one seed. Cycle 6 was inspected after an observed correction. The both-source replay passes a 1e-5 tolerance. On the 128-pair probe, the last mixed update moved 210.45 to 148.38 in cycle 6 and 216.64 to 170.45 in cycle 10. At cycle 10 the synthetic-only branch's own final step also lowered probe PPL from 338.49 to 325.44. Synthetic-only training still had the worst whole-epoch endpoint. Branches evolve at different weights, so averaging their curves or combining their endpoint deltas has no counterfactual interpretation.

**Sources**

- reports/20261116T195118Z-epoch-ablation/generated/verified-20261116/endpoints.csv
- reports/20261116T195118Z-epoch-ablation/generated/verified-20261116/per_update.csv
- data/sgd_epoch_endpoints.csv
- model_collapse/science/epoch_ablation.py
