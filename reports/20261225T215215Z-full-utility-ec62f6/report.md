# Can we identify a useful synthetic continuation before training?

**Gradient alignment was the strongest early signal. Its practical advantage did not hold up after the model trained on real text.** The primary test did not meet the criterion for advancing a selector. This experiment measured one-step benefits. We have no new measurement of final test perplexity from filtered training.

## Design

SmolLM2-135M generated two independent 64-token answers for each of 1,024 separate FineWeb-Edu prompts. The pretrained model (M0) and its real-only replay after 10,000 pairs and 79 SGD updates (M1) saw the same frozen candidates. We kept each comparison's other 127 examples fixed, including 64 real and 63 synthetic pairs. Three temporary updates omitted the slot or included answer A or B. All use SGD at 0.01 and the same denominator of 8,192 target positions. Every measurement restarted from its assigned checkpoint.

An answer helped if including it reduced mean real-document loss relative to leaving its slot empty. Only the 64 continuation tokens were scored. Changes smaller than the measured resolution of 0.614 millionths of a nat per token were counted as unresolved, with twice that threshold for the difference between two answers. A resolved difference can still be sensitive to which documents were evaluated.

We used 1,024 separate real training pairs for the reference gradient. A different panel of 128 training documents was reserved for measuring effects. Formal validation and test data were excluded. The planned confirmation used the last 512 prompts, eight batch backgrounds and the second 64 audit documents. The other prompts and audit half were set aside for exploration. All runs used seed 42.

## Which predictors worked?

The dot product compares the update suggested by one candidate to the update suggested by the reference text. The cosine measures their directional agreement while ignoring magnitude. The score is computed before SGD. The measured outcome uses the changed model on other real documents.

![How often training on a synthetic answer helped](generated/predictors-20261226/help_rate.png)

The lowest and highest alignment groups helped on 18% and 76% of examples at M0. The corresponding figures were 45% and 55% at M1. Even selecting the highest group did not reliably separate helpful answers after real training.

| Rule for choosing one of two answers | M0 success | M1 success |
|---|---:|---:|
| Larger gradient dot product | 64.6% | 54.0% |
| Larger gradient cosine | 65.5% | 53.6% |
| Higher student loss | 55.4% | 54.4% |
| Larger gradient norm | 50.3% | 53.0% |
| Higher deterministic text grade | 50.1% | 49.1% |
| Higher teacher probability | 45.1% | 45.0% |
| Larger teacher advantage over student | 50.1% | 48.3% |

*Table 1. Confirmation prompts only. The better answer caused the greater real loss reduction or the smaller increase. Tied and unresolved pairs are excluded. The original dot product comparison had 320 wins, 175 losses and 17 unresolved at M0, then 265 wins, 226 losses and 21 unresolved at M1.*

![Comparison of individual and same-prompt rankings](generated/predictors-20261226/scorecard.png)

The left column gives the probability of ranking a random helpful answer above a random harmful one, with score ties receiving half credit (ROC AUC). The right column is the success rate on sibling pairs. Only 212 of 512 prompts at M0 gave a resolved comparison for distinct-3. A high success rate on such a subset does not establish a general filter.

The 1.7B teacher measured likelihood, without instructions to fact-check or judge relevance. Its failure to pick the better training example leaves other ways of using a teacher open. All 4,096 interventions made the included answer itself easier to predict. The size of that improvement had almost no rank correlation with benefit to real documents (0.004 at M0 and 0.047 at M1 on confirmation).

## How much did selection help?

![Comparison across evaluation panels](generated/predictors-20261226/audit_panels.png)

On the planned confirmation panel, the mean advantage over a random draw was +5.57 millionths of a nat per token at M0 (95% interval −4.60 to +17.44) and +1.33 at M1 (−13.74 to +15.17). Relative to the blank slot, the respective gains were +5.37 and +3.71, also with intervals spanning zero. These paired intervals resample background blocks and audit documents. They describe a single seed and do not support a reliable average benefit at both checkpoints.

Holding the confirmation candidates fixed and changing only the real documents caused 380 of 989 resolved individual effects to change sign at M0, and 477 of 976 at M1. The M1 mean advantage was −13.97 on panel A and +1.33 on panel B. Pooling both panels gave −6.32. The result on panel B alone therefore overstates how well the rule transferred after training.

![Sensitivity to which real documents are used](generated/predictors-20261226/resampling.png)

The score compares two gradients at the starting weights. The actual extra benefit is evaluated after the batch's other 127 contributions have moved those weights. Near a point where the model has already adapted to real data, both that change in location and differences among the reference and evaluation texts could matter. These are possible explanations.

**Next test.** Repeat a small number of matched interventions with a substantially larger independent audit panel. Compare the original alignment score with one that evaluates the reference gradient after the other 127 examples' temporary step, keeping candidate gradients at the original checkpoint. This directly tests whether the evaluation point accounts for the deterioration. Use fresh documents for confirmation and retain the original final test set for a later matched training experiment.

## Evidence

[Planned design](../../docs/plans/smollm2-synthetic-example-utility.md) · [Verified individual measurements](generated/1798276053/individual.csv) · [Original analysis](generated/1798276053/scores.csv) · [All predictor results](generated/predictors-20261226/confirm_metrics.csv) · [Audit sensitivity](generated/predictors-20261226/audit_panel.csv) · [Analysis code](../../scripts/analysis/synthetic_example_predictors.py)

The main diagnostic took 72 minutes 46 seconds of billed time and cost $0.6945. GPU acceptance cost $0.0391. Both Pods were deleted, with no paid recovery volume. The retained evidence supports reanalysis of these measured effects. A larger evaluation would require regenerating the candidates and replaying the checkpoint.
