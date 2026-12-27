# Which generated completions improve predictions on other documents?

[Approved design](../../docs/plans/smollm2-synthetic-example-utility.md) · [spending limits](../../docs/validation/2026-12-25_synthetic-example-utility-authorization.json)

The generator is the frozen SmolLM2-135M base model. The same 2,048 continuations are tested at M0 and after replaying one real training chunk (M1). M1 never regenerates the targets. The 1.7B teacher scores continuations on the same tokens. The fixed text grader and the gradient-based score use original training data only. The audit panel is sampled from chunk 10 and held apart from adaptation, background batches, grading and the gradient reference. Formal validation and test documents are excluded.

The intervention changes one 64-token continuation in an SGD update. Each pair of siblings shares a 127-example background, checkpoint and audit panel. Removing one slot preserves the denominator 8,192. **Benefit** equals blank-slot real audit NLL minus filled-slot NLL. Positive values mean better immediate real predictions. The stored gradient prediction is the dot product of the example and reference gradients multiplied by 0.01 / 128.

The exploratory split uses the first eight backgrounds and 64 audit documents. Confirmation uses the remaining eight backgrounds and the other 64 documents. Scores and their directions are predeclared in [the analysis](../../model_collapse/analysis/example_utility.py). Rank by the dot product for the primary test. The additional metrics are exploratory. Bootstrap intervals jointly resample background blocks and audit documents. The number of independent backgrounds is small. A future training experiment would be needed to establish an improvement in final test perplexity.

Use the reviewed, pinned configurations and the disposable worker. These commands create paid resources and require their own recorded approval. Do not duplicate completed runs.

```powershell
$dir = "comparisons/smollm2_synthetic_example_utility"
python -m model_collapse smoke --config "$dir/smoke.yaml"
python -m model_collapse launch --config "$dir/full.yaml"
python -m model_collapse status RUN_ID
python -m model_collapse fetch RUN_ID --metadata-only
python -m model_collapse validate RUN_ID
python -m model_collapse report RUN_ID
```

The smoke check tests 16 paired prompts, 48 synthetic background fillers, an independent reference, 128 audit documents and one real update. The result is a compatibility check. Results-only recovery retains a private, ordered set of checksummed measurement bundles and selected examples. A partial fetch cannot certify completion. No persistent disk, saved weights, raw gradients or bulk generation archive survives the diagnostic.
