# Does adding synthetic continuations help?

Keep the 100,000 real training pairs from the [SmolLM2 SGD controls](../smollm2_sgd_greedy_mixtures/README.md). Add 100,000 greedy completions on separate FineWeb-Edu prompts. The primary comparison is final real test NLL and corpus perplexity against real-only training. The earlier 50% replacement condition retains half as many real examples.

| Per cycle | Real only | 50% replacement | Added completions |
|---|---:|---:|---:|
| Original real targets | 10,000 | 5,000 | 10,000 |
| Generated targets | 0 | 5,000 | 10,000 |
| Effective SGD updates | 79 | 79 | 157 |
| Final batch size | 16 | 16 | 32 |

The new condition trains for one epoch on each of ten fresh, shuffled 20,000-pair chunks. At the start of each cycle, freeze 10,000 greedy answers from the entering checkpoint on that cycle’s new prompts. Append those pairs to the original real chunk. The seeded shuffle orders all rows together. Individual batches can have different proportions. The model and training RNG continue across cycles.

Use SmolLM2-135M from the original base checkpoint, seed 42, FP32 with TF32 disabled, plain SGD at 0.01, microbatches of 32 and effective batches of 128. No momentum, weight decay, clipping or learning rate schedule. Keep the BOS and 64-token prompt visible. Score only the following 64 tokens. That gives 12.8 million scored target exposures in total.

## Data

The [prompt builder](../../model_collapse/science/augmentation_bank.py) uses the pinned sample-10BT stream and original SmolLM2 tokenizer. It reserves entire original documents, checks normalized identity and exact sliding 64-token matches, and retains the first half of each new 128-token window. The training code receives only the new prompts and their generated completions. It cannot see the withheld real answers to those prompts.

The locally retained banks are `data/smollm2_completion64_v2` and `data/smollm2_augmentation_v1`. Rebuilding requires the original held-out source collections and pinned tokenizer. A run verifies both banks and the original SGD calibration receipt before deployment.

## Execution

```powershell
$comparison = "comparisons/smollm2_sgd_greedy_augmentation"
python -m model_collapse.science.augmentation_bank
python -m model_collapse smoke --config "$comparison/smoke.yaml"
python -m model_collapse launch --config "$comparison/full.yaml" --generations 10
python -m model_collapse status RUN_ID
python -m model_collapse fetch RUN_ID --metadata-only
python -m model_collapse report RUN_ID
# Pass the report directory printed by the command above
python -m scripts.analysis.augmentation_figures PATH_TO_ANALYSIS
```

The smoke test uses 400 pairs from each source in two cycles, with a replay after the first step of cycle two. The full command requires a matching successful acceptance record and refuses duplicate full launches. Use [the deployment plan](../../docs/plans/smollm2-sgd-greedy-augmentation.md) for admission limits.

## Evidence and interpretation

The [bank summary](data_summary.json) records checksums and prompt counts. The [GPU test report](../../reports/20261219T194617Z-smoke-aug50-619418/setup-report.md) records the miniature run and resource cleanup. The additional figure script checks baseline prompt output identity before combining the full trajectories. It limits the optimizer-step comparison to the first 790 updates shared by all three runs.

Each stage exports a verified private archive with metrics, provenance, source labels, batch order, gradient and loss diagnostics, probe arrays and examples. A chained receipt identifies complete stages. The final receipt records intentional disposal. The temporary Pod has a provider deadline and a separate watchdog. No permanent volumes or trained model archives are used. Training cannot resume after Pod loss. Already exported results can still be fetched.

The report compares cycles on the full real test collection and optimizer steps on the shared 128-pair validation probe. It separates token-weighted loss shares, gradient norms, conditional effects and equal allocations of interactions. The held-out interventions are local measurements of each update. They do not predict the trajectories of separately trained models.

One seed and historical controls limit interpretation. Any change combines additional prompts, generated targets, more optimizer steps and different final batch sizes. This experiment cannot isolate the value of generated text from the extra computation.
