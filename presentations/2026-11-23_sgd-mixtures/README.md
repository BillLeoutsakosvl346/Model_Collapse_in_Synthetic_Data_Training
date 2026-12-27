# Detecting and Mitigating Model Collapse in Iterative Synthetic Data Training Pipelines for Language Models

Cambridge Engineering Part IIB, Bill Leoutsakos. The 23 November 2026 edition has 14 visible slides and a planned speaking time of 10 minutes. The first slide uses the project proposal’s exact title. [Google Slides](https://docs.google.com/presentation/d/1Y4hktQamSbHQcP5rRulqlTvYoPv051ROcUR7HMEA_vM/edit) · [PDF of this edition](presentation.pdf) · [Speaker notes](speaker-notes.md)

## Talk and evidence map

| Slides | Question | Measurement and result | Scope |
| --- | --- | --- | --- |
| 1–2 | Where do training examples come from after a team has used its text collection? | Hugging Face reports that 11 trillion training tokens for SmolLM2-1.7B amounted to about two passes over its collected datasets. Qwen’s team deliberately produced trillions of tokens of synthetic material for Qwen3, including textbooks and questions. | The two-pass figure refers to the specific training collection. Sutskever’s “peak data” argument is an assessment of web-scale training. [SmolLM2 §4](https://arxiv.org/html/2502.02737#S4) · [Qwen3 §3.1](https://arxiv.org/html/2505.09388v1#S3.SS1) · [NeurIPS 2024 talk](https://www.youtube.com/watch?v=WQQdd6qGxNs&t=500s) |
| 3 | Who writes the new training endings? | In a 50% synthetic round, 5,000 examples keep their original endings and 5,000 use endings from the previous checkpoint. The updated model writes the next round’s generated endings. | Five matched SmolLM2-135M runs use one seed, ten fresh prompt sets and constant-rate SGD. The percentage is the share of new endings in these experiments. The original 135M pretraining recipe included synthetic Cosmopedia material. The rain sentence and both endings are teaching illustrations. [SmolLM2 §6](https://arxiv.org/html/2502.02737#S6) |
| 4–8 | How much human text changes real-text prediction? | The common start is 17.96 perplexity. In reveal order, final values are 17.73 at 0%, 1,408.61 at 100%, 164.41 at 99%, 19.71 at 80%, and 18.59 at 50% synthetic. | Complete held-out real test with 7,303 pairs. The full-range and close-up panels keep identical positions and scales through all five reveals. |
| 9–10 | Which training targets still contribute loss? | At 99% synthetic, cycle-ten human and generated losses are 5.33 and 0.06 nats per source token. At 50% synthetic, they are 2.92 and 0.21. Human examples account for 49.1% and 93.3% of mean batch loss respectively. | Every update receives equal weight for the batch-loss share. Corpus-token weighting gives 47.5% at 99% synthetic. Loss share describes the training objective. Causal held-out effects require an intervention. |
| 11 | Does the 50/50 model’s writing change? | The share of four-token windows repeating an earlier window in the same answer rises from 33.2% to 46.3%. | 256 fixed validation prompts with 64-token greedy outputs. The all-human run finishes at 31.2%. |
| 12 | Does token diversity change within every answer in the same way as it does across answers? | At 50% synthetic, pooled empirical token entropy rises by 0.16 nats while average within-answer entropy falls by 0.13. | Entropy uses frequencies of the tokens actually emitted. |
| 13 | How varied are short sequences across the outputs? | At 99% and 100% synthetic, distinct-2 ends near 27% and distinct-3 near 36%, despite the large difference in real-test perplexity. | Counts pool unique types across outputs. Each pair or triple is formed within one answer. |
| 14 | What does the 50/50 result establish? | Real-text prediction stayed near its starting point while answers became more repetitive. | One model, seed, decoding rule and ten-cycle horizon. Replicating the equal mixture across seeds and longer runs would test whether this persists. |

The earlier edition preserves the overfitting controls, decoder comparisons, two-model fraction sweep and source-removal experiments, together with the research history. [17 November presentation and evidence map](../2026-11-17_research-story/README.md)

## Figures and verification

The editable charts refer to seven source tables in a dedicated workbook. The full-range and enlarged plots read the same table and add one series per slide. [Chart workbook](https://docs.google.com/spreadsheets/d/1poJgLhVXCy5Z11C_NcZ9KPFM0NkV1bdx1KewIw3XlwM/edit) · [Exact plotted values](data/plot_values.json) · [Chart definitions](data/figures.json)

An independent post-authoring review matched all 168 distinct plotted values to saved records. It also reproduced the output metrics from 21 recovered arrays of 256 × 64 token IDs and compared the title with the project proposal and planning form. The review prompted clearer wording about repeated windows, the original web continuations and the non-monotonic 80% trajectory.

The final native readback and PDF were checked for page order, visible text, all speaker notes, chart links and chart positions. The exported workbook confirms series ranges, colours and axis limits. The exported PDF keeps the same plot rectangles and rendered gridline positions throughout the five reveals. All 14 pages were inspected visually. [Verification record](verification.json) · [Slide outline and timing](outline.json) · [Source hashes](data/sources.json)

## Rebuild from the saved measurements

Run the following from this edition’s directory. The compiler uses the Python standard library and imports the native Slides drawing helpers from the archived 17 November edition. It issues no network requests.

~~~powershell
python -B code/build.py --work "$env:TEMP/iib-sgd-mixture-build"
~~~

This regenerates the plotted data, notes and structured native API requests. The default request batches reproduce the edit from the archived starting revision and its recorded page-element IDs. [Starting native structure](data/native_reference.json)

To reconstruct the slides in a separate blank native presentation, generate the fresh page batches and apply them in numerical order. They use the existing linked charts. A separate chart workbook can be selected with the workbook ID and its initial tab ID, using the generated sheet request on that workbook first.

~~~powershell
python -B code/build.py --fresh --work "$env:TEMP/iib-sgd-mixture-fresh"
~~~

Read back the new presentation after creating its pages. Resolve its Google-assigned speaker-notes IDs with the following command and apply the resulting speaker-notes batch.

~~~powershell
python -B code/build.py --notes-for native-readback.json --work "$env:TEMP/iib-sgd-mixture-fresh"
~~~

The verifier uses a native Slides JSON readback, the editable chart workbook’s XLSX export, an unformatted Sheets range readback, the native layout-check report and the PDF. The script checks the number and identity of the lines at each reveal and renders all pages with Poppler or PyMuPDF. [Verification code](code/verify.py)

