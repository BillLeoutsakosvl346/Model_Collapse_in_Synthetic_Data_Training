# When models write their training data

**Cambridge Engineering Part IIB, 17 November 2026.** The nine-slide main talk is paced for **9 minutes 34 seconds**. Google Slides skips eight discussion slides during presentation mode. The PDF includes them. [Open the native presentation](https://docs.google.com/presentation/d/1Y4hktQamSbHQcP5rRulqlTvYoPv051ROcUR7HMEA_vM/edit) · [PDF export](presentation.pdf)

## Main talk

| Time | Pages | Argument |
| --- | --- | --- |
| 0:00–1:36 | 1–2 | A model repeats an agency name on a real prompt. The training and display decoders can differ. The diagram establishes the matched prompt, target and held-out prediction task. |
| 1:36–2:51 | 3 | A fresh/repeated × real/generated comparison separates ordinary overfitting on repeated real examples from substantial deterioration on fresh synthetic prompts. |
| 2:51–4:03 | 4 | Under 100% synthetic OPT training, greedy and pure sampling produce markedly different training targets and held-out trajectories. |
| 4:03–5:19 | 5 | At seven shared synthetic fractions, OPT and SmolLM2 show the same ordering. Each model is compared with its own baseline. |
| 5:19–7:24 | 6–7 | Real examples come to carry 49.1% of mean batch loss in a 99% synthetic SGD run. Temporary source removal tests their effect on held-out loss. |
| 7:24–8:48 | 8 | One-epoch forks from M9 retain original source weights and evolve separately. Their paths on the 128-pair probe reveal the contribution of the final 16-row batch. |
| 8:48–9:34 | 9 | The decoder and real targets both affected prediction under the measured conditions. A proposed shuffle-seed and tail-weighting control addresses the largest late corrections. |

The skipped slides cover WikiText reset and checkpoint policies, the 20-epoch real-only control, mixture trajectories, pooled and within-output metrics, fixed-prompt excerpts, gradient geometry, the lower SGD fractions and full-test results for all three epoch forks. The [timed speaker notes](speaker_notes.md) include suggested narration, definitions, scope and a source list for each page. The same notes are in the native deck.

## Evidence and files

- The [concise evidence map](evidence_map.md) records each main research question, controlled comparison, measurement and limitation. The [weekly reading](evidence/weekly_reading.md) covers the complete five-week report and metric guide.
- The [early controls](evidence/early_controls.md), [mixtures and decoders](evidence/mixtures_decoders.md) and [SGD diagnostics](evidence/sgd_diagnostics.md) connect each result to its primary records. The [independent factual review](evidence/final_factual_review.md) checks the authored talk against those measurements.
- [Plotted series](data/figures.json) contain the exact chart values, axes, legends and native chart IDs. The seven linked figures use this edition’s [Google Sheets data](https://docs.google.com/spreadsheets/d/1XRm23ck5jFbuQmUrzGuJ_KSH5nnpzzeiptxP87RlQ4k/edit). The outline, typeset text, diagrams, equations and five tables remain editable in Slides.
- The [outline](outline.json), [native notes](notes.json), [source manifest](source_manifest.json) and [export verification](verification.json) identify the delivered edition. The original reports and run records retain their published locations.

## Reproduce from saved measurements

Run these commands from this edition directory. The figure and deck compiler uses standard-library Python and the audited tables in the data directory. It creates structured Google API request files locally. Scientific extraction additionally uses NumPy, and PDF verification uses PyMuPDF, Pillow and Poppler.

```powershell
python -B code/build_deck.py --requests-dir "$env:TEMP/iib-research-talk-requests"
```

The default reconstructs this in-place edit against the recorded prior native page and element IDs. To reproduce it in a separate blank native presentation, export its full Slides API readback to a JSON file and provide a dedicated chart spreadsheet ID and that spreadsheet’s starting tab ID.

```powershell
python -B code/build_deck.py --fresh --reference blank-deck.json --sheet-id "YOUR_CHART_SPREADSHEET_ID" --copied-tabs 0 --requests-dir "$env:TEMP/iib-research-talk-requests"
```

Apply the emitted `sheet.json` requests to the chart spreadsheet, then the 17 `page-NN.json` requests to the presentation. The native IDs for speaker-note placeholders are assigned by Google. Read back the created pages and resolve those IDs with the command below. Apply `speaker-notes.json`, then `order.json` and `retire.json` to remove the blank starter page if the reference contained one. In an in-place rebuild the existing notes objects are already populated by the page requests.

```powershell
python -B code/build_deck.py --notes-from-live created-deck.json --requests-dir "$env:TEMP/iib-research-talk-requests"
```

To rebuild the underlying research tables, use [the early-control extractor](code/extract_early_controls.py), [the mixture extractor](code/extract_mixtures.py) and [the SGD extractor](code/extract_sgd.py). The default mixture extraction includes 33 supplemental OPT rows whose primary records are available in the full local research workspace. Its public-only option regenerates the other 176 rows, including every mixture and decoder series used in the presentation. The delivered plotted values can be rebuilt directly from the saved CSVs. The SGD extractor’s optional `--verify-primary` pass checks the recovered journals, per-example arrays and epoch-branch seals.

After a native PDF export, use [the verification script](code/verify_export.py) with the full native readback, PDF, compiled geometry file, a temporary render directory and an output receipt. It checks page order and skip flags, speaker notes, native text, table contents and chart bindings. It renders every exported page at 120 dpi for visual inspection.
