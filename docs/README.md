# Documentation

| Need | Start here |
| --- | --- |
| FineWeb 85/90/95% own-checkpoint conditions and parallel execution | [Campaign handoff](fineweb-high-fractions-handoff.md) |
| Latest recorded run and spending authorization | [Current state](current-state.md) |
| Scientific protocol and differences between conditions | [Methodology](methodology.md) |
| Metric formulas, denominators and interpretation limits | [Metric definitions](metrics.md) |
| Installation, paid launch, monitoring and recovery | [Operations](operations.md) |
| Measurements-only retention and temporary-model disposal | [Artifact policy](artifact-retention.md) |
| Actual package responsibilities and intended boundaries | [Architecture](architecture.md) |
| November module organisation, compatibility and offline verification | [Cleanup record](validation/2026-11-07_repository-organisation.json) / [test map](../tests/README.md) |
| Conditions, configurations and run identities | [Experiment catalogue](../experiments/catalog.yaml) |
| Results and verification coverage | [Reports index](../reports/README.md) |
| Papers and project proposal | [Literature](../literature/README.md) / [project documents](project/README.md) |
| Earlier instructions and execution chronology | [History](history/README.md) |
| FineWeb-Edu real-only protocol and historical handoff | [Pilot handoff](fineweb-real-only-handoff.md) |
| Matched FineWeb 50/50 and 20/80 continuation mixtures | [Setup handoff](fineweb-completion-mixtures-handoff.md) / [methodology](../comparisons/fineweb_completion64_mixtures/README.md) |
| Matched real and synthetic continuation experiment | [Validated handoff](fineweb-completion64-handoff.md) / [methodology](../comparisons/fineweb_real_vs_synthetic_completion64/README.md) |
| Five-source train/validation/test bank and one-epoch evaluation | [Corpus bank](../corpora/README.md) / [cross-corpus report](../reports/20261106T171304Z-cross-corpus-evaluation/report.md) |

Keep shared definitions here, scientific settings beside their named experiment/comparison, and measurements/interpretation in dated reports. Dated JSON receipts under `validation/` and published report records retain their original bytes. Plans/audits describe decisions at their recorded date; they are not current launch authorization.

[October 31 cleanup verification](validation/2026-10-31_repository-cleanup.json) records the unchanged evidence/runtime/control hashes, private document moves, offline report rebuilding and 170 passed tests.

The [mixed-campaign handoff](mixed-campaign-handoff.md) and [1 November setup receipt](validation/2026-11-01_mixed-campaign-setup.json) record the newer 345-test baseline, three-job GPU validation, recovery and full-launch readiness. The full campaign was subsequently authorized and [launched](validation/2026-11-01_mixed-campaign-full-launch.json); its current state is recorded separately from setup acceptance.
