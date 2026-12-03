# Artifact retention

Effective **3 December 2026**, following the user's instruction to prioritize compute spending and stop accumulating trained models. This supersedes older requirements to retain all generations, duplicate paid backups and bulk-model recovery before disposal.

## Retain the research record

Keep losses/perplexities, per-update source measurements, probe scores, diversity/repetition statistics, generated examples, figures and reports. Preserve configurations, revisions, seeds, source selections, masks, hashes, lineage, environment and source/acceptance records. Keep the bounded probe arrays needed to recompute reported statistics.

Small suitable records belong in the repository. Credentials, private control state, local reference documents and source archives remain protected. Avoid per-run archival copies of the same shared data bank.

## Models are temporary

| Artifact | Default lifetime |
| --- | --- |
| Current weights and optimizer/RNG state | While training, continuing the next cycle or performing declared evaluations |
| Preceding/in-flight checkpoint | Until dependent generation, evaluation and immediate replay needs finish |
| Fixed initializer/reference model | Until the last scientific stage that needs it |
| Finished checkpoints and optimizer states | Discard after their declared uses; no permanent model archive |
| Full synthetic pools and regenerable caches | Discard after dependent training and required measurements |
| Working Pod and paid volumes | Remove after verified small-result export; do not retain stopped disks awaiting analysis |

Compute planned model-dependent metrics before removing a checkpoint. Later plots/reports should use saved measurements. Continued training normally needs only current and in-flight states; named reset/reference protocols may require an initializer throughout the run. Do not change scientific checkpoint meanings to simplify retention.

Discarding weights intentionally sacrifices arbitrary future re-evaluation, resumption and branching from those weights. Record that limitation and add disposal receipts without rewriting historical seals or pretending deleted objects were fully recovered.

## Future execution requirements

1. Declare temporary checkpoint dependencies, minimal working capacity and cleanup deadlines before provisioning.
2. Export small results incrementally to a durable destination; verify their inventory and checksums. Full model backups are off by default.
3. Remove model/state/bulk artifacts after their final declared use, preserving measurements and accurate provenance.
4. After final evaluation and checked export, stop compute and delete the task-owned Pod and all associated paid working/backup volumes. Verify deletion and close ledger intervals. GPU shutdown alone is insufficient.
5. Keep failure/budget cleanup independent of SSH, the laptop and the agent. Delete immediately on normal completion, with a **maximum one-hour post-compute cleanup window** for transient failures. Incremental result export must support bounded cleanup rather than indefinite model retention.

Verify the complete run/launch/Pod/volume ownership association. Never delete unrelated resources, credentials, source archives, registry/ledger records or unrelated local files. This instruction permits disposing of temporary trained-model artifacts, not publishing private research.

## Optional free archive

Archive a checkpoint only if specifically requested, using verified available **free Hugging Face capacity**. Do not purchase storage, subscribe to paid plans, create another paid Runpod backup volume or silently move the expense to Google Cloud.

Hugging Face currently documents **100 GB private storage for free accounts**. Count existing objects and repository history; do not assume the full allowance is unused. Public best-effort storage is not the default for private research. [Official limits](https://huggingface.co/docs/hub/storage-limits).

For a requested temporary off-Pod checkpoint, non-versioned Hub buckets can avoid accumulating old Git versions. Availability/quota still need verification; this is an option, not a newly implemented backend. [Official bucket documentation](https://huggingface.co/docs/hub/storage-buckets).

## Implementation boundary

The inspected legacy execution path retains working resources, uses full-stage backups/seals and requires bulk recovery for cleanup. The epoch-ablation launcher creates a separate paid backup volume. **Those behaviors have not been changed by this policy edit.**

Before the next separately authorized paid experiment, implement and test the lifecycle above and obtain appropriate acceptance for changed execution. This task authorizes no GPU testing or new run. Future agents must apply the new retention preference without asking the user to approve it again.
