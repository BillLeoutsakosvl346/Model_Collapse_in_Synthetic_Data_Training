"""Rebuild the early control table from preserved local measurements."""

import csv
import hashlib
import json
import math
from pathlib import Path


EDITION = Path(__file__).resolve().parents[1]
ROOT = EDITION.parents[1]
REPORTS = ROOT / "reports"
FINAL_FIVE = REPORTS / "20261030T180755Z-full-paired-final5"
REPEATED = REPORTS / "20261108T173505Z-full-completion64"
CONSTANT = REPORTS / "20261110T151528Z-full-completion64"
REAL_WIKI = REPORTS / "20261102T154833Z-full-continued"


def source_fields(path):
    return path.relative_to(ROOT).as_posix(), hashlib.sha256(path.read_bytes()).hexdigest()


def historical_probe_lookup(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return {(r["arm"], int(r["cycle"])): r for r in csv.DictReader(stream)}


def load_curve(family, condition, stage_root, last_cycle, supplement=None):
    rows = []
    for cycle in range(last_cycle + 1):
        path = stage_root / "seed_42" / f"gen_{cycle:02d}" / "metrics.json"
        metric = json.loads(path.read_bytes())
        test = metric["test"]
        nll = test["nll_sum"] / test["scored_tokens"]
        ppl = math.exp(nll)
        if not math.isclose(ppl, test["perplexity"], rel_tol=1e-12):
            raise ValueError(f"Saved test perplexity disagrees with the raw numerator: {path}")
        source_path, source_hash = source_fields(path)
        train = metric.get("training", {})
        probe = metric.get("probe", metric.get("diversity", {}))
        within = metric.get("probe_diagnostics", probe)
        supplement_path, supplement_hash = "", ""
        if "mean_within_repeated_4gram_rate" not in within and supplement:
            companion, lookup, arm = supplement
            within = lookup[arm, cycle]
            supplement_path, supplement_hash = source_fields(companion)
        rows.append({
            "family": family,
            "condition": condition,
            "cycle": cycle,
            "test_scored_targets": test["scored_tokens"],
            "test_nll_nats_per_token": nll,
            "test_perplexity": ppl,
            "fixed_real_training_chunk_nll": metric.get("fixed_real_anchor", {}).get("loss", ""),
            "selected_epoch_within_cycle": train.get("selected_epoch", ""),
            "pooled_token_entropy_nats": probe.get("token_entropy_nats", ""),
            "pooled_distinct_2": probe.get("distinct_2", ""),
            "pooled_distinct_3": probe.get("distinct_3", ""),
            "mean_within_output_entropy_nats": within.get("mean_within_entropy_nats", ""),
            "within_output_mean_repeated_4gram_fraction": within.get("mean_within_repeated_4gram_rate", ""),
            "selected_weights_sha256": metric.get("weights_sha256", train.get("selected_weights_sha256", "")),
            "source_record": source_path,
            "source_record_sha256": source_hash,
            "supplemental_within_output_record": supplement_path,
            "supplemental_record_sha256": supplement_hash,
        })
    return rows


def constant_lr_curve():
    # This public table preserves all 21 checkpoints in a clean checkout.
    path = CONSTANT / "analysis" / "constant-real20" / "metrics.csv"
    source_path, source_hash = source_fields(path)
    rows = []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for r in csv.DictReader(stream):
            if not math.isclose(math.exp(float(r["test_loss"])), float(r["test_perplexity"]), rel_tol=1e-12):
                raise ValueError(f"Saved test NLL and PPL disagree at epoch {r['cycle']}")
            rows.append({
                "family": "fineweb_constant_lr",
                "condition": "repeated_real",
                "cycle": r["cycle"],
                "test_scored_targets": r["test_targets"],
                "test_nll_nats_per_token": r["test_loss"],
                "test_perplexity": r["test_perplexity"],
                "fixed_real_training_chunk_nll": r["fixed_real_anchor_loss"],
                "selected_epoch_within_cycle": r["selected_epoch"],
                "pooled_token_entropy_nats": r["token_entropy_nats"],
                "pooled_distinct_2": r["distinct_2"],
                "pooled_distinct_3": r["distinct_3"],
                "mean_within_output_entropy_nats": r["mean_within_entropy_nats"],
                "within_output_mean_repeated_4gram_fraction": r["mean_within_repeated_4gram_rate"],
                "selected_weights_sha256": r["weights_sha256"],
                "source_record": source_path,
                "source_record_sha256": source_hash,
                "supplemental_within_output_record": "",
                "supplemental_record_sha256": "",
            })
    return rows


def write_source_hashes(records):
    paths = {ROOT / r["source_record"] for r in records}
    paths.update(ROOT / r["supplemental_within_output_record"] for r in records if r["supplemental_within_output_record"])
    first = REPORTS / "20261020T211121Z-full"
    paths.update((first / "records" / "seed_42").glob("gen_*/training_history.json"))
    paths.update((FINAL_FIVE / "records" / "probes").glob("*/gen_*.npy"))
    paths.update([
        first / "consistency_audit.json",
        REPEATED / "analysis" / "four-condition" / "target_stability.json",
        REPORTS / "20261106T171304Z-cross-corpus-evaluation" / "records" / "evaluations.json",
        ROOT / "docs" / "validation" / "2026-11-06_fineweb-full-completion-status.json",
        ROOT / "comparisons" / "shared_start_final_epoch5" / "full.yaml",
        ROOT / "comparisons" / "fineweb_completion64_repeated_chunk" / "full.yaml",
        ROOT / "comparisons" / "fineweb_real_vs_synthetic_completion64" / "full.yaml",
        ROOT / "comparisons" / "fineweb_completion64_repeated_real_constant20" / "full.yaml",
    ])
    lines = []
    for path in sorted(paths):
        relative, digest = source_fields(path)
        lines.append(f"{digest}  {relative}\n")
    (EDITION / "data" / "early_sources.sha256").write_bytes("".join(lines).encode("utf-8"))


def main():
    records = []
    for policy, run in [("fresh", "20261106T193918Z"), ("repeated", "20261108T173505Z")]:
        for source in ["real", "synthetic"]:
            start = REPEATED / "records" / f"{run}-full-completion64-{source}"
            records.extend(load_curve("matched_fineweb", f"{policy}_{source}", start, 10))

    paired_table = FINAL_FIVE / "analysis" / "results" / "metrics.csv"
    paired = historical_probe_lookup(paired_table)
    real_table = REAL_WIKI / "analysis" / "metrics.csv"
    real = historical_probe_lookup(real_table)
    controls = [
        ("pretrained_reset_best_validation", REPORTS / "20261020T211121Z-full" / "records", None),
        ("continued_best_validation", REPORTS / "20261026T192740Z-full-continued" / "records", None),
        ("s0_reset_best_validation", REPORTS / "20261027T211852Z-full-reset-s0" / "records", None),
        ("continued_final5_100pct_synthetic", FINAL_FIVE / "records" / "continued", (paired_table, paired, "continued")),
        ("s0_reset_final5_100pct_synthetic", FINAL_FIVE / "records" / "reset", (paired_table, paired, "reset")),
        ("continued_final5_50pct_synthetic", REPORTS / "20261031T163428Z-full-continued" / "records", (real_table, real, "mixed_50")),
        ("continued_final5_20pct_synthetic", REPORTS / "20261101T030306Z-full-mixed-campaign-continued-mixed20" / "records", (real_table, real, "mixed_20")),
        ("s0_reset_final5_20pct_synthetic", REPORTS / "20261101T030306Z-full-mixed-campaign-reset-mixed20" / "records", None),
        ("s0_reset_final5_50pct_synthetic", REPORTS / "20261101T030306Z-full-mixed-campaign-reset-mixed50" / "records", None),
        ("continued_final5_real_only", REAL_WIKI / "records", (real_table, real, "real_0")),
    ]
    for condition, start, companion in controls:
        records.extend(load_curve("wikitext", condition, start, 10, supplement=companion))
    records.extend(constant_lr_curve())

    out = EDITION / "data" / "early_controls.csv"
    out.parent.mkdir(exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    write_source_hashes(records)
    print(f"Wrote {len(records)} logical checkpoints to {out}")


if __name__ == "__main__":
    main()
