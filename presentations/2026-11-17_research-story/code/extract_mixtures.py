"""Extract the FineWeb AdamW sweeps from existing records. No model is loaded.

Run directly with Python and NumPy. By default this reconstructs all 209 rows.
For a clean checkout without the 20/85/90% OPT recovery records, use
--public-only --output-dir <another-directory> to reconstruct the other 176.
"""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np


EDITION = Path(__file__).resolve().parents[1]
ROOT = EDITION.parents[1]
REPORTS = ROOT / "reports"
AUDIT = REPORTS / "20261111_fineweb_fraction_audit"
OPT_RUN = "20261106T193918Z-full-completion64"
DEC_RUN = "20261110T234038Z-full-completion64-decoding"
SMOL_RUN = "20261111T210854Z-full-completion64-mixtures"
DEC_REPORT = REPORTS / DEC_RUN
SMOL_REPORT = REPORTS / SMOL_RUN
DEC_ANALYSIS = DEC_REPORT / "generated/decoding-20261111"
SMOL_ANALYSIS = SMOL_REPORT / "generated/smollm2-20261112"
COMMON = {"real": 0, "mixed50": .5, "mixed80": .8, "mixed95": .95,
          "mixed99": .99, "mixed99p9": .999, "synthetic": 1}


def read_json(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def relative(path):
    return path.relative_to(ROOT).as_posix()


def close(left, right):
    if not math.isclose(left, right, rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError(f"Disagreement between {left} and {right}")


def runs(public_only):
    """Yield model, arm, fraction, target decoder, GPU and physical run folder."""
    opt_folders = {path.name.rsplit("-", 1)[1]: path
                   for path in (AUDIT / "records").iterdir() if path.is_dir()}
    if set(COMMON) != set(opt_folders):
        raise ValueError("The OPT audit arm inventory has changed")
    opt_fractions = dict(COMMON)
    if not public_only:
        opt_folders["mixed20"] = ROOT / "runs/20261107T004033Z-full-completion64-mixtures-mixed20"
        extra = REPORTS / "20261107T151610Z-full-completion64-mixed95/generated/20261107T173152Z-eight-fractions/records"
        opt_folders["mixed85"] = extra / "20261107T150834Z-full-completion64-mixed85-mixed85"
        opt_folders["mixed90"] = extra / "20261107T151427Z-full-completion64-mixed90-mixed90"
        opt_fractions.update(mixed20=.2, mixed85=.85, mixed90=.9)
    for arm, fraction in sorted(opt_fractions.items(), key=lambda item: item[1]):
        gpu = "RTX PRO 4500" if fraction in (.85, .9, .95, .99, .999) else "RTX PRO 4000"
        yield "OPT-125M", arm, fraction, "real source" if fraction == 0 else "five-beam", gpu, opt_folders[arm]
    for arm in ("greedy", "sampling"):
        yield "OPT-125M", arm, 1, arm, "RTX PRO 4500", DEC_REPORT / "records" / f"{DEC_RUN}-{arm}"
    for arm, fraction in COMMON.items():
        yield "SmolLM2-135M", arm, fraction, "real source" if fraction == 0 else "five-beam", "RTX PRO 4000", SMOL_REPORT / "records" / f"{SMOL_RUN}-{arm}"


def primary_reference():
    """Independent, archived public summaries used only to cross-check the JSON."""
    rows = {}
    for r in read_json(AUDIT / "records/aggregate_metrics_110.json"):
        rows[("OPT-125M", r["synthetic_fraction"], "five-beam", r["cycle"])] = r
    for name, path in (("OPT-125M", DEC_ANALYSIS), ("SmolLM2-135M", SMOL_ANALYSIS)):
        with (path / "metrics.csv").open(encoding="utf-8-sig", newline="") as stream:
            for r in csv.DictReader(stream):
                mode = r["arm"] if r["arm"] in ("greedy", "sampling") else "five-beam"
                rows[(name, float(r["synthetic_fraction"]), mode, int(r["cycle"]))] = r
    return rows


def target_statistics():
    result = {}
    for model, analysis in (("OPT-125M", DEC_ANALYSIS), ("SmolLM2-135M", SMOL_ANALYSIS)):
        path = analysis / "training_target_statistics.json"
        for stats in read_json(path):
            arm = stats.get("arm", stats.get("condition"))
            if arm == "beam":
                arm = "synthetic"
            result[(model, arm)] = (path, stats)
    return result


def verify_output_array(array, output_stats):
    """Recompute a within-answer measure and the pooled entropy from token IDs."""
    if array.shape != (output_stats["probe_count"], 64):
        raise ValueError(f"Unexpected saved array shape {array.shape}")
    repeated = 0
    for row in array.tolist():
        repeated += 61 - len(set(zip(row, row[1:], row[2:], row[3:])))
    close(repeated / (len(array) * 61), output_stats["mean_within_repeated_4gram_rate"])
    _, counts = np.unique(array, return_counts=True)
    freq = counts / counts.sum()
    close(float(-(freq * np.log(freq)).sum()), output_stats["token_entropy_nats"])


def checkpoint_rows(specification, references, targets, verify_arrays):
    model, arm, fraction, decoder, hardware, run = specification
    if not (run / "seed_42/gen_00/metrics.json").is_file():
        raise FileNotFoundError(f"Missing source at {run}. The 20/85/90% OPT arms use "
                                "local recoveries. Use --public-only and a separate --output-dir if needed.")
    baseline = read_json(run / "seed_42/gen_00/metrics.json")["test"]["perplexity"]
    n_test, n_val = (7151, 7322) if model == "OPT-125M" else (7303, 7447)
    for cycle in range(11):
        stage = run / f"seed_42/gen_{cycle:02d}"
        path = stage / "metrics.json"
        source = read_json(path)
        test, valid, probe = source["test"], source["validation"], source["probe"]
        if source["generation"] != cycle or test["scored_tokens"] != 64 * n_test or valid["scored_tokens"] != 64 * n_val:
            raise ValueError(f"Wrong stage or denominator in {relative(path)}")
        reference = references[(model, fraction, "five-beam" if decoder == "real source" else decoder, cycle)]
        for key, measurement in (("test_perplexity", test["perplexity"]), ("test_loss", test["loss"]),
                                 ("validation_perplexity", valid["perplexity"]), ("validation_loss", valid["loss"])):
            close(measurement, float(reference[key]))
        for split in (test, valid):
            close(split["loss"], split["nll_sum"] / split["scored_tokens"])
            close(split["perplexity"], math.exp(split["loss"]))
        if source["weights_sha256"] != reference["weights_sha256"] or probe["probe_count"] != 256:
            raise ValueError(f"Unexpected weight identity or probe size in {relative(path)}")
        n_syn = round(fraction * 10000)
        row = {
            "model": model, "arm": arm, "synthetic_fraction": fraction, "training_decoder": decoder,
            "optimizer": "AdamW", "schedule": "global cosine 5e-6 to 1e-6", "training_precision": "BF16 autocast",
            "hardware": hardware, "seed": 42, "cycle": cycle, "baseline_test_perplexity": baseline,
            "test_perplexity": test["perplexity"], "test_ppl_ratio": test["perplexity"] / baseline,
            "test_loss": test["loss"], "test_nll_sum": test["nll_sum"],
            "test_pairs": n_test, "test_targets": test["scored_tokens"], "validation_loss": valid["loss"],
            "validation_perplexity": valid["perplexity"], "validation_pairs": n_val, "validation_targets": valid["scored_tokens"],
            "test_nll_median": test.get("median_example_nll"), "test_nll_p95": test.get("p95_example_nll"),
            "measured_scope": "complete real continuation test and validation; model-native tokenizer",
            "probe_decoder": "five-beam", "probe_scope": "256 fixed validation prompts, 64 generated tokens per output",
            "synthetic_pairs_trained": n_syn if cycle else 0, "real_pairs_trained": 10000 - n_syn if cycle else 0,
            "post_epoch_training_nll": source.get("training_evaluation", {}).get("loss"),
            "completed_updates": source.get("training", {}).get("global_step", 0),
            "weights_sha256": source["weights_sha256"], "source_file": relative(path), "source_sha256": sha(path),
        }
        if source.get("mixture") and cycle:
            if source["mixture"]["real_pairs"] != 10000 - n_syn or source["mixture"]["synthetic_pairs"] != n_syn:
                raise ValueError(f"Wrong real or synthetic row count at {relative(path)}")
        for key, value in probe.items():
            row["probe_" + key] = value
        for corpus, evaluation in source["secondary"].items():
            row["secondary_" + corpus + "_full_text_ppl"] = evaluation["perplexity"]
        history = stage / "training_history.json"
        if history.is_file() and cycle:
            record = read_json(history)[-1]
            row.update(learning_rate_end=record["learning_rate_end"], optimization_nll=record["train_loss"],
                       history_file=relative(history), history_sha256=sha(history))
        if verify_arrays:
            candidates = [stage, ROOT / ".state/decoding-analysis-recovery" / run.name / f"seed_42/gen_{cycle:02d}",
                          ROOT / ".state/smollm-analysis-recovery" / run.name / f"seed_42/gen_{cycle:02d}"]
            for directory in candidates:
                token_path = directory / f"probe/synthetic_for_gen_{cycle + 1:02d}/tokens.npy"
                if token_path.is_file():
                    array = np.load(token_path, allow_pickle=False)
                    if hashlib.sha256(array.tobytes()).hexdigest() != probe["continuation_tokens_sha256"]:
                        raise ValueError(f"Probe array identity mismatch at {relative(token_path)}")
                    verify_output_array(array, probe)
                    break
        if cycle == 10 and (model, arm) in targets:
            target_path, stats = targets[(model, arm)]
            row.update(target_stat_file=relative(target_path), target_stat_sha256=sha(target_path),
                       target_scope="10,000 actual cycle-10 training continuations; synthetic rows generated by M9")
            for key, value in stats.items():
                if key not in ("condition", "arm", "synthetic_fraction", "source"):
                    row["d10_" + key] = value
            if verify_arrays and model == "OPT-125M":
                pool = (ROOT / "data/fineweb_completion64/cycle_10/targets.npy" if arm == "real"
                        else ROOT / ".state/decoding-analysis-recovery" / run.name / "synthetic_for_gen_10/tokens.npy")
                if pool.is_file():
                    if sha(pool) != stats["array_sha256"]:
                        raise ValueError(f"Training array identity mismatch at {relative(pool)}")
                    verify_output_array(np.load(pool, allow_pickle=False), stats)
        yield row


def decoder_examples():
    manifest_path = DEC_ANALYSIS / "analysis_manifest.json"
    manifest = read_json(manifest_path)["inputs"]
    examples = {}
    for arm, run in (("real", OPT_RUN + "-real"), ("five-beam", OPT_RUN + "-synthetic"),
                     ("greedy", DEC_RUN + "-greedy"), ("sampling", DEC_RUN + "-sampling")):
        key = f"{run}/seed_42/gen_10/probe_examples.json"
        path = DEC_REPORT / "records" / key
        if sha(path) != manifest[key]:
            raise ValueError(f"Unverified example file {relative(path)}")
        selected = read_json(path)[:2]
        if [x["probe_index"] for x in selected] != [0, 1]:
            raise ValueError("Unexpected ordering of the two predetermined example prompts")
        examples[arm] = {"source_file": relative(path), "source_sha256": sha(path), "outputs": selected}
    for idx in (0, 1):
        if len({v["outputs"][idx]["prompt"] for v in examples.values()}) != 1:
            raise ValueError("Example prompts differ between arms")
    return {"model": "OPT-125M", "cycle": 10, "display_decoder": "five-beam",
            "selection": "First two predeclared prompts of the 256-prompt fixed validation probe.",
            "scope": "Examples illustrate behavior. Prevalence comes from the full probe.",
            "manifest": relative(manifest_path), "manifest_sha256": sha(manifest_path), "conditions": examples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public-only", action="store_true")
    parser.add_argument("--verify-arrays", action="store_true",
                        help="Verify available saved probe and OPT D10 arrays offline.")
    parser.add_argument("--output-dir", type=Path, default=EDITION / "data")
    args = parser.parse_args()
    if args.public_only and args.output_dir.resolve() == EDITION / "data":
        parser.error("--public-only requires a separate --output-dir to preserve the complete table")
    ref, targets = primary_reference(), target_statistics()
    rows = [row for spec in runs(args.public_only) for row in checkpoint_rows(spec, ref, targets, args.verify_arrays)]
    if len(rows) != (176 if args.public_only else 209):
        raise ValueError(f"Unexpected number of stages {len(rows)}")
    samples = decoder_examples()
    args.output_dir.mkdir(exist_ok=True, parents=True)
    path = args.output_dir / "mixtures_decoders.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    out = args.output_dir / "sample_excerpts.json"
    out.write_text(json.dumps(samples, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(rows)} checkpoints; {sha(path)}  {path.name}\n{sha(out)}  {out.name}")


if __name__ == "__main__":
    main()
