"""Rebuild the SGD/AdamW evidence tables using recorded measurements only.

From the repository root: .venv/Scripts/python presentations/2026-11-17_research-story/code/extract_sgd.py --verify-primary
The public-data pass works in a clean checkout. The optional audit also checks
the retained primary training journals, score arrays and whole-epoch branch seals.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median

import numpy as np


EDITION = Path(__file__).resolve().parents[1]
ROOT = EDITION.parents[1]
OLD = "20261114T001352Z-full-completion64-mixtures"
NEW = "20261114T150912Z-full-completion64-mixtures"
EPOCH = "20261116T195118Z-epoch-ablation"
ADAM = "20261113T183849Z-gradient-diagnostic"
SGD_DATA = ROOT / "reports" / NEW / "generated/source-effects-20261114-v2"
EPOCH_DATA = ROOT / "reports" / EPOCH / "generated/verified-20261116"
ADAM_DATA = ROOT / "reports" / ADAM / "records"
FRACTIONS = {"real": 0, "mixed50": .5, "mixed80": .8, "mixed99": .99, "synthetic": 1}
ACTIONS = ("no_update", "real", "synthetic", "mixed")
FLOOR = 1e-6


def near(left, right, tolerance=1e-11):
    if not math.isclose(float(left), float(right), rel_tol=tolerance, abs_tol=tolerance):
        raise ValueError(f"Recorded quantities disagree: {left!r}, {right!r}")


def require(condition, text):
    if not condition:
        raise ValueError(text)


def repository_path(path):
    return path.relative_to(ROOT).as_posix()


def fingerprint(path, files, expected=None):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if expected is not None:
        require(digest == expected, f"Hash mismatch for {path}")
    files[repository_path(path)] = digest
    return digest


def read_json(path, files, expected=None):
    fingerprint(path, files, expected)
    return json.loads(path.read_text(encoding="utf-8"))


def csv_records(path, files):
    fingerprint(path, files)
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def save_table(path, rows):
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def save_manifest(path, files):
    path.write_text(json.dumps(dict(sorted(files.items())), indent=2) + "\n", encoding="utf-8")


def group_updates(source, numeric):
    groups = defaultdict(list)
    for row in source:
        data = dict(row)
        for key in numeric:
            data[key] = float(row[key]) if row[key] else None
        groups[row["arm"], int(row["cycle"])].append(data)
    return groups


def summarize_updates(rows, frac, cycle):
    require([int(r["step"]) for r in rows] == list(range((cycle - 1)*79 + 1, cycle*79 + 1)),
            "Historical SGD updates are missing or out of order")
    counts = [r["real_pairs"] + r["synthetic_pairs"] for r in rows]
    require(counts == [128]*78 + [16], "Unexpected effective batch schedule")
    real = sum(r["real_pairs"] for r in rows)
    synth = sum(r["synthetic_pairs"] for r in rows)
    require((real, synth) == (10000 - round(10000*frac), round(10000*frac)), "Source count mismatch")
    mean = lambda field: fmean(r[field] for r in rows)
    mean_real, mean_syn = (mean(f"{s}_weighted_training_nll") for s in ("real", "synthetic"))
    real_sum, syn_sum = (math.fsum(r[f"{s}_weighted_training_nll"] * r["total_scored_targets"] for r in rows)
                         for s in ("real", "synthetic"))
    full_real, full_syn = (fmean(r[f"{s}_weighted_training_nll"] for r in rows[:-1])
                           for s in ("real", "synthetic"))
    cosines = [r["source_cosine"] for r in rows if r["source_cosine"] is not None]
    actual, orthogonal = mean("total_gradient_norm"), fmean(
        math.hypot(r["real_gradient_norm"], r["synthetic_gradient_norm"]) for r in rows)
    for r in rows:
        norm_real, norm_syn, norm_mix = r["real_gradient_norm"], r["synthetic_gradient_norm"], r["total_gradient_norm"]
        cross = 2 * norm_real * norm_syn * (r["source_cosine"] or 0)
        near(norm_real**2 + norm_syn**2 + cross, norm_mix**2, 1e-6)
        near(r["total_scored_targets"], 64*(r["real_pairs"] + r["synthetic_pairs"]))
        near(r["real_conditional_delta_nll"], r["mixed_probe_nll"] - r["synthetic_probe_nll"])
        near(r["synthetic_conditional_delta_nll"], r["mixed_probe_nll"] - r["real_probe_nll"])
        near(r["interaction_nll"], r["real_conditional_delta_nll"] + r["synthetic_conditional_delta_nll"] - r["mixed_delta_nll"])
    return {
        "scheduled_updates": len(rows), "training_rows_real": int(real), "training_rows_synthetic": int(synth),
        "mean_batch_real_nll_term": mean_real, "mean_batch_synthetic_nll_term": mean_syn,
        "real_share_of_mean_batch_loss": mean_real / (mean_real + mean_syn),
        "real_share_of_mean_full_batch_loss": full_real / (full_real + full_syn),
        "real_share_of_corpus_token_loss": real_sum / (real_sum + syn_sum),
        "real_per_token_nll": real_sum/(64*real) if real else None,
        "synthetic_per_token_nll": syn_sum/(64*synth) if synth else None,
        "real_gradient_norm_mean": mean("real_gradient_norm"), "synthetic_gradient_norm_mean": mean("synthetic_gradient_norm"),
        "combined_gradient_norm_mean": actual, "orthogonal_reference_norm_mean": orthogonal,
        "relative_norm_reduction_vs_orthogonal": 1 - actual/orthogonal,
        "both_source_updates": len(cosines), "opposed_updates": sum(c < 0 for c in cosines),
        "median_cosine_when_both": median(cosines) if cosines else None,
        "probe_validation_pairs": 128, "probe_ppl_epoch_start": rows[0]["no_update_probe_perplexity"],
        "probe_ppl_epoch_end": rows[-1]["mixed_probe_perplexity"],
        "mean_real_conditional_delta_nll": mean("real_conditional_delta_nll"),
        "mean_synthetic_conditional_delta_nll": mean("synthetic_conditional_delta_nll"),
        "mean_interaction_nll": mean("interaction_nll"), "mean_mixed_delta_nll": mean("mixed_delta_nll"),
        "updates_with_real": sum(r["real_pairs"] > 0 for r in rows),
        "real_helps_probe_updates": sum(r["real_conditional_delta_nll"] < -FLOOR for r in rows),
        "synthetic_hurts_probe_updates": sum(r["synthetic_conditional_delta_nll"] > FLOOR for r in rows),
        "tail_real_rows": int(rows[-1]["real_pairs"]), "tail_synthetic_rows": int(rows[-1]["synthetic_pairs"]),
        "probe_ppl_before_tail": rows[-1]["no_update_probe_perplexity"],
        "tail_mixed_delta_nll": rows[-1]["mixed_delta_nll"],
    }


def read_sgd(files):
    data = csv_records(SGD_DATA / "per_update.csv", files)
    needed = set("""real_pairs synthetic_pairs total_scored_targets real_weighted_training_nll synthetic_weighted_training_nll
        real_gradient_norm synthetic_gradient_norm total_gradient_norm source_cosine real_conditional_delta_nll
        synthetic_conditional_delta_nll interaction_nll mixed_delta_nll""".split())
    for action in ACTIONS:
        needed.update([action + "_probe_nll", action + "_probe_perplexity"])
    groups = group_updates(data, needed)
    tests = {(r["arm"], int(r["cycle"])): r for r in csv_records(SGD_DATA / "test_trajectory.csv", files)}
    outputs = {(r["arm"], int(r["cycle"])): r for r in csv_records(SGD_DATA / "output_metrics.csv", files)}
    rows = []
    for arm, frac in FRACTIONS.items():
        for cycle in range(11):
            metric = tests[arm, cycle]
            probe = outputs[arm, cycle]
            nll, ppl = (float(metric[k]) for k in ("test_nll", "test_perplexity"))
            near(math.exp(nll), ppl)
            row = {"arm": arm, "synthetic_fraction": frac, "cycle": cycle,
                   "complete_test_pairs": 7303, "complete_test_nll": nll, "complete_test_ppl": ppl,
                   "generated_probe_outputs": int(probe["probe_count"]),
                   "pooled_distinct_2": float(probe["distinct_2"]),
                   "pooled_distinct_3": float(probe["distinct_3"]),
                   "pooled_token_entropy_nats": float(probe["token_entropy_nats"]),
                   "mean_within_output_repeated_4gram": float(probe["mean_within_repeated_4gram_rate"])}
            if cycle:
                row.update(summarize_updates(groups[arm, cycle], frac, cycle))
            rows.append(row)
    require(len(tests) == 55 and len(groups) == 50 and len(data) == 3950, "SGD run coverage changed")
    return rows, groups, tests, outputs


def read_epoch(files, tests):
    raw = csv_records(EPOCH_DATA / "per_update.csv", files)
    ends = csv_records(EPOCH_DATA / "endpoints.csv", files)
    require(len(raw) == 711 and len(ends) == 9, "Whole-epoch run coverage changed")
    paths, endpoints, groups = [], [], defaultdict(list)
    for r in raw:
        groups[int(r["cycle"]), r["source"]].append(r)
    for end in ends:
        cycle, branch = int(end["cycle"]), end["source"]
        series = groups[cycle, branch]
        require([int(r["local_step"]) for r in series] == list(range(1,80)), "Fork order changed")
        full = dict(fork_cycle=cycle, starting_model=f"M{cycle-1}", branch=branch)
        start_nll = float(end["probe_nll_before"])
        initial = dict(full, local_step=0, probe_validation_pairs=128, probe_nll=start_nll, probe_ppl=math.exp(start_nll))
        paths.append(initial)
        for i, r in enumerate(series):
            real, synth = int(r["real_pairs"]), int(r["synthetic_pairs"])
            previous = float(series[i-1]["probe_nll"]) if i else start_nll
            near(previous, r["probe_nll_before"])
            near(math.exp(float(r["probe_nll"])), r["probe_perplexity"])
            near(64*(real+synth), r["denominator"])
            if branch != "both" and int(r[branch + "_pairs"]) == 0:
                near(previous, r["probe_nll"])
                near(r["gradient_norm"], 0)
            paths.append(dict(full, local_step=i+1, probe_validation_pairs=128, probe_nll=float(r["probe_nll"]),
                              probe_ppl=float(r["probe_perplexity"]), original_real_rows=real, original_synthetic_rows=synth,
                              original_batch_token_denominator=int(r["denominator"])))
        near(series[-1]["probe_nll"], end["probe_nll_after"])
        near(math.exp(float(end["test_nll"])), end["test_ppl"])
        endpoints.append(dict(full, scheduled_slots=79, original_real_rows=100, original_synthetic_rows=9900,
                              probe_validation_pairs=128, probe_ppl_start=math.exp(start_nll),
                              probe_ppl_at_step_78=float(series[-2]["probe_perplexity"]),
                              probe_ppl_end=float(end["probe_ppl_after"]),
                              tail_real_rows=int(series[-1]["real_pairs"]), tail_synthetic_rows=int(series[-1]["synthetic_pairs"]),
                              complete_test_pairs=7303, historical_start_complete_test_ppl=float(tests["mixed99",cycle-1]["test_perplexity"]),
                              complete_test_nll=float(end["test_nll"]), complete_test_ppl=float(end["test_ppl"])))
    return paths, endpoints, groups


def read_adam(files):
    rows = []
    supplement = read_json(ADAM_DATA / "supplement/layer_summary.json", files)
    for arm in ("mixed99", "synthetic"):
        for cycle in (1,5,10):
            name = f"{arm}-cycle{cycle:02d}"
            case = ADAM_DATA / "primary/cases" / name
            gradients = read_json(case / "gradients.json", files)
            interventions = read_json(case / "interventions.json", files)
            before_file = case / "probe_before.npz"
            fingerprint(before_file, files)
            with np.load(before_file, allow_pickle=False) as probe:
                before_nll = probe["nll_sum"].sum()/probe["counts"].sum()
                require(probe["counts"].shape == (1024,), "AdamW probe size changed")
            row = {"arm": arm, "before_cycle": cycle, "model": f"M{cycle-1}",
                   "real_targets": gradients["real_source"]["pairs"],
                   "synthetic_targets": gradients["synthetic_source"]["pairs"],
                   "real_target_status": "actual" if arm == "mixed99" else "counterfactual",
                   "real_source_nll": gradients["real_source"]["loss"], "synthetic_source_nll": gradients["synthetic_source"]["loss"],
                   "source_cosine": gradients["real_vs_synthetic"]["cosine"],
                   "matched_prompt_cosine": gradients["matched_real_vs_synthetic"]["cosine"],
                   "weighted_real_norm": gradients["weighted_real_norm"], "weighted_synthetic_norm": gradients["weighted_synthetic_norm"],
                   "fixed_validation_probe_pairs": 1024, "learning_rate": gradients["original_learning_rate"]}
            for record in interventions:
                if record["learning_rate_policy"] == "historical":
                    action = record["action"]
                    arr_path = case / f"historical-{action}-probe.npz"
                    fingerprint(arr_path, files)
                    with np.load(arr_path, allow_pickle=False) as arr:
                        delta = float(arr["nll_sum"].sum()/arr["counts"].sum() - before_nll)
                    near(delta, record["delta_nll"])
                    row[f"{action}_delta_probe_nll"] = delta
            repeat = next(r for r in supplement if (r["arm"],r["cycle"]) == (arm,cycle))
            for item in repeat["directional_interventions"]:
                action = item["action"]
                arr_path = ADAM_DATA / "supplement/directional_arrays" / f"{name}-{action}.npz"
                fingerprint(arr_path, files)
                with np.load(arr_path, allow_pickle=False) as arr:
                    delta = float((arr["after_nll_sum"]-arr["before_nll_sum"]).sum()/arr["counts"].sum())
                near(delta, item["observed_validation_delta_nll"])
                row[f"supplement_{action}_delta_probe_nll"] = delta
            rows.append(row)
    return rows


def verify_sgd_records(files, groups, tests, outputs):
    for arm in FRACTIONS:
        run, working = (NEW,"sgd-mixture-update-analysis") if arm in ("mixed50","mixed80") else (OLD,"sgd-update-analysis")
        child = ROOT / ".state" / working / f"{run}-{arm}"
        index = read_json(child / "artifact_index.json", files)["files"]
        for cycle in range(11):
            stage = child / f"seed_42/gen_{cycle:02}"
            def expected(path):
                return index[path.relative_to(child).as_posix()]["sha256"]
            path = stage / "metrics.json"
            m = read_json(path, files, expected(path))
            ref = tests[arm, cycle]
            for scope in ("test","validation"):
                near(m[scope]["nll_sum"]/m[scope]["scored_tokens"], ref[scope + "_nll"])
                near(m[scope]["perplexity"], ref[scope + "_perplexity"])
            require(m["test"]["scored_tokens"] == 7303*64, "Complete real-test denominator changed")
            for key in ("distinct_2","distinct_3","token_entropy_nats","mean_within_repeated_4gram_rate"):
                near(m["probe"][key], outputs[arm,cycle][key])
            if not cycle:
                continue
            path = stage / "diagnostics_manifest.json"
            seal = read_json(path, files, expected(path))
            rp, sp = (stage / seal[name] for name in ("records_path","scores_path"))
            for p in (rp,sp):
                near_hash = fingerprint(p, files, expected(p))
                require(near_hash == seal["files"][p.relative_to(stage).as_posix()], "Diagnostic seal mismatch")
            with rp.open(encoding="utf-8") as handle:
                journal = [json.loads(line) for line in handle]
            public = groups[arm, cycle]
            require(len(journal) == len(public) == seal["updates"] == 79 and seal["probe_pairs"] == 128, "Journal length changed")
            with np.load(sp, allow_pickle=False) as arr:
                require(arr["counts"].tolist() == [64]*128, "Probe token counts changed")
                for i,(r,pub) in enumerate(zip(journal,public)):
                    require(r["step"] == int(pub["step"]) == int(arr["steps"][i]), "Journal order differs")
                    for key in ("real_pairs", "synthetic_pairs", "real_weighted_training_nll", "synthetic_weighted_training_nll", "total_scored_targets"):
                        near(r[key], pub[key])
                    for g, col in {"real_norm":"real_gradient_norm", "synthetic_norm":"synthetic_gradient_norm","total_norm":"total_gradient_norm"}.items():
                        near(r["gradient"][g], pub[col])
                    cos = r["gradient"]["real_synthetic_cosine"]
                    if cos is None:
                        require(pub["source_cosine"] is None, "Cosine for absent source")
                    else:
                        near(cos, pub["source_cosine"])
                    for a in ACTIONS:
                        score = arr[a][i].sum()/arr["counts"].sum()
                        near(score, r["states"][a]["loss"])
                        near(score, pub[a + "_probe_nll"])


def verify_epoch_records(files, groups, endpoints):
    root = ROOT / "runs" / EPOCH
    index = read_json(root / "artifact_index.json", files)["files"]
    for end in endpoints:
        cycle, branch = end["fork_cycle"],end["branch"]
        folder = root / f"cases/cycle_{cycle:02d}" / branch
        done = folder / "branch_completion.json"
        value = read_json(done, files, index[done.relative_to(root).as_posix()]["sha256"])
        require(value["complete"] and value["updates"] == 79, "Unfinished branch")
        binding = value["binding"]
        require(binding["protocol"] == "epoch_ablation_original_batch_v1" and binding["cycle"] == cycle
                and binding["source"] == branch and binding["learning_rate"] == .01, "Ablation scope changed")
        if branch == "both":
            for quantity in ("relative_l2","maximum_probe_nll_discrepancy","validation_nll_discrepancy","test_nll_discrepancy"):
                require(abs(value["replay"][quantity]) < 1e-5, "Historical replay exceeds tolerance")
        journal = root / value["records"]
        digest = fingerprint(journal, files, index[journal.relative_to(root).as_posix()]["sha256"])
        require(digest == value["files"][journal.relative_to(folder).as_posix()], "Branch seal mismatch")
        with journal.open(encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle]
        public = groups[cycle,branch]
        require(len(rows) == len(public) == 79, "Ablation journal length differs")
        all_indices = []
        for row,r in zip(rows,public):
            for key in ("local_step","real_pairs","synthetic_pairs","denominator","probe_nll","probe_perplexity","gradient_norm"):
                near(row[key], r[key])
            indices = ast.literal_eval(r["original_rows"])
            require(row["original_rows"] == indices, "Epoch row order mismatch")
            all_indices.extend(indices)
        require(sorted(all_indices) == list(range(10000)), "Incomplete epoch row coverage")
        near(value["metrics"]["test"]["nll_sum"]/value["metrics"]["test"]["scored_tokens"], end["complete_test_nll"])
        near(math.exp(value["final_probe_nll"]), end["probe_ppl_end"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=EDITION / "data")
    parser.add_argument("--verify-primary", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    public = {}
    rows, groups, tests, outputs = read_sgd(public)
    paths, ends, epoch_groups = read_epoch(public, tests)
    adam = read_adam(public)
    for name in ("comparisons/smollm2_sgd_greedy_effects/full.yaml","comparisons/smollm2_sgd_greedy_mixtures/full.yaml",
                 "comparisons/smollm2_sgd_epoch_ablation/diagnostic.yaml","comparisons/smollm2_gradient_diagnostic/diagnostic.yaml",
                 "model_collapse/science/sgd_effects.py","model_collapse/science/epoch_ablation.py"):
        fingerprint(ROOT / name, public)
    private = {}
    if args.verify_primary:
        verify_sgd_records(private, groups, tests, outputs)
        verify_epoch_records(private, epoch_groups, ends)
        save_manifest(args.out / "sgd_primary_source_hashes.json", private)
    for name, values in (("sgd_diagnostics",rows),("sgd_epoch_paths",paths),("sgd_epoch_endpoints",ends),("sgd_adam_checkpoints",adam)):
        save_table(args.out / f"{name}.csv", values)
    save_manifest(args.out / "sgd_source_hashes.json", public)
    print(f"{len(rows)} SGD checkpoint rows, {len(paths)} epoch path points, {len(ends)} branch endpoints, "
          f"{len(adam)} AdamW checkpoints. {len(public)} public and {len(private)} primary input hashes.")


if __name__ == "__main__":
    main()

