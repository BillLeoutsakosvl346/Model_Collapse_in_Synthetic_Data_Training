"""Verify ten full chunks against the recovered greedy measurement archives, offline."""
import json

import numpy as np

from model_collapse.analysis.augmentation import controls
from model_collapse.common import PROJECT, config, digest, read_json, sha256, verify_files
from model_collapse.science.identity import token_hash
from model_collapse.workflow import augmentation as aug, completion

GREEDY = "20261219T195320Z-full-aug50-5a15e6"


def check():
    root = PROJECT / "runs" / GREEDY
    receipt = read_json(root / "completion.json")
    if not receipt["complete"] or receipt["run_id"] != GREEDY:
        raise RuntimeError("Missing complete greedy archive")
    conditions = {}
    for experiment in (aug.REAL, aug.SAMPLED):
        c = config(aug.DEFINITION.parent / experiment / "full.yaml")
        controls(c)
        conditions[experiment] = aug.inputs(c)
    if sha256(aug.CAL_FILE) != aug.CALIBRATION:
        raise RuntimeError("Calibration changed")
    verify_files(aug.CAL_FILE.parent, read_json(aug.CAL_FILE)["files"])
    real, sampled = conditions.values()
    bos = real["bos_token_id"]
    if bos != sampled["bos_token_id"] or aug.probe_config(sampled)["generation_decoder"] != "greedy":
        raise RuntimeError("Baseline inputs or evaluation decoding differ")
    answer_bank = read_json(aug.ANSWERS / "manifest.json")
    summary = dict(greedy_reference=GREEDY, original_manifest=aug.BANK, extra_manifest=real["extra_manifest"],
                   answer_manifest=aug.ANSWER_HASH, documents=answer_bank["documents"],
                   matched_extra_pairs=answer_bank["matched_pairs"], update_probe=aug.PROBE,
                   updates_per_run=10*aug.update_count(real), cycles=[])
    for cycle in range(1,11):
        name = f"cycle_{cycle:02d}"
        stage = root / f"seed_42/gen_{cycle:02d}"
        seal = read_json(stage/"stage_completion.json")
        if digest(seal) != receipt["stages"][cycle]["stage_digest"]:
            raise RuntimeError(f"Unverified reference stage {name}")
        files = ("training_input/manifest.json", "source_labels.npy", "generation.json")
        verify_files(stage, {key:seal["files"][key] for key in files})
        ref = read_json(stage/"training_input/manifest.json")
        meta = read_json(stage/"generation.json")["provenance"]
        p, t, _ = aug.load_pairs(aug.ORIGINAL, name)
        x = np.load(aug.EXTRA/name/"prompts.npy", allow_pickle=False)
        y = np.load(aug.ANSWERS/name/"targets.npy", allow_pickle=False)
        prompts, targets, labels = aug.combine(p, t, x, y, extra_real=True)
        tokens, attention, mask = aug.assemble(prompts, targets, bos)
        if (len(p)!=10000 or token_hash(prompts)!=ref["prompt_content_sha256"]
                or token_hash(completion._visible_prompt(x,bos))!=meta["prompt_tokens_sha256"]
                or ref["lineage"]["chunk_manifest_sha256"]!=sha256(aug.ORIGINAL/name/"manifest.json")
                or ref["lineage"]["extra_manifest"]!=real["extra_manifest"]
                or not np.array_equal(tokens[:10000,65:],t) or not np.array_equal(tokens[10000:,65:],y)
                or labels.any() or not np.array_equal(aug.source_labels(10000,False),np.load(stage/"source_labels.npy"))
                or mask[:,:65].any() or not mask[:,65:].all() or not attention.all()
                or mask.sum()!=ref["scored_targets"] or not np.all(tokens[:,0]==bos)):
            raise RuntimeError(f"Input mismatch in {name}")
        summary["cycles"].append(dict(cycle=cycle,prompt_sha256=token_hash(prompts),
            real_target_sha256=token_hash(targets),scored_tokens=int(mask.sum()),
            shuffle_sha256=token_hash(np.random.default_rng(real["seed"]+cycle).permutation(len(tokens)))))
    return summary


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))
