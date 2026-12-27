"""Recover authentic continuations at exactly the frozen extra prompt offsets."""
from __future__ import annotations

import json
from collections import defaultdict
from itertools import islice

import numpy as np
from filelock import FileLock

from ..common import PROJECT, config, digest, read_json, sha256, verify_files
from ..data import save_array
from ..fresh_data import document_keys
from .augmentation_bank import EXTRA, ORIGINAL, check_bank

ANSWERS = PROJECT / "data/smollm2_augmentation_answers_v1"
REFERENCE = PROJECT / "comparisons/smollm2_sgd_greedy_augmentation/full.yaml"


def recover(rows, requests, prompts, encode):
    """Resolve each window by document identity and offset, never by fuzzy matching."""
    outputs = {cycle: np.empty_like(p) for cycle, p in prompts.items()}
    pending = defaultdict(list)
    identities = {}
    seen = set()
    for cycle, windows in requests.items():
        if len(windows) != len(prompts[cycle]):
            raise ValueError("Missing source locations")
        for i, (file, row, offset, identity) in enumerate(windows):
            key = file, row
            if (identity in identities and identities[identity] != (key, cycle)
                    or (key, offset) in seen or offset < 0 or offset % 128):
                raise ValueError("Repeated or invalid document window")
            identities[identity] = key, cycle
            seen.add((key, offset))
            pending[key].append((cycle, i, offset, identity))
    for key, row in rows:
        windows = pending.pop(key, None)
        if not windows:
            continue
        identity = digest(sorted(document_keys(row)))
        ids = encode(row["text"])
        for cycle, i, off, expected in windows:
            if (identity != expected or len(ids) < off + 128
                    or not np.array_equal(ids[off:off+64], prompts[cycle][i])):
                raise ValueError(f"Different source, prompt or truncated answer at {key}, {off}")
            outputs[cycle][i] = ids[off+64:off+128]
        if not pending:
            break
    if pending:
        raise ValueError("Incomplete source stream")
    return outputs


def source(c, coverage):
    from datasets import load_dataset
    for file, count in coverage["read_rows_by_file"].items():
        if file not in c["dataset_files"]:
            raise ValueError("Unpinned input file")
        url = f"https://huggingface.co/datasets/{c['dataset']}/resolve/{c['dataset_revision']}/{file}"
        rows = load_dataset("parquet", data_files=url, split="train", streaming=True)
        for index, row in enumerate(islice(rows, count)):
            yield (file, index), row


def prepare(root=ANSWERS):
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer
    c = config(REFERENCE)
    check_bank(ORIGINAL, c["prepared_bank"])
    extra = check_bank(EXTRA, {"manifest_sha256": c["extra_manifest"]})
    root.mkdir(exist_ok=True, parents=True)
    with FileLock(str(root / "prepare.lock"), timeout=0):
        manifest = root / "manifest.json"
        meta = read_json(manifest)
        if meta:
            if meta["extra_manifest"] != c["extra_manifest"]:
                raise ValueError("Unrelated real targets")
            verify_files(root, meta["files"])
            return meta
        tok = Tokenizer.from_file(hf_hub_download(c["model"], "tokenizer.json", revision=c["model_revision"]))
        names = [f"cycle_{i:02d}" for i in range(1, 11)]
        requests = {k: read_json(EXTRA / k / "rows.json") for k in names}
        prompts = {k: np.load(EXTRA / k / "prompts.npy", allow_pickle=False) for k in names}
        if any(p.shape != (10000, 64) or p.dtype != np.int32 for p in prompts.values()):
            raise ValueError("Unexpected prompt dimensions")
        answers = recover(source(c, extra["coverage"]), requests, prompts,
                          lambda text: tok.encode(text, add_special_tokens=False).ids)
        meta = dict(version=1, extra_manifest=c["extra_manifest"], original_manifest=extra["original_manifest"],
                    source=c["dataset"], revision=c["dataset_revision"], tokenizer=c["model_revision"],
                    documents=len({r[3] for rows in requests.values() for r in rows}),
                    matched_pairs=sum(map(len, answers.values())), files={})
        for name, ids in answers.items():
            path = f"{name}/targets.npy"
            save_array(root / path, ids)
            meta["files"][path] = sha256(root / path)
        tmp = manifest.with_suffix(".partial")
        tmp.write_bytes((json.dumps(meta, sort_keys=True, indent=2) + "\n").encode())
        tmp.replace(manifest)
        return meta


if __name__ == "__main__":
    print(prepare()["matched_pairs"], sha256(ANSWERS / "manifest.json"))
