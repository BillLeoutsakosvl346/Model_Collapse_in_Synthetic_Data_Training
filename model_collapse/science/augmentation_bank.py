"""Build disjoint prompt-only additions without changing the historical v2 bank."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from filelock import FileLock

from ..common import PROJECT, atomic_json, digest, read_json, sha256, verify_files
from ..completion_data import records, source_bank
from ..data import save_array
from ..fresh_data import document_keys, passage_hashes
from .completion_bank_v2 import stream

ORIGINAL = PROJECT / "data/smollm2_completion64_v2"
EXTRA = PROJECT / "data/smollm2_augmentation_v1"
REFERENCE = PROJECT / "comparisons/smollm2_sgd_greedy_mixtures/full.yaml"


def check_bank(bank, spec):
    if sha256(bank / "manifest.json") != spec["manifest_sha256"]:
        raise ValueError("Wrong historical bank")
    meta = read_json(bank / "manifest.json")
    verify_files(bank, meta["files"])
    return meta


class Exclusions:
    """Compact sorted 128-bit arrays for prior documents, a set for recent ones."""
    def __init__(self):
        self.seen = set()
        self.blocks = []
        self.pending = set()

    def flush(self):
        if self.pending:
            block = np.frombuffer(b"".join(self.pending), dtype="V16").copy()
            block.sort()
            self.blocks.append(block)
            self.pending.clear()

    def reserve(self, row, ids):
        self.seen.update(document_keys(row))
        self.pending.update(passage_hashes(ids))
        if len(self.pending) >= 1_500_000:
            self.flush()

    def conflicts(self, hashes):
        if self.pending.intersection(hashes):
            return True
        items = np.frombuffer(b"".join(hashes), dtype="V16")
        for block in self.blocks:
            indices = np.searchsorted(block, items)
            if np.any(block[np.minimum(indices, len(block)-1)] == items):
                return True
        return False

    def select(self, rows, encode, size, rejected):
        prompts, provenance = [], []
        for row in rows:
            keys = document_keys(row)
            if not keys or self.seen.intersection(keys):
                rejected["identity"] += 1
                continue
            ids = encode(row["text"])
            if len(ids) < 128:
                rejected["short"] += 1
                continue
            hashes = passage_hashes(ids)
            if self.conflicts(hashes):
                rejected["passage"] += 1
                continue
            self.seen.update(keys)
            self.pending.update(hashes)
            if len(self.pending) >= 1_500_000:
                self.flush()
            identity = digest(sorted(keys))
            local = set()
            for offset in range(0, len(ids)-127, 128):
                prompt = ids[offset:offset+64]
                key = tuple(prompt)
                if key in local:
                    rejected["duplicate_prompt"] += 1
                    continue
                local.add(key)
                prompts.append(prompt)
                provenance.append([row["source_file"], row["source_row"], offset, identity])
                if len(prompts) == size:
                    return np.asarray(prompts, dtype=np.int32), provenance
        raise RuntimeError("Insufficient independent source text")


def prepare(root=EXTRA):
    import yaml
    from tokenizers import Tokenizer
    from huggingface_hub import hf_hub_download
    c = yaml.safe_load(REFERENCE.read_text())
    spec = c["prepared_bank"]
    check_bank(ORIGINAL, spec)
    source, _ = source_bank(c)
    tokenizer = Tokenizer.from_file(hf_hub_download(c["model"], "tokenizer.json", revision=c["model_revision"]))
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids
    contract = digest(dict(version=1, reference=sha256(REFERENCE), bank=spec["manifest_sha256"],
                           builder=sha256(__file__), seed=c["seed"]))
    root.mkdir(exist_ok=True, parents=True)
    with FileLock(str(root / "prepare.lock"), timeout=0):
        meta = read_json(root / "manifest.json")
        if meta:
            if meta["contract"] != contract:
                raise RuntimeError("Already prepared with different settings")
            verify_files(root, meta["files"])
            return meta
        excluded = Exclusions()
        # Reserve full documents, including unused text in the last document of each chunk.
        for path in [*sorted(source.glob("*/validation/documents.jsonl")),
                     *sorted(source.glob("*/test/documents.jsonl")),
                     *sorted(ORIGINAL.glob("*/documents.jsonl"))]:
            for row in records(path):
                excluded.reserve(row, encode(row["text"]))
            print("Reserved", path.parent.parent.name, path.parent.name, flush=True)
        excluded.flush()
        rejected = dict(identity=0, short=0, passage=0, duplicate_prompt=0)
        files, coverage = {}, {}
        rows = stream(c, coverage)
        unique = set()
        try:
            for cycle in range(1, 11):
                prompts, provenance = excluded.select(rows, encode, 10000, rejected)
                unique.update(hashlib.sha256(row.tobytes()).digest() for row in prompts)
                if len(unique) != cycle * 10000:
                    raise RuntimeError("Repeated augmentation prompt")
                name = f"cycle_{cycle:02d}"
                # Only prompt IDs and source offsets are kept. No corresponding answers.
                save_array(root / name / "prompts.npy", prompts)
                atomic_json(root / name / "rows.json", provenance)
                for file in ("prompts.npy", "rows.json"):
                    files[f"{name}/{file}"] = sha256(root / name / file)
                print(name, len(unique), rejected, flush=True)
        finally:
            rows.close()
        meta = dict(contract=contract, version=1, files=files, prompts=len(unique),
                    original_manifest=spec["manifest_sha256"], coverage=coverage, rejected=rejected,
                    source=c["dataset"], revision=c["dataset_revision"], tokenizer=c["model_revision"],
                    verification="full document IDs, normalized URL and text; exact sliding 64-token passages")
        atomic_json(root / "manifest.json", meta)
        return meta


if __name__ == "__main__":
    print(prepare()["prompts"], sha256(EXTRA / "manifest.json"))
