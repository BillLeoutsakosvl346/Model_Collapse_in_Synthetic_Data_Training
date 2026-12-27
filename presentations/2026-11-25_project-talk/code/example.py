"""Recover one matched training example directly from the recorded token arrays."""
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from figures import EDITION, ROOT, sha, write_json

ROW = 9
BANK = ROOT / "data/smollm2_completion64_v2/cycle_03"
RUN = ROOT / ".state/epoch-ablation-inputs/.sources/mixed99"
TOKENIZER = ROOT / ".state/smollm2-tokenizer/tokenizer.json"


def recover():
    paths = {"openings": BANK / "prompts.npy", "original_endings": BANK / "targets.npy",
             "training_rows": RUN / "seed_42/gen_03/training_input/tokens.npy",
             "training_loss_mask": RUN / "seed_42/gen_03/training_input/loss_mask.npy",
             "generated_endings": RUN / "synthetic_for_gen_03/tokens.npy",
             "generation_manifest": RUN / "synthetic_for_gen_03/manifest.json", "tokenizer": TOKENIZER}
    arrays = {key: np.load(p, mmap_mode="r") for key, p in paths.items() if p.suffix == ".npy"}
    opening, original = arrays["openings"][ROW], arrays["original_endings"][ROW]
    training = arrays["training_rows"][ROW]
    generated = training[65:]
    assert np.array_equal(training[1:65], opening)
    assert len(opening) == len(original) == len(generated) == 64
    assert not np.array_equal(original, generated)
    match, = np.flatnonzero(np.all(arrays["generated_endings"] == generated, axis=1))
    mask = arrays["training_loss_mask"][ROW]
    assert np.array_equal(np.flatnonzero(mask), np.arange(65, 129))
    config = json.loads(paths["generation_manifest"].read_text())
    assert config["provenance"]["generation"] == 2 and config["provenance"]["purpose"] == "training"
    assert config["provenance"]["new_tokens"] == 64
    decoder = Tokenizer.from_file(str(TOKENIZER))
    sequence = {k: a.tolist() for k, a in [("opening", opening), ("original", original), ("generated", generated)]}
    texts = {k: decoder.decode(v) for k, v in sequence.items()}
    snippets = {"opening": "A railway line ran to Warcop from Appleby but, no longer used, is",
                "original": "derelict. A pub and a village store complete the picture.",
                "generated": "now a railway station."}
    assert texts["opening"].endswith(snippets["opening"])
    for key in ["original", "generated"]:
        assert texts[key].lstrip().startswith(snippets[key])
    result = {"arm": "99% synthetic", "cycle": 3, "generator_checkpoint": 2,
              "training_row_zero_based": ROW, "generated_cache_row_zero_based": int(match),
              "selection": "Of the first twelve cycle-three rows inspected, this short, self-contained railway passage makes the split clear. The example illustrates construction only.",
              "excerpt": snippets, "token_ids": sequence,
              "source_sha256": {p.relative_to(ROOT).as_posix(): sha(p) for p in paths.values()}}
    write_json(EDITION / "data/paired_example.json", result)


if __name__ == "__main__":
    recover()
