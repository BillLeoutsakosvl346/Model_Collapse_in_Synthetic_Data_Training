"""Freeze a compact, role-separated sample of the two published FineWeb banks."""
from pathlib import Path
import tarfile
import tempfile

import numpy as np
import yaml

from ..common import PROJECT, STATE, atomic_json, digest, read_json, sha256
from ..completion_data import records, assemble
from ..fresh_data import document_keys, passage_hashes
from .augmentation_bank import ORIGINAL, EXTRA, check_bank
from .selection_metrics import token_hash

NAME = "smollm2_synthetic_example_utility"
DEFINITION = PROJECT/"comparisons"/NAME


def definition(kind):
    if kind not in ("smoke", "full"):
        raise ValueError("Invalid run type")
    c=yaml.safe_load((DEFINITION/(kind+".yaml")).read_bytes())
    full=kind=="full"
    fixed=dict(experiment_id=NAME,workflow="example_utility",kind=kind,learning_rate=.01,seed=42,
               precision="fp32",optimizer="plain_sgd",generation_batch=32,batch=128,microbatch=32,
               draws=2,prompts=1024 if full else 16,adapt_pairs=10000 if full else 128,
               reference_pairs=1024 if full else 128,audit_pairs=128,generation_decoder="sampling",
               block_size=64,new_tokens=64,num_beams=1,temperature=1.,top_k=0,top_p=1.,
               repetition_penalty=1.,storage_backend="container_only",container_disk_gb=20,
               required_gpu="NVIDIA RTX PRO 4000 Blackwell",required_host_cuda_version="13.2",
               required_image="runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404")
    if any(c.get(k)!=v for k,v in fixed.items()):
        raise ValueError("Unexpected diagnostic protocol")
    return c


def sample_docs(ids, seed, start, n):
    order = np.random.default_rng(seed).permutation(len(ids))
    # Pick a random window per document, then shuffle documents uniformly.
    by_doc = {ids[i]: int(i) for i in order}
    docs = sorted(by_doc)
    sel = np.random.default_rng(seed+100).permutation(len(docs))[start:start+n]
    if len(sel) != n:
        raise ValueError("Insufficient independent documents")
    return np.array([by_doc[docs[j]] for j in sel])


def build(c):
    if c != definition(c["kind"]):
        raise ValueError("Configuration drift")
    smoke = c["kind"] == "smoke"
    bank = check_bank(ORIGINAL, {"manifest_sha256": c["original_bank"]})
    extra = check_bank(EXTRA, {"manifest_sha256": c["extra_bank"]})
    if (extra["original_manifest"] != c["original_bank"] or extra["tokenizer"] != c["model_revision"]
            or bank["bos_token_id"] != 0 or bank["eos_token_id"] != 0):
        raise ValueError("Unexpected corpus alignment")
    arrays, roles = {}, {}
    pool = EXTRA/"cycle_01"
    rows = read_json(pool/"rows.json")
    count = max(64, c["prompts"])
    ix = sample_docs([x[3] for x in rows], 42, 1024 if smoke else 0, count)
    arrays["prompts"] = np.load(pool/"prompts.npy")[ix]
    roles["prompts"] = [dict(chunk=1, row=int(i), file=rows[i][0], source_row=rows[i][1],
                             offset=rows[i][2], doc=rows[i][3]) for i in ix]
    arrays["choices"] = np.random.default_rng(42).integers(0, 2, count, dtype=np.int32)
    used, spans = set(), set()
    for name, chunk, size in (("audit", 10, 128), ("reference", 3, c["reference_pairs"]),
                              ("background", 2, count), ("adapt", 4 if smoke else 1, c["adapt_pairs"])):
        path = ORIGINAL/f"cycle_{chunk:02d}"
        windows = np.load(path/"windows.npy")
        docs = [document_keys(row) for row in records(path/"documents.jsonl")]
        if name == "adapt":
            idx = np.arange(size)
        else:
            start = (128 if name=="audit" else 1024) if smoke else 0
            idx = sample_docs(windows[:,0].tolist(), 42+chunk, start, size)
        selected = {int(windows[i,0]) for i in idx}
        keys = set().union(*(docs[j] for j in selected))
        if keys & used:
            raise ValueError("Document overlap")
        used.update(keys)
        ids = {j:digest(sorted(docs[j])) for j in selected}
        roles[name] = [dict(chunk=chunk,row=int(i),doc=ids[int(windows[i,0])],offset=int(windows[i,1])) for i in idx]
        arr = assemble(np.load(path/"prompts.npy")[idx], np.load(path/"targets.npy")[idx], 0)[0]
        found = set().union(*(passage_hashes(row[1:]) for row in arr))
        if spans & found:
            raise ValueError("Shared passage across measurement roles")
        spans.update(found)
        arrays[name] = arr
    if ({r["doc"] for r in roles["prompts"]} & {r["doc"] for k in roles if k!="prompts" for r in roles[k]}
            or any(passage_hashes(p) & spans for p in arrays["prompts"])):
        raise ValueError("Additional prompt overlaps")
    provenance = dict(roles=roles, bank=c["original_bank"], extra=c["extra_bank"],
                      exclusion_scope=[bank["verification_scope"], extra["verification"]],
                      arrays={k:token_hash(v) for k,v in arrays.items()})
    return arrays, provenance


def pack(c):
    arrays, provenance = build(c)
    identity = digest(provenance)
    out = STATE/("utility-input-"+identity+".tar.gz")
    with tempfile.TemporaryDirectory() as d, tarfile.open(out,"w:gz",compresslevel=2) as archive:
        d=Path(d)
        np.savez(d/"inputs.npz", **arrays)
        atomic_json(d/"selections.json",provenance)
        for f in ("inputs.npz","selections.json"):
            archive.add(d/f,arcname=f)
        # The fixed grader only needs the reference answers and calibration prompts.
        for f in ["manifest.json","cycle_09/prompts.npy",*(f"cycle_{i:02d}/targets.npy" for i in range(1,10))]:
            archive.add(ORIGINAL/f, arcname=(ORIGINAL/f).relative_to(PROJECT).as_posix())
    return out,identity


def load(identity, root=PROJECT):
    spec = read_json(root/"selections.json")
    with np.load(root/"inputs.npz",allow_pickle=False) as z:
        a = dict(z)
    if digest(spec)!=identity or {k:token_hash(v) for k,v in a.items()}!=spec["arrays"]:
        raise ValueError("Corrupt diagnostic inputs")
    return a,spec
