"""Historical joins and selection summaries for best-of-ten SGD augmentation."""
import csv
from pathlib import Path

import numpy as np

from ..common import PROJECT, read_json, digest, sha256, verify_files, atomic_json
from ..science.continuation_grader import POLICY
from ..science.selection_metrics import verify_selection, token_hash
from ..workflow import augmentation as aug, completion
from .sgd_effects import _csv

SAMPLE="20261221T103239Z-full-augsample-0d3c53"
EXTRA_REAL="20261221T103239Z-full-augreal-0d3c53"
FILES={
    SAMPLE: ("9d45024887cde8e64fcd03304d4af0396f19c22fa33533d66b01d93096811127",
             "b4407f9c635853f808733f9f70d6b8fd9fd811d194f629badc23e14eed0bc61d",
             "73f0f5a36dae4f9153a45ed53530a6d448d92b89689de00573e6b9e84cfba83b"),
    EXTRA_REAL: ("e692e0d37fd7a6f5e4bca76a92ea0c815447626a075246e623f5653e3fd48026",
             "c7a8ade258313a80bea93fee542e4030207563e0edebd0ce74d8419b9c8b59f7",
             "1af281b710e3b08ab0c8443fb4a6e87da2cce7cdbca39dee984b8d6a104f8b82")}


def historical(c):
    tests,updates=[],[]
    for name,(receipt,metrics,steps) in FILES.items():
        root=PROJECT/"runs"/name
        verify_files(root,{"completion.json":receipt})
        control=read_json(root/"seed_42/gen_00/config.json")
        aug.validate(control)
        for k in ("seed","model_revision","prepared_bank","extra_manifest","update_probe_identity",
                  "precision","optimizer","learning_rate","train_pairs_per_cycle","update_diagnostics",
                  "generation_batch","effective_batch","microbatch","corpus_bank","required_gpu"):
            if c[k]!=control[k]:
                raise ValueError(f"Different historical setting {k}")
        prior=None
        for i,ref in enumerate(read_json(root/"completion.json")["stages"]):
            stage=root/f"seed_42/gen_{i:02d}"
            seal=read_json(stage/"stage_completion.json")
            if digest(seal)!=ref["stage_digest"] or seal["prior_stage"]!=prior:
                raise ValueError("Historical stage evidence changed")
            prior=digest(seal)
            keys=["training.json","test_sequences.json"] if i else ["config.json","test_sequences.json"]
            verify_files(stage,{k:seal["files"][k] for k in keys})
            if i:
                line=read_json(stage/"training.json")["lineage"]
                chunk=f"cycle_{i:02d}"
                if (line["extra_prompt_sha256"]!=sha256(aug.EXTRA/chunk/"prompts.npy")
                    or line["chunk_manifest_sha256"]!=sha256(aug.ORIGINAL/chunk/"manifest.json")
                    or (name==SAMPLE and i==1 and line["target_sha256"]!=POLICY["control_first_cycle_sha256"])):
                    raise ValueError("Extra prompt or original chunk mismatch")
        rec=PROJECT/"reports"/name/"generated/verified-20261222"
        verify_files(rec,{"metrics.csv":metrics,"per_update.csv":steps})
        for dest,file,count in ((tests,"metrics.csv",11),(updates,"per_update.csv",1570)):
            with (rec/file).open(encoding="utf-8-sig",newline="") as src:
                rows=list(csv.DictReader(src))
            if len(rows)!=count or any(r["arm"]!=control["arm_id"] for r in rows):
                raise ValueError("Incomplete historical series")
            dest.extend(rows)
    return tests,updates


def verify_grading(c,stage,cycle,line,gen):
    n=c["train_pairs_per_cycle"]//2
    report=verify_selection(stage,gen,n)
    prov=gen["provenance"]
    name=f"cycle_{cycle:02d}"
    path=aug.EXTRA/name/"prompts.npy"
    prompt=completion._visible_prompt(np.load(path,allow_pickle=False)[:n],c["bos_token_id"])
    if (sha256(path)!=line["extra_prompt_sha256"] or token_hash(prompt)!=prov["prompt_tokens_sha256"]
        or (c["kind"]=="smoke" and report.get("independently_rescored")!=10*n)
        or digest(report["reference"])!=prov["grader"] or gen["generated_continuations"]!=n*10
        or prov["contract"]!=digest(c) or prov["draws"]!=10
        or (cycle==1 and c["kind"]=="full" and gen["first_draw_sha256"]!=POLICY["control_first_cycle_sha256"])):
        raise ValueError("Incorrect scoring identity, draw count or initial sampling control")


def selection_report(root,epochs,out,plot,inputs):
    selected=[]
    changes=[]
    rows=[]
    full=len(epochs)==11
    if full:
        from ..science.gradients import paired_change
        if sha256(aug.ORIGINAL/"manifest.json")!=aug.BANK:
            raise RuntimeError("Held-out bank identity changed")
        verify_files(aug.ORIGINAL/"test",read_json(aug.ORIGINAL/"manifest.json")["collections"]["test"]["files"])
        documents=np.load(aug.ORIGINAL/"test/windows.npy",allow_pickle=False)[:,0]
        inputs["prior_controls"]=digest(FILES)
    for epoch in epochs:
        i=epoch["cycle"]
        rel=f"seed_42/gen_{i:02d}"
        stage=root/rel
        if full:
            before=read_json(PROJECT/"runs"/SAMPLE/rel/"test_sequences.json")
            after=read_json(stage/"test_sequences.json")
            counts=np.asarray(after["scored_tokens_per_sequence"])
            if not np.all(counts==64) or not np.array_equal(counts,before["scored_tokens_per_sequence"]):
                raise RuntimeError("Held-out scoring changed")
            pair=paired_change(np.asarray(before["sequence_mean_nll"])*counts,
                               np.asarray(after["sequence_mean_nll"])*counts,counts,documents)
            if abs(epoch["test_nll"]-pair["after_nll"])>1e-5:
                raise ValueError("Paired test NLL mismatch")
            changes.append(dict(cycle=i,**pair))
        if not i:
            continue
        r=read_json(stage/"selection.json")
        for file in ("selection.json","selection.npz"):
            inputs[f"{rel}/{file}"]=sha256(stage/file)
        gen=read_json(stage/"generation.json")
        selected.append(dict(cycle=i,ties=r["ties"],fallbacks=r["fallbacks"],draw_counts=r["draw_counts"],
                             examples=r["examples"],scores=r["scores"],corpora=r["corpora"]))
        for group,metrics in r["corpora"].items():
            stats=r["scores"].get(group,{})
            means={("mean_words" if k=="words" else k):v for k,v in stats.get("means",{}).items()}
            rows.append(dict(cycle=i,group=group,**metrics,**means,
                             veto_count=stats.get("vetoes"),copy_4_count=stats.get("prompt_copy_4plus"),
                             grading_seconds=gen["scoring_seconds"],generation_seconds=gen["seconds"]))
    inputs["selection_analysis"]=sha256(__file__)
    _csv(out/"selection.csv",rows)
    atomic_json(out/"selection.json",selected)
    if full:
        _csv(out/"paired_vs_sampled.csv",changes)
        last=changes[-1]
        atomic_json(out/"paired_test.json",last)
        diff=selected[-1]["corpora"]["selected"]["word_entropy_bits"]-selected[-1]["corpora"]["first"]["word_entropy_bits"]
        (out/"interpretation.md").write_text(
            "# Best-of-ten versus single sampling\n\n"
            f"Test perplexity reached {last['after_perplexity']:.4f} versus {last['before_perplexity']:.4f} "
            f"with single sampling. The paired change in NLL was {last['delta_nll']:+.6f}. "
            f"The document bootstrap interval was {last['delta_nll_document_bootstrap_95']}. "
            f"In the final cycle selection changed pooled word entropy by {diff:+.3f} bits versus the same model’s first draws. "
            "These descriptive results use a single training seed. The interval measures test document variation only. "
            "After cycle 1 the historical control and selected model can have different weights. "
            "A higher grader score alone cannot establish improved generalisation.\n",encoding="utf-8")
    for key,label in (("score","Mean grade / 100"),("word_entropy_bits","Pooled word entropy (bits)"),
                      ("token_entropy_nats","Pooled token entropy (nats)"),("distinct_2","Distinct bigram fraction"),
                      ("repeated_4gram_rate","Repeated 4-gram fraction"),("mean_within_repeated_4gram_rate","Mean within-answer repetition")):
        groups=[("first","First draw"),("selected","Selected")]
        if key!="score":
            groups.append(("original_training_real","Real training pairs"))
        plot("candidate_"+key,"cycle",label,
             [([x for x in rows if x["group"]==g],key,name) for g,name in groups])
