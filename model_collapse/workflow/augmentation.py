"""Matched additional-data experiments using one completion, measurement and SGD path."""
from __future__ import annotations

import gc
import hashlib
import math
import shutil
import time
from pathlib import Path

import numpy as np
from filelock import FileLock

from ..common import PROJECT, atomic_json, digest, now, read_json, sha256, verify_files
from ..completion_data import assemble, load_pairs
from ..science.augmentation_bank import ORIGINAL, EXTRA, check_bank
from ..science.augmentation_targets import ANSWERS
from ..science.continuation_grader import EXPERIMENT as BEST, POLICY
from ..science.decoding import decoder_config, decoding_settings, SAMPLING_POLICY
from ..artifacts.augmentation import export_stage, prefix, publish
from . import completion, sgd_validation

PROFILE = "smollm2_sgd_augmentation_v1"
ARM = "augmented50"
ARMS = [{"id": ARM, "synthetic_fraction": 0.5}]
BASE = "a0d487cdbeb5c74071aecac23d6978e7bad0e5015959eb0c833f5c398767cda0"
PROBE = "459083803b95659a49ec1a8134cb53f58629fdc5dff8ce829fb887656d4d9b42"
BANK = "8c475f058606fed0610d7555128139ea445b2f4753c2a1abc8eccd44e06c9837"
CALIBRATION = "8dc46a4fc9f5bf5cdbc7935d1ef814a735e45acb21d0ba8453eb10d1f0fea842"
DEFINITION = PROJECT / "comparisons/smollm2_sgd_greedy_augmentation"
REAL = "smollm2_sgd_real_augmentation"
SAMPLED = "smollm2_sgd_sampling_augmentation"
TAGS = {DEFINITION.name: "aug50", REAL: "augreal", SAMPLED: "augsample", BEST: "augbest10"}
ANSWER_HASH = "b28d6da7a0ed27510f709d5f5ff49245ce3a9b544b6f739d4113ef7693070bf8"
CAL_FILE = PROJECT / "runs/20261114T144856Z-smoke-completion64-mixtures/calibration/selection.json"


def specs(c):
    options = {DEFINITION.name: ARMS, REAL: [{"id": "extra_real", "synthetic_fraction": 0.0}],
               SAMPLED: [{"id": "sampled50", "synthetic_fraction": 0.5}],
               BEST: [{"id": "best10", "synthetic_fraction": 0.5}]}
    expected = options.get(c.get("experiment_id"))
    if not expected or c["completion_arms"] != expected:
        raise ValueError("Augmentation arm differs from its named condition")
    return [dict(expected[0])]


def is_real(c):
    return c["experiment_id"] == REAL


def probe_config(c):
    return dict(decoder_config(c, "greedy"), generation_purpose="probe")


def source_labels(count, extra_real):
    return np.repeat(np.array([0, 0 if extra_real else 1], dtype=np.uint8), count)


def validate(c):
    from .sgd_profile import require_calibration, DIAGNOSTICS
    from .configuration import validate_training_numbers
    validate_training_numbers(c)
    spec = specs(c)[0]
    require_calibration(c)
    decoding_settings(c)
    smoke = c.get("kind") == "smoke"
    expected = dict(model="HuggingFaceTB/SmolLM2-135M", model_revision="93efa2f097d58c2a74874c7e644dbc9b0cee75a2",
        dataset="HuggingFaceFW/fineweb-edu", dataset_config="sample-10BT",
        dataset_revision="87f09149ef4734204d70ed1d046ddc9ca3f2b8f9", full_train_pairs=10000,
        full_cycles=10, seed=42, learning_rate=.01, min_learning_rate=.01,
        generation_decoder="greedy", num_beams=1, do_sample=False, repetition_penalty=1.,
        optimizer="sgd", momentum=0., dampening=0., nesterov=False, maximize=False, foreach=False, fused=False,
        gradient_clipping=None, weight_decay=0., scheduler_policy="none", learning_rate_policy="constant",
        precision="fp32", generation_batch=32, eval_batch=32, microbatch=32, effective_batch=128,
        block_size=64, new_tokens=64, max_sequence_length=129, epochs=1, initialization="continued",
        optimizer_policy="carry_across_cycles", checkpoint_selection="final_epoch",
        mixture_selection_policy="append_disjoint_prompts_v1", completion_profile=PROFILE,
        storage_backend="container_only", backup_policy="measurements_only_v1", network_volume_gb=0,
        container_disk_gb=20, update_probe_identity=PROBE, update_diagnostics=DIAGNOSTICS,
        required_gpu="NVIDIA RTX PRO 4000 Blackwell", required_host_cuda_version="13.2",
        required_data_center="EU-RO-1", required_image="runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404",
        required_environment={"torch":"2.8.0+cu128","transformers":"4.37.2","datasets":"3.4.1"},
        secondary_corpora=["fineweb_edu", "wikitext103", "c4_en", "pg19", "ag_news"],
        generations=2 if smoke else 10, evaluation_pairs=128 if smoke else None,
        probe_count=32 if smoke else 256, generation_shard=32 if smoke else 256,
        train_pairs_per_cycle=800 if smoke else 20000)
    if is_real(c):
        expected.update(extra_target_source="fineweb", answer_manifest=ANSWER_HASH)
    elif c["experiment_id"] in (SAMPLED,BEST):
        expected.update(extra_target_source="sampling", generation_decoder="sampling", do_sample=True,
                        temperature=1., top_k=0, top_p=1., sampling_policy=SAMPLING_POLICY)
        if c["experiment_id"] == BEST:
            expected.update(extra_target_source="best_of_ten",candidate_selection=POLICY)
    if c.get("workflow") == "completion_arm":
        expected.update(arm_id=spec["id"], data_kind="real" if is_real(c) else "mixed",
                        synthetic_fraction=spec["synthetic_fraction"])
    wrong = [key for key, value in expected.items() if key not in c or c[key] != value]
    if (wrong or c["kind"] not in ("smoke", "full") or c["workflow"] not in ("completion_arm","completion_comparison")
            or c["prepared_bank"] != {"manifest_sha256": BANK}
            or c["extra_manifest"] != "f3ab32b62fc58a45b7aa93b44fa9568a8a23b6594d237c775ab2e303e56a6416"
            or c["calibration_reference"]["receipt_sha256"] != CALIBRATION
            or any(key in c and key not in expected for key in ("extra_target_source","answer_manifest","candidate_selection",
                "sampling_policy","epoch_ablation","decoding_arms","training_chunk_policy","backup_store",
                "generation_purpose","purpose","arm_id","synthetic_fraction","data_kind"))):
        raise ValueError(f"Augmentation protocol mismatch {wrong}")


def inputs(c):
    validate(c)
    meta = check_bank(ORIGINAL, c["prepared_bank"])
    extra = check_bank(EXTRA, {"manifest_sha256": c["extra_manifest"]})
    if (extra["original_manifest"] != BANK or extra["prompts"] != 100000 or
        extra["revision"] != c["dataset_revision"] or extra["tokenizer"] != c["model_revision"]):
        raise RuntimeError("Independent source prompt bank differs")
    real = {p.tobytes() for i in range(1,11) for p in np.load(ORIGINAL / f"cycle_{i:02d}/prompts.npy")}
    unique = set()
    for i in range(1,11):
        x = np.load(EXTRA / f"cycle_{i:02d}/prompts.npy", allow_pickle=False)
        if x.shape != (10000,64) or x.dtype != np.int32:
            raise RuntimeError("Wrong augmentation dimensions")
        unique.update(row.tobytes() for row in x)
    if len(unique) != 100000 or real.intersection(unique):
        raise RuntimeError("Duplicate or overlapping extra prompts")
    if is_real(c):
        meta_answers = check_bank(ANSWERS, {"manifest_sha256": c["answer_manifest"]})
        if (meta_answers["extra_manifest"] != c["extra_manifest"] or meta_answers["matched_pairs"] != 100000
                or any(meta_answers[k] != extra[k] for k in ("original_manifest", "source", "revision", "tokenizer"))
                or set(meta_answers["files"]) != {f"cycle_{i:02d}/targets.npy" for i in range(1,11)}):
            raise RuntimeError("Real answers are not aligned to the frozen prompts")
        for i in range(1,11):
            targets = np.load(ANSWERS / f"cycle_{i:02d}/targets.npy", allow_pickle=False)
            if targets.shape != (10000,64) or targets.dtype != np.int32:
                raise RuntimeError("Wrong real answer dimensions")
    c = {**c, "bos_token_id":meta["bos_token_id"], "newline_token_ids":meta["newline_token_ids"]}
    if completion.sgd_update_probe(ORIGINAL,c)["identity"] != PROBE:
        raise RuntimeError("Historical 128-pair SGD probe changed")
    return c


def combine(real_prompts, real_targets, extra_prompts, extra_targets, *, extra_real=False):
    n = len(real_prompts)
    if not n or any(v.shape != (n,64) for v in (real_prompts,real_targets,extra_prompts,extra_targets)):
        raise ValueError("Both sources must have equal-sized 64+64 rows")
    prompts = np.concatenate((real_prompts, extra_prompts))
    targets = np.concatenate((real_targets, extra_targets)).astype(np.int32)
    labels = source_labels(n, extra_real)
    return prompts, targets, labels


def update_count(c):
    return math.ceil(c["train_pairs_per_cycle"] / c["effective_batch"])


def audit_generation(manifest, previous, count, c, generation, purpose):
    if c["generation_decoder"] == "greedy":
        sgd_validation.audit_greedy_generation(manifest, previous, count)
    expected = dict(parent_weights_sha256=previous, prompt_count=count, new_tokens=64, num_beams=1,
                    repetition_penalty=1., decoder=c["generation_decoder"], decoding=decoding_settings(c),
                    generation=generation, seed=c["seed"], purpose=purpose, generation_batch=c["generation_batch"],
                    generation_shard=c["generation_shard"], sampling_policy=SAMPLING_POLICY if c["do_sample"] else None)
    if any(k not in manifest["provenance"] or manifest["provenance"][k] != v for k,v in expected.items()):
        raise RuntimeError("Incorrect decoder, checkpoint, purpose or sampling stream")


def validate_generation(folder, previous, prompts, c, generation, purpose):
    manifest = read_json(folder / "manifest.json")
    audit_generation(manifest, previous, len(prompts), c, generation, purpose)
    visible = completion._visible_prompt(prompts, c["bos_token_id"])
    if hashlib.sha256(visible.tobytes()).hexdigest() != manifest["provenance"]["prompt_tokens_sha256"]:
        raise RuntimeError("Wrong generation prompt identities")
    verify_files(folder, manifest["files"])
    ids = np.load(folder / "tokens.npy", allow_pickle=False)
    if ids.shape != prompts.shape or hashlib.sha256(ids.astype(np.int32).tobytes()).hexdigest() != manifest["continuation_tokens_sha256"]:
        raise RuntimeError("Wrong generation target identities")
    return manifest


def real_evidence(name, targets, prompts, c):
    return dict(source="fineweb", source_collection=name, answer_manifest=c["answer_manifest"],
                target_file_sha256=sha256(ANSWERS/name/"targets.npy"), prompt_count=len(targets),
                prompt_tokens_sha256=hashlib.sha256(prompts.tobytes()).hexdigest(),
                continuation_tokens_sha256=hashlib.sha256(targets.tobytes()).hexdigest(),
                seconds=0., generated=False)


def construct(root, stage, cycle, c, checkpoint, previous, optimizer_hash):
    from .. import engine
    from transformers import AutoTokenizer
    count = c["train_pairs_per_cycle"] // 2
    name = f"cycle_{cycle:02d}"
    p,t,_ = load_pairs(ORIGINAL, name, count)
    extra = np.load(EXTRA/name/"prompts.npy", allow_pickle=False)[:count]
    folder = root / f"synthetic_for_gen_{cycle:02d}"
    authentic = is_real(c)
    if authentic:
        added = np.load(ANSWERS/name/"targets.npy", allow_pickle=False)[:count]
        if added.dtype != np.int32 or folder.exists():
            raise RuntimeError("Wrong target bank or unexpected synthetic artifacts")
        g = real_evidence(name, added, extra, c)
        if g["target_file_sha256"] != read_json(ANSWERS/"manifest.json")["files"][name+"/targets.npy"]:
            raise RuntimeError("Real answers changed before training")
    else:
        model = engine.load_model(c, checkpoint)
        if engine.weights_hash(model) != previous:
            raise RuntimeError("Generator weights changed")
        if c["experiment_id"] == BEST:
            from .best_of_ten import generate
            added = generate(root,stage,cycle,c,model,previous,extra,t)
        else:
            added, _ = engine.generate(root, cycle-1, model, completion._visible_prompt(extra, c["bos_token_id"]), c, previous)
        del model
        gc.collect()
        g = validate_generation(folder, previous, extra, c, cycle-1, "training")
        if hashlib.sha256(added.astype(np.int32).tobytes()).hexdigest() != g["continuation_tokens_sha256"]:
            raise RuntimeError("Generator return differs from sealed targets")
    completion._write_fixed(stage / "generation.json", g)
    prompts, targets, labels = combine(p, t, extra, added, extra_real=authentic)
    lineage = dict(initializer_weights_sha256=previous, generator_weights_sha256=None if authentic else previous,
                   optimizer_parent_sha256=optimizer_hash, bank_manifest_sha256=BANK,
                   chunk_manifest_sha256=sha256(ORIGINAL/name/"manifest.json"),
                   extra_manifest=c["extra_manifest"], extra_prompt_sha256=sha256(EXTRA/name/"prompts.npy"),
                   source_collection=name, generation_manifest_sha256=None if authentic else sha256(folder/"manifest.json"),
                   target_sha256=g["continuation_tokens_sha256"], data_kind=c["arm_id"],
                   synthetic_fraction=c["synthetic_fraction"], real_pairs=count*2 if authentic else count,
                   synthetic_pairs=0 if authentic else count)
    if c["arm_id"] != ARM:
        lineage.update(extra_target_source=c["extra_target_source"], answer_manifest=c.get("answer_manifest"),
                       original_pairs=count, added_pairs=count, extra_evidence_sha256=digest(g))
    arrays = completion.freeze_input(stage, prompts, targets, c, lineage)
    if not all(np.array_equal(a,b) for a,b in zip(arrays,assemble(prompts,targets,c["bos_token_id"]))):
        raise RuntimeError("Frozen masks, targets or prompts changed")
    np.save(stage / "source_labels.npy",labels)
    tok = AutoTokenizer.from_pretrained(c["model"],revision=c["model_revision"])
    atomic_json(stage/"examples.json", [dict(row=i, source="synthetic" if labels[i] else "real",
        collection="original" if i<count else "additional",
        prompt=tok.decode(prompts[i]), continuation=tok.decode(targets[i])) for i in (0,1,count,count+1)])
    return arrays, labels, lineage


def progress(root, phase, cycle, **details):
    state=dict(phase=phase, cycle=cycle, time=now(), **details)
    atomic_json(root / "status.json",state)
    if "-augsample-" in root.name and "-augreal-" in root.parent.name:
        atomic_json(root.parent/"status.json",dict(state,active=root.name))


def require_device(model):
    import torch
    if (not torch.cuda.is_available() or torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32
            or any(t.device.type!="cuda" or t.dtype!=torch.float32 for t in model.parameters())):
        raise RuntimeError("Expected FP32 CUDA")


def train_one(root, stage, c, cycle, checkpoint, previous, state, probe, val, deadline):
    import torch
    from .. import engine
    per = update_count(c)
    state_hash = sha256(state) if state else None
    arrays, labels, lineage = construct(root,stage,cycle,c,checkpoint,previous,state_hash)
    ids, attention, scoring = arrays
    def step(index, **_):
        if now() > deadline-90:
            raise RuntimeError("Reached shutdown reserve")
        progress(root, "training", cycle, step=index)
    def train(inject):
        return engine.train(root,cycle,ids,val[0],c,previous,initial_checkpoint=checkpoint,lineage=lineage,
            masks=attention,loss_masks=scoring,val_masks=val[1],val_loss_masks=val[2],
            optimizer_checkpoint=state,total_steps=per*c["generations"],source_labels=labels,
            update_probe=probe,progress_callback=step,inject=inject)
    progress(root, "training", cycle, step=per*(cycle-1))
    inject = c["kind"]=="smoke" and cycle==2
    try:
        training=train(inject)
    except engine.ValidationInterruption:
        if not inject:
            raise
        training=None
    if training is None:
        gc.collect()
        torch.cuda.empty_cache()
        training=train(False)
    progress(root, "evaluating", cycle, step=per*cycle)
    verify_files(stage,training["state_files"])
    verify_files(stage/"checkpoint",training["checkpoint_files"])
    saved = torch.load(stage/"optimizer_state/cycle.pt", map_location="cpu",weights_only=False)
    state_check = sgd_validation.audit_state(saved,training,c,per*cycle)
    records, seal = sgd_validation._records(stage, expected_probe_identity=PROBE,
        expected_steps=range((cycle-1)*per+1,cycle*per+1))
    audit=sgd_validation.audit_records(records,labels,c,cycle)
    if inject:
        audit["replay"]=sgd_validation.audit_replay(stage,records,expected_step=per+1)
    audit.update(state=state_check,terminal_reloaded=True,source_counts_verified=True)
    atomic_json(stage/"audit.json",audit)
    return training, arrays


def measure(stage, cycle, c, model, weights, training=None, arrays=None):
    from .. import engine
    probe_c = probe_config(c)
    result = completion.measure(stage, model, ORIGINAL, probe_c, weights, cycle)
    folder=stage/"probe"/f"synthetic_for_gen_{cycle+1:02d}"
    prompts,_,_=load_pairs(ORIGINAL,"validation")
    indices=np.load(ORIGINAL/"probe_indices.npy")[:c["probe_count"]]
    prov=validate_generation(folder,weights,prompts[indices],probe_c,cycle,"probe")
    shutil.copyfile(folder/"tokens.npy",stage/"probe_tokens.npy")
    atomic_json(stage/"probe_generation.json",prov)
    if training:
        result["training"]=training
        result["training_evaluation"]=engine.evaluate(model,arrays[0],c,masks=arrays[1],loss_masks=arrays[2])
    if not cycle and c["kind"]=="full" and abs(result["test"]["loss"]-2.8880343990150554)>1e-5:
        raise RuntimeError("Pretrained control failed to reproduce")
    if c["kind"]=="smoke":
        import torch
        p,t,_=load_pairs(ORIGINAL,"test",1)
        ids,mask,loss=assemble(p,t,c["bos_token_id"])
        with torch.inference_mode():
            logits=model(input_ids=engine.tensor(ids),attention_mask=engine.tensor(mask),use_cache=False).logits
            direct=float(-torch.log_softmax(logits[0,64:128].float(),dim=-1)[torch.arange(64,device=logits.device),engine.tensor(t[0])].mean())
            shifted=float(engine.shifted_nll(logits,engine.tensor(ids),engine.tensor(loss)).sum()/64)
        if abs(direct-shifted)>1e-5:
            raise RuntimeError("Conditional first-token alignment differs")
        result["direct_nll_error"]=abs(direct-shifted)
        if not cycle:
            folder=ORIGINAL/"secondary/fineweb_edu"
            result["secondary_benchmark"]=engine.evaluate(model,np.load(folder/"tokens.npy")[:64],
                                                         c,masks=np.load(folder/"masks.npy")[:64])
            result["secondary_full_tokens"]=sum(int(np.load(ORIGINAL/"secondary"/name/"masks.npy")[:,1:].sum())
                                                for name in c["secondary_corpora"])
    atomic_json(stage/"metrics.json",result)


def dispose(root, relative):
    root=Path(root).resolve()
    directory=root / relative
    if directory.exists():
        if directory.is_symlink() or not directory.resolve().is_relative_to(root/"seed_42") and directory.parent!=root:
            raise RuntimeError("Outside disposable work area")
        import re
        if not re.fullmatch(r"(seed_42/gen_\d{2}/(checkpoint|resume|training_input|optimizer_state|probe)|synthetic_for_gen_\d{2})",relative):
            raise RuntimeError("Unknown disposable subtree")
        if directory.resolve()!=directory or not directory.resolve().is_relative_to(root):
            raise RuntimeError("Untrusted disposable path")
        shutil.rmtree(directory)


def run(root, validation=False):
    r=read_json(root/"resources.json")
    if "followup" in r:
        from .augmentation_pair import run_pair
        return run_pair(root, validation, r)
    return run_one(root, validation, r)


def run_one(root, validation, r):
    from .. import engine
    from ..pipeline import environment
    import torch
    from ..cloud.supervisor import deadline
    original_config = read_json(root/"config.json")
    if digest(original_config)!=r["configuration_sha256"] or validation!=(original_config["kind"]=="smoke"):
        raise ValueError("Deployment protocol mismatch")
    with FileLock(str(root/"worker.lock"),timeout=0):
        c=completion.arm_config(inputs(original_config), specs(original_config)[0]["id"])
        validate(c)
        cal=PROJECT/"calibration_receipt.json"
        if sha256(cal)!=CALIBRATION or read_json(cal)["selected_learning_rate"]!=.01:
            raise ValueError("Wrong historical rate")
        progress(root,"baseline",0)
        probe=completion.sgd_update_probe(ORIGINAL,c)
        p,t,_=load_pairs(ORIGINAL,"validation",c["evaluation_pairs"])
        val=assemble(p,t,c["bos_token_id"])
        prior=None
        previous=BASE
        state=None
        receipts=[]
        disposal=[]
        for i in range(c["generations"]+1):
            started=now()
            stage=root/f"seed_42/gen_{i:02d}"
            stage.mkdir(parents=True,exist_ok=True)
            checkpoint=stage/"checkpoint"
            if shutil.disk_usage(root).free<3_000_000_000 or deadline(r)-now()<90:
                raise RuntimeError("Insufficient time or disk")
            if i==0:
                model=engine.load_model(c)
                require_device(model)
                model.save_pretrained(checkpoint,safe_serialization=True)
                env=environment()
                if any(env.get(k,env["packages"].get(k))!=v for k,v in c["required_environment"].items()):
                    raise RuntimeError("Historical environment mismatch")
                atomic_json(stage/"environment.json",env)
                atomic_json(stage/"config.json",c)
                for name in ("source_bundle.json","calibration_receipt.json"):
                    shutil.copyfile(PROJECT/name,stage/name)
                training=arrays=None
            else:
                progress(root,"assembling" if is_real(c) else "generating",i)
                if r.get("stage_floor_seconds",0)>deadline(r)-now():
                    raise RuntimeError("Insufficient time for another measured stage")
                training,arrays=train_one(root,stage,c,i,previous_checkpoint,previous,state,probe,val,deadline(r))
                model=engine.load_model(c,checkpoint)
                previous=training["selected_weights_sha256"]
                state=stage/"optimizer_state/cycle.pt"
            if engine.weights_hash(model)!=previous:
                raise RuntimeError("Pretrained or reloaded terminal identity differs")
            measure(stage,i,c,model,previous,training,arrays)
            del arrays,model
            gc.collect()
            torch.cuda.empty_cache()
            atomic_json(stage/"execution.json",dict(cycle=i,run_id=root.name,launch_id=r["launch_id"],
                seconds_before_export=now()-started,rate=r["compute_hourly_usd"],elapsed_seconds=now()-r["created_at"],
                runtime=r["runtime_sha256"],configuration=r["configuration_sha256"],device=torch.cuda.get_device_name()))
            progress(root,"exporting",i)
            tic=now()
            receipt=export_stage(stage,root.name,i,prior)
            receipt["export_seconds"]=now()-tic
            prior=receipt["stage_digest"]
            if i:
                completion.verify_stage(stage,c,training["lineage"],update_probe_identity=PROBE)
            receipts.append(receipt)
            atomic_json(root/"exports.json",receipts)
            previous_checkpoint=checkpoint
            if i:
                dispose(root,f"synthetic_for_gen_{i:02d}")
                for item in ("checkpoint","optimizer_state"):
                    dispose(root,f"seed_42/gen_{i-1:02d}/"+item)
                for item in ("resume","training_input"):
                    dispose(root,f"seed_42/gen_{i:02d}/"+item)
            dispose(root,f"seed_42/gen_{i:02d}/probe")
            if i==c["generations"]:
                for item in ("checkpoint","optimizer_state"):
                    dispose(root,f"seed_42/gen_{i:02d}/"+item)
            disposal.append(dict(after_cycle=i,retained_initializer=i if i<c["generations"] else None))
        if list(root.rglob("*.safetensors")) or list(root.rglob("*.pt")):
            raise RuntimeError("Incomplete checkpoint disposal")
        import json
        result=dict(complete=True, run_id=root.name, stages=receipts, disposal=disposal, bulk_recovery=False,
                    runtime=r["runtime_sha256"],time=now(),elapsed_seconds=now()-r["created_at"],
                    configuration=r["configuration_sha256"],training_updates=c["generations"]*update_count(c),
                    extra_replay_updates=int(validation),retention=c["backup_policy"])
        publish(prefix(root.name)+"completion.json",json.dumps(result,allow_nan=False).encode())
        atomic_json(root/"completion.json",result)
        progress(root,"complete",c["generations"])
