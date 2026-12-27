"""Frozen target selection. The temporary raw shards live only until the winners are sealed."""
from __future__ import annotations

import io
import hashlib
import time
import numpy as np

from ..common import atomic_json, digest, read_json, sha256, verify_files
from ..science.continuation_grader import POLICY, frozen_grader
from ..science.selection_metrics import select, token_hash, verify_selection
from ..science.decoding import decoding_settings, SAMPLING_POLICY
from ..data import save_array

FIRST_SHARD = "b59fda27226ffa399a0ab911ce357af76222707bb804ef483ab130947756c36c"


def draw_config(c, j):
    if not 0<=j<10:
        raise ValueError("Invalid draw")
    return dict(c,generation_purpose="training" if j==0 else f"training_candidate_{j+1:02d}")


def sample(model,visible,start,end,c,provenance):
    import torch
    from .. import engine
    result=np.empty((end-start,10,64),dtype=np.int32)
    batch=c["generation_batch"]
    model.eval()
    with torch.inference_mode():
        for offset in range(start,end,batch):
            x=engine.tensor(visible[offset:min(end,offset+batch)])
            for j in range(10):
                draw=draw_config(c,j)
                with engine.generation_rng(draw,provenance["generation"],offset,provenance),engine.autocast(draw):
                    y=model.generate(input_ids=x,attention_mask=torch.ones_like(x),**provenance["decoding"])
                if y.shape!=(len(x),129) or not torch.equal(y[:,:65],x):
                    raise RuntimeError("Prompt changed or target length differs")
                result[offset-start:offset-start+len(x),j]=y[:,65:].cpu().numpy()
    return result


def shard(folder,model,visible,start,end,c,provenance):
    file=folder/f"shard_{start:07d}.npy"
    meta=file.with_suffix(".json")
    contract=digest(dict(first=start,end=end,provenance=provenance))
    if meta.exists():
        record=read_json(meta)
        if record["contract"]!=contract or record["sha256"]!=sha256(file):
            raise ValueError("Generation shard or sampling contract changed")
        tokens=np.load(file,allow_pickle=False)
    else:
        tic=time.perf_counter()
        tokens=sample(model,visible,start,end,c,provenance)
        elapsed=time.perf_counter()-tic
        save_array(file,tokens)
        record=dict(contract=contract,sha256=sha256(file),seconds=elapsed)
        atomic_json(meta,record)
    if tokens.shape!=(end-start,10,64) or tokens.dtype!=np.int32:
        raise ValueError("Incomplete candidates")
    if c["kind"]=="full" and provenance["generation"]==0 and start==0:
        data=io.BytesIO()
        np.save(data,np.ascontiguousarray(tokens[:,0]),allow_pickle=False)
        if hashlib.sha256(data.getvalue()).hexdigest()!=FIRST_SHARD:
            raise RuntimeError("First candidate shard differs from matched sampling control")
    return tokens,record


def generate(root,stage,cycle,c,model,previous,extra,real):
    from . import augmentation as aug, completion
    folder=root/f"synthetic_for_gen_{cycle:02d}"
    folder.mkdir(exist_ok=True)
    visible=completion._visible_prompt(extra,c["bos_token_id"])
    tic=time.perf_counter()
    grader,tok,reference=frozen_grader(aug.ORIGINAL,aug.BANK,c["model"],c["model_revision"])
    if c["kind"]=="full" and read_json(root/"resources.json")["accepted_grader_sha256"]!=digest(reference):
        raise RuntimeError("Runtime grader differs from GPU acceptance")
    if cycle>1 and read_json(root/"seed_42/gen_01/generation.json")["provenance"]["grader"]!=digest(reference):
        raise RuntimeError("Grader changed between cycles")
    reference_time=time.perf_counter()-tic
    n=len(visible)
    settings=decoding_settings(c)
    provenance=dict(version=3,parent_weights_sha256=previous,prompt_tokens_sha256=token_hash(visible),
        prompt_count=n,new_tokens=64,num_beams=1,repetition_penalty=1.,decoder="sampling",decoding=settings,
        seed=c["seed"],generation=cycle-1,purpose="training",sampling_policy=SAMPLING_POLICY,
        generation_batch=c["generation_batch"],generation_shard=c["generation_shard"],
        grader=digest(reference),contract=digest(c),draws=10)
    path=folder/"manifest.json"
    if path.exists():
        manifest=read_json(path)
        if manifest["provenance"]!=provenance:
            raise ValueError("Changed best-of-ten contract")
        verify_files(folder,manifest["files"])
        verify_selection(stage,manifest,n)
        return np.load(folder/"tokens.npy",allow_pickle=False)
    # Store only one cycle's temporary draws. A full cycle needs 25.6 MB.
    pool=np.empty((n,10,64),dtype=np.int32)
    parts={}
    generation_seconds=0.
    size=c["generation_shard"]
    for start in range(0,n,size):
        end=min(start+size,n)
        tokens,record=shard(folder,model,visible,start,end,c,provenance)
        pool[start:end]=tokens
        parts[str(start)]=record
        generation_seconds+=record["seconds"]
        aug.progress(root,"generating",cycle,complete_prompts=end,generated=end*10,total=n*10,
                     historical_shard_checked=cycle==1 and c["kind"]=="full")
    first=token_hash(pool[:,0])
    if cycle==1 and c["kind"]=="full" and first!=POLICY["control_first_cycle_sha256"]:
        raise RuntimeError("Cycle 1 sampling control differs")
    aug.progress(root,"grading",cycle,complete_prompts=n,generated=n*10,total=n*10)
    tic=time.perf_counter()
    winners,report=select(stage,grader,tok,extra,pool,real,c,reference)
    scoring_seconds=time.perf_counter()-tic
    save_array(folder/"tokens.npy",winners)
    meta=dict(provenance=provenance,continuation_tokens_sha256=token_hash(winners),first_draw_sha256=first,
              selection_sha256=sha256(stage/"selection.json"),candidate_shards=parts,
              files={"tokens.npy":sha256(folder/"tokens.npy")},seconds=generation_seconds,
              scoring_seconds=scoring_seconds,reference_seconds=reference_time,
              new_tokens_per_second=n*10*64/generation_seconds,generated_continuations=n*10)
    verify_selection(stage,meta,n)
    atomic_json(path,meta)
    for start in parts:
        raw=folder/f"shard_{int(start):07d}.npy"
        raw.unlink()
        raw.with_suffix(".json").unlink()
    return winners
