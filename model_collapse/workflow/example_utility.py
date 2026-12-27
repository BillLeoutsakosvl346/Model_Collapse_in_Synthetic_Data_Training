"""Two fixed checkpoints, one independent slot intervention per sampled answer."""
from collections import Counter
import gc
import json
import math
from pathlib import Path
import re

import numpy as np
import torch

from ..common import PROJECT, read_json, now, digest, sha256
from ..artifacts import utility as store
from ..completion_data import assemble
from ..science import engine
from ..science.decoding import decoding_settings, sampling_seed
from ..science.continuation_grader import frozen_grader, words, VETO
from ..science.example_utility import Measure, adapt, evaluate
from ..science.selection_metrics import corpus, token_hash
from ..science.utility_inputs import load, ORIGINAL
from .augmentation import progress, require_device, BASE


def tokenizer_check(c):
    from huggingface_hub import hf_hub_download
    for name in ("model","teacher"):
        file=hf_hub_download(c[name],"tokenizer.json",revision=c[name+"_revision"])
        if sha256(file)!=c["tokenizer_sha256"]:
            raise ValueError("Tokenizer mismatch")


def sample(model, prompts, c, tell):
    visible=np.column_stack([np.zeros(len(prompts),dtype=np.int32),prompts])
    provenance=dict(parent_weights_sha256=BASE,prompt_tokens_sha256=token_hash(visible))
    out=np.empty((len(prompts),2,64),dtype=np.int32)
    seeds=[]
    model.eval()
    with torch.inference_mode():
        for j in range(0,len(prompts),32):
            x=engine.tensor(visible[j:j+32])
            batch_seeds=[]
            for draw in range(2):
                spec=dict(c,generation_purpose=f"example_utility_{draw}")
                batch_seeds.append(sampling_seed(spec,0,j,provenance))
                with engine.generation_rng(spec,0,j,provenance):
                    y=model.generate(input_ids=x,attention_mask=torch.ones_like(x),**decoding_settings(c))
                if y.shape!=(len(x),129) or not torch.equal(y[:,:65],x):
                    raise ValueError("Generation invariant failed")
                out[j:j+32,draw]=y[:,65:].cpu().numpy()
            seeds.append(batch_seeds)
            tell(j+len(x))
    return out,seeds


def text_fields(grader,prompt,answer,tokens,newlines):
    w=words(answer)
    lengths=[len(words(s)) for s in re.split(r"[.?!]+(?:\s+|$)",answer) if words(s)]
    grade=grader.score(prompt,answer)
    return dict(**grade,**{k:v for k,v in corpus(tokens[None],[answer],newlines).items() if k not in grade},
                veto_flags=[label for bit,label in enumerate(VETO) if grade["veto"] & (1<<bit)],
                mean_word_chars=float(np.mean(list(map(len,w)))) if w else None,
                sentence_lengths=lengths,mean_sentence_words=float(np.mean(lengths)) if lengths else None,
                starts_at_window=True,unterminated_end=not bool(re.search(r"[.!?]\s*$",answer)))


def run(root, validation=False):
    from ..pipeline import environment
    root=Path(root)
    c=read_json(root/"config.json")
    r=read_json(root/"resources.json")
    if (digest(c)!=r["configuration_sha256"] or validation!=(c["kind"]=="smoke")
            or read_json(PROJECT/"source_bundle.json")["runtime_sha256"]!=r["runtime_sha256"]):
        raise ValueError("Deployment identity mismatch")
    times={}
    def tell(phase,epoch=0,step=0,**more):
        if now()>r["absolute_deadline"]-75:
            raise TimeoutError("Reached shutdown margin")
        progress(root,phase,epoch,step=step,**more)
    tell("loading")
    env=environment()
    if any(env.get(k,env["packages"].get(k))!=v for k,v in c["required_environment"].items()):
        raise RuntimeError("Unexpected environment")
    a,spec=load(r["input_hash"])
    tokenizer_check(c)
    model=engine.load_model(c)
    require_device(model)
    if engine.weights_hash(model)!=BASE:
        raise ValueError("Historical M0 mismatch")
    n=c["prompts"]
    t=now()
    y,seeds=sample(model,a["prompts"],c,lambda count:tell("sampling",generated=count*2))
    times["sample"]=now()-t
    pairs=assemble(a["prompts"].repeat(2,axis=0),y.reshape(-1,64),0)[0].reshape(-1,2,129)
    tell("teacher")
    other=engine.load_model(dict(c,model=c["teacher"],model_revision=c["teacher_revision"])).eval()
    require_device(other)
    if any((m.config.vocab_size,m.config.bos_token_id,m.config.eos_token_id)!=(49152,0,0) for m in (model,other)):
        raise ValueError("Model vocabulary changed")
    t=now()
    teacher=evaluate(other,engine.tensor(pairs[:n].reshape(-1,129)),micro=8)
    times["teacher"]=now()-t
    del other
    gc.collect()
    torch.cuda.empty_cache()
    tell("grading")
    t=now()
    grader,tok,grader_info=frozen_grader(ORIGINAL,c["original_bank"],c["model"],c["model_revision"])
    times["grader_fit"]=now()-t
    t=now()
    newlines=read_json(ORIGINAL/"manifest.json")["newline_token_ids"]
    prompts=tok.decode_batch(a["prompts"][:n].tolist(),skip_special_tokens=False)
    answers=tok.decode_batch(y[:n].reshape(-1,64).tolist(),skip_special_tokens=False)
    hashes=[token_hash(v) for v in y[:n].reshape(-1,64)]
    dup=Counter(hashes)
    fields=[]
    for j,answer in enumerate(answers):
        i,b=divmod(j,2)
        source=spec["roles"]["prompts"][i]
        fields.append(dict(candidate=j,sibling=j^1,prompt=i,draw=b,document=source["doc"],offset=source["offset"],
            split="smoke" if validation else ("explore" if i<512 else "confirm"),
            draw_seed=str(seeds[i//32][b]),batch_row=i%32,generator=BASE,scored_tokens=64,
            prompt_hash=token_hash(a["prompts"][i]),target_hash=hashes[j],duplicate_count=dup[hashes[j]]-1,
            teacher_nll=float(teacher[j]),teacher_ppl=math.exp(teacher[j]),teacher_mean_logp=-float(teacher[j]),
            text=text_fields(grader,prompts[i],answer,y[i,b],newlines)))
    times["grading"]=now()-t
    inputs=dict(config=c,selections=spec,fields=fields,environment=env,grader=grader_info,
                generation_seeds=seeds,choices=a["choices"].tolist(),pooled=corpus(y[:n].reshape(-1,64),answers,newlines),
                pair_hash=token_hash(pairs),mask_hash=token_hash(np.arange(129)>=65),
                runtime=r["runtime_sha256"],device=torch.cuda.get_device_name(),attempt=r["launch_id"])
    receipts=[]
    t=now()
    store.send(root,r,receipts,"inputs",inputs)
    times["inputs_export"]=now()-t
    audit=engine.tensor(a["audit"])
    reference=engine.tensor(a["reference"])
    selected=pairs[np.arange(len(pairs)),a["choices"]]
    history=[]
    metrics=[]
    tests=[]
    done=0
    checkpoints=[]
    for epoch in range(2):
        if epoch:
            t=now()
            history=adapt(model,engine.tensor(a["adapt"]),lambda step:tell("adapting",1,done,updates=step))
            times["adapt"]=now()-t
            anchor_mean=float(np.average(history,weights=[128] if validation else [128]*78+[16]))
            if len(history)!=(1 if validation else 79) or (not validation and
                    max(abs(history[0]-2.9547397326678038),abs(anchor_mean-2.8977427623942495))>1.e-5):
                raise ValueError("Real cycle 1 differs from historical SGD losses")
        h=engine.weights_hash(model)
        if epoch and h==BASE:
            raise ValueError("Adaptation did not move weights")
        checkpoints.append(h)
        tell("reference",epoch,done)
        t=now()
        bench=Measure(model,reference,audit)
        times[f"reference{epoch}"]=now()-t
        for start in range(0,n,64):
            block=start//64
            bg=np.concatenate((a["background"][start:start+64],selected[start:start+64]))
            bg_gpu=engine.tensor(bg)
            bench.begin(bg_gpu)
            records=[]
            checks=[]
            t=now()
            for i in range(start,min(n,start+64)):
                k=64+i-start
                chosen=int(a["choices"][i])
                if i==0:
                    same=bg_gpu[k:k+1].repeat(2,1)
                    _,duplicate=bench.measure(bg_gpu,same,chosen,k,False)
                    checks.extend(duplicate)
                pair,control=bench.measure(bg_gpu,engine.tensor(pairs[i]),chosen,k,i==start)
                checks.extend(control)
                for b,item in enumerate(pair):
                    item.update(candidate=i*2+b,slot=k,block=block,checkpoint=epoch,weights=h,
                                teacher_advantage=item["student_nll"]-fields[2*i+b]["teacher_nll"],
                                versus_sibling=item["benefit"]-pair[1-b]["benefit"])
                records.extend(pair)
                done+=2
                if i%4==0 or i==n-1:
                    tell("measuring",epoch,done,block=block)
            elapsed=now()-t
            if max(abs(x) for x,_ in checks)>1e-6 or max(v for _,v in checks)>1e-5:
                raise RuntimeError("Independent direct SGD check failed")
            tests.extend(checks)
            gains=[x["benefit"] for x in records]
            exemplars={start,start+int(np.argmax(gains))//2,start+int(np.argmin(gains))//2}
            examples=[dict(prompt_id=i,prompt=prompts[i],answers=answers[2*i:2*i+2]) for i in sorted(exemplars)]
            t=now()
            store.send(root,r,receipts,"block",dict(checkpoint=epoch,weights=h,block=block,
                background_hash=token_hash(bg),checks=checks,seconds=elapsed,records=records,examples=examples,
                audit_start=bench.start.tolist()))
            metrics.append(dict(seconds=elapsed,export=now()-t,records=len(records),
                                median_abs_gain=float(np.median(np.abs(gains)))))
        del bench
        if engine.weights_hash(model)!=h:
            raise ValueError("A diagnostic mutated the checkpoint")
    floor=max(1e-8,2*max(abs(v) for v,_ in tests))
    if done!=4*n or not np.isfinite(history).all():
        raise ValueError("Incomplete diagnostic")
    summary=dict(records=done,checkpoints=checkpoints,history=history,floor=floor,times=times,
        elapsed=now()-r["created_at"],peak_gb=torch.cuda.max_memory_allocated()/1e9,blocks=metrics,
        anchor_mean=anchor_mean,control_worst_doc=max(v for _,v in tests))
    store.send(root,r,receipts,"summary",summary)
    proof=dict(id=root.name,signature=r["signature"],receipts=receipts)
    store.publish(store.prefix(root.name)+"complete.json",json.dumps(proof,allow_nan=False).encode())
    progress(root,"complete",1,step=done,state="complete")
