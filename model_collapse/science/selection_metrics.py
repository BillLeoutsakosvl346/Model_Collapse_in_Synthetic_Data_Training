"""Candidate statistics. Pooled n-grams never cross an answer boundary."""
import hashlib
from collections import Counter

import numpy as np

from .continuation_grader import VETO, choose, words
from ..common import atomic_json, read_json, sha256


def token_hash(values):
    return hashlib.sha256(np.asarray(values,dtype="<i4").tobytes()).hexdigest()


def entropy(counts):
    p=np.asarray(counts,dtype=float)
    p=p[p>0]
    p/=p.sum()
    return float(-p @ np.log(p))


def corpus(ids,texts,newlines):
    """Collision-free counts for this model's 16-bit vocabulary, including 4-grams."""
    if ids.ndim!=2 or ids.shape[1]!=64 or ids.min()<0 or ids.max()>=65536:
        raise ValueError("Invalid 64-token corpus")
    wc=Counter()
    for a in texts:
        wc.update(words(a))
    count=sum(wc.values())
    result=dict(pairs=len(ids),tokens=ids.size,words=count,word_types=len(wc),
                word_entropy_bits=entropy(list(wc.values()))/float(np.log(2)),
                token_entropy_nats=entropy(np.bincount(ids.ravel())),
                newline_token_share=float(np.isin(ids,newlines).mean()),
                duplicate_continuation_rate=1-len(set(row.tobytes() for row in ids))/len(ids))
    g=ids.astype(np.uint64)
    for n in range(1,5):
        if n>1:
            g=(g[:,:-1]<<16) | ids[:,n-1:].astype(np.uint64)
        distinct=len(np.unique(g))/g.size
        if n<4:
            result[f"distinct_{n}"]=distinct
        else:
            result["repeated_4gram_rate"]=1-distinct
            g.sort(axis=1)
            dup=(g[:,1:]==g[:,:-1]).sum(axis=1)
            result["mean_within_repeated_4gram_rate"]=float(dup.mean()/61)
            result["fraction_outputs_with_repeated_4gram"]=float((dup>0).mean())
    result["mean_within_entropy_nats"]=float(np.mean([entropy(list(Counter(row).values())) for row in ids.tolist()]))
    return result


def describe(rows):
    scores=np.array([r["score"] for r in rows])
    return dict(count=len(rows),means={k:float(np.mean([r[k] for r in rows])) for k in rows[0] if k!="veto"},
                quantiles_0_05_25_50_75_95_100=np.quantile(scores,[0,.05,.25,.5,.75,.95,1]).tolist(),
                bins_of_ten=np.histogram(scores,bins=np.arange(0,101,10))[0].tolist(),
                vetoes=sum(bool(r["veto"]) for r in rows),
                reasons={key:sum(bool(r["veto"] & (1<<i)) for r in rows) for i,key in enumerate(VETO)},
                prompt_copy_4plus=sum(r["copy_words"]>=4 for r in rows))


def decisions(scores,veto):
    if (scores.ndim!=2 or scores.shape[1]!=10 or scores.shape!=veto.shape
            or not np.isfinite(scores).all() or (veto>15).any() or (veto<0).any()
            or np.any(scores[veto>0]!=0)):
        raise ValueError("Candidate evidence malformed")
    return np.array([choose(s,v) for s,v in zip(scores,veto)],dtype=np.int32).T


def select(stage,grader,tok,prompts,pool,real,c,reference):
    n=len(prompts)
    if pool.shape!=(n,10,64) or real.shape!=(n,64):
        raise ValueError("Candidate or real comparison dimensions differ")
    def decode(ids):
        return tok.decode_batch(ids.tolist(),skip_special_tokens=False)
    pp=decode(prompts)
    answers=decode(pool.reshape(-1,64))
    rows=[grader.score(pp[i//10],a) for i,a in enumerate(answers)]
    scores=np.array([r["score"] for r in rows]).reshape(n,10)
    veto=np.array([r["veto"] for r in rows],dtype=np.uint8).reshape(n,10)
    chosen,tie,fallback=decisions(scores,veto)
    ids=np.arange(n)
    offsets=10*ids+chosen
    best=pool[ids,chosen].copy()
    # A separate stable ranking check, including the all-veto fallback.
    for i in ids:
        eligible=[int(j) for j in range(10) if not rows[10*i+j]["veto"]]
        j=min(eligible,key=lambda j:(-round(rows[10*i+j]["score"],8),j),default=0)
        if j!=chosen[i] or not np.array_equal(pool[i,j],best[i]):
            raise RuntimeError("Winner or target placement mismatch")
    np.savez_compressed(stage/"selection.npz",scores=scores,veto=veto,chosen=chosen.astype(np.uint8),
                        fallback=fallback.astype(bool),tie=tie.astype(bool))
    examples=[]
    for i in range(min(n,4)):
        def example(j):
            return dict(draw=int(j)+1,text=answers[i*10+j],detail=rows[i*10+j])
        examples.append(dict(row=i,prompt=pp[i],first=example(0),best=example(chosen[i]),
                             lowest=example(int(scores[i].argmin()))))
    groups={"all":(pool.reshape(-1,64),answers,rows),
            "first":(pool[:,0],answers[::10],rows[::10]),
            "selected":(best,[answers[i] for i in offsets],[rows[i] for i in offsets])}
    report=dict(reference=reference,examples=examples,draw_counts=np.bincount(chosen,minlength=10).tolist(),
                ties=int(tie.sum()),fallbacks=int(fallback.sum()),fallback_fraction=float(fallback.mean()),
                scores={},corpora={},draw_tokens_sha256=[token_hash(pool[:,j]) for j in range(10)],
                selection_sha256=sha256(stage/"selection.npz"),selected_tokens_sha256=token_hash(best),
                eligible_winner_checks=n)
    if c["kind"]=="smoke":
        from .grader_check import audit_draws
        report["independently_rescored"]=audit_draws(grader,pp,answers,scores,veto,pool,best)
    for k,(tokens,strings,grades) in groups.items():
        report["scores"][k]=describe(grades)
        report["corpora"][k]=corpus(tokens,strings,c["newline_token_ids"])
    report["corpora"]["original_training_real"]=corpus(real, decode(real),c["newline_token_ids"])
    atomic_json(stage/"selection.json",report)
    return best,report


def verify_selection(stage,manifest,count):
    from .continuation_grader import POLICY
    report=read_json(stage/"selection.json")
    if (sha256(stage/"selection.json")!=manifest["selection_sha256"]
            or sha256(stage/"selection.npz")!=report["selection_sha256"]
            or report["reference"]["policy"]!=POLICY
            or report["selected_tokens_sha256"]!=manifest["continuation_tokens_sha256"]
            or report["eligible_winner_checks"]!=count
            or report["draw_tokens_sha256"][0]!=manifest["first_draw_sha256"]
            or len(report["draw_tokens_sha256"])!=10):
        raise ValueError("Scoring receipt mismatch")
    with np.load(stage/"selection.npz",allow_pickle=False) as z:
        scores,veto=z["scores"],z["veto"]
        chosen,tie,fallback=decisions(scores,veto)
        if (len(chosen)!=count or not np.array_equal(chosen,z["chosen"]) or not np.array_equal(tie,z["tie"])
                or not np.array_equal(fallback,z["fallback"]) or report["ties"]!=int(tie.sum())
                or report["fallbacks"]!=int(fallback.sum())
                or report["draw_counts"]!=np.bincount(chosen,minlength=10).tolist()):
            raise ValueError("Selected draw differs")
        for group,x in [("selected",scores[np.arange(count),chosen]),("first",scores[:,0]),("all",scores.ravel())]:
            record=report["scores"][group]
            if (record["count"]!=x.size or report["corpora"][group]["pairs"]!=x.size
                    or abs(record["means"]["score"]-float(x.mean()))>1e-8):
                raise ValueError("Scoring statistics differ")
    return report
