"""Immediate individual-example utility in fixed 128-pair SGD backgrounds."""
import copy
import math
from collections import defaultdict

import numpy as np
import torch

from . import engine
from .sgd_effects import _layer, preserve_rng

LR = .01
BATCH = 128


def losses(model, x):
    if x.ndim != 2 or x.shape[1]!=129 or (x[:,0]!=0).any():
        raise ValueError("Expected BOS plus 64+64")
    logits = model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False).logits
    mask = torch.zeros_like(x)
    mask[:,65:] = 1
    return engine.shifted_nll(logits,x,mask)[:,64:]


@torch.no_grad()
def evaluate(model, ids, micro=32):
    return torch.cat([losses(model,b).double().mean(1) for b in ids.split(micro)]).cpu().numpy()


def gradient(model, ids, *, omit=None, denominator=None):
    """The blank masks a loss term. Other terms keep exactly their old scale."""
    denom = len(ids) if denominator is None else denominator
    if not 0 < len(ids) <= denom or (omit is not None and not 0<=omit<len(ids)):
        raise ValueError("Invalid source mask or denominator")
    model.zero_grad(set_to_none=True)
    values=[]
    for j,x in enumerate(ids.split(32)):
        nll=losses(model,x)
        values.append(nll.detach().double().mean(1))
        row=nll.sum(1)
        if omit is not None and j==omit//32:
            row=row.clone()
            row[omit%32]=0
        (row.sum()/(64*denom)).backward()
    gradients=[p.grad.detach() for p in model.parameters()]
    model.zero_grad(set_to_none=True)
    return gradients,torch.cat(values).cpu().numpy()


def adapt(model, ids, callback):
    """Same order and tail handling as persistent completion training, cycle 1."""
    model.train()
    optimizer=torch.optim.SGD(model.parameters(),lr=LR,momentum=0,weight_decay=0,foreach=False,fused=False)
    order=np.random.default_rng(43).permutation(len(ids))
    history=[]
    for first in range(0,len(ids),BATCH):
        positions=order[first:first+BATCH]
        grad,values=gradient(model,ids[positions])
        for p,g in zip(model.parameters(),grad):
            p.grad=g
        if not torch.isfinite(torch.nn.utils.clip_grad_norm_(model.parameters(),float("inf"))):
            raise ValueError("Nonfinite SGD gradient")
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        history.append(float(values.mean()))
        callback(len(history))
    model.eval()
    return history


@torch.no_grad()
def geometry(names, grad, reference):
    stats=defaultdict(list)
    for name,g,h in zip(names,grad,reference,strict=True):
        x,y=g.double(),h.double()
        stats[_layer(name)].append(torch.stack([x.square().sum(),y.square().sum(),(x*y).sum()]))
    vals=torch.stack([torch.stack(xs).sum(0) for xs in stats.values()]).cpu().numpy()

    def summary(v):
        a,b,dot=map(float,v)
        norm,ref=math.sqrt(a),math.sqrt(b)
        return dict(norm=norm,reference_norm=ref,dot=dot,
                    cosine=dot/(norm*ref) if min(norm,ref)>1e-12 else None)
    if not np.isfinite(vals).all():
        raise ValueError("Nonfinite gradient statistic")
    overall=summary(vals.sum(0))
    return dict(**overall,weighted_norm=overall["norm"]/BATCH,
                nominal_displacement=LR/BATCH*overall["norm"],prediction=LR/BATCH*overall["dot"],
                layers={name:summary(v) for name,v in zip(stats,vals)})


@torch.no_grad()
def set_step(shadow, model, base, extra=None):
    # One rounded SGD step from the common checkpoint, never from a previous candidate.
    for i,(dst,p,g) in enumerate(zip(shadow.parameters(),model.parameters(),base,strict=True)):
        if extra is not None:
            g=g.add(extra[i],alpha=1/BATCH)
        dst.copy_(p).add_(g,alpha=-LR)


@torch.no_grad()
def remove(base, g):
    return [v.sub(x,alpha=1/BATCH) for v,x in zip(base,g,strict=True)]


class Measure:
    def __init__(self,model,reference,audit):
        self.model=model.eval()
        self.scratch=copy.deepcopy(model).eval().requires_grad_(False)
        self.names=[k for k,_ in model.named_parameters()]
        self.audit=audit
        self.reference,_=gradient(model,reference)
        self.start=evaluate(model,audit)

    def verify_step(self,rows,omit,expected):
        """Independent masked 4-microbatch SGD, including the unmodified denominator."""
        direct,_=gradient(self.model,rows,omit=omit)
        set_step(self.scratch,self.model,direct)
        actual=evaluate(self.scratch,self.audit)
        error=actual-expected
        return float(np.max(np.abs(error.reshape(2,-1).mean(1)))),float(np.max(np.abs(error)))

    def measure(self,background,alternatives,chosen,k,check):
        if len(background)!=128 or len(alternatives)!=2 or k<64 or k>=128 or chosen not in (0,1):
            raise ValueError("Expected a complete background and paired continuations")
        if not (torch.equal(alternatives[chosen],background[k]) and
                torch.equal(alternatives[0,:65],alternatives[1,:65])):
            raise ValueError("Prompt, slot or background changed")
        with preserve_rng():
            return self._pair(background,alternatives,chosen,k,check)

    def _pair(self,x,pair,chosen,k,check):
        base,mean=self.base
        grads,own=zip(*(gradient(self.model,z[None]) for z in pair))
        blank=remove(base,grads[chosen])
        set_step(self.scratch,self.model,blank)
        before=evaluate(self.scratch,self.audit)
        own_blank=evaluate(self.scratch,pair)
        tests=[]
        if check:
            tests.append(self.verify_step(x,k,before))
            set_step(self.scratch,self.model,blank)
            repeat=evaluate(self.scratch,self.audit)
            tests.append((float((repeat-before).mean()),float(abs(repeat-before).max())))
            set_step(self.scratch,self.model,blank,[torch.zeros_like(g) for g in grads[0]])
            zero=evaluate(self.scratch,self.audit)
            tests.append((float((zero-before).mean()),float(abs(zero-before).max())))
        out=[]
        for i,g in enumerate(grads):
            stats=geometry(self.names,g,self.reference)
            set_step(self.scratch,self.model,blank,g)
            after=evaluate(self.scratch,self.audit)
            own_after=float(evaluate(self.scratch,pair)[i])
            if check:
                filled=x.clone()
                filled[k]=pair[i]
                tests.append(self.verify_step(filled,None,after))
            benefit=before-after
            indiv=float(own[i][0])
            total=float(mean.sum()-mean[k]+indiv)
            out.append(dict(student_nll=indiv,student_ppl=math.exp(indiv),
                student_blank_nll=float(own_blank[i]),student_filled_nll=own_after,
                student_blank_ppl=math.exp(own_blank[i]),student_filled_ppl=math.exp(own_after),
                self_gain=float(own_blank[i]-own_after),weighted_loss=indiv/BATCH,loss_share=indiv/total,
                gradient=stats,blank=float(before.mean()),filled=float(after.mean()),start=float(self.start.mean()),
                blank_ppl=math.exp(before.mean()),filled_ppl=math.exp(after.mean()),start_ppl=math.exp(self.start.mean()),
                benefit=float(benefit.mean()),se=float(benefit.std(ddof=1)/math.sqrt(len(benefit))),
                audit_gain=benefit.tolist(),audit_blank=before.tolist()))
        if torch.equal(pair[0],pair[1]):
            tests.append((out[0]["benefit"]-out[1]["benefit"],float(np.max(np.abs(
                np.subtract(out[0]["audit_gain"],out[1]["audit_gain"]))))))
        return out,tests

    def begin(self,background):
        self.base=gradient(self.model,background)
