"""Independent implementation for smoke validation of every candidate before disposal."""
from __future__ import annotations

import bisect
import math
import re
import unicodedata

import numpy as np


def audit_score(ref,prompt,answer):
    def split(s):
        return re.findall(r"[^\W_]+(?:['’][^\W_]+)*",unicodedata.normalize("NFKC",s).casefold())

    def rank(series,value):
        return (bisect.bisect_left(series,value)+bisect.bisect_right(series,value))/(2*len(series))

    p,w=split(prompt),split(answer)
    seq=" "+" ".join(p)+" "
    longest=0
    for i in range(len(w)):
        for n in range(longest+1,min(12,len(w)-i)+1):
            if (" "+" ".join(w[i:i+n])+" ") not in seq:
                break
            longest=n
    phrases=[" ".join(w[k:k+4]) for k in range(len(w)-3)]
    duplicate=len(phrases)-len(set(phrases))
    flags=int(any(w[i]==w[i+1]==w[i+2]==w[i+3] for i in range(len(w)-3)))
    flags+=2*int(any(not c.isspace() and answer[i:i+8]==c*8 for i,c in enumerate(answer)))
    flags+=4*int(bool(phrases) and duplicate/len(phrases)>=.2)
    flags+=8*int(longest>=8)
    if flags:
        return 0.,flags
    pairs=list(zip(w,w[1:]))
    coverage=sum(ref.pairs[pair]>1 for pair in pairs)/max(len(pairs),1)
    q=rank(ref.diversity,len(set(w))/max(len(w),1))
    score=40*min(1.,2*rank(ref.order,coverage))+40*min(1.,4*q,4-4*q)
    if longest>=4:
        score-=10*(longest-4)
    else:
        def mass(x):
            return math.fsum(ref.weights.get(word,ref.unknown) for word in x)
        denom=math.sqrt(mass(set(p))*mass(set(w)))
        overlap=mass(set(p)&set(w))/denom if denom else 0.
        score+=20*min(1.,overlap/ref.cap)
    return max(0.,score-min(30,10*duplicate)),0


def audit_draws(grader,pp,answers,scores,veto,pool,selected):
    checks=0
    for i,p in enumerate(pp):
        eligible=[]
        for j in range(10):
            score,mask=audit_score(grader,p,answers[i*10+j])
            if abs(score-scores[i,j])>1e-10 or mask!=veto[i,j]:
                raise RuntimeError("Independent scorer disagrees")
            if not mask:
                eligible.append((-round(score,8),j))
            checks+=1
        winner=min(eligible,default=(0,0))[1]
        if not np.array_equal(pool[i,winner],selected[i]):
            raise RuntimeError("Selected token row differs from independent grade")
    return checks
