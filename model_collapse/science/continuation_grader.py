"""Frozen text-only continuation grader from the 100-prompt pilot.

The reference is original training text. Gold continuations for the additional
prompts and held-out examples are deliberately absent from this interface.
"""
from __future__ import annotations

import hashlib
import itertools
import math
import re
import unicodedata
from collections import Counter
from functools import lru_cache

import numpy as np

from ..common import digest, sha256

EXPERIMENT = "smollm2_sgd_best_of_ten_augmentation"
POLICY = {
    "rule": "fineweb_word_pairs_pilot_v2", "draws": 10, "score_precision": 8,
    "reference_chunks": list(range(1, 9)), "calibration_chunk": 9,
    "first_draw": "training", "other_draws": "training_candidate_02_to_10",
    "tie_break": "earliest_eligible", "all_vetoed": "first_draw_logged",
    "tokenizer_sha256": "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c",
    "control_first_cycle_sha256": "6539949710212ccc01830a7e987068c03c1fcacfd050c61cc2dd75bb36c135f9"
}
WORD = re.compile(r"[^\W_]+(?:['’][^\W_]+)*")
CHAR_RUN = re.compile(r"(\S)\1{7,}")
VETO = ("word_loop", "character_loop", "repeated_phrases", "prompt_echo")


def words(text):
    return WORD.findall(unicodedata.normalize("NFKC", text).casefold())


def grams(seq, n):
    return zip(*(seq[i:] for i in range(n)))


def percentile(ref, x):
    return (int(ref.searchsorted(x, "left")) + int(ref.searchsorted(x, "right"))) / (2 * len(ref))


def evaluate_row(p, text, w, components):
    """Use integer counts at the inclusive 20% boundary to avoid rounding down."""
    count = max(0, len(w)-3)
    duplicates = count - len(set(grams(w, 4)))
    repeated = 1 - (count-duplicates)/count if count else 0.
    span = 0
    for k in range(4, min(12, len(w), len(p))+1):
        if set(grams(p,k)).isdisjoint(grams(w,k)):
            break
        span = k
    loop = any(sum(1 for _ in group) >= 4 for _,group in itertools.groupby(w))
    flags = (loop, bool(CHAR_RUN.search(text)), count>0 and 5*duplicates>=count, span >= 8)
    veto = sum(1 << i for i,v in enumerate(flags) if v)
    order, lexical, topic = components
    copy_loss = topic + 10*(span-4) if span >= 4 else 0.
    repeat_loss = min(30, 10*duplicates)
    score = 0. if veto else max(0., order+lexical+topic-copy_loss-repeat_loss)
    return dict(score=score, order=order, diversity=lexical, topic=topic,
                copy_penalty=copy_loss, repeat_penalty=repeat_loss, veto=veto,
                words=len(w), unique_fraction=len(set(w))/max(1,len(w)), copy_words=span,
                repeated_word_4gram_rate=repeated)


def choose(scores, veto):
    """Only non-vetoed candidates compete, including eligible zero scores."""
    if len(scores)!=10 or len(veto)!=10 or not all(math.isfinite(s) and 0<=s<=100 for s in scores):
        raise ValueError("Expected ten finite grades")
    valid=[j for j,v in enumerate(veto) if not v]
    if not valid:
        return 0, False, True
    grades=[round(float(s),8) for s in scores]
    peak=max(grades[j] for j in valid)
    winners=[j for j in valid if grades[j]==peak]
    return winners[0], len(winners)>1, False


class Grader:
    def __init__(self, chunks, calibration):
        self.pairs=Counter()
        df=Counter()
        n=0
        for chunk in chunks:
            for a in chunk:
                w=words(a)
                self.pairs.update(grams(w,2))
                df.update(set(w))
                n+=1
        self.weights={k: math.log((n+1)/(1+v))**2 for k,v in df.items()}
        self.unknown=math.log(n+1)**2
        order, diversity, overlap=[],[],[]
        for prompt, answer in calibration:
            p,w=words(prompt),words(answer)
            order.append(self.coverage(w))
            diversity.append(len(set(w))/max(len(w),1))
            overlap.append(self.overlap(p,w))
        self.order=np.sort(order)
        self.diversity=np.sort(diversity)
        self.cap=float(np.median(overlap))
        if not self.cap>0:
            raise ValueError("Empty calibration overlap")
        self.fit=dict(reference_rows=n, calibration_rows=len(order), cap=self.cap,
                      order_median=float(np.median(order)), diversity_median=float(np.median(diversity)),
                      calibration_hash=digest([order,diversity,overlap]))

    def coverage(self,w):
        return sum(self.pairs[g]>=2 for g in grams(w,2))/max(1,len(w)-1)

    def overlap(self,p,w):
        u,v=set(p),set(w)
        def norm(seq):
            return math.fsum(self.weights.get(k,self.unknown) for k in seq)
        denom=math.sqrt(norm(u)*norm(v))
        return norm(u&v)/denom if denom else 0.

    def score(self,prompt,answer):
        p,w=words(prompt),words(answer)
        q=percentile(self.diversity,len(set(w))/max(len(w),1))
        points=(40*min(1.,2*percentile(self.order,self.coverage(w))),
                40*min(1.,4*q,4*(1-q)),20*min(1.,self.overlap(p,w)/self.cap))
        return evaluate_row(p,answer,w,points)


@lru_cache(maxsize=1)
def frozen_grader(bank, bank_hash, model, revision):
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer
    from ..common import read_json
    file=hf_hub_download(model,"tokenizer.json",revision=revision)
    if sha256(file)!=POLICY["tokenizer_sha256"] or sha256(bank/"manifest.json")!=bank_hash:
        raise ValueError("Scorer reference or tokenizer changed")
    tok=Tokenizer.from_file(file)
    meta=read_json(bank/"manifest.json")["collections"]
    inputs={}
    def decode(i,name="targets.npy"):
        cycle=f"cycle_{i:02d}"
        path=bank/cycle/name
        inputs[f"{cycle}/{name}"]=h=sha256(path)
        if h!=meta[cycle]["files"][name]:
            raise ValueError("Invalid training reference")
        values=np.load(path,allow_pickle=False)
        if values.shape!=(10000,64):
            raise ValueError("Incorrect calibration shape")
        return tok.decode_batch(values.tolist(),skip_special_tokens=False)
    grader=Grader((decode(i) for i in range(1,9)),zip(decode(9,"prompts.npy"),decode(9)))
    identity=dict(policy=POLICY,inputs=inputs,bank=bank_hash,fit=grader.fit,
                  code=hashlib.sha256(open_source()).hexdigest(),unicode=unicodedata.unidata_version)
    return grader,tok,identity


def open_source():
    from pathlib import Path
    return Path(__file__).read_bytes().replace(b"\r\n",b"\n")
