"""Static, CPU-only checks for the named best-of-ten condition."""
import numpy as np
import pytest
from model_collapse.common import config, sha256, read_json
from model_collapse.workflow import augmentation as aug, completion, best_of_ten as bt
from model_collapse.science.continuation_grader import POLICY, Grader, choose, words, evaluate_row
from model_collapse.science.selection_metrics import select, verify_selection, token_hash, corpus
from model_collapse.science.decoding import sampling_seed, decoding_settings
from model_collapse.artifacts.augmentation import inventory, prefix
from model_collapse.cloud import augmentation_budget as budget


def cfg(kind="smoke"):
    return config(aug.DEFINITION.parent/aug.BEST/(kind+".yaml"))


def test_policy_counts_and_exclusions():
    c=cfg()
    assert c["candidate_selection"]==POLICY and c["train_pairs_per_cycle"]==800
    assert aug.update_count(c)==7 and aug.update_count(cfg("full"))==157
    assert aug.specs(c)==[{"id":"best10","synthetic_fraction":.5}]
    for patch in (dict(candidate_selection={**POLICY,"draws":9}),dict(answer_manifest="bad"),
                  dict(generation_decoder="greedy"),dict(extra_target_source="sampling")):
        with pytest.raises(ValueError):
            aug.validate({**c,**patch})
    with pytest.raises(ValueError):
        aug.validate(dict(config(aug.DEFINITION.parent/aug.SAMPLED/"smoke.yaml"),candidate_selection=POLICY))


def test_penalties_ties_vetoes():
    p=words("One two three four five six seven eight")
    def grade(a):
        return evaluate_row(p,a,words(a),[40,40,20])
    assert grade("one two three four")["score"]==80.
    assert grade("one two three four five six")["score"]==60.
    assert grade("one two three four five six seven eight")["veto"]==8
    assert grade("a b c d a b c d")["veto"]==4
    for a in ["X x x X","aa ........","a b c d a b c d a b c d"]:
        assert grade(a)["veto"] and grade(a)["score"]==0
    assert choose([0.]*10,[1]*10)==(0,False,True)
    assert choose([0.]*10,[1,0]+[1]*8)==(1,False,False)
    assert choose([1.,2.,2.+1e-10]+[0]*7,[0]*10)==(1,True,False)
    with pytest.raises(ValueError):
        choose([1.]*9+[float("nan")],[0]*10)


def test_sampling_matches_original_draw_and_preserves_rng(tmp_path,monkeypatch):
    import torch
    from model_collapse import engine
    c=cfg()
    monkeypatch.setattr(engine,"device",lambda:"cpu")
    v=np.arange(65*33,dtype=np.int32).reshape(33,65)
    prov=dict(parent_weights_sha256="M1",prompt_tokens_sha256=token_hash(v),generation=1,decoding=decoding_settings(c))
    seeds=[sampling_seed(bt.draw_config(c,i),1,0,prov) for i in range(10)]
    assert len(set(seeds))==10
    assert seeds[0]==sampling_seed(c,1,0,prov)
    assert sampling_seed(c,1,0,dict(prov,parent_weights_sha256="M0"))!=seeds[0]
    class Model:
        def eval(self): return self
        def generate(self,input_ids,attention_mask,**kw):
            assert input_ids.shape[1]==65 and attention_mask.all() and kw==prov["decoding"]
            return torch.cat([input_ids,torch.randint(0,9999,(len(input_ids),64))],1)
    rng=torch.get_rng_state()
    m=Model()
    control,_=engine.generate(tmp_path,1,m,v,c,"M1")
    a,_=bt.shard(tmp_path,m,v,0,32,c,prov)
    b,_=bt.shard(tmp_path,m,v,32,33,c,prov)
    assert np.array_equal(control,np.concatenate([a,b])[:,0])
    assert torch.equal(rng,torch.get_rng_state())
    assert np.array_equal(bt.shard(tmp_path,None,v,0,32,c,prov)[0],a)
    with pytest.raises(ValueError):
        bt.shard(tmp_path,None,v,0,32,c,dict(prov,generation=0))
    (tmp_path/"shard_0000000.npy").write_bytes(b"bad")
    with pytest.raises(ValueError):
        bt.shard(tmp_path,None,v,0,32,c,prov)


def test_selection_masks_and_corruption(tmp_path):
    c=cfg()
    class Tok:
        def decode_batch(self,ids,**_):
            return ["hello there more text to read" if row[0]==1 else "oo oo oo oo" for row in ids]
    g=Grader([["hello there more text to read"]*2+["other words"]],[("hello","hello there more text to read")])
    prompts=np.ones((4,64),np.int32)
    pool=np.zeros((4,10,64),np.int32)
    for i in range(3):pool[i,2*i+1]=1
    selected,r=select(tmp_path,g,Tok(),prompts,pool,prompts,dict(c,newline_token_ids=[198]),{"policy":POLICY})
    assert r["fallbacks"]==1 and np.array_equal(selected[:,0],[1,1,1,0])
    with np.load(tmp_path/"selection.npz") as x:
        assert np.array_equal(x["chosen"],[1,3,5,0])
    p,t,l=aug.combine(prompts,prompts,prompts,selected)
    x,attn,mask=aug.assemble(p,t,0)
    assert np.array_equal(x[4:,65:],selected) and mask.sum()==512 and attn.all()
    assert l.tolist()==[0]*4+[1]*4 and not mask[:,:65].any()
    meta=dict(selection_sha256=sha256(tmp_path/"selection.json"),
              continuation_tokens_sha256=token_hash(selected),first_draw_sha256=token_hash(pool[:,0]))
    verify_selection(tmp_path,meta,4)
    (tmp_path/"selection.npz").write_bytes(b"broken")
    with pytest.raises(ValueError):
        verify_selection(tmp_path,meta,4)


def test_exact_pooled_and_within_statistics():
    from model_collapse.science.metrics import diversity
    from model_collapse.workflow.smollm import probe_diagnostics
    ids=np.random.default_rng(42).integers(0,40,(200,64),dtype=np.int32)
    ids[3]=ids[0]
    ids[4]=6
    m=corpus(ids,["a b"]*len(ids),[6])
    ref={**diversity(ids),**probe_diagnostics(ids,[6])}
    for k in m.keys()&ref.keys():
        assert abs(m[k]-ref[k])<1e-10


def test_separate_lifetime_and_results_only_inventory():
    r="20261222T123456Z-full-augbest10-abcdef"
    assert prefix(r).endswith(r+"/")
    extra=inventory(1,"attempt",run_id=r)-inventory(1,"attempt")
    assert extra=={"selection.json","selection.npz","validation_sequences.json"}
    d=dict(total_budget_usd=134,setup_budget_usd=6.1,launches=[],volumes={},allocations={})
    with pytest.raises(RuntimeError):
        budget.admit(d,30,"smoke",name=aug.BEST)
    d["allocations"][aug.BEST]=dict(budget_usd=17,reserve_usd=2,validation_cap_usd=.2,
                                            validation_max_seconds=900,authorization="test")
    assert budget.admit(d,30,"smoke",name=aug.BEST)==900
    assert budget.admit(d,30,"full",76000,name=aug.BEST)==23*3600
    assert budget.admit(d,30,"full",24000,name=budget.NAME)==9*3600
    with pytest.raises(RuntimeError):
        budget.admit(d,30,"full",23*3600,name=aug.BEST)
    with pytest.raises(RuntimeError):
        budget.admit(d,6,"full",76000,name=aug.BEST)
