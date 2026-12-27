from types import SimpleNamespace
import hashlib
import json

import numpy as np
import pytest
import torch

from model_collapse.common import digest,atomic_json,read_json
from model_collapse.science import example_utility as sci
from model_collapse.science.utility_inputs import definition,NAME,sample_docs
from model_collapse.workflow import example_utility as w
from model_collapse.cloud import example_utility as cloud
from model_collapse.artifacts import utility as store
from model_collapse.analysis import example_utility as analysis


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.table=torch.nn.Embedding(11,11)
        self.config=SimpleNamespace(bos_token_id=0,eos_token_id=0,vocab_size=49152)

    def forward(self,input_ids,attention_mask,use_cache):
        assert attention_mask.all()
        return SimpleNamespace(logits=self.table(input_ids))

    def generate(self,input_ids,attention_mask,**kw):
        assert kw["do_sample"] and kw["top_k"]==0 and kw["top_p"]==1.
        return torch.cat([input_ids,torch.randint(1,11,(len(input_ids),64))],1)


@pytest.fixture()
def data():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    x=torch.randint(1,11,(128,129))
    x[:,0]=0
    return Tiny(),x


def test_conditional_and_weights(data):
    m,x=data
    assert sci.losses(m,x).shape==(128,64)
    g=sci.gradient(m,x,omit=64)[0][0]
    direct=-m.table(x[:,64:-1]).log_softmax(-1).gather(-1,x[:,65:,None]).squeeze(-1)
    assert torch.allclose(direct,sci.losses(m,x))
    keep=torch.arange(128)!=64
    exact=torch.autograd.grad(direct[keep].sum()/(128*64),m.table.weight)[0]
    assert torch.allclose(g,exact,atol=1e-7)
    assert torch.allclose(sci.remove(sci.gradient(m,x)[0],sci.gradient(m,x[64:65])[0])[0],g,atol=1e-7)


def test_control(data):
    m,x=data
    bench=sci.Measure(m,x[:20],x)
    bench.begin(x)
    prior=m.table.weight.detach().clone()
    dup=x[64:65].repeat(2,1)
    rng=torch.get_rng_state()
    out,checks=bench.measure(x,dup,0,64,True)
    assert out[0]==out[1] and torch.equal(torch.get_rng_state(),rng)
    assert max(a[1] for a in checks)<1.e-5
    dup[1,66:]=1
    out,checks=bench.measure(x,dup,0,64,True)
    assert torch.equal(prior,m.table.weight)
    assert abs(out[0]["benefit"]-out[1]["benefit"])>1e-8
    for row in out:
        assert row["blank"]-row["filled"]==pytest.approx(row["benefit"],abs=1e-12)
    with pytest.raises(ValueError):
        bench.measure(x,dup,1,64,False)


def test_sign_zero():
    x=[torch.tensor([1.,-2.])]
    z=[torch.zeros(2)]
    g=sci.geometry(["weight"],x,x)
    assert g["prediction"]==pytest.approx(.01*5/128)
    assert sci.geometry(["weight"],x,z)["cosine"] is None
    assert sci.geometry(["weight"],x,[-x[0]])["prediction"]<0


def test_data_and_seeds(data,monkeypatch):
    monkeypatch.setattr(w.engine,"device",lambda:"cpu")
    ids=np.arange(1024+64).repeat(3)
    sample=sample_docs(ids,42,0,1024)
    assert len(set(ids[sample]))==1024
    assert not set(ids[sample])&set(ids[sample_docs(ids,42,1024,64)])
    model,x=data
    c=definition("smoke")
    rng=torch.get_rng_state()
    a,s=w.sample(model,x[:,1:65].numpy(),c,lambda n:None)
    assert torch.equal(rng,torch.get_rng_state())
    assert len(set(np.ravel(s)))==8 and a.shape==(128,2,64)
    assert np.array_equal(a,w.sample(model,x[:,1:65].numpy(),c,lambda n:None)[0])


def test_limits(monkeypatch):
    d=dict(total_budget_usd=134.,setup_budget_usd=6.10,launches=[],
           allocations={NAME:read_json(cloud.AUTH)["allocation"]})
    monkeypatch.setattr(cloud.ex,"accrued",lambda d,kind=None:5.32 if kind else 124.9)
    assert cloud.admit(d,10,"smoke")==900
    with pytest.raises(ValueError):
        cloud.admit(d,1,"smoke")
    d["launches"].append(dict(allocation=NAME,kind="smoke",compute_started_at=2,compute_stopped_at=152))
    assert cloud.admit(d,10,"full",900)==10650
    with pytest.raises(ValueError):
        cloud.admit(d,10,"full",10600)
    d["launches"].append(dict(allocation=NAME,kind="full"))
    with pytest.raises(ValueError):
        cloud.admit(d,10,"full",900)


def test_integrity(tmp_path):
    root=tmp_path/"20261225T123456Z-full-utility-aaccbb"
    root.mkdir()
    r=dict(signature="p",input_hash="i")
    data=store.encode(dict(id=root.name,signature="p",input_hash="i",kind="inputs",previous=None,payload=[1]))
    filename="000-inputs.json.gz"
    (root/filename).write_bytes(data)
    rec=dict(file=store.prefix(root.name)+filename,sha256=hashlib.sha256(data).hexdigest())
    assert store.read_shard(root,r,rec,0,"inputs",None)==[1]
    with pytest.raises(ValueError):
        store.read_shard(root,r,rec,0,"inputs","wrong")
    (root/filename).write_bytes(data+b"x")
    with pytest.raises(ValueError):
        store.read_shard(root,r,rec,0,"inputs",None)


def test_mock_workflow(data,tmp_path,monkeypatch):
    from model_collapse import pipeline
    from model_collapse.science.continuation_grader import Grader
    model,x=data
    root=tmp_path/"20261225T123456Z-smoke-utility-aabbcc"
    root.mkdir()
    c=definition("smoke")
    arr=x.numpy()
    a=dict(adapt=arr,prompts=arr[:64,1:65],background=arr[:64],reference=arr,audit=arr,
           choices=np.arange(64)%2)
    spec=dict(roles=dict(prompts=[dict(doc=str(i),offset=0) for i in range(64)]),
              arrays=dict(reference="fake"))
    r=dict(run_id=root.name,configuration_sha256=digest(c),runtime_sha256="smoke",input_hash=digest(spec),
           signature="sig",launch_id="l",absolute_deadline=1e12,kind="smoke",created_at=w.now())
    atomic_json(root/"config.json",c)
    atomic_json(root/"resources.json",r)
    atomic_json(root/"source_bundle.json",dict(runtime_sha256="smoke"))
    atomic_json(root/"manifest.json",dict(newline_token_ids=[8]))
    monkeypatch.setattr(w,"PROJECT",root)
    monkeypatch.setattr(w,"ORIGINAL",root)
    monkeypatch.setattr(w,"BASE",w.engine.weights_hash(model))
    monkeypatch.setattr(analysis,"BASE",w.BASE)
    monkeypatch.setattr(w.engine,"load_model",lambda cfg:model)
    monkeypatch.setattr(w.engine,"device",lambda:"cpu")
    monkeypatch.setattr(w,"load",lambda h:(a,spec))
    monkeypatch.setattr(w,"tokenizer_check",lambda x:None)
    monkeypatch.setattr(w,"require_device",lambda model:None)
    monkeypatch.setattr(pipeline,"environment",lambda:dict(packages=c["required_environment"]))
    monkeypatch.setattr(torch.cuda,"get_device_name",lambda:"cpu")
    monkeypatch.setattr(torch.cuda,"max_memory_allocated",lambda:0)
    tok=SimpleNamespace(decode_batch=lambda x,**kw:["words words words other different words"]*len(x))
    grader=Grader([["the text is about things","a second different document"]],[("the text","the text is about things")])
    monkeypatch.setattr(w,"frozen_grader",lambda *a:(grader,tok,{}))
    def publish(name,blob):
        (root/name.split("/")[-1]).write_bytes(blob)
        return dict(file=name,sha256=hashlib.sha256(blob).hexdigest()),blob
    monkeypatch.setattr(store,"publish",publish)
    w.run(root,True)
    proof=read_json(root/"complete.json")
    atomic_json(root/"recovery.json",dict(proof=proof))
    evidence=store.read_all(root,r)
    assert len(analysis.verify(*evidence))==64
    assert analysis.report(root,r,tmp_path/"analysis")["records"]==64
    with pytest.raises(ValueError):
        broken=json.loads(json.dumps(evidence))
        del broken[0]["fields"][0]["text"]["distinct_1"]
        analysis.verify(*broken)
    monkeypatch.setattr(store,"download",lambda name,revision:(root/name.split("/")[-1]).read_bytes())
    result=store.partial(root,r,"frozen",[a["file"] for a in proof["receipts"][:2]])
    assert result["complete"] is False and result["records"]==32
    evidence[1][0]["records"][0]["benefit"]+=1
    with pytest.raises(ValueError):
        analysis.verify(*evidence)
