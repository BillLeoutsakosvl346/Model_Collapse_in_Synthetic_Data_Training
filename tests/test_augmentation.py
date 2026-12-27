"""Exercise the additive protocol without network calls, expensive models or private assets."""
import hashlib
import json
import time

import numpy as np
import pytest

from model_collapse.common import config, atomic_json, read_json, digest, sha256
from model_collapse.workflow import augmentation as aug, completion
from model_collapse.science.augmentation_bank import Exclusions
from model_collapse.artifacts import augmentation as exports
from model_collapse.cloud import disposable, augmentation_budget as budget, augmentation as cloud
from model_collapse.analysis.augmentation import report, controls


def test_additive_config_and_row_semantics():
    full=config(aug.DEFINITION/"full.yaml")
    assert aug.update_count(full)==157
    assert aug.update_count(config(aug.DEFINITION/"smoke.yaml"))==7
    for key,value in (("train_pairs_per_cycle",10000),("extra_manifest","b"*64),("learning_rate",.001),
                      ("network_volume_gb",60),("generation_decoder","beam"),("completion_arms",[])):
        with pytest.raises((ValueError,RuntimeError)):
            aug.validate(dict(full,**{key:value}))
    p,t,y=aug.combine(*(np.full((10000,64),i,dtype=np.int32) for i in range(1,5)))
    ids,attention,scoring=aug.assemble(p,t,0)
    assert np.all(p[:,0]==1+2*y) and np.all(t[:,0]==2+2*y)
    assert attention.all() and scoring[:,65:].all() and not scoring[:,:65].any()
    assert ids.shape==(20000,129) and scoring.sum()==1280000
    assert np.bincount(y).tolist()==[10000,10000]
    assert len(controls(full)[0])==22


def test_separation_and_reconstruction():
    def run():
        e=Exclusions()
        e.reserve(dict(id="A",text="unseen test",url="https://foo.org/a"),list(range(500)))
        e.flush()
        counters=dict(identity=0,short=0,passage=0,duplicate_prompt=0)
        data=[dict(text=str(i),id=k,source_file="test",source_row=n) for n,(i,k) in
              enumerate([(800,"A"),(427,"B"),(2000,"C"),(2111,"D"),(5000,"E")])]
        x,rows=e.select(data,lambda t:list(range(int(t),int(t)+256)),3,counters)
        assert counters["identity"]==1 and counters["passage"]==2
        assert [r[1] for r in rows]==[2,2,4] and x[:,0].tolist()==[2000,2128,5000]
        return x.tobytes()
    assert run()==run()


def test_exclusion_archive(tmp_path,monkeypatch):
    stage=tmp_path/"stage"
    for name in exports.inventory(0)|{"checkpoint/model.safetensors","optimizer_state/cycle.pt",".env"}:
        path=stage/name
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text("test")
    raw,h=exports.pack(stage,"a",0,None)
    assert exports.unpack(raw,tmp_path/"recovered","a",0,None)==h
    assert not list((tmp_path/"recovered").glob("**/*.safetensors"))
    assert not (tmp_path/"recovered"/".env").exists()
    with pytest.raises(ValueError):
        exports.unpack(raw,None,"b",0,None)
    monkeypatch.setattr(exports,"publish",lambda *a: (_ for _ in ()).throw(IOError("export failed")))
    with pytest.raises(IOError):
        exports.export_stage(stage,"20261219T010000Z-smoke-aug50-abc123",0,None)
    assert (stage/"checkpoint/model.safetensors").exists()


def test_guard_failure_paths_and_storage(tmp_path):
    r=dict(created_at=0,absolute_deadline=900,session_allowance_usd=.16,guard_hourly_usd=.64,
           launch_id="test-01",run_id="test",pod_id="abc",volume_id=None,storage_backend="container_only")
    c=config(aug.DEFINITION/"smoke.yaml")
    payload=cloud.request(c,r)
    pod=dict(payload,id="abc")
    disposable.check_guards(pod,r)
    assert payload["mounts"]=={} and "templateId" not in payload
    for patch in (dict(name="foreign"),dict(mounts={"persistent":{"size":20}}),dict(restarts={})):
        with pytest.raises(RuntimeError):
            disposable.check_guards({**pod,**patch},r)
    assert disposable.reason(tmp_path,r,530)=="bootstrap_timeout"
    atomic_json(tmp_path/"supervisor.json",dict(time=100))
    assert disposable.reason(tmp_path,r,180)=="missing_supervisor"
    atomic_json(tmp_path/"stop_request.json",dict(time=180,reason="failure"))
    assert disposable.reason(tmp_path,r,210)=="failure"
    assert disposable.reason(tmp_path,r,845)=="deadline"
    class Provider:
        def pod(self,key):
            return dict(pod,name="foreign")
        def request(self,*args):
            pytest.fail("A foreign Pod must never be deleted")
    with pytest.raises(RuntimeError):
        disposable.retire(Provider(),r)
    class Mounted(Provider):
        def pod(self,key):
            return dict(pod,mounts={"network":[{"volumeId":"foreign"}]})
    with pytest.raises(RuntimeError):
        disposable.retire(Mounted(),r)


def test_ambiguous_creation_has_pending_owner_and_no_retry(tmp_path,monkeypatch):
    path=tmp_path/"pending.json"
    monkeypatch.setattr(cloud,"PENDING",path)
    c=config(aug.DEFINITION/"smoke.yaml")
    r=dict(launch_id="test-01",run_id="test",absolute_deadline=time.time()+300)
    class Provider:
        writes=0
        def request(self,verb,endpoint,body=None):
            assert read_json(path)==r
            if verb=="POST":
                self.writes+=1
                raise IOError("lost response")
            return {"pods":[dict(name="test-01",id="new")],"pagination":{}}
    api=Provider()
    assert cloud.create(api,c,r)=="new" and api.writes==1
    with pytest.raises(RuntimeError,match="unresolved"):
        cloud.launch(None,"smoke")


def test_combined_deadlines(monkeypatch):
    d=dict(total_budget_usd=130,setup_budget_usd=6.1,launches=[],volumes={})
    assert budget.admit(d,10,"smoke")==900
    d["launches"].append(dict(launch_id="x",allocation=budget.NAME,kind="smoke",compute_started_at=10,
                              compute_hourly_usd=.58,compute_stopped_at=90,created_at=10,volume_id=None))
    assert budget.admit(d,10,"smoke")==820
    assert budget.admit(d,10,"full",23000)<=32400
    d["launches"][0]["actual_usd"]=.21
    with pytest.raises(RuntimeError):
        budget.admit(d,10,"full",23000)
    d["launches"][0]["actual_usd"]=.016
    with pytest.raises(RuntimeError):
        budget.admit(d,3,"full",23000)
    d["launches"][0]["compute_stopped_at"]=610
    with pytest.raises(RuntimeError):
        budget.admit(d,10,"smoke")


@pytest.mark.parametrize("experiment", list(aug.TAGS))
def test_two_cycle_export_replay_and_offline_report(tmp_path,monkeypatch,experiment):
    import torch
    import transformers
    from model_collapse import engine,pipeline
    from model_collapse.analysis import augmentation as analysis
    torch.set_num_threads(1)
    cfg=config(aug.DEFINITION.parent/experiment/"smoke.yaml")
    model=transformers.GPT2LMHeadModel(transformers.GPT2Config(vocab_size=17,n_positions=129,n_embd=12,
        n_layer=1,n_head=2,attn_pdrop=0.,embd_pdrop=0.,resid_pdrop=0.))
    base=tmp_path/"pretrained"
    model.save_pretrained(base)
    def load(c,checkpoint=None):
        engine.seed_all(c["seed"])
        return transformers.GPT2LMHeadModel.from_pretrained(checkpoint or base).cpu()
    monkeypatch.setattr(engine,"load_model",load)
    monkeypatch.setattr(engine,"device",lambda:"cpu")
    monkeypatch.setattr(aug,"require_device",lambda model:None)
    monkeypatch.setattr(aug,"BASE",engine.weights_hash(model))
    monkeypatch.setattr(torch.cuda,"is_available",lambda:False)
    monkeypatch.setattr(torch.cuda,"get_device_name",lambda *a:"Test")
    monkeypatch.setattr(pipeline,"environment",lambda:{**cfg["required_environment"],"packages":{}})
    monkeypatch.setattr(transformers.AutoTokenizer,"from_pretrained",lambda *a,**kw:
                        type("Tokenizer",(),{"decode":lambda self,ids:str(ids.tolist())})())
    calls=[]
    def generate(self,input_ids,**kwargs):
        assert input_ids.shape[1]==65 and kwargs["min_new_tokens"]==kwargs["max_new_tokens"]==64
        calls.append(kwargs["do_sample"])
        targets=(torch.randint_like(input_ids[:,1:],17) if kwargs["do_sample"] else (input_ids[:,1:]+3)%17)
        return torch.cat((input_ids,targets),dim=1)
    monkeypatch.setattr(transformers.GPT2LMHeadModel,"generate",generate)
    original=tmp_path/"original"
    extra=tmp_path/"extra"
    monkeypatch.setattr(aug,"ORIGINAL",original)
    monkeypatch.setattr(aug,"EXTRA",extra)
    if experiment==aug.BEST:
        from model_collapse.workflow import best_of_ten as bt
        from model_collapse.science.continuation_grader import Grader, POLICY
        tok=type("Decoder",(),{"decode_batch":lambda self,ids,**kw:[" ".join(map(str,x)) for x in ids]})()
        grader=Grader([["1 2 3 4","5 6"]],[("1","1 2 3")])
        monkeypatch.setattr(bt,"frozen_grader",lambda *a:(grader,tok,{"policy":POLICY}))
    answers=tmp_path/"answers"
    monkeypatch.setattr(aug,"ANSWERS",answers)
    monkeypatch.setattr(aug,"PROJECT",tmp_path)
    atomic_json(tmp_path/"source_bundle.json",dict(runtime_sha256="trial"))
    cal=tmp_path/"calibration_receipt.json"
    atomic_json(cal,dict(selected_learning_rate=.01))
    monkeypatch.setattr(aug,"CALIBRATION",sha256(cal))
    cfg["calibration_reference"]["receipt_sha256"]=sha256(cal)
    rng=np.random.default_rng(42)
    for name in ("validation","test","cycle_01","cycle_02"):
        d=original/name
        d.mkdir(parents=True)
        np.save(d/"prompts.npy",rng.integers(0,17,(400,64),dtype=np.int32))
        np.save(d/"targets.npy",rng.integers(0,17,(400,64),dtype=np.int32))
        np.save(d/"windows.npy",np.arange(400).reshape(-1,1))
        atomic_json(d/"manifest.json",dict(pairs=400,files={p.name:sha256(p) for p in d.iterdir()}))
        (extra/name).mkdir(parents=True)
        np.save(extra/name/"prompts.npy",rng.integers(0,17,(400,64),dtype=np.int32))
    if experiment==aug.REAL:
        files={}
        for name in ("cycle_01","cycle_02"):
            (answers/name).mkdir(parents=True)
            path=answers/name/"targets.npy"
            np.save(path,rng.integers(0,17,(400,64),dtype=np.int32))
            files[name+"/targets.npy"]=sha256(path)
        atomic_json(answers/"manifest.json",dict(files=files))
        cfg["answer_manifest"]=sha256(answers/"manifest.json")
        monkeypatch.setattr(aug,"ANSWER_HASH",cfg["answer_manifest"])
    np.save(original/"probe_indices.npy",np.arange(256))
    for name in cfg["secondary_corpora"]:
        d=original/"secondary"/name
        d.mkdir(parents=True)
        for field in ("tokens","masks"):
            np.save(d/(field+".npy"),np.ones((2,129),dtype=np.int32))
    monkeypatch.setattr(aug,"inputs",lambda c:dict(c,bos_token_id=0,newline_token_ids=[8]))
    identity=completion.sgd_update_probe(original,aug.inputs(cfg))["identity"]
    monkeypatch.setattr(aug,"PROBE",identity)
    cfg["update_probe_identity"]=identity
    root=tmp_path/"runs"/f"20261219T010000Z-smoke-{aug.TAGS[experiment]}-abc123"
    atomic_json(root/"config.json",cfg)
    atomic_json(root/"resources.json",dict(configuration_sha256=digest(cfg),created_at=time.time(),
             session_allowance_usd=.2,guard_hourly_usd=.64,runtime_sha256="trial",compute_hourly_usd=.57,launch_id="t"))
    storage={}
    def publish(name,blob):
        storage[name]=blob
        return dict(revision="test",file=name,sha256=__import__("hashlib").sha256(blob).hexdigest()),blob
    monkeypatch.setattr(exports,"publish",publish)
    monkeypatch.setattr(aug,"publish",publish)
    aug.run(root,True)
    assert calls.count(True)=={aug.SAMPLED:26,aug.BEST:260}.get(experiment,0)
    assert len(calls)=={aug.REAL:3,aug.BEST:263}.get(experiment,29)
    for i in [1,2]:
        stage=root/f"seed_42/gen_{i:02d}"
        t=read_json(stage/"training.json")
        prev=read_json(root/f"seed_42/gen_{i-1:02d}/metrics.json")["weights_sha256"]
        g=read_json(stage/"generation.json")
        assert read_json(stage/"probe_generation.json")["provenance"]["decoder"]=="greedy"
        assert t["lineage"]["initializer_weights_sha256"]==prev
        assert t["lineage"]["real_pairs"]==(800 if experiment==aug.REAL else 400)
        if experiment==aug.REAL:
            assert g["generated"] is False and t["lineage"]["generator_weights_sha256"] is None
            assert not (stage/"training_input").exists()
        else:
            assert g["provenance"]["parent_weights_sha256"]==prev
            assert g["provenance"]["decoder"]==cfg["generation_decoder"]
    assert not list(root.rglob("*.pt")) and not list(root.rglob("*.safetensors"))
    assert not list(root.rglob("shard_*.npy"))
    target=tmp_path/"retrieved"/root.name
    monkeypatch.setattr(exports,"download",lambda name,revision:storage[name])
    import huggingface_hub
    from types import SimpleNamespace
    monkeypatch.setattr(huggingface_hub.HfApi,"dataset_info",lambda *a,**k:
        SimpleNamespace(sha="test",private=True,siblings=[SimpleNamespace(rfilename=p) for p in storage]))
    assert exports.fetch(target)["complete"]
    if experiment==aug.REAL:
        for i in [1,2]:
            added=np.load(answers/f"cycle_{i:02d}/targets.npy")
            targets=np.concatenate([np.load(original/f"cycle_{i:02d}/targets.npy"),added])
            recovered=read_json(target/f"seed_42/gen_{i:02d}/training_input/manifest.json")
            assert recovered["target_content_sha256"]==hashlib.sha256(targets.tobytes()).hexdigest()
    result=report(target,tmp_path/"plots")
    assert result["physical_updates"]==15 and result["logical_updates"]==14
    assert len(list((tmp_path/"plots").glob("*.png")))>=5
    p=target/"seed_42/gen_01/source_labels.npy"
    p.write_bytes(b"corrupt")
    with pytest.raises(RuntimeError):
        analysis.verify(target)
