import pytest

from model_collapse.cloud import augmentation_pair as pair, disposable
from model_collapse.common import atomic_json, digest, read_json
from model_collapse.workflow import augmentation as aug, augmentation_pair as remote


def ledger():
    d=dict(total_budget_usd=130,setup_budget_usd=6.1,launches=[],volumes={},allocations={})
    for name,cap in zip(pair.NAMES,(6,8)):
        d["allocations"][name]=dict(budget_usd=cap,reserve_usd=2,validation_cap_usd=.2,
            validation_max_seconds=900,authorization="test",sequence_owner=aug.REAL)
    return d


def test_joint_budget():
    d=ledger()
    assert pair.admit(d,20,"smoke",{})==(900,900,900)
    f={n:dict(padded_seconds=t) for n,t in zip(pair.NAMES,(14000,24000))}
    assert pair.admit(d,20,"full",f)==(39200,14600,24600)
    with pytest.raises(RuntimeError):
        pair.admit(d,9,"full",f)
    with pytest.raises(RuntimeError):
        pair.budget.admit(d,20,"full",10000,name=aug.SAMPLED)
    d["launches"].append(dict(allocation=aug.REAL,kind="full",compute_stopped_at=100))
    with pytest.raises(RuntimeError):
        pair.admit(d,20,"full",f)


@pytest.mark.parametrize("fail",[False,True])
def test_handoff(tmp_path,monkeypatch,fail):
    a,b=pair.settings("smoke")
    root=tmp_path/"20261221T010000Z-smoke-augreal-abcdef"
    child=root.name.replace("augreal","augsample")
    atomic_json(root/"config.json",a)
    r=dict(run_id=root.name,configuration_sha256=digest(a),kind="smoke",created_at=0,
           absolute_deadline=900,session_allowance_usd=.2,guard_hourly_usd=.64,
           followup=dict(id=child,config=b,config_hash=digest(b),contract="ok",first_cutoff=700,
                         second_seconds=370,second_min_seconds=180,second_floor_seconds=0))
    events=[]
    def run(folder,validation,resources):
        src=read_json(folder/"config.json")
        assert validation and digest(src)==resources["configuration_sha256"]
        events.append(src["experiment_id"])
        atomic_json(folder/"completion.json",dict(complete=not fail,run_id=folder.name,stages=[0,1,2],
             training_updates=14,configuration=digest(src),disposal=[dict(retained_initializer=None)]))
        aug.progress(folder,"training",1,step=3)
    monkeypatch.setattr(aug,"run_one",run)
    monkeypatch.setattr(aug,"inputs",lambda c:c)
    monkeypatch.setattr(remote,"now",lambda:300)
    monkeypatch.setattr(remote,"remove_deployed_answers",lambda r:events.append("removed"))
    if fail:
        with pytest.raises(RuntimeError,match="chain"):
            remote.run_pair(root,True,r)
        assert events==[aug.REAL]
    else:
        remote.run_pair(root,True,r)
        assert events==[aug.REAL,"removed",aug.SAMPLED]
        assert read_json(root/"sequence.json")["complete"]
        assert read_json(root/"status.json")["active"]==child
        assert disposable.reason(root,r,615)=="sequence_deadline"
