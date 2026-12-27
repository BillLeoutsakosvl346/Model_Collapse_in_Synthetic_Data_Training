"""Single physical charge interval for the two matched augmentation controls."""
import json
import math
import secrets
import time
from filelock import FileLock

from ..common import STATE, atomic_json, config, digest, now, read_json, sha256
from ..workflow import augmentation as aug
from ..analysis import augmentation as analysis
from ..artifacts import augmentation as results
from . import augmentation as cloud, augmentation_budget as budget, execution as ex


NAMES = (aug.REAL, aug.SAMPLED)
CERT = STATE/"acceptance"/"matched_augmentation_pair.json"


def settings(kind):
    return [config(aug.DEFINITION.parent/name/(kind+".yaml")) for name in NAMES]


def contract(runtime):
    return digest([cloud.signature(runtime,aug.DEFINITION.parent/name) for name in NAMES])


def admit(d, credit, kind, forecasts):
    # One physical ledger row, under the first allocation. The validation charge
    # counts once. The common smoke session is bounded by the smaller allowance.
    if any(d["allocations"][name].get("sequence_owner")!=aug.REAL for name in NAMES):
        raise RuntimeError("Both allocations must belong to this sequence")
    if any(x.get("allocation") in NAMES and (x["kind"]=="full" or not x.get("compute_stopped_at"))
           for x in d["launches"]):
        raise RuntimeError("Duplicate or unresolved sequence")
    durations=[]
    for name in NAMES:
        expected=forecasts[name]["padded_seconds"] if kind=="full" else 0
        durations.append(budget.admit(d,credit,kind,expected,name=name,paired=True))
    if kind=="smoke":
        duration=min(durations)
        if duration<630:
            raise RuntimeError("Insufficient time for both smoke checks")
        return duration, duration, duration
    durations=[min(cap, math.ceil(forecasts[name]["padded_seconds"]+600))
               for cap,name in zip(durations,NAMES)]
    reserves=sum(budget.limits(d,name)[1] for name in NAMES)
    if (sum(durations)*budget.GUARD_RATE/3600+reserves >
            min(credit,min(ex.task_budget(d),130.)-ex.accrued(d))):
        raise RuntimeError("Combined time, credit or cumulative budget insufficient")
    return sum(durations), *durations


def validate_pair(api, signature, runtime):
    cert=read_json(CERT,{})
    if not cert.get("accepted") or cert.get("contract")!=signature or cert.get("runtime")!=runtime:
        raise RuntimeError("Missing acceptance of this exact sequence")
    first,second=cert["ids"]
    r=ex.local_resources(first)
    cloud.check_allocation(first,r)
    if (r["kind"]!="smoke" or r["runtime_sha256"]!=runtime or r["followup"]["id"]!=second
            or r["followup"]["contract"]!=signature or not cloud.retired(api,r)
            or read_json(cloud.RUNS/first/"shutdown.json")!=cert["shutdown"]):
        raise RuntimeError("Unverified smoke session")
    forecasts={}
    for name, run_id in zip(NAMES,cert["ids"]):
        folder=cloud.RUNS/run_id
        c, _=analysis.verify(folder)
        if (c["experiment_id"]!=name or c["kind"]!="smoke" or read_json(folder/"acceptance.json")!=cert
                or sha256(folder/"completion.json")!=cert["receipts"][name]):
            raise RuntimeError("Changed smoke proof")
        forecasts[name]=analysis.forecast(folder)
    if forecasts!=cert["forecasts"]:
        raise RuntimeError("Forecast drift")
    return forecasts


def accept(r, shutdown):
    ids=[r["run_id"],r["followup"]["id"]]
    ledger=ex.ledger()
    for name in NAMES:
        budget.validation_usage(ledger,name)
    if (shutdown["allocated_seconds_upper_bound"]>budget.TEST_SECONDS
            or shutdown["estimated_upper_usd"]>budget.TEST_USD):
        raise RuntimeError("Acceptance deadline exceeded")
    cert=dict(ids=ids,accepted=True,contract=r["followup"]["contract"],runtime=r["runtime_sha256"],
              shutdown=shutdown,receipts={},forecasts={},checks={})
    for name,rid in zip(NAMES,ids):
        path=cloud.RUNS/rid
        results.fetch(path)
        record=analysis.report(path)
        if (not record["smoke"] or record["physical_updates"]!=15 or record["logical_updates"]!=14
                or read_json(path/"seed_42/gen_00/config.json")["experiment_id"]!=name):
            raise RuntimeError("Smoke trajectory mismatch")
        cert["receipts"][name]=sha256(path/"completion.json")
        cert["forecasts"][name]=record["forecast"]
        cert["checks"][name]=record
    for rid in ids:
        atomic_json(cloud.RUNS/rid/"acceptance.json",cert)
    atomic_json(CERT,cert)
    return cert


def launch(kind):
    if kind not in ("smoke","full"):
        raise ValueError("Choose smoke or full")
    with FileLock(str(STATE/"launch.lock"),timeout=0):
        if cloud.PENDING.exists():
            raise RuntimeError("Resolve the pending creation before continuing")
        first,second=settings(kind)
        for c in settings("full"):
            analysis.controls(c)
        api=cloud.Runpod()
        code,runtime=ex.source_archive()
        signature=contract(runtime)
        smoke=kind=="smoke"
        forecasts={} if smoke else validate_pair(api,signature,runtime)
        print("Checking common model, data, matched settings and budget",flush=True)
        ex.verify_start_checkpoint(first)
        admit(ex.ledger(),cloud.ready(api,first)["credit"],kind,forecasts)
        aug.inputs(second)
        bank=cloud.bundle(first)
        rid=time.strftime("%Y%m%dT%H%M%SZ",time.gmtime())+"-"+kind+"-augreal-"+secrets.token_hex(3)
        child=rid.replace("-augreal-","-augsample-")
        root=cloud.RUNS/rid
        print("Verifying private measurement storage for",rid,child,flush=True)
        storage=results.preflight(rid,arms=2)
        storage["second_round_trip"],_=results.publish(results.prefix(child)+"admission.json",
            json.dumps(dict(run_id=child,owner=rid,retention="measurements_only_v1")).encode())
        stock=cloud.ready(api,first)
        duration,one,two=admit(ex.ledger(),stock["credit"],kind,forecasts)
        root.mkdir(parents=True,exist_ok=False)
        (cloud.RUNS/child).mkdir(parents=True,exist_ok=False)
        atomic_json(root/"config.json",first)
        atomic_json(cloud.RUNS/child/"config.json",second)
        atomic_json(cloud.RUNS/child/"sequence_owner.json",dict(run_id=rid))
        atomic_json(root/"admission.json",dict(storage=storage,placement=stock,signature=signature))
        stamp=now()
        combined={"padded_seconds":sum(f["padded_seconds"] for f in forecasts.values())}
        plan=dict(id=child,config=second,config_hash=digest(second),contract=signature,
                  first_cutoff=int(stamp)+one-10,second_seconds=two-10,
                  second_min_seconds=180 if smoke else forecasts[aug.SAMPLED]["padded_seconds"],
                  second_floor_seconds=0 if smoke else forecasts[aug.SAMPLED]["seconds"]*.092)
        r=dict(created_at=stamp,launch_id=rid+"-01",run_id=rid,allocation=aug.REAL,kind=kind,
               workflow=first["workflow"],volume_id=None,storage_backend="container_only",runtime_sha256=runtime,
               remote_root=cloud.REMOTE+"/runs/"+rid,guard_hourly_usd=budget.GUARD_RATE,
               compute_hourly_usd=stock["price"]+ex.CONTAINER_HOURLY,configuration_sha256=digest(first),
               session_allowance_usd=duration*budget.GUARD_RATE/3600,absolute_deadline=int(stamp)+duration-10,
               forecast=combined,forecasts=forecasts,followup=plan,
               stage_floor_seconds=0 if smoke else forecasts[aug.REAL]["seconds"]*.092)
        print("Provisioning one temporary Pod",stock,"seconds",duration,flush=True)
        r["pod_id"]=cloud.create(api,first,r)
        try:
            atomic_json(cloud.PENDING,r)
            ex.register_resources(r)
            ex.update_ledger(r,state="provisioning",sequence_ids=[rid,child],allocations=list(NAMES))
            cloud.PENDING.unlink()
            print("Owned Pod",r["pod_id"],flush=True)
            cloud.deploy(api,first,r,code,bank)
            obs=cloud.monitor(api,first,r)
        except BaseException:
            cloud.terminate(api,r)
            raise
        if smoke:
            print("Compute retired. Checking both result chains.",flush=True)
            return accept(r,obs)
        return dict(ids=[rid,child],pod_id=r["pod_id"],forecasts=forecasts,deadline=r["absolute_deadline"],**obs)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("kind",choices=["smoke","full"])
    print(json.dumps(launch(parser.parse_args().kind),indent=2))
