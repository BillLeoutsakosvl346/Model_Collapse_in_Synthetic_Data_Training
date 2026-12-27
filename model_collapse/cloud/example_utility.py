"""Admission and remote monitoring for one disposable example-level diagnostic."""
from pathlib import Path
import math
import secrets
import time

from filelock import FileLock
import paramiko

from ..common import PROJECT, STATE, now, digest, read_json, atomic_json,sha256,load_secrets
from ..science.utility_inputs import NAME, DEFINITION, definition, pack
from ..artifacts import utility as store
from ..analysis import example_utility as analysis
from . import augmentation as cloud, augmentation_budget as budget, execution as ex

CERT=STATE/"acceptance"/(NAME+".json")
AUTH=PROJECT/"docs/validation/2026-12-25_synthetic-example-utility-authorization.json"
AUTH_HASH="0185419272d8fc52e4d722c286dffb293f18546be128837917e9cfdfbdfebf36"


def admit(d,credit,kind,padded=0):
    record=read_json(AUTH)
    if (sha256(AUTH)!=AUTH_HASH or d.get("allocations",{}).get(NAME)!=record["allocation"] or
            sha256(PROJECT/record["plan"])!=record["plan_sha256"]):
        raise ValueError("Phase 1 authorization changed")
    if any(v.get("allocation")==NAME and v["kind"]!="smoke" for v in d["launches"]):
        raise ValueError("Existing main launch")
    elapsed,spent=budget.validation_usage(d,NAME)
    available=min(4-spent,credit,min(134,ex.task_budget(d))-ex.accrued(d))-2
    if not math.isfinite(available) or available<=0:
        raise ValueError("No funding")
    duration=min(10800-elapsed,available*3600/budget.GUARD_RATE)
    if kind=="smoke":
        duration=min(duration,budget.admit(d,credit,"smoke",name=NAME))
    elif kind!="full" or not math.isfinite(padded) or padded<=0 or duration<padded+300:
        raise ValueError("Padded main job and cleanup cannot fit")
    return int(duration)


def forecast(s):
    t=s["times"]
    # Measured 64 prompts including filler rows. Only the first 16 are intervened on.
    measure=sum(b["seconds"] for b in s["blocks"])*64
    generation=t["sample"]*16
    grade=t["grader_fit"]+(t["teacher"]+t["grading"])*64
    adapt=t["adapt"]*79
    ref=(t["reference0"]+t["reference1"])*8
    transfer=sum(b["export"] for b in s["blocks"])*16+t["inputs_export"]*2
    compute=measure+generation+grade+adapt+ref+transfer
    return dict(measure=measure,generation=generation,grade=grade,adapt=adapt,reference=ref,
                export=transfer,seconds=math.ceil(compute+300),padded_seconds=math.ceil(compute*1.5+600),
                estimated_usd=(compute+300)*.57/3600)


def owner(run_id):
    store.prefix(run_id)
    r=ex.local_resources(run_id)
    if (r["allocation"]!=NAME or r["workflow"]!="example_utility" or r.get("storage_backend")!="container_only"
            or r["volume_id"] is not None or r["kind"]!=store.RUN.fullmatch(run_id).group(1)):
        raise ValueError("Unexpected launch association")
    return r


def monitor(api,c,r):
    root=cloud.RUNS/r["run_id"]
    last=None
    last_ok=now()
    first=None
    detached=durable=False
    smoke=c["kind"]=="smoke"
    while now()<r["absolute_deadline"]-5:
        time.sleep(3 if smoke else 6)
        try:
            if cloud.retired(api,r):
                if not detached:
                    raise ValueError("Pod gone without detached progress")
                return cloud.record_shutdown(api,r)
            pod=api.pod(r["pod_id"])
            if pod["status"] in ("EXITED","TERMINATED"):
                if not detached:
                    raise ValueError("Premature exit")
                return cloud.terminate(api,r)
            cloud.check_pod(pod,c,r)
            obs=cloud.observe(pod,r)
        except (OSError,EOFError,paramiko.SSHException,RuntimeError) as err:
            if str(err).startswith("Remote worker failed") or now()-last_ok>95:
                raise
            continue
        st=obs["status"]
        if cloud.healthy(obs,r):
            last_ok=now()
            count=st.get("step",0)
            if first is None:
                first=count,obs["supervisor"]["time"]
            elif count>first[0] and obs["supervisor"]["time"]>first[1]:
                detached=True
            if obs["exports"] and not durable:
                store.read_shard(root,r,obs["exports"][0],0,"inputs",None)
                durable=True
        if now()-last_ok>95:
            raise RuntimeError("Supervisor or watchdog heartbeat expired")
        state=(st.get("phase"),st.get("step"),len(obs["exports"]))
        if last!=state:
            print("Observation",state,flush=True)
            last=state
        atomic_json(root/"last_observation.json",obs)
        if detached and durable and cloud.healthy(obs,r) and st.get("step",0)>0:
            atomic_json(root/"startup_verified.json",obs)
            if not smoke:
                ex.update_ledger(r,state="running",detached_verified=True)
                return dict(detached=True,status=st)
    raise RuntimeError("Remote progress deadline")


def accepted(api,signature):
    cert=read_json(CERT,{})
    if not cert.get("accepted") or cert.get("signature")!=signature:
        raise ValueError("Missing acceptance for this source and protocol")
    r=owner(cert["run_id"])
    root=cloud.RUNS/r["run_id"]
    if (r["signature"]!=signature or r["kind"]!="smoke" or not cloud.retired(api,r)
        or read_json(root/"acceptance.json")!=cert or read_json(root/"shutdown.json")!=cert["shutdown"]
        or sha256(root/"recovery.json")!=cert["results"] or not (root/"startup_verified.json").exists()):
        raise RuntimeError("Incomplete smoke verification")
    evidence=store.read_all(root,r)
    analysis.verify(*evidence)
    prediction=forecast(evidence[2])
    if prediction!=cert["forecast"]:
        raise RuntimeError("Smoke benchmark drift")
    return prediction


def launch(path,command):
    from ..workflow.example_utility import tokenizer_check
    load_secrets()
    kind={"smoke":"smoke","launch":"full"}[command]
    c=definition(kind)
    if Path(path).resolve()!=(DEFINITION/(kind+".yaml")).resolve():
        raise ValueError("Unknown configuration")
    with FileLock(str(STATE/"launch.lock"),timeout=0):
        if cloud.PENDING.exists():
            raise ValueError("Unresolved earlier creation")
        api=cloud.Runpod()
        code,runtime=ex.source_archive()
        signature=digest([runtime,definition("smoke"),definition("full"),AUTH_HASH])
        expected=accepted(api,signature) if kind=="full" else {}
        tokenizer_check(c)
        bank,identity=pack(c)
        run_id=time.strftime("%Y%m%dT%H%M%SZ",time.gmtime())+"-"+kind+"-utility-"+secrets.token_hex(3)
        root=cloud.RUNS/run_id
        admission=cloud.results.preflight(run_id,path_for_run=store.prefix)
        stock=cloud.ready(api,c)
        duration=admit(ex.ledger(),stock["credit"],kind,expected.get("padded_seconds",0))
        root.mkdir(parents=True,exist_ok=False)
        atomic_json(root/"config.json",c)
        atomic_json(root/"admission.json",dict(storage=admission,placement=stock,signature=signature))
        stamp=now()
        r=dict(created_at=stamp,launch_id=run_id+"-01",run_id=run_id,allocation=NAME,kind=kind,
            workflow=c["workflow"],volume_id=None,storage_backend="container_only",runtime_sha256=runtime,
            remote_root=cloud.REMOTE+"/runs/"+run_id,guard_hourly_usd=budget.GUARD_RATE,
            compute_hourly_usd=stock["price"]+ex.CONTAINER_HOURLY,configuration_sha256=digest(c),
            session_allowance_usd=duration*budget.GUARD_RATE/3600,absolute_deadline=int(stamp)+duration-10,
            forecast=expected,input_hash=identity,signature=signature)
        print(run_id,"creating ephemeral Pod",stock["placement"],stock["price"],duration,flush=True)
        r["pod_id"]=cloud.create(api,c,r)
        try:
            atomic_json(cloud.PENDING,r)
            ex.register_resources(r)
            ex.update_ledger(r,state="provisioning")
            cloud.PENDING.unlink()
            print("Registered",r["pod_id"],flush=True)
            cloud.deploy(api,c,r,code,bank)
            obs=monitor(api,c,r)
        except BaseException:
            cloud.terminate(api,r)
            raise
        if kind=="smoke":
            budget.validation_usage(ex.ledger(),NAME)
            if obs["allocated_seconds_upper_bound"]>duration or not (root/"startup_verified.json").exists():
                raise RuntimeError("Unverified or late smoke shutdown")
            store.fetch(root,r)
            evidence=store.read_all(root,r)
            analysis.verify(*evidence)
            cert=dict(run_id=run_id,signature=signature,accepted=True,runtime=runtime,shutdown=obs,
                      forecast=forecast(evidence[2]),results=sha256(root/"recovery.json"),summary=evidence[2])
            atomic_json(root/"acceptance.json",cert)
            atomic_json(CERT,cert)
            return cert
        return dict(run_id=run_id,pod_id=r["pod_id"],deadline=r["absolute_deadline"],forecast=expected,**obs)


def operation(command,run_id,out=None):
    load_secrets()
    r=owner(run_id)
    root=cloud.RUNS/run_id
    if command=="validate":
        return {"records":len(analysis.verify(*store.read_all(root,r)))}
    if command=="report":
        return analysis.report(root,r,out)
    api=cloud.Runpod()
    if cloud.retired(api,r):
        shutdown=cloud.record_shutdown(api,r)
        if command=="fetch":
            recovery=store.fetch(root,r,require_complete=False)
            if recovery.get("complete") is False:
                return dict(shutdown=shutdown,complete=False,records=recovery["records"])
            return dict(shutdown=shutdown,complete=True,records=len(analysis.verify(*store.read_all(root,r))))
        return {"shutdown":shutdown}
    pod=api.pod(r["pod_id"])
    if command=="cleanup" and pod["status"] in ("EXITED","TERMINATED"):
        return cloud.terminate(api,r)
    if command not in ("status","verify-detached"):
        raise ValueError("Fetch after completion. Active resources cannot be removed or resumed.")
    obs=cloud.observe(pod,r)
    return dict(healthy=cloud.healthy(obs,r),status=obs["status"],exports=len(obs["exports"]),
                deadline=r["absolute_deadline"])
