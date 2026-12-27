"""Bounded, container-only deployment of the one additional-data condition."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import secrets
import shlex
import tarfile
import time
from pathlib import Path

import paramiko
from filelock import FileLock
from huggingface_hub import get_token

from ..common import PROJECT, STATE, config, digest, atomic_json, read_json, now, sha256, verify_files
from ..artifacts import augmentation as results
from ..workflow import augmentation as aug
from . import execution as ex, disposable, augmentation_budget as budget
from .ownership import OWNER_FIELDS
from .runpod import Runpod

KEY = STATE/"runpod_ed25519"
CERT = STATE/"acceptance"/(budget.NAME+".json")
PENDING = STATE/"registry"/(budget.NAME+"-pending.json")
REMOTE = "/opt/iib"
RUNS = PROJECT/"runs"


def bank_folders(c):
    return (aug.ORIGINAL, aug.EXTRA, aug.ANSWERS) if aug.is_real(c) else (aug.ORIGINAL, aug.EXTRA)


def bundle(c, *, directory=None):
    aug.inputs(c)
    if sha256(aug.CAL_FILE)!=aug.CALIBRATION:
        raise RuntimeError("Historical learning-rate receipt is missing")
    verify_files(aug.CAL_FILE.parent,read_json(aug.CAL_FILE)["files"])
    path=(directory or STATE)/("aug-input-"+digest([aug.BANK,c["extra_manifest"],c.get("answer_manifest"),aug.CALIBRATION])+".tar.gz")
    temp=path.with_suffix(".tmp")
    with tarfile.open(temp,"w:gz",compresslevel=2) as tar:
        for folder in bank_folders(c):
            for rel in ["manifest.json",*read_json(folder/"manifest.json")["files"]]:
                src=folder/rel
                if not src.is_file() or src.is_symlink() or not src.resolve().is_relative_to(folder):
                    raise ValueError("Invalid bank input")
                tar.add(src,arcname=src.relative_to(PROJECT).as_posix(),recursive=False)
        tar.add(aug.CAL_FILE,arcname="calibration_receipt.json",recursive=False)
    temp.replace(path)
    return path


def ready(api,c):
    status=api.account()
    if status["currentSpendPerHr"] or status["isAutoPayEnabled"] or status["enableBackupPayments"]:
        raise RuntimeError("Account state changed before launch")
    if api.request("GET","/pods?limit=100")["pods"] or api.request("GET","/network-volumes?limit=100")["networkVolumes"]:
        raise RuntimeError("Unexpected running or retained resources")
    if not KEY.exists() or KEY.with_suffix(".pub").read_text().strip() not in api.request("GET","/account/ssh-keys")["keys"]:
        raise RuntimeError("Expected registered SSH key not found")
    catalog=api.request("GET","/catalog/gpus?include=AVAILABILITY&product=POD&cloud=SECURE&count=1&cudaVersions=13.2")
    gpu=next(x for x in catalog["gpus"] if x["id"]==c["required_gpu"])
    places=[x for x in gpu["dataCenters"] if x["id"]==c["required_data_center"] and x["availability"] in ("HIGH","MEDIUM","LOW")]
    if not places or not gpu["secure"] or gpu["price"]["secure"]!=.57:
        raise RuntimeError("Required hardware unavailable or price changed")
    return {"credit":status["clientBalance"],"gpu":gpu["id"],"placement":places[0],"price":.57,"time":now()}


def request(c,r):
    expiry=dt.datetime.fromtimestamp(r["absolute_deadline"],dt.timezone.utc).isoformat().replace("+00:00","Z")
    return dict(name=r["launch_id"],cloud="SECURE",image=c["required_image"],disk=c["container_disk_gb"],
        gpu={"id":c["required_gpu"],"count":1,"allowedCudaVersions":[c["required_host_cuda_version"]]},
        dataCenterIds=[c["required_data_center"]],ports=["22/tcp"],mounts={},startSsh=True,startJupyter=False,
        restarts={"policy":"NEVER","terminateOnExit":True},stopAt=expiry)


def check_pod(pod,c,r):
    disposable.check_guards(pod,r)
    if (pod["gpu"]["id"]!=c["required_gpu"] or pod["gpu"]["count"]!=1 or pod["cloud"]!="SECURE"
            or pod["cost"]>.57 or pod["image"]!=c["required_image"] or pod["disk"]!=c["container_disk_gb"]
            or pod["dataCenterId"]!=c["required_data_center"] or pod["cudaVersion"]!=c["required_host_cuda_version"]):
        raise RuntimeError("Runpod readback differs from accepted placement")


def create(api,c,r):
    atomic_json(PENDING,r)
    try:
        pod=api.request("POST","/pods",request(c,r))
        return pod["id"]
    except Exception as err:
        # Never retry a creation POST with ambiguous delivery.
        if any(f": HTTP {code}:" in str(err) for code in (400,401,403,422)):
            PENDING.unlink()
            raise
        until=min(now()+120,r["absolute_deadline"])
        while now()<until:
            try:
                listing=api.request("GET","/pods?limit=100")
                matches=[p for p in listing["pods"] if p["name"]==r["launch_id"]]
                if len(matches)==1 and not listing["pagination"].get("hasNextPage"):
                    return matches[0]["id"]
            except (OSError,RuntimeError):
                pass
            time.sleep(4)
        raise


def retired(api,r):
    try:
        pod=api.pod(r["pod_id"])
    except RuntimeError as err:
        if ": HTTP 404:" not in str(err):
            raise
        listing=api.request("GET","/pods?limit=100")
        if listing["pagination"].get("hasNextPage") or any(x["id"]==r["pod_id"] for x in listing["pods"]):
            return False
        return True
    if not disposable.owned(pod,r):
        raise RuntimeError("Owner changed")
    return False


def record_shutdown(api,r):
    path=RUNS/r["run_id"]/"shutdown.json"
    if path.exists():
        return read_json(path)
    if not retired(api,r):
        raise RuntimeError("Provider deletion is unverified")
    stamp=now()
    # The Pod may have disappeared while the laptop was asleep.
    stop=stamp
    receipt=dict(verified_absent_at=stamp,compute_stop_upper_bound=stop,
        allocated_seconds_upper_bound=stop-r["created_at"],pod_id=r["pod_id"],volume_id=None,
        estimated_upper_usd=budget.GUARD_RATE*(stop-r["created_at"])/3600)
    try:
        days=max(2,int((stamp-r["created_at"])/86400)+2)
        billing=api.request("GET",f"/billing/pods?lastN={days}&bucketSize=day&limit=100")
        rows=billing["records"]
        meta=billing.get("metadata",{})
        start=dt.datetime.fromisoformat(meta["query"]["startTime"].replace("Z","+00:00")).timestamp()
        if (start>r["created_at"] or len(rows)>=100 or billing.get("pagination",{}).get("hasNextPage")
                or len(rows)!=meta["recordCount"]):
            raise RuntimeError("Incomplete billing period")
        charges=sum(x["totalAmount"] for x in rows if x["podId"]==r["pod_id"])
        seconds=sum(x.get("timeBilledMs",0) for x in rows if x["podId"]==r["pod_id"])/1000
        receipt["provider_observed_seconds"]=seconds
        if charges>0:
            receipt["provider_observed_usd"]=charges
        if charges>0 and seconds>0 and r["kind"]=="full" and stamp>r["absolute_deadline"]:
            stop=r["created_at"]+seconds
            receipt.update(compute_stop_upper_bound=None,allocated_seconds_upper_bound=None,
                estimated_upper_usd=None,interval_source="provider_billed_seconds")
    except Exception:
        receipt["billing_provisional"]=True
    ex.update_ledger(r,stopped_at=stop,state="deleted",provider_shutdown_verified=True,
                     actual_usd=receipt.get("provider_observed_usd",0),estimated_usd=receipt["estimated_upper_usd"])
    atomic_json(path,receipt)
    return receipt


def terminate(api,r):
    until=now()+3600
    while now()<until:
        try:
            if retired(api,r):
                return record_shutdown(api,r)
            disposable.retire(api,r)
        except (RuntimeError,OSError) as exc:
            if "owner" in str(exc).lower() or "mismatched" in str(exc):
                raise
        time.sleep(4)
    raise RuntimeError("Could not verify provider deletion within retry window")


def check_allocation(run_id, r):
    tag = results.RUN.fullmatch(run_id).group(2)
    if (r["run_id"] != run_id or aug.TAGS.get(r.get("allocation")) != tag
            or r.get("storage_backend") != "container_only" or r["volume_id"] is not None):
        raise RuntimeError("Wrong launch allocation")


def external_check(run_id):
    """Optional independent off-Pod verifier. No shutdown relies on this computer."""
    results.prefix(run_id)
    api=Runpod()
    r=ex.local_resources(run_id)
    check_allocation(run_id, r)
    while True:
        try:
            if retired(api,r):
                return record_shutdown(api,r)
            pod=api.pod(r["pod_id"])
            if pod["status"] in ("TERMINATED","EXITED") or now()>=r["absolute_deadline"]:
                if now()<=r["absolute_deadline"]+3600:
                    return terminate(api,r)
                raise RuntimeError("Automatic verification window expired")
        except (RuntimeError,OSError) as exc:
            if now()>=r["absolute_deadline"]+3600 or "owner" in str(exc).lower():
                raise
        time.sleep(60)


def ssh_ready(api,c,r):
    cutoff=min(r["created_at"]+300,r["absolute_deadline"]-290)
    while now()<cutoff:
        pod=api.pod(r["pod_id"])
        if pod["status"]=="RUNNING" and pod.get("ssh",{}).get("direct"):
            check_pod(pod,c,r)
            try:
                return ex.ssh_connect(pod,KEY)
            except (paramiko.SSHException,OSError):
                pass
        time.sleep(4)
    raise RuntimeError("GPU startup time limit reached")


def detach(client,cmd,log):
    work="cd "+REMOTE+" && umask 077 && "
    ex.command(client,work+"sh -c "+shlex.quote("setsid sh -ec "+shlex.quote(cmd)+
                     " </dev/null >"+REMOTE+"/"+log+" 2>&1 &"),timeout=20)


def deploy(api,c,r,archive,bank):
    rr=r["remote_root"]
    with ssh_ready(api,c,r) as client, client.open_sftp() as sftp:
        print("Placement, storage and provider cutoff verified. Deploying watchdog.",flush=True)
        sftp.get_channel().settimeout(90)
        ex.command(client,"umask 077; mkdir -p "+rr+" && test ! -e /opt/iib/source_bundle.json")
        sftp.put(str(archive),"/opt/iib/code.tar.gz")
        verify=("import json,pathlib,hashlib,shutil; m=json.load(open('source_bundle.json')); "
                "assert m['runtime_sha256']=="+repr(r["runtime_sha256"])+"; "
                "assert all(hashlib.sha256(pathlib.Path(k).read_bytes()).hexdigest()==v for k,v in m['files'].items()); "
                "assert shutil.disk_usage('.').free>=7000000000")
        ex.command(client,"cd /opt/iib && tar xzf code.tar.gz && python3 -c "+shlex.quote(verify))
        for name,value in (("config",c),("resources",r),("owner",{k:r[k] for k in OWNER_FIELDS})):
            ex.upload_json(sftp,rr+"/"+name+".json",value)
        for file,key,value in [("guard","RUNPOD_API_KEY",api.key),("export","HF_TOKEN",get_token())]:
            if not value:
                raise RuntimeError("Missing runtime credential")
            path="/run/iib-"+file
            ex.command(client,"umask 077; touch "+path+"; chmod 600 "+path)
            with sftp.open(path,"w") as f:
                f.write("export "+key+"="+shlex.quote(value)+"\n")
        detach(client,". /run/iib-guard; exec python3 -m model_collapse watchdog --root "+rr,"watchdog.log")
        ex.command(client,"for n in $(seq 1 15); do test -s "+rr+
                   "/watchdog.json && exit 0; sleep 1; done; tail -10 /opt/iib/watchdog.log; exit 1")
        print("Independent watchdog running. Transferring verified data and installing dependencies.",flush=True)
        detach(client,"python3 -m venv --system-site-packages /opt/iib-venv && "
               "/opt/iib-venv/bin/pip install --disable-pip-version-check --progress-bar off -e . && "
               "touch /opt/iib/installed","install.log")
        sftp.put(str(bank),"/opt/iib/input.tar.gz")
        ex.command(client,"cd /opt/iib && echo '"+sha256(bank)+"  input.tar.gz' | sha256sum -c - && "
                   "tar xzf input.tar.gz && rm input.tar.gz")
        ex.command(client,"cd /opt/iib; for n in $(seq 1 110); do test -f installed && exit 0; "
                   "sleep 2; done; tail -12 install.log; exit 1",timeout=240)
        if now()>r["absolute_deadline"]-max(230,r.get("forecast",{}).get("padded_seconds",0)-600):
            raise RuntimeError("No longer sufficient time after bootstrap")
        env=(". /run/iib-export; export PYTHONPATH=/opt/iib HF_HOME=/opt/iib/hf-cache "
             "TOKENIZERS_PARALLELISM=false HF_HUB_DOWNLOAD_TIMEOUT=100 HF_HUB_DISABLE_PROGRESS_BARS=1; ")
        detach(client,env+"exec /opt/iib-venv/bin/python -m model_collapse supervisor --root "+
               rr+(" --validation" if c["kind"]=="smoke" else ""),"supervisor.log")
        print("Detached supervisor started. Closing setup SSH.",flush=True)


def observe(pod,r):
    script="""import json,time,os,pathlib
root=pathlib.Path(%r)
def read(name,default):
    p=root/(name+'.json')
    return json.loads(p.read_bytes()) if p.is_file() else default
guard=read('watchdog',{})
supervisor=read('supervisor',{})
status=read('status',{})
sequence=read('sequence',{})
alive=True
for pid in (guard.get('pid'),supervisor.get('pid'),supervisor.get('child_pid')):
    try: os.kill(pid,0)
    except (TypeError,OSError): alive=False
active=root/sequence["active"] if sequence.get("active") not in (None,root.name) else root
files=list(active.glob('synthetic_for_gen_*/shard_*.npy'))
print(json.dumps(dict(remote_time=time.time(),guard=guard,supervisor=supervisor,status=status,
    exports=read('exports',[]),alive=alive,shards=len(files),sequence=sequence)))
""" % r["remote_root"]
    with ex.ssh_connect(pod,KEY) as client:
        obs=json.loads(ex.command(client,"python3 -c "+shlex.quote(script),timeout=20))
        if obs["status"].get("state")=="failed":
            tail=ex.command(client,"tail -c 3000 "+r["remote_root"]+"/pipeline.log")
            import re
            tail=re.sub(r"(?i)(hf_[a-z0-9]+|https?://[^\s]+|[a-z0-9_-]{80,})","[redacted]",tail)
            for s in (os.environ.get("RUNPOD_API_KEY"),get_token()):
                if s:
                    tail=tail.replace(s,"[redacted]")
            raise RuntimeError("Remote worker failed\n"+tail)
    return obs


def healthy(obs,r):
    g,h,t=obs["guard"],obs["supervisor"],obs["remote_time"]
    return bool(obs["alive"] and 0<=t-g.get("time",0)<25 and 0<=t-h.get("time",0)<25
                and g.get("launch_id")==r["launch_id"] and g.get("deadline")==r["absolute_deadline"]
                and not g.get("reason") and h.get("child_pid"))


def monitor(api,c,r):
    root=RUNS/r["run_id"]
    last=None
    observed=None
    detached=False
    last_ok=now()
    durable=False
    smoke=c["kind"]=="smoke"
    first_generated=None
    while now()<r["absolute_deadline"]-10:
        time.sleep(5 if smoke else 15)
        try:
            if retired(api,r):
                if not smoke or not detached:
                    raise RuntimeError("Pod disappeared before detached progress was verified")
                return record_shutdown(api,r)
            pod=api.pod(r["pod_id"])
            if pod["status"]!="RUNNING":
                if smoke and detached and pod["status"] in ("EXITED","TERMINATED"):
                    return terminate(api,r)
                continue
            check_pod(pod,c,r)
            obs=observe(pod,r)
        except (OSError,EOFError,paramiko.SSHException,RuntimeError) as err:
            if str(err).startswith("Remote worker failed") or now()-last_ok>100:
                raise
            continue
        st=obs["status"]
        if healthy(obs,r):
            last_ok=now()
            if (r.get("allocation")==aug.BEST and st.get("phase")=="generating"
                    and st["cycle"]==1 and st.get("historical_shard_checked") and obs["shards"]):
                if first_generated is None:
                    first_generated=(st["generated"],obs["supervisor"]["time"])
                elif st["generated"]>first_generated[0] and obs["supervisor"]["time"]>first_generated[1]:
                    detached=True
            step=st.get("step",0)
            if observed and step>observed[0] and observed[1]<obs["supervisor"]["time"]:
                detached=True
            if observed is None or step>observed[0]:
                observed=step,obs["supervisor"]["time"]
        if now()-last_ok>95:
            raise RuntimeError("Watchdog or supervisor liveness expired")
        state=(st.get("phase"),st.get("cycle"),st.get("step"),obs["shards"],len(obs["exports"]))
        if state!=last:
            print("Observation",state,flush=True)
            last=state
        atomic_json(root/"last_observation.json",obs)
        if not smoke and obs["exports"] and not durable:
            receipt=obs["exports"][0]
            blob=results.download(receipt["file"],receipt["revision"])
            if (hashlib.sha256(blob).hexdigest()!=receipt["sha256"]
                    or results.unpack(blob,root/"seed_42/gen_00",root.name,0,None)!=receipt["stage_digest"]):
                raise RuntimeError("Baseline recovery mismatch")
            durable=True
        sequence_ok=("followup" not in r or (obs["sequence"].get("ordered_ids")==[r["run_id"],r["followup"]["id"]]
                    and obs["sequence"].get("contract")==r["followup"]["contract"]))
        generating=(r.get("allocation")==aug.BEST and st.get("historical_shard_checked")
                    and st.get("generated",0)>=5120 and obs["shards"]>=2)
        if not smoke and durable and detached and healthy(obs,r) and (st.get("step",0)>0 or generating) and sequence_ok:
            atomic_json(root/"startup_verified.json",obs)
            ex.update_ledger(r,state="running",detached_verified=True)
            return {"detached":True,"step":st.get("step",0),"cycle":st["cycle"],"baseline_export":obs["exports"][0],
                    "phase":st["phase"],"generated":st.get("generated")}
    raise RuntimeError("Startup or acceptance did not finish inside authorized window")


def signature(runtime, definition=aug.DEFINITION):
    return digest({"runtime":runtime,"smoke":config(definition/"smoke.yaml"),
                   "full":config(definition/"full.yaml"),"receipt":aug.CALIBRATION})


def launch(path,command,generations=None,gpu=None):
    with FileLock(str(STATE/"launch.lock"),timeout=0):
        if PENDING.exists():
            raise RuntimeError("Previous creation response unresolved. Reconcile the pending launch first")
        c=config(path)
        name=c["experiment_id"]
        if name not in aug.TAGS:
            raise ValueError("Unregistered experiment")
        definition=aug.DEFINITION.parent/name
        cert_file=STATE/"acceptance"/(name+".json")
        smoke=command=="smoke"
        kind="smoke" if smoke else "full"
        if (command not in ("launch","smoke") or c!=config(definition/(kind+".yaml"))
                or c["kind"]!=kind or generations not in (None,c["generations"]) or gpu not in (None,c["required_gpu"])):
            raise ValueError("Unexpected augmentation launch settings")
        from ..analysis.augmentation import controls,report
        budget.limits(ex.ledger(), name)
        controls(config(definition/"full.yaml"))
        if name==aug.BEST:
            from huggingface_hub import hf_hub_download
            from ..science.continuation_grader import POLICY
            ex.verify_start_checkpoint(c)
            tok=hf_hub_download(c["model"],"tokenizer.json",revision=c["model_revision"])
            if sha256(tok)!=POLICY["tokenizer_sha256"]:
                raise RuntimeError("Unexpected tokenizer for best-of-ten scoring")
        api=Runpod()
        code,runtime=ex.source_archive()
        contract=signature(runtime, definition)
        cert=read_json(cert_file,{})
        forecast={}
        if not smoke:
            if cert.get("signature")!=contract or not cert.get("accepted"):
                raise RuntimeError("Missing smoke acceptance for these exact inputs and source")
            check=ex.local_resources(cert["run_id"])
            check_allocation(cert["run_id"], check)
            if check["kind"]!="smoke" or check["runtime_sha256"]!=runtime or not retired(api,check):
                raise RuntimeError("Unverified acceptance shutdown")
            validated=RUNS/cert["run_id"]
            if (read_json(validated/"acceptance.json")!=cert or sha256(validated/"completion.json")!=cert["result_sha256"]
                    or read_json(validated/"shutdown.json")!=cert["shutdown"]):
                raise RuntimeError("Invalid local validation proof")
            from ..analysis.augmentation import verify,forecast as compute_forecast
            verified, _=verify(validated)
            if verified["experiment_id"]!=name or verified["kind"]!="smoke":
                raise RuntimeError("Smoke evidence is for a different experiment")
            if name==aug.BEST:
                final=read_json(validated/"completion.json")
                grader=read_json(validated/"seed_42/gen_01/generation.json")["provenance"]["grader"]
                if (final["configuration"]!=check["configuration_sha256"] or final["runtime"]!=runtime
                        or final["configuration"]!=digest(config(definition/"smoke.yaml"))
                        or grader!=cert.get("grader_sha256")):
                    raise RuntimeError("Acceptance identity changed")
            forecast=compute_forecast(validated)
            if forecast!=cert["forecast"]:
                raise RuntimeError("Forecast drift")
        print("Checking verified inputs, private export, billing and stock",flush=True)
        bank=bundle(c)
        if name==budget.NAME:
            budget.reconcile(api)
        run_id=time.strftime("%Y%m%dT%H%M%SZ",time.gmtime())+"-"+kind+"-"+aug.TAGS[name]+"-"+secrets.token_hex(3)
        root=RUNS/run_id
        admission=results.preflight(run_id)
        stock=ready(api,c)
        duration=budget.admit(ex.ledger(),stock["credit"],kind,forecast.get("padded_seconds",0),name=name)
        root.mkdir(parents=True,exist_ok=False)
        atomic_json(root/"config.json",c)
        atomic_json(root/"admission.json",dict(storage=admission,placement=stock,signature=contract))
        stamp=now()
        r=dict(created_at=stamp,launch_id=run_id+"-01",run_id=run_id,allocation=name,kind=kind,
            workflow=c["workflow"],volume_id=None,storage_backend="container_only",runtime_sha256=runtime,
            remote_root=REMOTE+"/runs/"+run_id,guard_hourly_usd=budget.GUARD_RATE,
            compute_hourly_usd=stock["price"]+ex.CONTAINER_HOURLY,configuration_sha256=digest(c),
            session_allowance_usd=duration*budget.GUARD_RATE/3600,absolute_deadline=int(stamp)+duration-10,
            forecast=forecast,stage_floor_seconds=forecast.get("seconds",0)*.092)
        if name==aug.BEST and not smoke:
            r["accepted_grader_sha256"]=cert["grader_sha256"]
        print(run_id,"creating one ephemeral Pod, time limit",duration,"seconds",flush=True)
        r["pod_id"]=create(api,c,r)
        try:
            atomic_json(PENDING,r)
            ex.register_resources(r)
            ex.update_ledger(r,state="provisioning")
            PENDING.unlink()
            print("Owned Pod",r["pod_id"],flush=True)
            deploy(api,c,r,code,bank)
            observation=monitor(api,c,r)
        except BaseException:
            terminate(api,r)
            raise
        if smoke:
            budget.validation_usage(ex.ledger(),name)
            results.fetch(root)
            if name==aug.BEST:
                first=read_json(root/"seed_42/gen_01/generation.json")
                final=read_json(root/"completion.json")
                if final["configuration"]!=r["configuration_sha256"] or final["runtime"]!=runtime:
                    raise RuntimeError("Unregistered acceptance configuration or runtime")
                if (first["first_draw_sha256"]!="96c17d14a11412830b649d4f3ea5e95e88ae3a15a2c7bf979301e9dc8110f39d"
                   or first["provenance"]["prompt_tokens_sha256"]!="2cf3aa36aae479d5452c1318fa6dd1d741e81f69cba0387183e6cba017894393"):
                    raise RuntimeError("First draw differs from historical sampling smoke")
            record=report(root)
            if name==aug.BEST:
                record["grader_sha256"]=first["provenance"]["grader"]
            if (observation["allocated_seconds_upper_bound"]>duration
                    or observation["estimated_upper_usd"]>budget.TEST_USD or record["physical_updates"]!=15
                    or record["logical_updates"]!=14):
                raise RuntimeError("Validation duration or update-count gate failed")
            acceptance=dict(accepted=True,signature=contract,runtime=runtime,shutdown=observation,
                            result_sha256=sha256(root/"completion.json"),**record)
            atomic_json(root/"acceptance.json",acceptance)
            atomic_json(cert_file,acceptance)
            return acceptance
        return {"run_id":run_id,"pod_id":r["pod_id"],"deadline":r["absolute_deadline"],
                "forecast":forecast,**observation}


def operation(command,run_id,out=None):
    results.prefix(run_id)
    root=RUNS/run_id
    if command in ("report","validate"):
        from ..analysis.augmentation import report,verify
        if command=="validate":
            return {"verified_evaluations":len(verify(root)[1])}
        return report(root,out)
    if command=="resume":
        raise RuntimeError("Results-only retention. A disposed job cannot resume.")
    api=Runpod()
    parent=read_json(root/"sequence_owner.json",{}).get("run_id",run_id)
    r=ex.local_resources(parent)
    check_allocation(parent,r)
    if parent!=run_id and r.get("followup",{}).get("id")!=run_id:
        raise RuntimeError("Unregistered sequence member")
    if command=="fetch":
        recovered=results.fetch(root,require_complete=False)
        if retired(api,r):
            recovered["shutdown"]=record_shutdown(api,r)
        return recovered
    if retired(api,r):
        return {"run_id":run_id,"shutdown":record_shutdown(api,r),"retrieved":read_json(root/"result_recovery.json")}
    pod=api.pod(r["pod_id"])
    if command=="cleanup":
        if parent!=run_id:
            raise RuntimeError("Only the physical owner can clean up the shared Pod")
        if pod["status"] not in ("EXITED","TERMINATED"):
            raise RuntimeError("Cleanup cannot interrupt the active job")
        return terminate(api,r)
    if command in ("status","verify-detached"):
        obs=observe(pod,r)
        return {"run_id":run_id,"pod":pod["status"],"healthy":healthy(obs,r),"status":obs["status"],
                "deadline":r["absolute_deadline"],"generated_shards":obs["shards"],"exported_stages":len(obs["exports"])}
    raise ValueError("Unsupported operation")
