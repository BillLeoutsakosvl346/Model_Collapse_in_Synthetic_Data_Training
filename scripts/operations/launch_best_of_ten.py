"""One local launch for the approved 20% admission margin. Ship the original tested archive."""
from __future__ import annotations

import argparse
import json
import secrets
import time
from pathlib import Path

from filelock import FileLock
from huggingface_hub import hf_hub_download

from model_collapse.analysis.augmentation import controls, forecast, verify
from model_collapse.cloud import augmentation as cloud
from model_collapse.cloud import augmentation_budget as budget, execution as ex
from model_collapse.common import PROJECT, STATE, atomic_json, config, digest, now, read_json, sha256
from model_collapse.science.continuation_grader import POLICY
from model_collapse.workflow import augmentation as aug

AUTH = "docs/validation/2026-12-22_sgd-best-of-ten-margin.json"
EXPERIMENT = aug.BEST
DEFINITION = aug.DEFINITION.parent / EXPERIMENT


def admission_forecast(d, cert):
    entry = d["allocations"][EXPERIMENT]
    a = read_json(PROJECT/AUTH)
    measured = cert["forecast"]
    if (entry["margin_authorization"] != AUTH or sha256(PROJECT/AUTH) != entry["margin_authorization_sha256"]
            or a["base_authorization_sha256"] != sha256(PROJECT/entry["authorization"])
            or a["experiment"] != EXPERIMENT or a["margin"] != 0.20 or a["two_buffers_seconds"] != 600
            or a["smoke"] != cert["run_id"] or a["protocol_signature"] != cert["signature"]
            or a["runtime_sha256"] != cert["runtime"] or a["forecast_sha256"] != digest(measured)
            or a["signed_smoke_result_sha256"] != cert["result_sha256"]
            or a["unchanged_limits"] != {k:v for k,v in entry.items() if not k.startswith("margin_authorization")}
            or a["central_seconds"] != measured["seconds"] or a["credit_only"] is not True):
        raise RuntimeError("The launch authorization no longer matches the accepted condition")
    padded = measured["seconds"] * (1 + a["margin"]) + 300
    # budget.admit checks an additional 300 seconds independently.
    if padded + 300 != a["required_seconds"] or padded + 300 > min(82800,entry["full_max_seconds"]):
        raise RuntimeError("Revised projection does not fit the hard cutoff")
    return dict(measured, padded_seconds=padded, padded_guard_usd=padded*budget.GUARD_RATE/3600,
                forecast_margin=a["margin"], margin_authorization=AUTH,
                original_forecast_sha256=digest(measured), required_seconds=padded+300)


def validated_inputs(api):
    c = config(DEFINITION/"full.yaml")
    if c["experiment_id"] != EXPERIMENT or c["generations"] != 10 or c["kind"] != "full":
        raise RuntimeError("Unexpected launch configuration")
    controls(c)
    ex.verify_start_checkpoint(c)
    tokenizer = hf_hub_download(c["model"],"tokenizer.json",revision=c["model_revision"])
    if sha256(tokenizer) != POLICY["tokenizer_sha256"]:
        raise RuntimeError("Wrong pretrained tokenizer")
    archive, runtime = ex.source_archive()
    cert = read_json(STATE/"acceptance"/(EXPERIMENT+".json"))
    if (cert["accepted"] is not True or cert["signature"] != cloud.signature(runtime,DEFINITION)
            or cert["runtime"] != runtime):
        raise RuntimeError("Source or acceptance changed")
    smoke = cert["run_id"]
    r = ex.local_resources(smoke)
    cloud.check_allocation(smoke,r)
    proof = cloud.RUNS/smoke
    final = read_json(proof/"completion.json")
    if (r["kind"] != "smoke" or r["runtime_sha256"] != runtime or not cloud.retired(api,r)
            or read_json(proof/"acceptance.json") != cert or sha256(proof/"completion.json") != cert["result_sha256"]
            or read_json(proof/"shutdown.json") != cert["shutdown"] or final["runtime"] != runtime
            or final["configuration"] != r["configuration_sha256"]
            or final["configuration"] != digest(config(DEFINITION/"smoke.yaml"))
            or cert["grader_sha256"] != read_json(proof/"seed_42/gen_01/generation.json")["provenance"]["grader"]):
        raise RuntimeError("Invalid smoke receipt or unsettled test Pod")
    verified, _ = verify(proof)
    if (verified["experiment_id"] != EXPERIMENT or verified["kind"] != "smoke"
            or forecast(proof) != cert["forecast"]):
        raise RuntimeError("Smoke evidence is inconsistent")
    return c, cert, archive


def run(launch=False):
    with FileLock(str(STATE/"launch.lock"),timeout=0):
        if cloud.PENDING.exists():
            raise RuntimeError("Unresolved earlier creation request")
        api = cloud.Runpod()
        c, cert, archive = validated_inputs(api)
        f = admission_forecast(ex.ledger(),cert)
        stock = cloud.ready(api,c)
        duration = budget.admit(ex.ledger(),stock["credit"],"full",f["padded_seconds"],name=EXPERIMENT)
        if not launch:
            return dict(preflight=True,placement=stock,deadline_seconds=duration,forecast=f)
        print("Checking frozen input archive and verified private export",flush=True)
        bank = cloud.bundle(c)
        uid = time.strftime("%Y%m%dT%H%M%SZ",time.gmtime())+"-full-"+aug.TAGS[EXPERIMENT]+"-"+secrets.token_hex(3)
        root = cloud.RUNS/uid
        storage = cloud.results.preflight(uid)
        stock = cloud.ready(api,c)
        ledger = ex.ledger()
        if admission_forecast(ledger,cert) != f:
            raise RuntimeError("Launch authorization changed")
        duration = budget.admit(ledger,stock["credit"],"full",f["padded_seconds"],name=EXPERIMENT)
        if duration > 82800 or duration < f["required_seconds"]:
            raise RuntimeError("Runtime allowance changed")
        root.mkdir(parents=True,exist_ok=False)
        atomic_json(root/"config.json",c)
        atomic_json(root/"admission.json",dict(storage=storage,placement=stock,signature=cert["signature"],
                    margin_authorization=read_json(PROJECT/AUTH),launcher_sha256=sha256(Path(__file__))))
        stamp = now()
        r = dict(created_at=stamp,launch_id=uid+"-01",run_id=uid,allocation=EXPERIMENT,kind="full",
                 workflow=c["workflow"],volume_id=None,storage_backend="container_only",runtime_sha256=cert["runtime"],
                 remote_root=cloud.REMOTE+"/runs/"+uid,guard_hourly_usd=budget.GUARD_RATE,
                 compute_hourly_usd=stock["price"]+ex.CONTAINER_HOURLY,configuration_sha256=digest(c),
                 session_allowance_usd=duration*budget.GUARD_RATE/3600,absolute_deadline=int(stamp)+duration-10,
                 forecast=f,stage_floor_seconds=f["seconds"]*.092,accepted_grader_sha256=cert["grader_sha256"])
        print(uid,"creating one ephemeral Pod, time limit",duration,"seconds",flush=True)
        r["pod_id"] = cloud.create(api,c,r)
        try:
            atomic_json(cloud.PENDING,r)
            ex.register_resources(r)
            ex.update_ledger(r,state="provisioning")
            cloud.PENDING.unlink()
            print("Owned Pod",r["pod_id"],flush=True)
            cloud.deploy(api,c,r,archive,bank)
            observation = cloud.monitor(api,c,r)
        except BaseException:
            cloud.terminate(api,r)
            raise
        return dict(run_id=uid,deadline=r["absolute_deadline"],forecast=f,**observation)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--launch",action="store_true",help="Provision after all checks pass")
    print(json.dumps(run(parser.parse_args().launch),indent=2))
