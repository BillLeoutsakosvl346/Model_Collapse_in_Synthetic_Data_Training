"""Receipt-backed closure of vanished storage and admission of one disposable run."""
from __future__ import annotations

import datetime as dt
import math
import time

from filelock import FileLock

from ..common import STATE, atomic_json, read_json, sha256
from . import execution
from ..science.continuation_grader import EXPERIMENT as BEST

NAME = "smollm2_sgd_greedy_augmentation"
CAP = 8.
RESERVE = 2.
TEST_USD = .20
TEST_SECONDS = 900
GUARD_RATE = .64  # Covers a $0.57 Pod plus the temporary 20 GB container disk with margin.
MAX_SECONDS = 9*3600


def reconcile(api):
    """Settle a closed historical period once. Keep original IDs and receipts intact."""
    with FileLock(str(STATE/"ledger.lock"),timeout=30):
        d=execution.ledger()
        if NAME in d["allocations"]:
            return d["allocations"][NAME]
        if any(x.get("allocation")==NAME for x in d["launches"]):
            raise RuntimeError("Unregistered prior launch")
        evidence={}
        for path,field in (("/pods","pods"),("/network-volumes","networkVolumes")):
            r=api.request("GET",path+"?limit=100")
            if r[field] or r["pagination"].get("hasNextPage"):
                raise RuntimeError("Historical reconciliation requires empty resource lists")
            evidence[field]=r
        months=(dt.datetime.now(dt.timezone.utc).year-2026)*12+dt.datetime.now(dt.timezone.utc).month-9
        for path,key in (("/billing","total"),("/billing/network-volumes","storage"),("/billing/pods","compute")):
            r=api.request("GET",path+f"?lastN={months}&bucketSize=month&limit=100")
            if (len(r["records"])>=100 or not r["metadata"]["query"]["startTime"].startswith("2026-10-01")
                    or len(r["records"])!=r["metadata"]["recordCount"]):
                raise RuntimeError("Incomplete billing period")
            evidence[key]=r
        def charges(key,field,component="totalAmount"):
            result={}
            for row in evidence[key]["records"]:
                result[row[field]]=result.get(row[field],0)+row[component]
            return result
        volumes=charges("storage","networkVolumeId")
        pods=charges("compute","podId")
        disk=charges("compute","podId","diskAmount")
        total=evidence["total"]["metadata"]["totals"]["totalAmount"]
        if abs(sum(volumes.values())+sum(pods.values())-total)>1e-4:
            raise RuntimeError("Unreconciled account charges")
        open_volumes={k:v for k,v in d["volumes"].items() if v.get("charge_started_at") and not v.get("deleted_at")}
        closed={}
        for k,v in open_volumes.items():
            if k in volumes:
                closed[k]=volumes[k]
            elif k in disk and any(x["pod_id"]==k and x["volume_id"]==k for x in d["launches"]):
                closed[k]=disk[k]
            else:
                raise RuntimeError("Missing provider receipt for open interval")
        smoke_runs={x["run_id"] for x in d["launches"] if x["kind"]=="smoke"}
        smoke_pods={x["pod_id"] for x in d["launches"] if x["kind"]=="smoke"}
        if not smoke_pods.issubset(pods):
            raise RuntimeError("Missing setup billing rows")
        smoke=sum(pods[x] for x in smoke_pods)
        smoke+=sum(volumes.get(k,0) for k,v in d["volumes"].items()
                   if v.get("kind")=="smoke" or v["run_id"] in smoke_runs)
        smoke+=sum(x.get("validation_estimated_usd",0) for x in d["launches"] if x["kind"]=="diagnostic")
        stamp=time.time()
        record=STATE/"audits"/NAME/f"settlement-{int(stamp)}"
        record.mkdir(exist_ok=False,parents=True)
        (record/"ledger-before.json").write_bytes((STATE/"ledger.json").read_bytes())
        atomic_json(record/"billing.json",evidence)
        proof={"observed_absent_at":stamp,"provider_amounts":closed,"provider_total":total,
               "setup_with_diagnostic_estimates":smoke,"billing_sha256":sha256(record/"billing.json"),
               "ledger_sha256":sha256(record/"ledger-before.json"),"receipt":record.relative_to(STATE).as_posix()}
        # Exclude already verified historical charges from forward projection. No fabricated deletion timestamps.
        d["settled_billing"]=dict(proof,launch_ids=[x["launch_id"] for x in d["launches"]],
                                  volume_ids=list(d["volumes"]))
        allocation={"budget_usd":CAP,"reserve_usd":RESERVE,"validation_cap_usd":TEST_USD,
                    "validation_max_seconds":TEST_SECONDS,"created_at":stamp,
                    "authorization":"docs/plans/smollm2-sgd-greedy-augmentation.md"}
        d["allocations"][NAME]=allocation
        atomic_json(STATE/"ledger.json",d)
        return allocation


def limits(d, name):
    """Follow-ups cannot draw on the completed greedy run's allocation."""
    if name == NAME:
        return CAP, RESERVE, TEST_USD, TEST_SECONDS
    entry = d.get("allocations", {}).get(name, {})
    keys = ("budget_usd", "reserve_usd", "validation_cap_usd", "validation_max_seconds")
    if not entry.get("authorization") or any(
        type(entry.get(k)) not in (int, float) or not math.isfinite(entry[k]) or entry[k] <= 0 for k in keys
    ):
        raise RuntimeError(f"No recorded authorization for {name}")
    return (min(17. if name==BEST else CAP, entry["budget_usd"]), max(RESERVE, entry["reserve_usd"]),
            min(TEST_USD, entry["validation_cap_usd"]), min(TEST_SECONDS, entry["validation_max_seconds"]))


def validation_usage(d, name=NAME):
    _, _, test_usd, test_seconds = limits(d, name)
    entries=[x for x in d["launches"] if x.get("allocation")==name and x["kind"]=="smoke"]
    if any(not x.get("compute_stopped_at") for x in entries):
        raise RuntimeError("Unresolved validation Pod")
    elapsed=sum(max(0,x["compute_stopped_at"]-x["compute_started_at"]) for x in entries)
    spent=sum(max(x.get("actual_usd",0),(x["compute_stopped_at"]-x["compute_started_at"])*GUARD_RATE/3600)
              for x in entries)
    if (spent>test_usd or elapsed>test_seconds
            or execution.accrued(d,"smoke")>min(6.10,execution.setup_budget(d))):
        raise RuntimeError("Validation cap exceeded")
    return elapsed,spent


def admit(d, credit, kind, expected_seconds=0, *, name=NAME, paired=False):
    if d.get("allocations",{}).get(name,{}).get("sequence_owner") and not paired:
        raise RuntimeError("Use the sequential launcher for these matched conditions")
    cap, reserve, test_usd, test_seconds = limits(d, name)
    entries=[x for x in d["launches"] if x.get("allocation")==name]
    if any(x["kind"]=="full" or not x.get("compute_stopped_at") for x in entries):
        raise RuntimeError("Existing full launch or unresolved Pod")
    elapsed,spent=validation_usage(d, name)
    available=min(cap-spent,credit,min(134. if name==BEST else 130.,execution.task_budget(d))-execution.accrued(d))-reserve
    if kind=="smoke":
        available=min(available,test_usd-spent,min(6.10,execution.setup_budget(d))-execution.accrued(d,"smoke"))
        seconds=min(test_seconds-elapsed,available/GUARD_RATE*3600)
        if seconds<360:
            raise RuntimeError("Insufficient time or funding for acceptance")
    elif kind=="full":
        seconds=min(23*3600 if name==BEST else MAX_SECONDS,available/GUARD_RATE*3600)
        if not math.isfinite(expected_seconds) or expected_seconds<=0 or seconds<expected_seconds+300:
            raise RuntimeError("Conservative forecast exceeds authorized deadline")
    else:
        raise ValueError("Invalid launch type")
    return int(seconds)
