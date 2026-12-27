"""Stdlib-only Pod watchdog. No dependencies on SSH, Torch, HF, or the coordinator."""
from __future__ import annotations

import datetime as dt
import os
import time
from pathlib import Path

from ..common import atomic_json, now, read_json
from .ownership import same_owner
from .runpod import Runpod
from .supervisor import deadline


def unattached(pod):
    mounts=pod.get("mounts")
    return (isinstance(mounts,dict) and set(mounts)<= {"global","network","external","persistent"}
            and all(mounts.get(k) in (None,[]) for k in ("global","network","external"))
            and mounts.get("persistent") is None)


def owned(pod,r):
    return (pod.get("id")==r["pod_id"] and pod.get("name")==r["launch_id"]
            and r["launch_id"]==r["run_id"]+"-01" and r["volume_id"] is None
            and r.get("storage_backend")=="container_only")


def check_guards(pod,r):
    if not owned(pod,r) or not unattached(pod):
        raise RuntimeError("Unexpected Pod identity or persistent storage")
    stop=dt.datetime.fromisoformat(pod["stopAt"].replace("Z","+00:00")).timestamp()
    restarts=pod.get("restarts",{})
    if (abs(stop-deadline(r))>2 or restarts.get("policy")!="NEVER"
            or restarts.get("terminateOnExit") is not True):
        raise RuntimeError("Independent provider safeguards missing")


def retire(api,r):
    # A verified DELETE is idempotent. Never rely on a terminal status as proof of absence.
    try:
        pod=api.pod(r["pod_id"])
    except RuntimeError as exc:
        if ": HTTP 404:" in str(exc):
            return True
        raise
    if not owned(pod,r) or not unattached(pod):
        raise RuntimeError("Refusing to delete mismatched Pod")
    api.request("DELETE","/pods/"+r["pod_id"])
    return False


def reason(root,r,stamp):
    if stamp>=deadline(r)-60:
        return "deadline"
    if "followup" in r:
        plan=r["followup"]
        seq=read_json(root/"sequence.json",{})
        limit=plan["first_cutoff"]
        if seq.get("active")==plan["id"] and seq.get("answers_removed"):
            limit=seq["handoff"]+plan["second_seconds"]
        if stamp>=limit-60:
            return "sequence_deadline"
    signal=read_json(root/"stop_request.json")
    if signal:
        if signal["reason"]=="failure" and stamp-signal.get("time",0)<20:
            return None  # short observation window for the launching client
        return signal["reason"]
    heart=read_json(root/"supervisor.json")
    if not heart:
        return "bootstrap_timeout" if stamp-r["created_at"]>min(720,(deadline(r)-r["created_at"])*.58) else None
    if stamp-heart["time"]>60:
        return "missing_supervisor"
    status=read_json(root/"status.json",{})
    if stamp-status.get("time",heart["time"])>1800:
        return "stalled"
    if heart.get("state")=="awaiting_shutdown":
        return "complete"
    return None


def watch(root):
    root=Path(root)
    r=read_json(root/"resources.json")
    api=Runpod()
    if not same_owner(r,read_json(root/"owner.json",{})) or root.name!=r["run_id"]:
        raise RuntimeError("Watchdog session changed")
    if os.environ.get("RUNPOD_POD_ID",r["pod_id"])!=r["pod_id"]:
        raise RuntimeError("Wrong host")
    while True:
        try:
            stop=reason(root,r,now())
            atomic_json(root/"watchdog.json",dict(pid=os.getpid(),time=now(),deadline=deadline(r),
                                                  launch_id=r["launch_id"],reason=stop))
            if stop:
                break
        except Exception:
            break
        time.sleep(3)
    cutoff=min(now()+3600,deadline(r)+3600)
    while now()<cutoff:
        try:
            if retire(api,r):
                return
        except Exception:
            pass
        time.sleep(5)
