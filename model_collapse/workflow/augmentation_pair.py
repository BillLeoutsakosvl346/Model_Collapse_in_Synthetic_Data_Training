"""One disposable host. Separate model, data, state and export identities."""
import os
from pathlib import Path

from ..artifacts.augmentation import prefix
from ..cloud.ownership import same_owner
from ..common import PROJECT, atomic_json, digest, now, read_json, sha256
from . import augmentation as aug


def remove_deployed_answers(r):
    """Only on the allocated ephemeral host, before starting the sampling process."""
    root = aug.ANSWERS
    if (os.name != "posix" or PROJECT.resolve() != Path("/opt/iib")
            or os.getenv("RUNPOD_POD_ID",r["pod_id"]) != r["pod_id"]
            or not same_owner(r, read_json(PROJECT/"runs"/r["run_id"]/"owner.json",{}))
            or root.resolve() != PROJECT/"data/smollm2_augmentation_answers_v1"
            or r["storage_backend"] != "container_only" or r["volume_id"] is not None
            or sha256(root/"manifest.json") != aug.ANSWER_HASH):
        raise RuntimeError("Cannot verify temporary real-answer directory")
    for i in range(1,11):
        folder = root/f"cycle_{i:02d}"
        path = folder/"targets.npy"
        if path.resolve() != path:
            raise RuntimeError("Unexpected deployment path")
        path.unlink()
        folder.rmdir()
    (root/"manifest.json").unlink()
    root.rmdir()


def run_pair(root, validation, r):
    plan = r["followup"]
    first, second = read_json(root/"config.json"), plan["config"]
    for c in (first, second):
        aug.validate(c)
    prefix(root.name)
    prefix(plan["id"])
    if (root.name != r["run_id"] or "-augreal-" not in root.name
            or plan["id"] != root.name.replace("-augreal-","-augsample-")
            or first["experiment_id"] != aug.REAL or second["experiment_id"] != aug.SAMPLED
            or first["kind"] != second["kind"] or first["kind"] != r["kind"]
            or plan["config_hash"] != digest(second)
            or digest(first) != r["configuration_sha256"]):
        raise RuntimeError("Sequence or source changed")
    aug.inputs(second)
    child = root/plan["id"]
    child.mkdir(exist_ok=False)
    atomic_json(child/"config.json",second)
    state = dict(ordered_ids=[root.name, child.name], active=root.name, contract=plan["contract"],
                 real_config=digest(first), sampled_config=digest(second))
    atomic_json(root/"sequence.json",state)
    aug.run_one(root, validation, dict(r, absolute_deadline=plan["first_cutoff"]))
    receipt = read_json(root/"completion.json")
    if (not receipt["complete"] or receipt["run_id"] != root.name
            or receipt["configuration"] != digest(first)
            or len(receipt["stages"]) != first["generations"]+1
            or receipt["training_updates"] != first["generations"]*aug.update_count(first)
            or receipt["disposal"][-1]["retained_initializer"] is not None):
        raise RuntimeError("No complete real measurement chain")
    remove_deployed_answers(r)
    start = now()
    if start >= plan["first_cutoff"] or r["absolute_deadline"]-start < plan["second_min_seconds"]:
        raise RuntimeError("Insufficient time for the sampled run")
    state.update(active=child.name, real_complete=digest(receipt), handoff=start, answers_removed=True)
    atomic_json(root/"sequence.json",state)
    second_r = dict(r, created_at=start, configuration_sha256=plan["config_hash"],
                    absolute_deadline=min(r["absolute_deadline"],start+plan["second_seconds"]),
                    stage_floor_seconds=plan["second_floor_seconds"])
    aug.run_one(child, validation, second_r)
    state.update(complete=True, sampled_complete=digest(read_json(child/"completion.json")))
    atomic_json(root/"sequence.json",state)
