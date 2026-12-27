"""Private, forward-only, results-only bundles for the augmented SGD experiment."""
from __future__ import annotations

import hashlib
import io
import json
import re
import time
import zipfile
from pathlib import Path

from ..common import atomic_json, digest, read_json, sha256, verify_files

ORG = "iib-model-collapse-bill"
REPO = ORG + "/iib-model-collapse-data"
REPOS = {"dataset": REPO, "model": ORG + "/iib-model-collapse-models"}
MAX_BYTES = 16_000_000
RUN = re.compile(r"[0-9]{8}T[0-9]{6}Z-(smoke|full)-(aug50|augreal|augsample|augbest10)-[0-9a-f]{6}")
BASE = {"metrics.json", "probe_examples.json", "probe_tokens.npy", "test_sequences.json",
        "probe_generation.json", "execution.json"}
TRAIN = {"diagnostics_manifest.json", "training_history.json", "training.json", "generation.json",
         "training_input/manifest.json", "audit.json", "examples.json", "source_labels.npy"}


def inventory(cycle, attempt=None, abandoned=None, run_id=""):
    base = BASE | {"validation_sequences.json"} if "-augbest10-" in run_id else BASE
    if not cycle:
        return base | {"config.json", "environment.json", "source_bundle.json", "calibration_receipt.json"}
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,100}", attempt or ""):
        raise ValueError("Invalid diagnostic attempt")
    replay={"selection.npz","selection.json"} if "-augbest10-" in run_id else set()
    if abandoned is not None:
        if cycle!=2 or abandoned==attempt or not re.fullmatch(r"[a-zA-Z0-9_-]{1,100}",abandoned):
            raise ValueError("Invalid interrupted attempt")
        replay.update("update_diagnostics/attempts/"+abandoned+"/"+name for name in ("updates.jsonl","attempt.json"))
    return replay | base | TRAIN | {"update_diagnostics/attempts/" + attempt + "/" + name
                           for name in ("probe_scores.npz", "updates.jsonl", "attempt.json")}


def pack(stage, run_id, cycle, previous):
    seal = read_json(stage / "diagnostics_manifest.json", {})
    others=[p.parent.name for p in (stage/"update_diagnostics/attempts").glob("*/updates.jsonl")
            if p.parent.name!=seal.get("attempt_id")]
    if len(others)!=int(cycle==2 and "-smoke-" in run_id):
        raise RuntimeError("Unexpected replay attempt count")
    interrupted=others[0] if others else None
    paths = sorted(inventory(cycle, seal.get("attempt_id"), interrupted,run_id))
    if any((stage / p).is_symlink() or not (stage / p).resolve().is_relative_to(stage.resolve()) for p in paths):
        raise ValueError("Invalid result path")
    meta = {"run_id": run_id, "cycle": cycle, "prior_stage": previous,
            "attempt": seal.get("attempt_id"), "interrupted":interrupted, "files": {p: sha256(stage / p) for p in paths},
            "retention": "measurements_only_v1", "post_disposal_resume": False}
    atomic_json(stage / "stage_completion.json", meta)
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for name in [*paths, "stage_completion.json"]:
            z.writestr(name, (stage / name).read_bytes())
    if out.tell() > MAX_BYTES:
        raise RuntimeError("Result export exceeds allowlisted size")
    return out.getvalue(), digest(meta)


def unpack(blob, destination, run_id, cycle, previous):
    if len(blob) > MAX_BYTES:
        raise ValueError("Oversized results archive")
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        if sum(x.file_size for x in z.infolist()) > 60_000_000:
            raise ValueError("Oversized stage")
        meta = json.loads(z.read("stage_completion.json"))
        paths = inventory(cycle, meta["attempt"],meta.get("interrupted"),run_id)
        if (set(meta["files"]) != paths or meta["cycle"] != cycle or meta["run_id"] != run_id
                or meta["prior_stage"] != previous or len(z.namelist()) != len(paths)+1
                or set(z.namelist()) != paths | {"stage_completion.json"}):
            raise ValueError("Wrong result inventory, owner or prior-stage hash")
        for name in paths:
            if hashlib.sha256(z.read(name)).hexdigest() != meta["files"][name]:
                raise ValueError("Result checksum failed")
        if destination is not None:
            destination = Path(destination)
            for name in [*sorted(paths), "stage_completion.json"]:
                path = destination / name
                if not path.resolve().is_relative_to(destination.resolve()):
                    raise ValueError("Unsafe recovery path")
                path.parent.mkdir(parents=True, exist_ok=True)
                payload = z.read(name)
                if path.exists() and path.read_bytes() != payload:
                    raise RuntimeError("Cannot replace previously fetched evidence")
                if not path.exists():
                    tmp = path.with_suffix(path.suffix + ".partial")
                    tmp.write_bytes(payload)
                    tmp.replace(path)
            verify_files(destination, meta["files"])
        return digest(meta)


def prefix(run_id):
    if not RUN.fullmatch(run_id):
        raise ValueError("Invalid augmentation ID")
    return "sgd-augmentation-v1/" + run_id + "/"


def download(name, revision):
    from huggingface_hub import hf_hub_url, get_token
    import requests
    url = hf_hub_url(REPO, name, repo_type="dataset", revision=revision)
    with requests.get(url, headers={"Authorization": "Bearer " + get_token()}, timeout=(10, 50)) as r:
        r.raise_for_status()
        return r.content


def publish(name, blob):
    from huggingface_hub import HfApi
    api = HfApi()
    if not api.dataset_info(REPO).private:
        raise RuntimeError("Export requires a private repo")
    checksum = hashlib.sha256(blob).hexdigest()
    for attempt in range(3):
        try:
            if api.file_exists(REPO, name, repo_type="dataset"):
                revision = api.dataset_info(REPO).sha
            else:
                revision = api.upload_file(path_or_fileobj=blob, path_in_repo=name, repo_id=REPO,
                    repo_type="dataset", commit_message="Record verified experiment measurements").oid
            restored = download(name, revision)
            if restored != blob:
                raise ValueError("Remote result differs from the intended bytes")
            return {"revision": revision, "file": name, "sha256": checksum, "bytes": len(blob)}, restored
        except ValueError:
            raise
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def preflight(run_id, *, arms=1, path_for_run=prefix):
    from huggingface_hub import HfApi
    from ..cloud.hf_storage import check_storage
    api = HfApi()
    if (set(x.id for x in api.list_datasets(author=ORG)) != {REPO}
            or set(x.id for x in api.list_models(author=ORG)) != {REPOS["model"]}
            or list(api.list_spaces(author=ORG))):
        raise RuntimeError("Private namespace inventory changed")
    result = check_storage(REPOS, ORG, 100_000_000_000, arms*200_000_000, 1_000_000_000, api)
    result["round_trip"], _ = publish(path_for_run(run_id) + "admission.json",
        json.dumps({"run_id": run_id, "retention": "measurements_only_v1"}).encode())
    return result


def export_stage(stage, run_id, cycle, previous):
    blob, expected = pack(stage, run_id, cycle, previous)
    receipt, restored = publish(prefix(run_id) + f"cycle_{cycle:02d}.zip", blob)
    if unpack(restored, None, run_id, cycle, previous) != expected:
        raise ValueError("Restored results diverged")
    return {**receipt, "stage_digest": expected, "cycle": cycle}


def fetch(root, require_complete=True):
    from huggingface_hub import HfApi
    api = HfApi()
    base = prefix(root.name)
    info = api.dataset_info(REPO)
    if not info.private:
        raise RuntimeError("Results destination is no longer private")
    names = {x.rfilename for x in info.siblings}
    complete = base + "completion.json" in names
    receipt = json.loads(download(base + "completion.json", info.sha)) if complete else {}
    if require_complete and not complete:
        raise RuntimeError("Final receipt unavailable, use fetch to recover partial results")
    prior = None
    references = []
    for i in range(11):
        name = base + f"cycle_{i:02d}.zip"
        if name not in names:
            break
        ref = receipt["stages"][i] if complete else None
        blob = download(name, ref["revision"] if ref else info.sha)
        prior = unpack(blob, root / f"seed_42/gen_{i:02d}", root.name, i, prior)
        checksum = hashlib.sha256(blob).hexdigest()
        if ref and (ref["stage_digest"] != prior or ref["sha256"] != checksum or ref["file"] != name):
            raise RuntimeError("Pinned receipt mismatch")
        references.append({"sha256": checksum, "stage_digest": prior})
    if complete:
        if receipt["run_id"] != root.name or not receipt["complete"] or len(references) != len(receipt["stages"]):
            raise RuntimeError("Incomplete stage inventory")
        atomic_json(root / "completion.json", receipt)
    if references:
        atomic_json(root / "result_recovery.json", {"revision": info.sha, "complete": complete,
                    "scope": "measurements only, no weights or training state", "stages": references})
    return {"complete": complete, "stages": len(references), "revision": info.sha}
