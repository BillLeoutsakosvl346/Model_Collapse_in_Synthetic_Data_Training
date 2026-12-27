"""Private, bounded, checksummed diagnostic shards. No optimizer or model artifacts."""
import gzip
import hashlib
import io
import json
import re
from pathlib import Path

from ..common import atomic_json, read_json, digest, sha256
from .augmentation import publish, download, REPO

RUN=re.compile(r"\d{8}T\d{6}Z-(smoke|full)-utility-[a-f0-9]{6}")


def prefix(name):
    if not RUN.fullmatch(name):
        raise ValueError("Invalid run ID")
    return "sgd-utility-v1/"+name+"/"


def encode(data):
    return gzip.compress(json.dumps(data,allow_nan=False,sort_keys=True,separators=(",",":")).encode(),mtime=0)


def decode(blob):
    if len(blob)>16_000_000:
        raise ValueError("Excessive measurement bundle")
    with gzip.open(io.BytesIO(blob)) as stream:
        raw = stream.read(60_000_001)
    if len(raw)>60_000_000:
        raise ValueError("Excessive unpacked size")
    return json.loads(raw)


def send(root,r,items,kind,payload):
    name=prefix(root.name)+f"{len(items):03d}-{kind}.json.gz"
    value=dict(id=root.name,signature=r["signature"],input_hash=r["input_hash"],kind=kind,
               previous=items[-1]["sha256"] if items else None,payload=payload)
    blob=encode(value)
    if decode(blob)["id"]!=root.name:
        raise ValueError("Broken export")
    receipt,_=publish(name,blob)
    items.append(receipt)
    atomic_json(root/"exports.json",items)


def read_shard(root,r,receipt,index,kind,prior):
    file=f"{index:03d}-{kind}.json.gz"
    if receipt["file"]!=prefix(root.name)+file:
        raise ValueError("Wrong result path")
    path=root/file
    blob=path.read_bytes() if path.exists() else download(receipt["file"],receipt["revision"])
    if hashlib.sha256(blob).hexdigest()!=receipt["sha256"]:
        raise ValueError("Failed transfer checksum")
    doc=decode(blob)
    if (doc["id"]!=root.name or doc["previous"]!=prior or doc["kind"]!=kind or
        doc["signature"]!=r["signature"] or doc["input_hash"]!=r["input_hash"]):
        raise ValueError("Invalid provenance")
    if not path.exists():
        tmp=path.with_suffix(".partial")
        tmp.write_bytes(blob)
        tmp.replace(path)
    return doc["payload"]


def partial(root,r,revision,files):
    """Recover the verified prefix after a bounded failure. Never write recovery.json."""
    prior=None
    receipts=[]
    n=1 if r["kind"]=="smoke" else 16
    count=0
    for i,kind in enumerate(["inputs"]+["block"]*n*2+["summary"]):
        name=prefix(root.name)+f"{i:03d}-{kind}.json.gz"
        if name not in files:
            break
        blob=download(name,revision)
        item=dict(file=name,revision=revision,sha256=hashlib.sha256(blob).hexdigest())
        payload=read_shard(root,r,item,i,kind,prior)
        if kind=="block":
            count+=len(payload["records"])
        receipts.append(item)
        prior=item["sha256"]
    result=dict(complete=False,records=count,receipts=receipts)
    atomic_json(root/"partial-recovery.json",result)
    return result


def fetch(root,r,require_complete=True):
    from huggingface_hub import HfApi
    path=prefix(root.name)+"complete.json"
    api=HfApi()
    revision=api.dataset_info(REPO).sha
    if not require_complete:
        files=api.list_repo_files(REPO,revision=revision,repo_type="dataset")
        if path not in files:
            return partial(root,r,revision,files)
    proof=json.loads(download(path,revision))
    if proof["id"]!=root.name or proof["signature"]!=r["signature"]:
        raise ValueError("Wrong completion record")
    target=root/"recovery.json"
    if target.exists() and read_json(target)["proof"]!=proof:
        raise RuntimeError("Completion record changed")
    read_all(root,r,proof)
    if not target.exists():
        atomic_json(target,dict(proof=proof,revision=revision))
    return proof


def read_all(root,r,proof=None):
    if proof is None:
        proof=read_json(root/"recovery.json")["proof"]
    n=1 if r["kind"]=="smoke" else 16
    expected=["inputs"]+["block"]*n*2+["summary"]
    prior=None
    data=[]
    for j,(kind,receipt) in enumerate(zip(expected,proof["receipts"],strict=True)):
        row=read_shard(root,r,receipt,j,kind,prior)
        data.append(row)
        prior=receipt["sha256"]
    if digest(data[0]["selections"])!=r["input_hash"] or digest(data[0]["config"])!=r["configuration_sha256"]:
        raise ValueError("Wrong deployed data or settings")
    return data[0],data[1:-1],data[-1]
