"""One-shot retrieval for the disposable diagnostic. No provisioning or model transfer."""
import argparse
import time
from pathlib import Path
from filelock import FileLock

from model_collapse.cloud.example_utility import cloud, owner, operation
from model_collapse.common import now, atomic_json, read_json, load_secrets


def recover(run_id):
    load_secrets()
    r=owner(run_id)
    if r["kind"]!="full":
        raise ValueError("Expected the main diagnostic")
    root=cloud.RUNS/run_id
    target=root/"report_receipt.json"
    api=cloud.Runpod()
    with FileLock(str(root/"recovery.lock"),timeout=0):
        if target.exists():
            return read_json(target)
        # One bounded observer. The independent provider cutoff and watchdog remain authoritative.
        failures=0
        while True:
            try:
                if cloud.retired(api,r):
                    receipt=operation("fetch",run_id)
                    if receipt["complete"]:
                        result=operation("report",run_id)
                        atomic_json(target,dict(retrieved_at=now(),**result))
                        return result
                    if failures>=3:
                        return receipt
                    failures+=1
                elif now()>r["absolute_deadline"]+3600:
                    raise TimeoutError("Check provider state manually")
                else:
                    failures=0
            except TimeoutError:
                raise
            except (OSError,RuntimeError) as e:
                failures+=1
                if failures>=5:
                    raise RuntimeError("Retrieval failed: "+type(e).__name__) from None
            time.sleep(20 if failures else 90)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("run_id")
    print(recover(parser.parse_args().run_id))
