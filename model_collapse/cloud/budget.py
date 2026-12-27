"""Pure conservative cost estimates; provider observations stay in the ledger."""

def accrued_cost(d, timestamp, kind=None, *, default_volume_hourly=30 * 0.07 / 730):
    # Apply the provider settlement only to the whole ledger. Filtered historical
    # allocation queries must never inherit the account-wide payment amount.
    settled = d.get("settled_billing")
    if settled and kind in (None, "smoke") and timestamp >= settled["observed_absent_at"]:
        old = set(settled["launch_ids"])
        if old.issubset({x["launch_id"] for x in d["launches"]}):
            recent = {"launches": [x for x in d["launches"] if x["launch_id"] not in old],
                      "volumes": {k:v for k,v in d["volumes"].items() if k not in settled["volume_ids"]}}
            return (settled["provider_total" if kind is None else "setup_with_diagnostic_estimates"]
                    + accrued_cost(recent, timestamp, kind, default_volume_hourly=default_volume_hourly))
    total = 0.0
    for x in d["launches"]:
        if kind == "smoke" and x.get("kind") == "diagnostic":
            # This is a subset of the already charged compute interval, not a second debit.
            total += x.get("validation_estimated_usd", 0.0)
            continue
        if kind and x["kind"] != kind:
            continue
        if x.get("compute_started_at") is not None:
            end = x.get("compute_stopped_at", x.get("stopped_at", timestamp))
            estimate = max(0, end - x["compute_started_at"]) / 3600 * x["compute_hourly_usd"]
        else:
            # Preserve original receipts and conservative historical estimates byte-for-byte.
            end = x.get("stopped_at", timestamp)
            estimate = x.get("estimated_usd", max(0, end - x["created_at"]) / 3600 * x["guard_hourly_usd"])
        total += max(estimate, x.get("actual_usd", 0))
    volumes = dict(d.get("volumes", {}))
    # Read old ledgers without mutation, coalescing repeated resumes of one retained volume.
    for x in d["launches"]:
        vid = x.get("volume_id")
        if not vid or vid in d.get("volumes", {}) or not x.get("volume_retained_since"):
            continue
        previous = volumes.get(vid)
        start = x["volume_retained_since"]
        if previous is None or start < previous["charge_started_at"]:
            volumes[vid] = {"run_id": x.get("run_id"), "charge_started_at": start,
                "hourly_usd": x.get("volume_hourly_usd", default_volume_hourly), "deleted_at": x.get("volume_deleted_at")}
    allowed_runs = {x.get("run_id") for x in d["launches"] if not kind or x["kind"] == kind}
    for volume in volumes.values():
        if volume.get("charge_started_at") is None or (kind and volume.get("run_id") not in allowed_runs and volume.get("kind") != kind):
            continue
        end = volume.get("deleted_at") or timestamp
        total += max(0, end - volume["charge_started_at"]) / 3600 * volume["hourly_usd"]
    return total
