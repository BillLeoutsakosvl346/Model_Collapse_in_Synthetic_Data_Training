"""Reproduce the augmentation figures and validate the results without checkpoint files."""
from __future__ import annotations

import csv
import hashlib
import math
import time
from pathlib import Path

import numpy as np

from ..common import PROJECT, read_json, atomic_json, digest, sha256, verify_files
from ..workflow import augmentation as aug, completion, sgd_validation
from .sgd_effects import _collect_updates, _csv, source_summary

CONTROLS = (PROJECT / "reports/20261114T150912Z-full-completion64-mixtures/generated"
            / "source-effects-20261114-v2")
COUNTS = {"validation":476608,"test":467392}
LABELS = {"real":"100k real", "mixed50":"50% replacement", aug.ARM:"Real + greedy",
          "extra_real":"200k real", "sampled50":"Real + sampled", "best10":"Real + best of ten"}
GREEDY = PROJECT/"reports/20261219T195320Z-full-aug50-5a15e6/records"
GREEDY_FILES = {"metrics.csv":"18bd134f72f63c85b2b0fcc8508fd83ab990195c1992cd501ae21cb8d161b22d",
                "per_update.csv":"ae8e8216269e7fb1b77c8f4c1a1212afbac455091e81ad2367e7faad212a2898"}


def controls(c):
    aug.validate(c)
    verify_files(CONTROLS,{"compatibility.json":"64f8e037bbaaf13766cf7a1bb616f4ea392396dbda6ad37907edd089c1abbf37",
        "test_trajectory.csv":"5bf8eeea59d48a28ef8b42f57c5cb1b10f4771dc2d912ca5b71c26aa58eb940a",
        "per_update.csv":"c2da0cc20ff7883edb8fa2bb8c0c3b553fb6345d69b14bec57923e7df4ffb684"})
    shared=read_json(CONTROLS/"compatibility.json")["shared_contract"]
    if (shared["bank_manifest_sha256"]!=aug.BANK or shared["baseline_weights_sha256"]!=aug.BASE
            or shared["primary_scored_tokens"]!=COUNTS
            or any({"train_pairs_per_cycle":10000,"generation_decoder":"greedy"}.get(k,c.get(k))!=v
                   for k,v in shared["settings"].items())):
        raise RuntimeError("Historical scientific settings differ")
    def table(name):
        with (CONTROLS/name).open(encoding="utf-8-sig",newline="") as f:
            return [x for x in csv.DictReader(f) if x["arm"] in ("real","mixed50")]
    tests,updates=table("test_trajectory.csv"),table("per_update.csv")
    for arm in ("real","mixed50"):
        u=[x for x in updates if x["arm"]==arm]
        t=[x for x in tests if x["arm"]==arm]
        if ([int(x["cycle"]) for x in t]!=list(range(11)) or abs(float(t[0]["test_nll"])-2.888034399)>1e-6
                or [int(x["step"]) for x in u]!=list(range(1,791))
                or sum(int(x["real_pairs"]) for x in u)!=(100000 if arm=="real" else 50000)):
            raise RuntimeError("Control trajectory or source counts changed")
    if len(tests)!=22 or len(updates)!=1580 or any(x["probe_identity"]!=aug.PROBE for x in updates):
        raise RuntimeError("Partial historical comparison")
    if c["experiment_id"] != aug.DEFINITION.name:
        verify_files(GREEDY,GREEDY_FILES)
        with (GREEDY/"metrics.csv").open(encoding="utf-8-sig",newline="") as f:
            t=list(csv.DictReader(f))
        with (GREEDY/"per_update.csv").open(encoding="utf-8-sig",newline="") as f:
            u=list(csv.DictReader(f))
        if ([int(r["cycle"]) for r in t]!=list(range(11)) or [int(r["step"]) for r in u]!=list(range(1,1571))
                or any(r["probe_identity"]!=aug.PROBE for r in u)):
            raise RuntimeError("Greedy augmentation control is incomplete")
        tests.extend(t)
        updates.extend(u)
    if c["experiment_id"]==aug.BEST:
        from .best_of_ten import historical
        t,u=historical(c)
        tests=[r for r in tests if r["arm"]!="mixed50"]+t
        updates=[r for r in updates if r["arm"]!="mixed50"]+u
    return tests,updates


def verify_extra(c, stage, cycle, previous, line, gen):
    count=c["train_pairs_per_cycle"]//2
    authentic=aug.is_real(c)
    if (line["generator_weights_sha256"]!=(None if authentic else previous)
            or line["synthetic_pairs"]!=(0 if authentic else count)
            or line["real_pairs"]!=(2*count if authentic else count)
            or line["synthetic_fraction"]!=c["synthetic_fraction"] or line["data_kind"]!=c["arm_id"]):
        raise RuntimeError("Additional source counts or generator changed")
    if c["arm_id"]!=aug.ARM:
        if (line["extra_evidence_sha256"]!=digest(gen) or line["extra_target_source"]!=c["extra_target_source"]
                or line["answer_manifest"]!=c.get("answer_manifest")
                or line["original_pairs"]!=count or line["added_pairs"]!=count):
            raise RuntimeError("Additional source manifest differs")
    if authentic:
        if (gen["source"]!="fineweb" or gen["generated"] is not False or gen["seconds"]!=0
                or gen["source_collection"]!=line["source_collection"] or gen["prompt_count"]!=count
                or gen["answer_manifest"]!=c["answer_manifest"] or line["generation_manifest_sha256"] is not None):
            raise RuntimeError("Invalid authentic-target evidence")
    else:
        aug.audit_generation(gen,previous,count,c,cycle-1,"training")
        if c["experiment_id"]==aug.BEST:
            from .best_of_ten import verify_grading
            verify_grading(c,stage,cycle,line,gen)
        if sha256(stage/"generation.json")!=line["generation_manifest_sha256"]:
            raise RuntimeError("Generation manifest differs")


def verify(root):
    root=Path(root)
    final=read_json(root/"completion.json")
    recovery=read_json(root/"result_recovery.json")
    base=root/"seed_42/gen_00"
    c=read_json(base/"config.json")
    aug.validate(c)
    smoke=c["kind"]=="smoke"
    n=c["train_pairs_per_cycle"]
    steps=aug.update_count(c)
    if (not final["complete"] or not recovery["complete"] or final["run_id"]!=root.name
            or final["bulk_recovery"] or final["training_updates"]!=steps*c["generations"]
            or final["extra_replay_updates"]!=int(smoke) or len(final["stages"])!=c["generations"]+1
            or final["disposal"][-1]["retained_initializer"] is not None
            or read_json(base/"source_bundle.json")["runtime_sha256"]!=final["runtime"]
            or sha256(base/"calibration_receipt.json")!=aug.CALIBRATION):
        raise RuntimeError("Invalid completion evidence")
    previous, parent, prior = aug.BASE, None, None
    epochs=[]
    for i,ref in enumerate(final["stages"]):
        stage=root/f"seed_42/gen_{i:02d}"
        seal=read_json(stage/"stage_completion.json")
        verify_files(stage,seal["files"])
        if (seal["prior_stage"]!=prior or seal["run_id"]!=root.name or seal["cycle"]!=i
                or digest(seal)!=ref["stage_digest"] or recovery["stages"][i]["stage_digest"]!=digest(seal)):
            raise RuntimeError("Export chain mismatch")
        prior=digest(seal)
        m=read_json(stage/"metrics.json")
        exec_info=read_json(stage/"execution.json")
        if (exec_info["runtime"]!=final["runtime"] or exec_info["configuration"]!=final["configuration"]
                or m["generation"]!=i or set(m["secondary"])!=set(c["secondary_corpora"])
                or (smoke and m["direct_nll_error"]>1e-5)):
            raise RuntimeError("Wrong deployment, secondary sets or NLL")
        for key,count in COUNTS.items():
            value=m[key]
            if (value["scored_tokens"]!=(8192 if smoke else count) or not math.isfinite(value["loss"])
                    or not math.isclose(value["perplexity"],math.exp(value["loss"]),rel_tol=1e-9)):
                raise RuntimeError("Incorrect continuation evaluation")
            if c["experiment_id"]==aug.BEST:
                details=read_json(stage/(key+"_sequences.json"))
                nll=np.asarray(details["sequence_mean_nll"],dtype=float)
                counts=np.asarray(details["scored_tokens_per_sequence"])
                if (counts.shape!=(value["scored_tokens"]//64,) or not np.all(counts==64)
                        or nll.shape!=counts.shape or not np.all(np.isfinite(nll))
                        or abs(float(np.mean(nll))-value["loss"])>1e-5):
                    raise ValueError("Held-out sequence scores disagree with aggregate evaluation")
        aug.audit_generation(read_json(stage/"probe_generation.json"),m["weights_sha256"],c["probe_count"],
                             aug.probe_config(c),i,"probe")
        probe=np.load(stage/"probe_tokens.npy")
        if (probe.shape!=(c["probe_count"],64) or
                hashlib.sha256(probe.astype(np.int32).tobytes()).hexdigest()!=m["probe"]["continuation_tokens_sha256"]):
            raise RuntimeError("Output probe changed")
        row={"arm":c["arm_id"],"cycle":i, "updates":steps*i, "elapsed_seconds":exec_info["elapsed_seconds"],
             "estimated_compute_usd":exec_info["rate"]*exec_info["elapsed_seconds"]/3600,
             "export_seconds":ref["export_seconds"], "test_nll_median":m["test"]["median_example_nll"],
             "test_nll_p95":m["test"]["p95_example_nll"],**m["probe"]}
        for key in COUNTS:
            row[key+"_nll"]=m[key]["loss"]
            row[key+"_perplexity"]=m[key]["perplexity"]
            if c["experiment_id"]==aug.BEST:
                row[key+"_nll_median"]=m[key]["median_example_nll"]
                row[key+"_nll_p95"]=m[key]["p95_example_nll"]
        if i:
            t=read_json(stage/"training.json")
            line=t["lineage"]
            frozen=read_json(stage/"training_input/manifest.json")
            gen=read_json(stage/"generation.json")
            verify_extra(c,stage,i,previous,line,gen)
            if c["experiment_id"]==aug.BEST and i>1:
                if gen["provenance"]["grader"]!=read_json(root/"seed_42/gen_01/generation.json")["provenance"]["grader"]:
                    raise RuntimeError("Scoring reference drift")
            if (t!=m["training"] or t["global_step"]!=i*steps or t["selected_weights_sha256"]==previous
                    or line["initializer_weights_sha256"]!=previous
                    or line["optimizer_parent_sha256"]!=parent or t["optimizer_parent_sha256"]!=parent
                    or line["source_collection"]!=f"cycle_{i:02d}" or line["extra_manifest"]!=c["extra_manifest"]
                    or line["bank_manifest_sha256"]!=aug.BANK or line["target_sha256"]!=gen["continuation_tokens_sha256"]
                    or frozen["lineage"]!=line or frozen["scored_targets"]!=n*64 or t["training_blocks"]!=n
                    or m["training_evaluation"]["scored_tokens"]!=n*64):
                raise RuntimeError("Training handoff or token count differs")
            completion.verify_stage(stage,c,line,update_probe_identity=aug.PROBE)
            labels=np.load(stage/"source_labels.npy")
            if not np.array_equal(labels,aug.source_labels(n//2,aug.is_real(c))):
                raise RuntimeError("Source labels moved")
            records,_=sgd_validation._records(stage,expected_steps=range((i-1)*steps+1,i*steps+1))
            checks=sgd_validation.audit_records(records,labels,c,i)
            audit=read_json(stage/"audit.json")
            if smoke and i==2 and sgd_validation.audit_replay(stage,records,expected_step=8)!=audit["replay"]:
                raise RuntimeError("Interrupted step does not reproduce")
            if (checks["final_batch_pairs"]!=32 or any(audit[k]!=v for k,v in checks.items())
                    or audit["state"]["global_step"]!=i*steps or not audit["terminal_reloaded"]
                    or (smoke and i==2 and audit["replay"]["replayed_first_step"]!=8)):
                raise RuntimeError("Incomplete optimizer, tail or diagnostic evidence")
            previous=t["selected_weights_sha256"]
            parent=t["state_files"]["optimizer_state/cycle.pt"]
            row.update(optimization_loss=read_json(stage/"training_history.json")[0]["train_loss"],
                post_epoch_training_nll=m["training_evaluation"]["loss"], target_tokens=n*64,
                peak_gpu_bytes=t["peak_allocated_gpu_bytes"],training_seconds=t["seconds"],
                generation_seconds=gen["seconds"],real_pairs=line["real_pairs"],synthetic_pairs=line["synthetic_pairs"])
        if previous!=m["weights_sha256"]:
            raise RuntimeError("Evaluation weights mismatch")
        epochs.append(row)
    return c,epochs


def forecast(root):
    base=read_json(root/"seed_42/gen_00/metrics.json")
    sec=base["secondary_benchmark"]
    full_times=[]
    gen_seconds=eval_seconds=grading=fit=0.
    for i in [1,2]:
        stage=root/f"seed_42/gen_{i:02d}"
        records,_=sgd_validation._records(stage)
        full_times.extend(r["step_seconds"] for r in records if r["total_scored_targets"]==8192)
        g=read_json(stage/"generation.json")
        gen_seconds+=g["seconds"]
        grading+=g.get("scoring_seconds",0)
        fit+=g.get("reference_seconds",0)
        eval_seconds+=read_json(stage/"metrics.json")["training_evaluation"]["seconds"]
    sec_per_step=float(np.mean(full_times))
    cfg=read_json(root/"seed_42/gen_00/config.json")
    real=aug.is_real(cfg)
    best=cfg["experiment_id"]==aug.BEST
    if real:
        # Only the three fixed output probes are generated in this smoke test.
        gen_seconds=sum(read_json(root/f"seed_42/gen_{i:02d}/probe_generation.json")["seconds"] for i in range(3))
    gen_rate=(96 if real else 8000 if best else 800)*64/gen_seconds
    primary_rate=1600*64/eval_seconds
    secondary_rate=sec["scored_tokens"]/sec["seconds"]
    export_s=max(r["export_seconds"] for r in read_json(root/"completion.json")["stages"])
    parts=dict(training=1570*sec_per_step, generation=((0 if real else 100000)+11*256)*64/gen_rate,
               primary=(sum(COUNTS.values())*11+12800000+10*COUNTS["validation"])/primary_rate,
               secondary=11*base["secondary_full_tokens"]/secondary_rate, export=11*export_s)
    if best:
        # Preserve the measured cost of a partially filled final generation batch.
        parts.update(generation=gen_seconds*(313*10*10)/(13*10*2),
                     scoring=grading*125+fit,
                     greedy_probes=sum(read_json(root/f"seed_42/gen_{i:02d}/probe_generation.json")["seconds"]
                                       for i in range(3))*11*8/3)
    central=sum(parts.values())+600
    padded=central*1.5+300
    return dict(seconds_by_task=parts,seconds=central,padded_seconds=padded,
                full_update_seconds=sec_per_step,generated_tokens_per_second=gen_rate,
                primary_tokens_per_second=primary_rate,secondary_tokens_per_second=secondary_rate,
                max_stage_export_seconds=export_s,forecast_gpu_usd=central*.57/3600,
                padded_guard_usd=padded*.64/3600)


def report(root,out=None):
    root=Path(root)
    c,epochs=verify(root)
    smoke=c["kind"]=="smoke"
    current=c["arm_id"]
    rows,layers,summary,inputs=_collect_updates(root,{current:root},verified_config=c)
    for row in rows:
        if current=="best10":
            total=row["real_weighted_training_nll"]+row["synthetic_weighted_training_nll"]
            strength=row["real_gradient_norm"]+row["synthetic_gradient_norm"]
            row["cancellation_vs_sum"]=1-row["total_gradient_norm"]/strength if strength else None
            for name in ("real","synthetic"):
                row[name+"_loss_share"]=row[name+"_weighted_training_nll"]/total if total else None
        for name in ("real","synthetic"):
            row[name+"_symmetric_allocation"]=(row[name+"_conditional_delta_nll"]+row[name+"_only_delta_nll"])/2
    sources=source_summary(rows)
    out=Path(out) if out else PROJECT/"reports"/root.name/"generated"/f"analysis-{time.time_ns()}"
    out.mkdir(parents=True,exist_ok=False)
    secondary=[]
    for epoch in epochs:
        m=read_json(root/f"seed_42/gen_{epoch['cycle']:02d}/metrics.json")
        secondary.extend(dict(cycle=epoch["cycle"],corpus=name,**value) for name,value in m["secondary"].items())
    for name,values in (("metrics",epochs),("per_update",rows),("per_layer",layers),("source_summary",sources),
                        ("secondary",secondary),("probe_effects",summary)):
        _csv(out/(name+".csv"),values)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    old_tests,old_rows=([],[]) if smoke else controls(c)
    if not smoke:
        for file in ("compatibility.json","test_trajectory.csv","per_update.csv"):
            inputs["historical/"+file]=sha256(CONTROLS/file)
        if current!=aug.ARM:
            inputs.update({"greedy/"+k:v for k,v in GREEDY_FILES.items()})
            reference=next(x for x in old_tests if x["arm"]==aug.ARM and int(x["cycle"])==0)
            if reference["continuation_tokens_sha256"]!=epochs[0]["continuation_tokens_sha256"]:
                raise RuntimeError("Pretrained output probe differs from greedy baseline")
            _csv(out/"comparison.csv",[{k:r[k] for k in ("arm","cycle","test_nll","test_perplexity")}
                                        for r in old_tests+epochs])
    def plot(name,x,y,lines):
        fig,ax=plt.subplots(figsize=(6,6),layout="constrained")
        for index,(points,key,label) in enumerate(lines):
            ax.plot([int(r[x]) for r in points],[float(r[key]) for r in points],
                    label=label,lw=2 if x=="cycle" else 1,marker="o" if x=="cycle" else None,
                    color=("#128585","#ba4a41","#6147ad","#20519d","#c28c21")[index])
        ax.set(xlabel="Training cycle" if x=="cycle" else "Optimizer update",ylabel=y)
        ax.set_title(("Pipeline check · " if smoke else "")+y,loc="left",weight="bold")
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(alpha=.2)
        ax.legend(frameon=False)
        fig.savefig(out/(name+".png"),dpi=170)
        plt.close(fig)
    if current=="best10":
        from .best_of_ten import selection_report
        selection_report(root,epochs,out,plot,inputs)
    for name,x,points,key,title in (
        ("test","cycle",old_tests+epochs,"test_perplexity","Real test perplexity"),
        ("update_probe","step",old_rows+rows,"mixed_probe_perplexity","128-pair probe perplexity")):
        plot(name,x,title,[([r for r in points if r["arm"]==arm],key,label) for arm,label in LABELS.items()
                           if arm==current or (not smoke and any(r["arm"]==arm for r in old_tests))])
    all_epochs=[s for s in sources if s["population"]=="all_updates"]
    for name,title,keys in (("loss","Training NLL contribution",["token_weighted_real_nll","token_weighted_synthetic_nll"]),
        ("gradients","Mean gradient norm",["mean_real_gradient_norm","mean_synthetic_gradient_norm","mean_combined_gradient_norm"]),
        ("effects","Immediate conditional change in probe NLL",["real_conditional_delta_nll","synthetic_conditional_delta_nll"])):
        plot(name,"cycle",title,[(all_epochs,key,label) for key,label in zip(keys,["Real","Synthetic","Combined"])
                                 if not aug.is_real(c) or label=="Real"])
    for key in ("token_entropy_nats","distinct_2","distinct_3","repeated_4gram_rate",
                "mean_within_repeated_4gram_rate","mean_within_entropy_nats"):
        series=[(epochs,key,LABELS[current])]
        if not smoke and current=="best10":
            for arm in ("sampled50","extra_real",aug.ARM):
                series.append(([r for r in old_tests if r["arm"]==arm],key,LABELS[arm]))
        elif not smoke and current!=aug.ARM:
            series.insert(0,([r for r in old_tests if r["arm"]==aug.ARM],key,LABELS[aug.ARM]))
        plot(key,"cycle",key.replace("_"," ").capitalize(),series)
    replay=read_json(root/"seed_42/gen_02/audit.json").get("replay",{}).get("abandoned_recorded_updates",0)
    result=dict(run_id=root.name,report=str(out),logical_updates=len(rows),physical_updates=len(rows)+replay,
                smoke=smoke, c10_test_ppl=None if smoke else epochs[-1]["test_perplexity"],
                forecast=forecast(root) if smoke else None)
    if not smoke:
        result["delta_test_nll_vs_controls"]={r["arm"]:epochs[-1]["test_nll"]-float(r["test_nll"])
                                             for r in old_tests if int(r["cycle"])==10}
    atomic_json(out/"summary.json",dict(result,epochs=epochs,sources=sources,effects=summary))
    atomic_json(out/"manifest.json",dict(input_hashes=inputs,recovery_sha256=sha256(root/"result_recovery.json"),
                analysis_sha256=sha256(__file__),numpy=np.__version__,matplotlib=matplotlib.__version__,
                files={p.name:sha256(p) for p in out.iterdir()}))
    return result
