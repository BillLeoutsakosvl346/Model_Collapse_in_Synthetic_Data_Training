"""Standalone paper figures from a verified augmentation export and two historical controls.

Run from the checkout with python -m scripts.analysis.augmentation_figures PATH_TO_ANALYSIS.
The smoke export uses smaller evaluations and is always plotted separately.
"""
import argparse
import csv
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from model_collapse.analysis.augmentation import CONTROLS, LABELS, controls
from model_collapse.common import atomic_json, read_json, sha256, verify_files, config
from model_collapse.workflow.augmentation import ARM, DEFINITION

COLORS={"real":"#00766C","mixed50":"#CB6432",ARM:"#5641A8"}
OUTPUT_HASH="250a4513a1c3ec5409a65cb28b926a848e35053523708726c6df2c6b36a55c64"


def rows(path):
    with path.open(encoding="utf-8-sig",newline="") as stream:
        return list(csv.DictReader(stream))


def figure(out,name,title,subtitle,axis,curves,*,percent=False,zero=False,updates=False):
    fig=plt.figure(figsize=(7,7),facecolor="white")
    ax=fig.add_axes([.16,.135,.795,.61])
    fig.text(.055,.949,title,color="#162942",va="top",weight="bold",fontsize=17)
    fig.text(.055,.887,subtitle,color="#4B586A",va="top",fontsize=10.6)
    if zero:
        ax.axhline(0,color="#7A8294",lw=1,ls="--")
    for x,y,label,color in curves:
        ax.plot(x,y,label=label,color=color,marker=None if updates else "o",
                markersize=6.5,lw=1.15 if updates else 2.4,markeredgecolor="white",markeredgewidth=.8)
    ax.grid(axis="y",color="#E1E6EB",lw=.8)
    ax.set_axisbelow(True)
    ax.spines[["right","top"]].set_visible(False)
    for edge in ("left","bottom"):
        ax.spines[edge].set_color("#A8B1BF")
    if percent:
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    if not updates:
        ax.set_xticks(curves[-1][0])
    ax.tick_params(length=0,pad=8,colors="#42536A")
    ax.set_ylabel(axis,labelpad=9)
    ax.set_xlabel("Optimizer update" if updates else "Training cycle",labelpad=9)
    legend=fig.legend(loc="upper left",bbox_to_anchor=(.048,.839),frameon=False,ncol=len(curves),
                      fontsize=9.6,handlelength=1.8,columnspacing=1.4)
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    for item in [*fig.texts,legend,ax.xaxis.label,ax.yaxis.label]:
        box=item.get_window_extent(renderer)
        if box.x0<0 or box.y0<0 or box.x1>fig.bbox.x1 or box.y1>fig.bbox.y1:
            raise RuntimeError("Figure would clip a title or label")
    fig.savefig(out/(name+".png"),dpi=180)
    plt.close(fig)


def render(folder):
    folder=Path(folder)
    verify_files(folder,read_json(folder/"manifest.json")["files"])
    meta=read_json(folder/"summary.json")
    smoke=meta["smoke"]
    expected=2 if smoke else 10
    measured=rows(folder/"metrics.csv")
    if [int(m["cycle"]) for m in measured]!=list(range(expected+1)):
        raise ValueError("Partial trajectory")
    out=folder.parent/("figures-"+str(time.time_ns()))
    out.mkdir(exist_ok=False)
    participants=[ARM] if smoke else list(LABELS)
    trajectories={ARM:measured}
    probe={ARM:rows(folder/"per_update.csv")}
    inputs={"new_analysis":sha256(folder/"manifest.json")}
    if not smoke:
        tests,updates=controls(config(DEFINITION/"full.yaml"))
        verify_files(CONTROLS,{"output_metrics.csv":OUTPUT_HASH})
        inputs.update({f:sha256(CONTROLS/f) for f in ("compatibility.json","test_trajectory.csv","output_metrics.csv","per_update.csv")})
        outputs=rows(CONTROLS/"output_metrics.csv")
        for arm in ("real","mixed50"):
            ref={int(x["cycle"]):x for x in outputs if x["arm"]==arm}
            if ref[0]["continuation_tokens_sha256"]!=measured[0]["continuation_tokens_sha256"]:
                raise RuntimeError("Baseline output tokens differ. Check the probe before combining.")
            trajectories[arm]=[{**x,**ref[int(x["cycle"])]} for x in tests if x["arm"]==arm]
            probe[arm]=[x for x in updates if x["arm"]==arm and int(x["step"])<=790]
    detail="Validation run only  /  2 cycles  /  800 pairs per cycle" if smoke else "SmolLM2-135M  /  greedy continuations  /  fixed real evaluation"
    for key,title,axis,percent in [
        ("test_perplexity","How well does the model predict real text?","Test perplexity",False),
        ("token_entropy_nats","Pooled token entropy","Entropy (nats)",False),
        ("mean_within_entropy_nats","Entropy within a continuation","Mean entropy (nats)",False),
        ("mean_within_repeated_4gram_rate","Repetition within a continuation","Mean repeated 4-gram share",True),
        ("distinct_2","Distinct two-token phrases","Distinct-2",True),
        ("distinct_3","Distinct three-token phrases","Distinct-3",True)]:
        curves=[(list(range(expected+1)),[float(x[key]) for x in trajectories[arm]],LABELS[arm],COLORS[arm])
                for arm in participants]
        figure(out,key,title,detail,axis,curves,percent=percent)
    curves=[]
    limit=14 if smoke else 790
    for arm in participants:
        data=probe[arm][:limit]
        if [int(x["step"]) for x in data]!=list(range(1,limit+1)):
            raise ValueError("Probe update coverage differs")
        curves.append((np.arange(0,limit+1),[float(data[0]["no_update_probe_perplexity"])]+[
            float(r["mixed_probe_perplexity"]) for r in data],LABELS[arm],COLORS[arm]))
    figure(out,"matched_steps","Predictions at equal update counts",
           "Fixed 128-pair validation probe  /  first "+str(limit)+" updates","Probe perplexity",curves,updates=True)
    terms=[r for r in rows(folder/"source_summary.csv") if r["population"]=="all_updates"]
    for key,title,axis,keys in [
        ("effects","How does each source affect predictions?","Mean conditional change in probe NLL",
         ["real_conditional_delta_nll","synthetic_conditional_delta_nll"]),
        ("loss","Where does the training loss come from?","Contribution to token-weighted NLL",
         ["token_weighted_real_nll","token_weighted_synthetic_nll"]),
        ("gradients","How large are the gradient contributions?","Mean L2 norm per update",
         ["mean_real_gradient_norm","mean_synthetic_gradient_norm","mean_combined_gradient_norm"])]:
        curves=[(list(range(1,expected+1)),[float(r[field]) for r in terms],label,color) for field,label,color in
                zip(keys,["Real","Synthetic","Combined"],COLORS.values())]
        figure(out,key,title,detail if smoke else "Augmented condition  /  all updates, including the final batch",
               axis,curves,zero=key=="effects")
    atomic_json(out/"manifest.json",dict(analysis=sha256(__file__),inputs=inputs,
                numpy=np.__version__,matplotlib=matplotlib.__version__,run_id=meta["run_id"],
                files={x.name:sha256(x) for x in out.glob("*.png")}))
    return out


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    print(render(parser.parse_args().folder))
