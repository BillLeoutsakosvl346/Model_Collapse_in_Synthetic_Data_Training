"""Descriptive split-probe check. Never fit a selector to validation or test text."""
import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from model_collapse.common import PROJECT, read_json, verify_files, sha256, atomic_json

ARMS = {
    "sampled50": ("20261221T103239Z-full-augsample-0d3c53","verified-20261222"),
    "best10": ("20261222T100856Z-full-augbest10-d62f6f","verified-20261223")
}


def ranks(x):
    assert (np.diff(np.sort(x,axis=-1),axis=-1)>0).all()
    return x.argsort(axis=-1).argsort(axis=-1)


def analyse(out):
    evidence={}
    documents=None
    records=[]
    rng=np.random.default_rng(42)
    masks=np.zeros((200,128))
    for mask in masks:
        mask[rng.permutation(128)[:64]]=1/64
    for arm,(run,analysis) in ARMS.items():
        folder=PROJECT/"reports"/run/"generated"/analysis
        manifest=read_json(folder/"manifest.json")
        verify_files(folder,manifest["files"])
        evidence[run]=sha256(folder/"manifest.json")
        with (folder/"per_update.csv").open(encoding="utf-8-sig",newline="") as stream:
            updates=list(csv.DictReader(stream))
        assert len(updates)==1570
        y=[]
        losses=[]
        for i in range(1,11):
            rel=f"seed_42/gen_{i:02d}"
            stage=PROJECT/"runs"/run/rel
            seal=read_json(stage/"diagnostics_manifest.json")
            for path in ["diagnostics_manifest.json",seal["scores_path"]]:
                assert sha256(stage/path)==manifest["input_hashes"][f"{arm}/{rel}/{path}"]
            with np.load(stage/seal["scores_path"],allow_pickle=False) as z:
                if documents is None:
                    documents=z["documents"].copy()
                assert np.array_equal(documents,z["documents"]) and len(np.unique(documents))==128
                assert (z["counts"]==64).all()
                assert np.array_equal(z["steps"],np.arange((i-1)*157+1,i*157+1))
                u=[updates[n-1] for n in z["steps"]]
                assert [int(r["total_scored_targets"]) for r in u]==[8192]*156+[2048]
                assert all(r["arm"]==arm and r["attempt_id"]==seal["attempt_id"] for r in u)
                # Positive means adding the synthetic terms improved predictions.
                diff=(z["real"]-z["mixed"])/64
                assert np.max(np.abs(diff.mean(1)+[float(r["synthetic_conditional_delta_nll"]) for r in u]))<1e-10
                y.append(diff[:-1])
                losses.append([float(r["synthetic_source_mean_nll"]) for r in u[:-1]])
        y=np.stack(y)
        left=(y.reshape(-1,128)@masks.T).T.reshape(200,10,156)
        right=2*y.mean(axis=2)-left
        for method,score in [("probe_A_gain",left),("synthetic_training_loss",np.broadcast_to(losses,left.shape))]:
            rank=ranks(score)
            rho=((rank-77.5)*(ranks(right)-77.5)).mean(axis=-1)/np.var(np.arange(156))
            for group in range(4):
                heldout=right[rank//39==group].reshape(200,10,39)
                gain=heldout.mean((0,2))
                records.append(dict(arm=arm,ranking=method,quartile=group+1,mean_gain_nats=float(gain.mean()),
                                    mean_rank_correlation=float(rho.mean()),cycles_with_mean_gain=int((gain>0).sum()),
                                    **{f"cycle_{i+1}":float(g) for i,g in enumerate(gain)}))
        print(arm,"full probe loss vs benefit rank correlation",np.mean((ranks(np.array(losses))-77.5)*(ranks(y.mean(2))-77.5))/np.var(np.arange(156)))
    out.mkdir(parents=True,exist_ok=False)
    with (out/"transfer.csv").open("w",encoding="utf-8",newline="") as fh:
        writer=csv.DictWriter(fh,fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    fig,ax=plt.subplots(figsize=(6.3,5.55),dpi=160)
    fig.subplots_adjust(left=.16,right=.965,top=.76,bottom=.235)
    fig.text(.045,.94,"Does an update help other documents?",size=16.5,weight="bold",color="#20354b")
    fig.text(.045,.885,"Rank updates on 64 real documents. Measure the effect on the other 64.",fontsize=10,color="#334c66")
    for j,(arm,label,color) in enumerate([("sampled50","One random draw","#6343ad"),("best10","Best of ten","#b02e58")]):
        values=[r["mean_gain_nats"]*1e6 for r in records if r["arm"]==arm and r["ranking"]=="probe_A_gain"][::-1]
        rect=ax.bar(np.arange(4)+(.19 if j else -.19),values,width=.35,color=color,label=label,zorder=3)
        ax.bar_label(rect,fmt="%+.0f",padding=3,fontsize=9,color=color)
    ax.set_xticks(range(4),["Best 25%","Second","Third","Worst 25%"])
    ax.set_ylim(-510,86)
    ax.grid(axis="y",color="#e2e8ee",lw=.8)
    ax.axhline(0,color="#35485c",lw=1)
    ax.spines[["top","right","left"]].set_visible(False)
    ax.tick_params(length=0,pad=6,colors="#23344a")
    ax.set_ylabel("Reduction in real NLL per update (× 10⁻⁶)",fontsize=10.4,labelpad=9)
    fig.legend(loc="upper center",bbox_to_anchor=(.50,.86),ncol=2,frameon=False)
    fig.text(.045,.123,"Positive values mean the synthetic part helped relative to the real part alone.",size=9.4,color="#20354b",weight="bold")
    fig.text(.045,.045,"1,560 full updates per run, ranked within each cycle. Averages over 200 paired\nsplits of the same 128 validation documents. These are one-step effects.",size=9.4,color="#334c66")
    fig.savefig(out/"transfer.png")
    plt.close(fig)
    atomic_json(out/"manifest.json",dict(input_report_sha256=evidence,code=sha256(__file__),
        matplotlib=matplotlib.__version__,numpy=np.__version__,seed=42,splits=200,full_batches_per_run=1560,
        note="Retrospective check only. No example-level attribution or training. Positive is a reduction in NLL.",
        files={f.name:sha256(f) for f in out.iterdir()}))


if __name__=="__main__":
    analyse(Path(sys.argv[1]))
