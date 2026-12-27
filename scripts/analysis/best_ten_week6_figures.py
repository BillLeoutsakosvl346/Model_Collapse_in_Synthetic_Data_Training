"""Generate the Week 6 figures and rescore smaller candidate sets without training."""
from pathlib import Path
import sys
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, FormatStrFormatter
from model_collapse.common import PROJECT, read_json, atomic_json, sha256, verify_files

ID = "20261222T100856Z-full-augbest10-d62f6f"
BEST = PROJECT/"reports/20261222T100856Z-full-augbest10-d62f6f/generated/verified-20261223"
SINGLE = PROJECT/"reports/20261221T103239Z-full-augsample-0d3c53/generated/verified-20261222"
COLOURS = {"sampled50":"#6540B2", "best10":"#AE315E", "real":"#53647A", "extra_real":"#007468",
           "first":"#286696", "selected":"#AE315E"}
MARKERS = dict(zip(COLOURS,"^Dso^D"))
INK = "#263C54"
plt.rcParams.update({"font.size":11.9, "text.color":INK, "axes.labelcolor":INK, "xtick.color":INK,
                     "ytick.color":INK,"axes.edgecolor":"#93a4b7","axes.spines.top":False,
                     "axes.spines.right":False, "font.family":"DejaVu Sans"})

def rows(folder, name):
    with (folder/(name+".csv")).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))

def series(folder, name, key, group=None):
    return [float(r[key]) for r in rows(folder, name)
            if group is None or group==r.get("population", r.get("group", r.get("arm")))]

def figure(paired=False):
    fig, panels = plt.subplots(2 if paired else 1,1,figsize=(7,6.12 if paired else 5.6),squeeze=False)
    fig.subplots_adjust(left=.133,bottom=.092,top=.855,right=.976,hspace=.45)
    return fig, list(panels[:,0])

def axis(a, title, low, high, ticks, fmt):
    a.set_title(title, fontsize=12.8, weight="bold",loc="left",pad=8)
    a.set_ylim(low,high)
    a.set_yticks(ticks)
    a.yaxis.set_major_formatter(fmt)
    a.grid(axis="y",color="#dce4ec",lw=.8)
    a.set_axisbelow(True)
    a.tick_params(length=0,pad=5,labelsize=10.6)
    a.set_xlabel("Training cycle",labelpad=4)
    a.margins(x=.025)

def line(ax, values, key, label):
    x=range(11-len(values),11)
    assert len(x) in (10,11)
    ax.set_xticks(list(x))
    ax.plot(x,values,marker=MARKERS[key],mec="white",mew=.7,ms=7.6,lw=2.2,ls="--" if key=="real" else "-",
            label=label,color=COLOURS[key])

def save(fig,out,name):
    h,l=fig.axes[0].get_legend_handles_labels()
    fig.legend(h,l,ncol=len(h),loc="upper center",bbox_to_anchor=(.52,.998),frameon=False,
               handlelength=2.1,handletextpad=.45,columnspacing=1.35,fontsize=11.2)
    fig.savefig(out/(name+".png"),dpi=180,facecolor="white")
    plt.close(fig)

def main(out):
    out.mkdir(parents=True,exist_ok=False)
    for folder in (BEST,SINGLE):
        verify_files(folder,read_json(folder/"manifest.json")["files"])
    evidence={f.parent.parent.parent.name:sha256(f/"manifest.json") for f in (BEST,SINGLE)}
    fig,(a,)=figure()
    axis(a,"Test perplexity on real continuations",17.68,17.975,
         [17.70,17.75,17.80,17.85,17.90,17.95],FormatStrFormatter("%.2f"))
    for arm,label in [("real","100k real"),("extra_real","200k real"),("sampled50","One draw"),("best10","Best of ten")]:
        line(a,series(BEST,"comparison","test_perplexity",arm),arm,label)
    save(fig,out,"perplexity")

    fig,(a,b)=figure(True)
    axis(a,"A   Repeated four-token phrases within each answer",0,.0086,
         [0,.002,.004,.006,.008],PercentFormatter(1,1))
    axis(b,"B   Distinct token pairs across the whole set",.43,.524,[.44,.46,.48,.50,.52],PercentFormatter(1,0))
    for arm,label in [("first","First draw"),("selected","Selected answer")]:
        line(a,series(BEST,"selection","mean_within_repeated_4gram_rate",arm),arm,label)
        line(b,series(BEST,"selection","distinct_2",arm),arm,label)
    save(fig,out,"candidates")

    fig,(a,)=figure()
    axis(a,"Effect of adding the synthetic gradient  (NLL × 1,000)",-.105,.82,
         [-.1,0,.1,.2,.3,.4,.5,.6,.7,.8],FormatStrFormatter("%.1f"))
    a.axhline(0,color="#798799",ls="--",lw=1)
    for folder,arm,label in [(SINGLE,"sampled50","One draw"),(BEST,"best10","Best of ten")]:
        line(a,1000*np.asarray(series(folder,"source_summary","synthetic_conditional_delta_nll","all_updates")),arm,label)
    save(fig,out,"updates")

    fig,(a,b)=figure(True)
    axis(a,"A   Repeated four-token phrases within each output",.274,.367,
         [.28,.30,.32,.34,.36],PercentFormatter(1,0))
    axis(b,"B   Distinct token pairs across all 256 outputs",.375,.433,[.38,.39,.40,.41,.42,.43],PercentFormatter(1,0))
    for folder,arm,label in [(SINGLE,"sampled50","One draw"),(BEST,"best10","Best of ten")]:
        line(a,series(folder,"metrics","mean_within_repeated_4gram_rate"),arm,label)
        line(b,series(folder,"metrics","distinct_2"),arm,label)
    save(fig,out,"outputs")

    # Restrict eligibility to prefixes of the recorded ten draws for each prompt.
    # This holds the historical generator fixed, so the results cannot predict test NLL.
    arrays=[]
    for i in range(1,11):
        stage=PROJECT/"runs"/ID/f"seed_42/gen_{i:02d}"
        path=stage/"selection.npz"
        assert sha256(path)==read_json(stage/"selection.json")["selection_sha256"]
        assert sha256(path)==read_json(BEST/"manifest.json")["input_hashes"][f"seed_42/gen_{i:02d}/selection.npz"]
        with np.load(path,allow_pickle=False) as z:
            arrays.append({k:z[k] for k in ("scores","veto","chosen")})
        evidence[f"cycle_{i:02d}"]=sha256(path)
    scores=np.vstack([d["scores"] for d in arrays])
    veto=np.vstack([d["veto"] for d in arrays])
    winners=np.concatenate([d["chosen"] for d in arrays])
    assert scores.shape==(100000,10) and np.isfinite(scores).all()
    results=[]
    for k in range(1,11):
        v=np.where(veto[:,:k]==0,np.round(scores[:,:k],8),-1)
        idx=v.argmax(axis=1)
        top=v.max(1)
        if k==10:
            assert np.array_equal(idx,winners)
        results.append(dict(draws=k,mean_score=float(scores[np.arange(len(idx)),idx].mean()),
             perfect=int((top==100).sum()),first_kept=int((idx==0).sum()),fallbacks=int((top<0).sum()),
             ties=int(np.sum(((v==top[:,None]).sum(1)>1)&(top>=0)))))
    with (out/"selection_by_draw_count.csv").open("w",newline="",encoding="utf-8") as file:
        w=csv.DictWriter(file,fieldnames=results[0])
        w.writeheader()
        w.writerows(results)
    atomic_json(out/"manifest.json",dict(inputs=evidence,script=sha256(__file__),
        scope="Selection diagnostic on observed draws only, with the original generator in each cycle.",
        files={p.name:sha256(p) for p in out.iterdir()}))

if __name__=="__main__":
    main(Path(sys.argv[1]))
