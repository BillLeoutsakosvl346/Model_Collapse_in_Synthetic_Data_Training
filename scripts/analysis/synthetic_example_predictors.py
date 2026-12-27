"""Recompute the signed effects and separate predeclared tests from sensitivity checks.

Run from the project root. Provide a new output directory as the sole argument.
"""
import sys
import platform
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from model_collapse.analysis.example_utility import RULES, resample
from model_collapse.common import PROJECT, read_json, sha256, verify_files, atomic_json

RUN="20261225T215215Z-full-utility-ec62f6"
root=PROJECT/"runs"/RUN
rep=PROJECT/"reports"/RUN/"generated"/"1798276053"
labels={"gradient_dot":"Gradient dot product","gradient_cosine":"Gradient cosine",
        "student_nll":"Higher training loss","gradient_norm":"Gradient magnitude",
        "text_score":"Original text grade","teacher_nll":"Teacher confidence",
        "teacher_advantage":"Teacher advantage","text_distinct_2":"Distinct-2",
        "text_distinct_3":"Distinct-3","text_token_entropy_nats":"Token entropy",
        "text_mean_sentence_words":"Sentence length","text_topic":"Prompt overlap",
        "self_gain":"Own loss reduction"}
extra=["text_token_entropy_nats","text_word_entropy_bits","text_distinct_1","text_distinct_2",
       "text_distinct_3","text_unique_fraction","text_repeated_4gram_rate","text_repeated_word_4gram_rate",
       "text_newline_token_share","text_mean_sentence_words","text_mean_word_chars","text_order","text_topic",
       "text_diversity","text_veto","text_copy_penalty","text_repeat_penalty","text_words","self_gain"]
directions={**RULES,**{k:-1 if any(s in k for s in ("repeated","penalty","veto")) else 1 for k in extra}}
ink="#14283E"
muted="#445B70"
grid="#DAE3EC"
colors=["#007D79","#7943B4"]
names=["Pretrained","After 10,000 real pairs"]
plt.rcParams.update({"font.family":"DejaVu Sans","axes.spines.top":False,"axes.spines.right":False,
                     "axes.spines.left":False,"axes.spines.bottom":False,"axes.labelcolor":ink,
                     "xtick.color":muted,"ytick.color":muted,"text.color":ink,"font.size":11,
                     "xtick.major.size":0,"ytick.major.size":0,"axes.axisbelow":True})


def compare(x, per_doc, floor):
    # Micro-nats. Movement below the measured resolution is inconclusive.
    gain=per_doc.mean(1)
    ok=np.isfinite(x)&(abs(gain)>floor)
    rank=pd.Series(x[ok]).rank().to_numpy()
    pos=gain[ok]>0
    a,b=pos.sum(),len(pos)-pos.sum()
    auc=(rank[pos].sum()-a*(a+1)/2)/(a*b) if a*b else np.nan
    rho=pd.Series(x).rank().corr(pd.Series(gain).rank()) if np.nanstd(x)>0 else np.nan
    pair=per_doc.reshape(-1,2,per_doc.shape[-1])
    w=np.sign(x[::2]-x[1::2])
    w=np.where(np.isfinite(w),w,0)
    better=(pair[:,0]-pair[:,1])*w[:,None]/2
    selected=pair.mean(1)+better
    gap=better.mean(1)
    wins=int((gap>floor).sum())
    losses=int((gap< -floor).sum())
    return dict(auc=auc,rho=rho,helpful=a,harmful=b,unresolved=len(x)-a-b,
                pair_wins=wins,pair_losses=losses,pair_undecided=len(w)-wins-losses,
                pair_success=wins/(wins+losses) if wins+losses else np.nan,score_ties=int((w==0).sum()),
                mean_advantage=better.mean(),selected_gain=selected.mean(),random_gain=per_doc.mean(),
                top_half_gain=gain[np.argsort(-x)[:len(x)//2]].mean() if len(set(x))==len(x) else None),better


def compute(dest):
    manifest=read_json(rep/"manifest.json")
    verify_files(rep,manifest["files"])
    assert manifest["proof"]==sha256(root/"recovery.json")
    f=pd.read_csv(rep/"individual.csv",float_precision="round_trip")
    s=pd.read_csv(rep/"scores.csv")
    z=np.load(rep/"audit.npz")
    summary=read_json(rep/"summary.json")
    floor=summary["floor"]*1e6
    y=z["gain"]*1e6
    assert np.array_equal(f.candidate,z['candidate']) and np.array_equal(f.checkpoint,z['checkpoint'])
    assert np.allclose(y.mean(1),f.benefit*1e6)
    assert y.shape==(4096,128) and f.target_hash[:2048].tolist()==f.target_hash[2048:].tolist()
    assert f.candidate.tolist()==list(range(2048))*2 and f.document.nunique()==1024
    assert np.array_equal(f.background_hash.to_numpy()[:2048],f.background_hash.to_numpy()[2048:])
    # All resampled panels reuse the fixed pool. These are descriptive, not new independent trials.
    rng=np.random.default_rng(42)
    masks=np.zeros((2000,128))
    for pick in masks:
        pick[rng.permutation(128)[:64]]=1/64
    details=[]; bins=[]; audit=[]; stability=[]; samples=[]; candidates=[]
    layer_stats=[]
    layers=pd.read_csv(rep/"layers.csv")
    for e in [0,1]:
        a=f[(f.checkpoint==e)&(f.split=="confirm")]
        assert len(a)==1024 and a.prompt.nunique()==512
        d=y[a.index]
        dot=a.gradient_dot.to_numpy()
        left,right=d[:,:64].mean(1),d[:,64:].mean(1)
        clear=(abs(left)>floor)&(abs(right)>floor)
        stability.append(dict(checkpoint=e,eligible=int(clear.sum()),sign_swaps=int(((left*right<0)&clear).sum()),
                              loss_improved=int((a.self_gain>0).sum()),
                              resolved=int((abs(right)>floor).sum()),
                              sign_correct=int(((dot*right>0)&(abs(right)>floor)).sum()),
                              panel_rho=pd.Series(left).rank().corr(pd.Series(right).rank())))
        cand=a[["checkpoint","candidate","prompt","block","target_hash","gradient_dot","gradient_cosine","student_nll",
                "teacher_nll","teacher_advantage","text_score","self_gain"]].copy()
        cand["A_gain_micro"]=left
        cand["B_gain_micro"]=right
        cand["status_B"]=np.select([right>floor,right< -floor],["help","hurt"],default="unresolved")
        for j,ix in enumerate(np.array_split(dot.argsort(),5)):
            g=right[ix]
            cand.loc[cand.index[ix],"dot_quintile"]=j+1
            bins.append(dict(checkpoint=e,quintile=j+1,rows=len(ix),help=int((g>floor).sum()),
                             hurt=int((g< -floor).sum()),unresolved=int((abs(g)<=floor).sum()),
                             helped_pct=100*np.mean(g>floor),gain=g.mean()))
        candidates.append(cand)
        for key,direction in directions.items():
            r,_=compare(a[key].to_numpy()*direction,d[:,64:],floor)
            if key in RULES:
                old=s[(s.checkpoint==e)&(s.subset=="confirm")&(s.score==key)].iloc[0]
                assert old.wins==r["pair_wins"] and old.losses==r["pair_losses"]
                assert abs(old.improvement*1e6-r["mean_advantage"])<1e-8 and abs(old.spearman-r["rho"])<1e-8
                r.update(lower=old.lower*1e6,upper=old.upper*1e6)
            details.append(dict(checkpoint=e,feature=key,direction=direction,
                status="predeclared score" if key in RULES else "post-update" if key=="self_gain" else "exploratory",**r))
        for name,subset in [("A",d[:,:64]),("B",d[:,64:]),("A+B",d)]:
            row,b=compare(dot,subset,floor)
            lo,hi=resample(b.reshape(8,64,-1).mean(1))
            audit.append(dict(checkpoint=e,panel=name,lower=lo,upper=hi,**row))
        layer=layers[layers.checkpoint==e].pivot(index="candidate",columns="layer",values="dot").loc[a.candidate]
        assert np.allclose(layer.sum(1),dot)
        for name in layer.columns:
            for part,u in [("A",d[:,:64]),("B",d[:,64:]),("A+B",d)]:
                row,_=compare(layer[name].to_numpy(),u,floor)
                layer_stats.append(dict(checkpoint=e,layer=name,panel=part,**row))
        benefits=masks@b.mean(0)
        samples.append(pd.DataFrame({"checkpoint":e,"panel_id":np.arange(len(masks)),"mean_advantage":benefits}))
    outputs={"confirm_metrics":pd.DataFrame(details),"audit_panel":pd.DataFrame(audit),"individual_confirm":pd.concat(candidates),
             "alignment_groups":pd.DataFrame(bins),"stability":pd.DataFrame(stability),"resampled_panels":pd.concat(samples),
             "layers_exploratory":pd.DataFrame(layer_stats)}
    for name,obj in outputs.items():
        obj.to_csv(dest/(name+".csv"),index=False)
    return outputs


def title(fig,main,sub):
    fig.text(.055,.949,main,fontsize=17,weight="bold",va="top")
    fig.text(.055,.888,sub,fontsize=10.6,color=muted,va="top",linespacing=1.5)


def legend(fig,at=.80):
    for x,c,t in zip((.058,.355),colors,names):
        fig.text(x,at,"●",color=c,size=14,va="center")
        fig.text(x+.031,at,t,size=11,weight="bold",color=c,va="center")


def save(fig,dest,name):
    fig.savefig(dest/(name+".png"),dpi=170,facecolor="white",bbox_inches=None)
    plt.close(fig)


def charts(dest,out):
    fig=plt.figure(figsize=(7.55,7.55))
    title(fig,"How often did an answer help?","We ranked answers by how closely their gradients aligned with real data.\nEach point covers about 205 answers on the confirmation set.")
    legend(fig,.805)
    ax=fig.add_axes([.12,.226,.82,.52])
    ax.set_ylim(0,89)
    ax.set_yticks(np.arange(0,81,20))
    ax.yaxis.set_major_formatter(PercentFormatter(100))
    ax.grid(axis="y",color=grid)
    ax.set_xlim(.82,5.18)
    ax.set_xticks(range(1,6),["Lowest","2","3","4","Highest"])
    ax.tick_params(pad=7)
    ax.set_xlabel("Gradient dot product  ·  five equal-sized groups",labelpad=12)
    for e in (0,1):
        a=out["alignment_groups"].query("checkpoint==@e")
        ax.plot(a.quintile,a.helped_pct,"o-",lw=2.8,ms=8,color=colors[e],mec="white",mew=1.2)
        for i,v in enumerate(a.helped_pct):
            above=(i>=3 if e==0 else i<=2)
            ax.annotate(f"{v:.0f}%",(i+1,v),xytext=(0,11 if above else -18),textcoords="offset points",
                        color=colors[e],ha="center",size=11,weight="bold")
    fig.text(.055,.091,"An answer helped if adding it lowered loss on 64 other real documents.",fontsize=10.7,weight="bold")
    fig.text(.055,.055,"Each checkpoint ranks the same 1,024 answers. Unresolved effects count in the denominator.",fontsize=9.4,color=muted)
    save(fig,dest,"help_rate")
    fig=plt.figure(figsize=(8,8))
    title(fig,"Which scores identified useful answers?","Chance is 50% in both columns. The first column compares helpful and harmful\nanswers across prompts. The second compares the two answers to each prompt.")
    legend(fig,.803)
    order=list(labels)
    h=len(order)
    for idx,(key,cap) in enumerate([("auc","Helpful ranked higher"),("pair_success","Better sibling chosen")]):
        ax=fig.add_axes([.338+.325*idx,.174,.292,.546])
        ax.set_ylim(h-.3,-.67)
        ax.set_xlim(39,81)
        ax.set_xticks([40,50,60,70,80],["40%","50%","60%","70%","80%"])
        ax.tick_params(axis="x",labelsize=9,pad=6)
        ax.set_yticks(range(h),[labels[k] for k in order] if idx==0 else [""]*h)
        ax.tick_params(axis="y",labelsize=10.3,pad=6)
        ax.set_title(cap,fontsize=10.8,weight="bold",pad=12)
        ax.grid(axis="x",color=grid,linewidth=.7)
        ax.axvline(50,color=muted,ls="--",lw=1)
        for j in [6.5,11.5]:
            ax.axhline(j,color=grid,lw=1.3)
        for e in (0,1):
            values=out["confirm_metrics"].query("checkpoint==@e").set_index("feature").loc[order,key]*100
            ax.scatter(values,np.arange(h)+(e-.5)*.32,s=43,edgecolor="white",lw=.6,c=colors[e],zorder=4)
    fig.text(.055,.095,"512 confirmation prompts  ·  Unresolved comparisons excluded",weight="bold",size=10.4)
    fig.text(.055,.057,"First seven scores specified in advance. Text features below the line are exploratory.",color=muted,size=9.6)
    fig.text(.055,.031,"Own loss reduction can only be measured after taking the step.",color=muted,size=9.6)
    save(fig,dest,"scorecard")
    fig=plt.figure(figsize=(7.65,7.65))
    title(fig,"The result depends on the real texts","Extra gain from picking the higher dot product instead of choosing at random.\nAll rows use the same 512 pairs of answers. Only the evaluation documents change.")
    legend(fig,.805)
    ax=fig.add_axes([.205,.239,.744,.50])
    ax.set_xlim(-33,33)
    ax.set_ylim(2.62,-.62)
    ax.set_yticks([0,1,2],["Panel A\n64 texts","Panel B\n64 texts","A + B\n128 texts"])
    ax.tick_params(pad=8)
    ax.set_xticks(range(-30,31,10))
    ax.axvline(0,color=ink,lw=1.2)
    ax.grid(axis="x",color=grid,lw=.8)
    ax.set_xlabel("Reduction in real loss relative to random choice (× 10⁻⁶ nats/token)",labelpad=11,size=10)
    for e in (0,1):
        a=out["audit_panel"].query("checkpoint==@e")
        for j,v in enumerate(a.itertuples()):
            y=j+(e-.5)*.40
            ax.plot([v.lower,v.upper],[y,y],color=colors[e],lw=2.4)
            ax.scatter([v.mean_advantage],[y],s=75,c=colors[e],edgecolor="white",zorder=4)
            ax.annotate(f"{v.mean_advantage:+.1f}",(v.mean_advantage,y),ha="center",size=10.7,
                        xytext=(0,9 if e==0 else -18),textcoords="offset points",color=colors[e],weight="bold")
    ax.text(-17,-.727,"Worse than random",ha="center",color=muted,size=10.3)
    ax.text(17,-.727,"Better than random",ha="center",color=muted,size=10.3)
    fig.text(.055,.111,"Panel B is the planned confirmation. The other rows check sensitivity.",weight="bold",size=10.6)
    fig.text(.055,.068,"Lines show 95% bootstrap intervals over documents and batch backgrounds. Both panel B",color=muted,size=9.8)
    fig.text(.055,.039,"intervals include zero. The intervals do not capture variation across training seeds.",color=muted,size=9.8)
    save(fig,dest,"audit_panels")

    fig=plt.figure(figsize=(7.55,7.55))
    title(fig,"How sensitive is the effect to the sample?","Each draw uses 64 of the same 128 real evaluation documents. We keep the 512\nconfirmation prompts fixed and recalculate the benefit of gradient selection.")
    legend(fig,.805)
    ax=fig.add_axes([.12,.241,.82,.487])
    for e in (0,1):
        a=out["resampled_panels"].query("checkpoint==@e").mean_advantage.to_numpy()
        ax.hist(a,bins=np.arange(-27,28,1.25),color=colors[e],alpha=.68,weights=np.ones(len(a))*100/len(a))
        ax.axvline(np.mean(a),ls="--",color=colors[e],lw=1.5)
    ax.axvline(0,color=ink,lw=1.4)
    ax.yaxis.set_major_formatter(PercentFormatter(100,decimals=0))
    ax.set_xlabel("Mean advantage over random choice (× 10⁻⁶ nats/token)",labelpad=12)
    ax.set_ylabel("Share of the 2,000 draws",labelpad=8)
    ax.grid(axis="y",color=grid)
    ax.set_xlim(-26,26)
    ax.tick_params(pad=6)
    fig.text(.055,.107,"Dashed lines mark the average. Positive values favour the higher score.",size=10.4,weight="bold")
    fig.text(.055,.066,"These overlapping subsets describe sensitivity within the saved documents.",color=muted,size=10)
    fig.text(.055,.036,"They cannot replace fresh evaluation documents or independent training runs.",color=muted,size=10)
    save(fig,dest,"resampling")


if __name__=="__main__":
    dest=Path(sys.argv[1])
    dest.mkdir(exist_ok=False,parents=True)
    data=compute(dest)
    charts(dest,data)
    atomic_json(dest/"manifest.json",dict(source=RUN,source_manifest=sha256(rep/"manifest.json"),
        code=sha256(__file__),bootstrap_code=sha256(PROJECT/"model_collapse/analysis/example_utility.py"),
        software=dict(python=platform.python_version(),pandas=pd.__version__,numpy=np.__version__,matplotlib=matplotlib.__version__),
        outcome="Positive blank NLL minus filled NLL, micro-nats per token. Same fixed 512 confirmation prompts throughout.",
        rules=RULES,directions=directions,auc="Excludes |effect| at or below floor. Score ties get half credit.",
        pairs="Excludes ties and effects at/below the predeclared 2 x floor sibling threshold.",
        panels="A exploratory, B confirmation. A+B and 2,000 draws are sensitivity checks, seed 42.",
        files={p.name:sha256(p) for p in dest.iterdir()}))
