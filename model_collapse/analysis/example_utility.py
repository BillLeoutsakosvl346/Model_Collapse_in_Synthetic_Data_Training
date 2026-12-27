"""Frozen scoring rules, paired prompt comparisons, and uncertainty over panels and blocks."""
import math
from pathlib import Path
import numpy as np
from ..common import atomic_json,sha256,now,digest,PROJECT
from ..artifacts.utility import read_all
from ..workflow.augmentation import BASE

# Only these pre-update scores are eligible. Higher values rank first, with exact ties split.
RULES={"gradient_dot":1,"gradient_cosine":1,"text_score":1,"teacher_nll":-1,
       "teacher_advantage":1,"student_nll":1,"gradient_norm":1}
PRIMARY="gradient_dot"
REQUIRED_TEXT=set("""score order diversity topic veto copy_penalty repeat_penalty repeated_word_4gram_rate
    unique_fraction words copy_words word_entropy_bits token_entropy_nats distinct_1 distinct_2 distinct_3
    repeated_4gram_rate newline_token_share mean_word_chars mean_sentence_words sentence_lengths veto_flags
    starts_at_window unterminated_end""".split())
REQUIRED_MEASURE=set("""student_nll student_ppl student_blank_nll student_filled_nll student_blank_ppl
    student_filled_ppl self_gain weighted_loss loss_share teacher_advantage blank filled start blank_ppl
    filled_ppl start_ppl benefit se audit_gain audit_blank versus_sibling""".split())


def verify(inputs,blocks,summary):
    n=inputs["config"]["prompts"]
    small=n==16
    if n not in (16,1024) or inputs["config"]["kind"]!=("smoke" if small else "full"):
        raise ValueError("Wrong run size")
    fields=inputs["fields"]
    if len(fields)!=2*n or len(set(f["document"] for f in fields))!=n:
        raise ValueError("Individual records incomplete")
    if len(summary["history"])!=(1 if small else 79) or summary["records"]!=4*n:
        raise ValueError("Missing adaptation or interventions")
    if summary["checkpoints"][0]!=BASE or len(set(summary["checkpoints"]))!=2:
        raise ValueError("Incorrect adaptation")
    if len(blocks)!=2*max(n//64,1):
        raise ValueError("Missing blocks")
    worst=0.
    rows=[]
    panel={}
    for i,b in enumerate(blocks):
        epoch,block=divmod(i,max(n//64,1))
        if (b["block"]!=block or b["checkpoint"]!=epoch or b["weights"]!=summary["checkpoints"][epoch]
                or len(b["records"])!=min(2*n,128) or len(b["checks"])<5):
            raise ValueError("Incomplete block or checkpoint mismatch")
        if (max(x[1] for x in b["checks"])>1e-5 or len(b["audit_start"])!=128 or
                b["background_hash"]!=blocks[block]["background_hash"] or
                panel.setdefault(epoch,b["audit_start"])!=b["audit_start"]):
            raise ValueError("Direct SGD mismatch")
        worst=max(worst,max(abs(x[0]) for x in b["checks"]))
        for offset,r in enumerate(b["records"]):
            j=block*128+offset
            f=fields[j]
            if (not REQUIRED_TEXT.issubset(f["text"]) or not REQUIRED_MEASURE.issubset(r)
                or not {"duplicate_count","teacher_nll","teacher_mean_logp","teacher_ppl","target_hash",
                        "draw_seed","batch_row","offset","prompt","draw"}.issubset(f)
                or f["split"]!=("smoke" if small else ("explore" if j<1024 else "confirm"))
                or f["prompt"]!=j//2 or f["batch_row"]!=(j//2)%32 or
                not {"norm","reference_norm","cosine","dot","nominal_displacement","layers"}.issubset(r["gradient"])
                or any(not {"norm","reference_norm","dot","cosine"}.issubset(layer)
                       for layer in r["gradient"]["layers"].values())):
                raise ValueError("Missing or mislabeled individual metrics")
            if (r["candidate"]!=j or r["block"]!=block or r["weights"]!=b["weights"] or
                    r["checkpoint"]!=epoch or r["slot"]!=64+offset//2 or f["candidate"]!=j
                    or f["sibling"]!=j^1 or f["prompt_hash"]!=fields[j^1]["prompt_hash"] or
                    f["generator"]!=BASE or f["scored_tokens"]!=64 or f["draw"]!=j%2
                    or f["document"]!=inputs["selections"]["roles"]["prompts"][j//2]["doc"]
                    or not 0<=f["text"]["score"]<=100):
                raise ValueError("Candidate mapping mismatch")
            gain=np.array(r["audit_gain"])
            if gain.shape!=(128,) or len(r["audit_blank"])!=128 or not np.isfinite(gain).all():
                raise ValueError("Invalid probe")
            g=r["gradient"]
            def same(x,y):
                return math.isclose(x,y,rel_tol=1e-9,abs_tol=1e-12)
            if (not same(r["blank"]-r["filled"],r["benefit"]) or not same(gain.mean(),r["benefit"])
                    or not same(g["prediction"],g["dot"]*.01/128) or not g["layers"]
                    or not same(np.mean(r["audit_blank"]),r["blank"])
                    or not same(g["weighted_norm"],g["norm"]/128)
                    or not same(r["student_nll"]-f["teacher_nll"],r["teacher_advantage"])
                    or not same(r["versus_sibling"],r["benefit"]-b["records"][offset^1]["benefit"])
                    or r["audit_blank"]!=b["records"][offset^1]["audit_blank"]):
                raise ValueError("Inconsistent measured effects")
            rows.append({**f,**r,"background_hash":b["background_hash"]})
    if worst>1e-6 or summary["floor"]!=max(1e-8,2*worst):
        raise ValueError("Numerical control failure")
    if small and any(np.median([abs(r["benefit"]) for r in rows if r["checkpoint"]==ep])<=summary["floor"] for ep in (0,1)):
        raise ValueError("Numerical resolution insufficient for launch")
    return rows


def flatten(row,floor):
    flat={k:v for k,v in row.items() if not isinstance(v,(dict,list))}
    for key in ("gradient","text"):
        flat.update({f"{key}_{k}":v for k,v in row[key].items() if not isinstance(v,dict)})
    flat["resolution_floor"]=floor
    flat["unresolved"]=abs(row["benefit"])<=floor
    flat["sibling_unresolved"]=abs(row["versus_sibling"])<=2*floor
    return flat


def choices(scores):
    """Two sibling draws. Score ties are a fair coin in expectation."""
    a,b=scores.T
    return np.where((a==b)|~np.isfinite(a)|~np.isfinite(b),.5,(a>b).astype(float))[:,None]


def resample(blocks, reps=2000):
    rng=np.random.default_rng(42)
    n,m=blocks.shape
    x=rng.multinomial(n,[1/n]*n,size=reps)/n
    y=rng.multinomial(m,[1/m]*m,size=reps)/m
    return np.quantile(((x@blocks)*y).sum(1),[.025,.975]).tolist()


def score_table(frame,gains,floor):
    import pandas as pd
    results=[]
    for ep in range(2):
        for split,cols in (("explore",slice(0,64)),("confirm",slice(64,128)),("both",slice(0,128))):
            mask=(frame.checkpoint==ep) & ((frame.split==split) if split!="both" else True)
            hold=gains[mask,cols].reshape(-1,2,64 if split!="both" else 128)
            sub=frame[mask]
            for key,sign in RULES.items():
                scores=sign*sub[key].to_numpy(dtype=float)
                w=choices(scores.reshape(-1,2))
                chosen=w*hold[:,0]+(1-w)*hold[:,1]
                delta=chosen-hold.mean(1)
                def interval(z):
                    return resample(z.reshape(-1,64,z.shape[-1]).mean(1))
                adv_lo,adv_hi=interval(delta)
                gain_lo,gain_hi=interval(chosen)
                d=delta.mean(1)
                y=hold.mean(2).ravel()
                rho=pd.Series(scores).rank().corr(pd.Series(y).rank())
                rank=pd.Series(scores).rank(method="min").to_numpy()
                # Break ties at the top-half cut fractionally.
                threshold=np.sort(np.where(np.isfinite(scores),scores,-np.inf))[len(y)//2]
                above=scores>threshold
                tied=np.where(np.isfinite(scores),scores,-np.inf)==threshold
                weights=above.astype(float)+tied*((len(y)//2-above.sum())/max(1,tied.sum()))
                results.append(dict(checkpoint=ep,subset=split,score=key,spearman=rho,gain=chosen.mean(),
                    gain_lower=gain_lo,gain_upper=gain_hi,random=hold.mean(),improvement=delta.mean(),
                    lower=adv_lo,upper=adv_hi,wins=int((d>floor).sum()),losses=int((d< -floor).sum()),
                    unresolved=int((abs(d)<=floor).sum()),ties=int((w==.5).sum()),
                    best_half_minus_random=float(np.average(y,weights=weights)-y.mean())))
    return pd.DataFrame(results)


def report(root,r,out=None):
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    inputs,blocks,summary=read_all(root,r)
    rows=verify(inputs,blocks,summary)
    dest=Path(out) if out else PROJECT/"reports"/root.name/"generated"/str(int(now()))
    dest.mkdir(parents=True,exist_ok=False)
    floor=summary["floor"]
    df=pd.DataFrame([flatten(row,floor) for row in rows])
    df["reference_hash"]=inputs["selections"]["arrays"]["reference"]
    df["attempt"]=inputs["attempt"]
    df.to_csv(dest/"individual.csv",index=False)
    layers=[dict(checkpoint=row["checkpoint"],candidate=row["candidate"],layer=k,**v)
            for row in rows for k,v in row["gradient"]["layers"].items()]
    pd.DataFrame(layers).to_csv(dest/"layers.csv",index=False)
    gains=np.array([row["audit_gain"] for row in rows])
    np.savez_compressed(dest/"audit.npz",gain=gains,blank=np.array([row["audit_blank"] for row in rows]),
                        start=np.array([b["audit_start"] for b in blocks]),
                        candidate=df.candidate.to_numpy(),checkpoint=df.checkpoint.to_numpy())
    atomic_json(dest/"examples.json",[dict(checkpoint=b["checkpoint"],pairs=b["examples"]) for b in blocks])
    atomic_json(dest/"summary.json",summary)
    record=dict(records=len(rows),floors=floor,run=root.name)
    if r["kind"]=="full":
        stats=score_table(df,gains,floor)
        stats.to_csv(dest/"scores.csv",index=False)
        tests=stats[stats.subset=="confirm"]
        for ep in (0,1):
            t=tests[tests.checkpoint==ep]
            fig,ax=plt.subplots(figsize=(7,7),layout="constrained")
            ax.axvline(0,color="#48536a",lw=1)
            for j,z in enumerate(t.itertuples()):
                ax.plot([z.lower*1e6,z.upper*1e6],[j,j],lw=2,color="#568aa2")
                ax.plot(z.improvement*1e6,j,"o",color="#143761")
            ax.set_yticks(range(len(t)),t.score.str.replace("_"," "))
            ax.invert_yaxis()
            ax.set(xlabel="Gain over random choice (NLL × 10⁻⁶)",title=f"Which answer helped more?  ·  M{ep} confirmation")
            fig.savefig(dest/f"choice_M{ep}.png",dpi=180)
            plt.close(fig)
        fig,ax=plt.subplots(figsize=(7,7),layout="constrained")
        for ep,color in enumerate(["#4455a3","#b04c26"]):
            m=df.checkpoint==ep
            ax.scatter(df.loc[m,"gradient_prediction"]*1e6,df.loc[m,"benefit"]*1e6,s=10,alpha=.27,
                       color=color,label=f"M{ep}")
        ax.axhline(0,color="#456",lw=.8)
        ax.axvline(0,color="#456",lw=.8)
        ax.legend()
        ax.set(title="Does gradient alignment predict improvement?",xlabel="Predicted NLL reduction × 10⁻⁶",ylabel="Measured reduction × 10⁻⁶")
        fig.savefig(dest/"predicted.png",dpi=180)
        plt.close(fig)
        deciles=[]
        for key,direction in RULES.items():
            fig,ax=plt.subplots(figsize=(7,7),layout="constrained")
            for ep in (0,1):
                m=df.checkpoint==ep
                x=df.loc[m,key]*direction
                tmp=pd.DataFrame({"nll":df.loc[m,"benefit"],"decile":np.ceil(x.rank(pct=True)*10)})
                line=tmp.groupby("decile").nll.mean()
                deciles.extend(dict(score=key,checkpoint=ep,decile=int(k),mean_nll_gain=float(v)) for k,v in line.items())
                ax.plot(line.index,line*1e6,"o-",label=f"M{ep}")
            ax.axhline(0,color="#435",lw=.8)
            ax.legend()
            ax.set(xlabel="Score decile (higher is preferred)",ylabel="Mean NLL reduction × 10⁻⁶",title=key.replace("_"," ").capitalize()+"  ·  all candidates")
            fig.savefig(dest/f"{key}.png",dpi=180)
            plt.close(fig)
        pd.DataFrame(deciles).to_csv(dest/"deciles.csv",index=False)
        z=tests[tests.score==PRIMARY].sort_values("checkpoint")
        record["primary"]=z.to_dict("records")
        record["supported"]=bool((z[["lower","gain_lower"]]>floor).all().all())
    atomic_json(dest/"manifest.json",dict(**record,revision=sha256(__file__),runtime=r["runtime_sha256"],
        config=r["configuration_sha256"],inputs=r["input_hash"],proof=sha256(root/"recovery.json"),
        versions=dict(numpy=np.__version__,pandas=pd.__version__,matplotlib=matplotlib.__version__),
        files={p.name:sha256(p) for p in dest.iterdir()}))
    return dict(destination=str(dest),**record)
