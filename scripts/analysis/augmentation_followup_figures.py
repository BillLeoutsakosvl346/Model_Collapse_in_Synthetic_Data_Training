"""Week 6 follow-up. Plot only verified augmentation measurements for the report."""
from pathlib import Path
import csv
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, PercentFormatter
import numpy as np

from model_collapse.analysis.augmentation import GREEDY, GREEDY_FILES
from model_collapse.common import PROJECT, atomic_json, read_json, sha256, verify_files
from scripts.analysis.augmentation_controls import REAL, SAMPLED

NAVY = "#263c54"
COLORS = {"real": "#53647a", "extra_real": "#007468", "sampled50": "#6540b2", "augmented50": "#be4a14"}
LABELS = {"real": "100k real", "extra_real": "200k real", "sampled50": "Sampled", "augmented50": "Greedy"}
MARKERS = dict(zip(COLORS, "so^D"))
plt.rcParams.update({"font.size": 11.6, "axes.labelcolor": NAVY, "text.color": NAVY,
    "xtick.color": NAVY, "ytick.color": NAVY, "axes.edgecolor": "#93a4b7",
    "axes.spines.top": False, "axes.spines.right": False})


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as src:
        return list(csv.DictReader(src))


def axis(ax, title, low, high, ticks, fmt=None, zero=False):
    ax.set_title(title, fontsize=12.4, loc="left", weight="bold", pad=8)
    ax.set_ylim(low, high)
    ax.set_yticks(ticks)
    if fmt:
        ax.yaxis.set_major_formatter(fmt)
    ax.grid(axis="y", color="#dce4ec", linewidth=.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=5, labelsize=10.6)
    if zero:
        ax.axhline(0, linewidth=1.1, color="#8191a1", ls="--", zorder=1)


def lines(ax, records, arms, metric, scale=1):
    for arm in arms:
        pts = [s for s in records if s["arm"] == arm]
        x = [int(s["cycle"]) for s in pts]
        assert x in [list(range(11)), list(range(1,11))]
        ax.plot(x, [scale * float(s[metric]) for s in pts], color=COLORS[arm],
                marker=MARKERS[arm], mec="white", mew=.7, ms=7.3, lw=2.2,
                ls="--" if arm == "real" else "-", label=LABELS[arm])
    ax.set_xticks(x)
    ax.margins(x=.026)


def save(fig, out, title, ncol):
    fig.legend(*fig.axes[0].get_legend_handles_labels(), loc="upper center", ncol=ncol,
               bbox_to_anchor=(.52,1.005), fontsize=10.6, columnspacing=1.3,
               handlelength=2.0, handletextpad=.45, frameon=False)
    fig.axes[-1].set_xlabel("Training cycle", labelpad=5)
    fig.savefig(out / (title + ".png"), dpi=190, facecolor="white")
    plt.close(fig)


def render(out):
    verify_files(GREEDY, GREEDY_FILES)
    matched = PROJECT / "reports/20261222_sgd-augmentation-comparison/records"
    verify_files(matched, read_json(matched / "manifest.json")["files"])
    paths = [matched / "comparison.csv"]
    scores = rows(paths[0])
    sources, metrics = [], []
    for dr in [GREEDY, *[PROJECT / "reports" / rid / "generated/verified-20261222" for rid in (REAL, SAMPLED)]]:
        if dr != GREEDY:
            verify_files(dr, read_json(dr / "manifest.json")["files"])
        paths.extend([dr / "metrics.csv", dr / "source_summary.csv"])
        metrics.extend(rows(paths[-2]))
        sources.extend(r for r in rows(paths[-1]) if r["population"] == "all_updates")
    out.mkdir(parents=True, exist_ok=False)
    fig, (a, b) = plt.subplots(2, 1, figsize=(7, 7.35))
    fig.subplots_adjust(left=.113, bottom=.095, top=.87, right=.985, hspace=.45)
    axis(a, "A   Test perplexity across all four runs",17.6,19.5,[17.7,18.1,18.5,18.9,19.3],FormatStrFormatter("%.1f"))
    lines(a,scores,list(COLORS),"test_perplexity")
    axis(b,"B   Closer view of the three lower curves",17.675,17.988,
         [17.70,17.75,17.80,17.85,17.90,17.95],FormatStrFormatter("%.2f"))
    lines(b,scores,list(COLORS)[:3],"test_perplexity")
    save(fig,out,"perplexity",4)

    mixed = ["augmented50","sampled50"]
    fig, (a,b) = plt.subplots(2,1,figsize=(7,6.1))
    fig.subplots_adjust(left=.115,right=.984,bottom=.115,top=.845,hspace=.6)
    axis(a,"A   Real share of training loss",.38,1.01,[.4,.5,.6,.7,.8,.9,1],PercentFormatter(1,0))
    a.axhline(.5,ls="--",color="#8191a1",lw=1)
    lines(a,sources,mixed,"real_share_of_corpus_loss")
    axis(b,"B   Mean cosine between real and synthetic gradients",-.95,.13,
         [-.8,-.6,-.4,-.2,0],FormatStrFormatter("%.1f"),True)
    lines(b,sources,mixed,"mean_source_cosine")
    save(fig,out,"gradients",2)

    fig, (a,b) = plt.subplots(2,1,figsize=(7,6.0))
    fig.subplots_adjust(left=.127,right=.984,bottom=.117,top=.845,hspace=.61)
    axis(a,"A   Extra probe loss from including synthetic targets",-.0015,.0183,[0,.004,.008,.012,.016],
         FormatStrFormatter("%.3f"),True)
    lines(a,sources,mixed,"synthetic_conditional_delta_nll")
    axis(b,"B   Sampling alone, with an expanded vertical scale",-.00006,.000225,
         [-.00005,0,.00005,.0001,.00015,.0002],FormatStrFormatter("%.5f"),True)
    lines(b,sources,["sampled50"],"synthetic_conditional_delta_nll")
    save(fig,out,"effects",2)

    fig,a = plt.subplots(figsize=(7,5.75))
    fig.subplots_adjust(left=.118,right=.984,bottom=.122,top=.84)
    axis(a,"Repeated four-token phrases within each answer",.285,.552,
         np.arange(.3,.56,.05),PercentFormatter(1,0))
    lines(a,metrics,["extra_real","sampled50","augmented50"],"mean_within_repeated_4gram_rate")
    save(fig,out,"repetition",3)
    atomic_json(out/"figure-sources.json",dict(script=sha256(__file__),
        matplotlib=matplotlib.__version__,inputs={p.relative_to(PROJECT).as_posix():sha256(p) for p in paths},
        figures={p.name:sha256(p) for p in out.glob("*.png")}))


if __name__ == "__main__":
    render(Path(sys.argv[1]))
