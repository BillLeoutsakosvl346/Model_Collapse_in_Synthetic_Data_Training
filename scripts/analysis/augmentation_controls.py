"""Plot matched results from the verified full augmentation reports and earlier control."""
import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter

from model_collapse.common import PROJECT, read_json, verify_files, sha256, atomic_json
from model_collapse.analysis.augmentation import GREEDY, GREEDY_FILES, CONTROLS

REAL = "20261221T103239Z-full-augreal-0d3c53"
SAMPLED = "20261221T103239Z-full-augsample-0d3c53"
STYLES = {
    "real": ("100k real", "#45556a", "s", "--"),
    "extra_real": ("200k real", "#00776e", "o", "-"),
    "sampled50": ("100k real + 100k sampled", "#6441af", "^", "-"),
    "augmented50": ("100k real + 100k greedy", "#bd471a", "D", "-"),
}


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def compare(out):
    verify_files(GREEDY, GREEDY_FILES)
    results = [r for r in rows(CONTROLS / "test_trajectory.csv") if r["arm"] == "real"]
    results.extend(rows(GREEDY / "metrics.csv"))
    inputs = [GREEDY / "metrics.csv", CONTROLS / "test_trajectory.csv"]
    for run in (REAL, SAMPLED):
        directory = PROJECT / "reports" / run / "generated/verified-20261222"
        audit = read_json(directory / "manifest.json")
        verify_files(directory, audit["files"])
        if audit["input_hashes"]["historical/test_trajectory.csv"] != sha256(inputs[1]):
            raise ValueError("Historical control mismatch")
        if audit["input_hashes"]["greedy/metrics.csv"] != sha256(inputs[0]):
            raise ValueError("Greedy control mismatch")
        inputs.append(directory / "metrics.csv")
        results.extend(rows(inputs[-1]))
    data = {arm: [r for r in results if r["arm"] == arm] for arm in STYLES}
    if any([int(r["cycle"]) for r in group] != list(range(11)) for group in data.values()):
        raise ValueError("Missing or repeated cycle")
    for metric in ("test_perplexity", "validation_perplexity"):
        if len({float(group[0][metric]) for group in data.values()}) != 1:
            raise ValueError("Different initial score")
    out.mkdir(parents=True, exist_ok=False)
    with (out / "comparison.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["arm", "cycle", "validation_perplexity",
            "test_perplexity", "test_nll", "validation_nll"], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.35))
    fig.subplots_adjust(left=.069, right=.985, bottom=.16, top=.745, wspace=.195)
    fig.text(.037, .92, "Does adding 100,000 examples help?", fontsize=21, weight="bold", color="#142637")
    handles = []
    for j, ax in enumerate(axes):
        for arm, (name, color, marker, style) in STYLES.items():
            if j and arm == "augmented50":
                continue
            y = [float(r["test_perplexity"]) for r in data[arm]]
            line, = ax.plot(range(11), y, marker=marker, ls=style, label=name,
                            color=color, lw=2.2, ms=6.2, mec="white", mew=.65)
            if not j:
                handles.append(line)
        ax.set_title(("All four runs", "Closer view without greedy")[j], loc="left",
                     pad=12, color="#1f344b", fontsize=13, weight="bold")
        ax.set_ylim(((17.62, 19.39), (17.675, 17.976))[j])
        ax.set_xticks(range(11))
        ax.set_xlabel("Training cycle", labelpad=8)
        ax.grid(axis="y", alpha=.35)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#a9b8c5")
        ax.tick_params(colors="#35495a", length=0, pad=6)
        ax.yaxis.set_major_formatter(FormatStrFormatter(("%.1f", "%.2f")[j]))
    axes[0].set_ylabel("Held-out test perplexity   (lower is better)", labelpad=10)
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.027, .9), ncol=4,
               frameon=False, handlelength=2.4, columnspacing=2, fontsize=11)
    fig.text(.037, .031, "SmolLM2-135M   /   FineWeb-Edu   /   SGD at 0.01   /   One seed       •       "
             "All runs start at 17.958. The original 100k run has fewer updates.", color="#45556a", fontsize=10)
    fig.savefig(out / "test-perplexity.png", dpi=150, facecolor="white")
    plt.close(fig)
    atomic_json(out / "manifest.json", dict(
        inputs={p.relative_to(PROJECT).as_posix(): sha256(p) for p in inputs},
        script=sha256(__file__), matplotlib=matplotlib.__version__,
        files={p.name: sha256(p) for p in out.iterdir()}))


if __name__ == "__main__":
    compare(Path(sys.argv[1]))
