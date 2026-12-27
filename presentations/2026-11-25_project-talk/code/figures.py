"""Build the plotted data and linked Sheets chart specifications from saved records."""
import csv
import hashlib
import json
import sys
from pathlib import Path

EDITION = Path(__file__).resolve().parents[1]
ROOT = EDITION.parents[1]
PRIOR = EDITION.parent / "2026-11-17_research-story"
sys.path.append(str(PRIOR / "code"))
from native import INK, MUTED, OCHRE, PAPER, PURPLE, RUST, TEAL, rgb

DATA = ROOT / "reports/20261114T150912Z-full-completion64-mixtures/generated/source-effects-20261114-v2"
TAB = 26112301
SHEET = "1poJgLhVXCy5Z11C_NcZ9KPFM0NkV1bdx1KewIw3XlwM"
DECK = "1Y4hktQamSbHQcP5rRulqlTvYoPv051ROcUR7HMEA_vM"
MOTIVATION_SOURCES = {
    "peak_data_talk": "https://www.youtube.com/watch?v=WQQdd6qGxNs&t=500s",
    "smollm2_recipe": "https://arxiv.org/html/2502.02737",
    "qwen3_recipe": "https://arxiv.org/html/2505.09388v1#S3.SS1",
    "filtered_web_2026": "https://arxiv.org/abs/2609.40295",
    "public_text_stock": "https://proceedings.mlr.press/v235/villalobos24a.html",
}
ARMS = ["real", "synthetic", "mixed99", "mixed80", "mixed50"]
LOW_TO_HIGH = ["real", "mixed50", "mixed80", "mixed99", "synthetic"]
BLUE = "#30659A"
COLOURS = dict(zip(ARMS, [TEAL, RUST, PURPLE, OCHRE, BLUE]))
LABEL = dict(zip(ARMS, ["0%", "100%", "99%", "80%", "50%"]))
FILES = [
    DATA / "test_trajectory.csv", DATA / "cycle_source_summary.csv", DATA / "output_metrics.csv",
    ROOT / "comparisons/smollm2_sgd_greedy_effects/full.yaml",
    ROOT / "comparisons/smollm2_sgd_greedy_mixtures/full.yaml",
    ROOT / "comparisons/smollm2_sgd_greedy_effects/README.md",
    PRIOR / "data/sgd_diagnostics.csv", PRIOR / "code/native.py"
]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, obj, compact=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=True, indent=None if compact else 2,
                               separators=(",", ":") if compact else None) + "\n", encoding="utf-8")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def lookup(name, keep=lambda row: True):
    rows = [r for r in read_csv(DATA / name) if keep(r)]
    index = {(r["arm"], int(r["cycle"])): r for r in rows}
    assert len(index) == len(rows), name
    return index


def make_tables():
    test = lookup("test_trajectory.csv")
    outputs = lookup("output_metrics.csv")
    losses = lookup("cycle_source_summary.csv", lambda r: r["population"] == "all_updates")
    check = {(r["arm"], int(r["cycle"])): r for r in read_csv(FILES[6])}
    assert len(test) == len(outputs) == 55
    tables = {}

    def add(key, header, rows):
        tables[key] = {"header": header, "rows": rows}

    add("trajectories", ["Training cycle"] + [LABEL[a] + " synthetic" for a in ARMS],
        [[c] + [float(test[a, c]["test_perplexity"]) for a in ARMS] for c in range(11)])
    for a in ["mixed99", "mixed50"]:
        values = []
        for c in range(1, 11):
            r = losses[a, c]
            count = sum(int(r[k]) for k in ["real_pairs", "synthetic_pairs"])
            assert count == 10000
            # Both sources have exactly 64 scored tokens per row. The report's
            # token_weighted_* terms use all tokens as their denominator.
            pair = [float(r["token_weighted_" + src + "_nll"]) * count / int(r[src + "_pairs"])
                    for src in ("real", "synthetic")]
            for j, src in enumerate(("real", "synthetic")):
                assert abs(pair[j] - float(check[a, c][src + "_per_token_nll"])) < 1e-8
            values.append([c] + pair)
        add("loss_" + a, ["Training cycle", "Human-written target", "Generated target"], values)
    add("loss_share", ["Training cycle", "99% synthetic", "50% synthetic"],
        [[c] + [100 * float(losses[a, c]["real_share_of_mean_batch_loss"])
                for a in ["mixed99", "mixed50"]] for c in range(1, 11)])
    arms = ["real", "mixed50", "mixed99"]
    add("repetition", ["Training cycle"] + [LABEL[a] + " synthetic" for a in arms],
        [[c] + [100 * float(outputs[a, c]["mean_within_repeated_4gram_rate"])
                for a in arms] for c in range(11)])
    add("entropy", ["Synthetic share", "All outputs pooled", "Within one output (mean)"],
        [[LABEL[a]] + [float(outputs[a, 10][k]) - float(outputs[a, 0][k])
                       for k in ["token_entropy_nats", "mean_within_entropy_nats"]] for a in LOW_TO_HIGH])
    add("distinct", ["Synthetic share", "Distinct-2", "Distinct-3"],
        [[LABEL[a]] + [100 * float(outputs[a, 10][k]) for k in ["distinct_2", "distinct_3"]]
         for a in LOW_TO_HIGH])
    for key, metric in [("entropy_pooled", "token_entropy_nats"),
                        ("entropy_within", "mean_within_entropy_nats")]:
        baseline = float(outputs["real", 0][metric])
        assert all(float(outputs[arm, 0][metric]) == baseline for arm in LOW_TO_HIGH)
        add(key, ["Training cycle"] + [LABEL[arm] + " synthetic" for arm in LOW_TO_HIGH],
            [[cycle] + [float(outputs[arm, cycle][metric]) - baseline for arm in LOW_TO_HIGH]
             for cycle in range(11)])
    all_cycles = []
    for arm in ("mixed99", "mixed50"):
        records = [losses[arm, cycle] for cycle in range(1, 11)]
        real_fractions = [float(row["real_share_of_mean_batch_loss"]) for row in records]
        add("loss_split_" + arm, ["Training cycle", "Real endings (%)", "Synthetic endings (%)"],
            [[cycle, 100 * real, 100 * (1 - real)] for cycle, real in enumerate(real_fractions, 1)])
        # Add the loss components over all updates before calculating the full-run shares.
        totals = [sum(int(row["updates"]) * float(row[f"mean_weighted_{source}_nll"]) for row in records)
                  for source in ("real", "synthetic")]
        all_cycles.append([LABEL[arm] + " synthetic"] + [100 * part / sum(totals) for part in totals])
    add("loss_split_all_cycles", ["Training mix", "Real endings (%)", "Synthetic endings (%)"], all_cycles)
    return tables


def make_charts():
    figures = {}

    def add(key, table, cols, title, desc, y_range, colours, px, x_range=None, kind="LINE", dashes=None):
        figures[key] = dict(key=key, id=4200+len(figures), table=table, columns=cols, title=title,
                            description=desc, y=y_range, x=x_range, colours=colours,
                            pixels=px, kind=kind, dashes=dashes or ["SOLID"] * len(cols))

    for n in range(1, 6):
        for label, bounds in [("full", [0, 1500]), ("zoom", [16, 26])]:
            title = "Real-test perplexity, " + ("full range" if label == "full" else "close-up")
            add(f"{label}{n}", "trajectories", list(range(1, n+1)), title,
                "Real continuation perplexity at cycles 0 to 10. Displayed synthetic fractions: "
                + ", ".join(LABEL[a] for a in ARMS[:n]) + ". Vertical range " + " to ".join(map(str, bounds)) + ".",
                bounds, [COLOURS[a] for a in ARMS[:n]], [480, 254], [0, 10])
    for a in ["mixed99", "mixed50"]:
        add("loss_" + a, "loss_" + a, [1, 2], "Target loss at " + LABEL[a] + " synthetic",
            "Corpus means for real and generated targets. Each source uses its own scored tokens as the denominator.",
            [0, 6], [TEAL, RUST], [480, 254], [1, 10], dashes=["SOLID", "MEDIUM_DASHED"])
    add("loss_share", "loss_share", [1, 2], "Real share of the mean batch loss",
        "Each step has equal weight. Real component divided by the sum of the real and generated component means, in percent.",
        [0, 100], [PURPLE, BLUE], [590, 318], [1, 10])
    add("repetition", "repetition", [1, 2, 3], "Four-token windows that repeat within an answer",
        "Excess four-gram occurrences as a percentage of all four-token windows, averaged over 256 fixed-prompt greedy answers.",
        [0, 65], [TEAL, BLUE, PURPLE], [590, 318], [0, 10])
    add("entropy", "entropy", [1, 2], "Change in empirical token entropy from the pretrained model",
        "At each synthetic fraction, cycle-10 minus cycle-0 Shannon entropy in nats. Pooled counts and average per-answer entropy.",
        [-0.5, 0.25], [TEAL, OCHRE], [590, 318], kind="COLUMN")
    add("distinct", "distinct", [1, 2], "Distinct two- and three-token sequences at cycle 10",
        "Percentage of within-answer bigram or trigram occurrences represented by unique types across all 256 outputs.",
        [0, 65], [BLUE, PURPLE], [590, 318], kind="COLUMN")
    for key, title, definition in [
            ("entropy_pooled", "Pooled token entropy", "Token frequencies are counted across all 256 generated endings."),
            ("entropy_within", "Mean within-ending token entropy", "Token entropy is calculated for each 64-token ending, then averaged over all 256 endings.")]:
        add(key, key, [1, 2, 3, 4, 5], title,
            definition + " Points show change from cycle 0 in nats at each of the eleven checkpoints for 0%, 50%, 80%, 99% and 100% synthetic training endings.",
            [-0.5, 0.5], [COLOURS[a] for a in LOW_TO_HIGH], [480, 206], [0, 10],
            dashes=["SOLID", "SOLID", "SOLID", "SOLID", "MEDIUM_DASHED"])
    for arm in ("mixed99", "mixed50"):
        key = "loss_split_" + arm
        add(key, key, [1, 2], "Share of training loss at " + LABEL[arm] + " synthetic",
            "In each cycle the real and synthetic contributions to mean batch training loss sum to 100%. The lower segment is real and the upper segment is synthetic. Each of the 79 training steps has equal weight.",
            [0, 100], [TEAL, RUST], [480, 194], kind="COLUMN")
        figures[key]["stacked"] = True
    return figures


def sheet_requests(tables, figures, copied_tab):
    requests = [{"addSheet": {"properties": {"sheetId": TAB, "title": "SGD mixture figures", "index": 0,
                 "gridProperties": {"rowCount": 480, "columnCount": 24, "hideGridlines": True}}}},
                {"deleteSheet": {"sheetId": copied_tab}}]
    row = 0
    for t in tables.values():
        start = row
        data = [t["header"]] + t["rows"]
        rows = [{"values": [{"userEnteredValue": {"numberValue": v} if isinstance(v, (int,float))
                             else {"stringValue": v}} for v in line]} for line in data]
        requests.extend([{"updateCells": {"start": {"sheetId": TAB, "rowIndex": start},
                     "rows": rows, "fields": "userEnteredValue"}},
            {"repeatCell": {"range": {"sheetId": TAB, "startRowIndex": start, "endRowIndex": start+1,
                             "endColumnIndex": len(t["header"])}, "cell": {"userEnteredFormat":
                            {"backgroundColor": rgb("#E2EBE3"), "textFormat": {"bold": True}}},
                            "fields": "userEnteredFormat"}}])
        row += len(rows) + 2
        t["sheet_rows"] = [start, start + len(rows)]
    for i, f in enumerate(figures.values()):
        start, end = tables[f["table"]]["sheet_rows"]

        def column(c):
            return {"sourceRange": {"sources": [{"sheetId": TAB, "startRowIndex": start, "endRowIndex": end,
                                                  "startColumnIndex": c, "endColumnIndex": c+1}]}}

        series = []
        for c, colour, dash in zip(f["columns"], f["colours"], f["dashes"], strict=True):
            item = {"series": column(c), "targetAxis": "LEFT_AXIS", "colorStyle": {"rgbColor": rgb(colour)}}
            if f["kind"] == "LINE":
                point_size = 6 if f["key"] in ("entropy_pooled", "entropy_within") else 4
                item.update(lineStyle={"width": 3, "type": dash}, pointStyle={"shape": "CIRCLE", "size": point_size})
            series.append(item)

        def axis(position, bounds):
            a = {"position": position, "format": {"fontSize": 16, "foregroundColor": rgb(INK)}}
            if bounds:
                a["viewWindowOptions"] = {"viewWindowMode": "EXPLICIT",
                                          "viewWindowMin": bounds[0], "viewWindowMax": bounds[1]}
            return a

        spec = {"fontName": "Arial", "backgroundColorStyle": {"rgbColor": rgb(PAPER)}, "altText": f["description"],
                "basicChart": {"chartType": f["kind"], "headerCount": 1, "legendPosition": "NO_LEGEND",
                 "axis": [axis("BOTTOM_AXIS", f["x"]), axis("LEFT_AXIS", f["y"])],
                 "domains": [{"domain": column(0)}], "series": series}}
        if f.get("stacked"):
            spec["basicChart"]["stackedType"] = "STACKED"
        w, h = f["pixels"]
        requests.append({"addChart": {"chart": {"chartId": f["id"], "spec": spec, "position": {
                         "overlayPosition": {"anchorCell": {"sheetId": TAB, "rowIndex": i*23, "columnIndex": 9},
                                             "widthPixels": w, "heightPixels": h}}}}})
    requests.append({"updateDimensionProperties": {"range": {"sheetId": TAB, "dimension": "COLUMNS", "startIndex": 0,
                    "endIndex": 6}, "properties": {"pixelSize": 157}, "fields": "pixelSize"}})
    return requests

