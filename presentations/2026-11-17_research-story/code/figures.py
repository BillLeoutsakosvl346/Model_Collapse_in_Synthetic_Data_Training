"""Derive the seven editable Sheets charts and the slide lookups from audited CSVs."""
import csv
import json
from pathlib import Path

from native import BLUE, INK, MUTED, OCHRE, PAPER, PURPLE, RUST, TEAL, rgb

EDITION = Path(__file__).resolve().parents[1]
TAB = 26111721


def read_rows(name):
    with (EDITION / "data" / name).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def indexed(name, keys):
    rows = read_rows(name)
    index = {tuple(row[k] for k in keys): row for row in rows}
    assert len(index) == len(rows), name
    return index


class Data:
    def __init__(self):
        self.early = indexed("early_controls.csv", ["family","condition","cycle"])
        self.mixture = indexed("mixtures_decoders.csv", ["model","arm","cycle"])
        self.sgd = indexed("sgd_diagnostics.csv", ["arm","cycle"])
        self.paths = indexed("sgd_epoch_paths.csv", ["fork_cycle","branch","local_step"])
        self.ends = indexed("sgd_epoch_endpoints.csv", ["fork_cycle","branch"])
        self.adam = indexed("sgd_adam_checkpoints.csv", ["arm","before_cycle"])
        self.examples = json.loads((EDITION/"data/sample_excerpts.json").read_text(encoding="utf-8"))

    def early_value(self, family, condition, cycle, key="test_perplexity"):
        return float(self.early[family,condition,str(cycle)][key])

    def mix(self, model, arm, cycle, key="test_perplexity"):
        return float(self.mixture[model,arm,str(cycle)][key])

    def step(self, arm, cycle, key="complete_test_ppl"):
        return float(self.sgd[arm,str(cycle)][key])

    def end(self, cycle, branch, key="complete_test_ppl"):
        return float(self.ends[str(cycle),branch][key])


def make_figures(d):
    opt, smol = "OPT-125M", "SmolLM2-135M"
    charts = {}

    def add(key, title, description, kind, header, rows, colors, y_title, bounds, x_title, pixels,
            point_sizes=None, dash=None):
        charts[key] = {"key":key, "id":3200+len(charts),"title":title,"description":description,
                       "kind":kind,"header":header,"rows":rows,"colors":colors,"y_title":y_title,
                       "y_bounds":bounds,"x_title":x_title,"pixels":pixels,
                       "points":point_sizes or [3]*len(colors),"dashes":dash or {}}

    add("decoder","OPT test perplexity under two training decoders",
        "Complete real test after every cycle. Both 100% synthetic arms use identical OPT/AdamW settings and the same GPU class.",
        "LINE",["Cycle","Greedy","Pure sampling"],
        [[c,d.mix(opt,"greedy",c),d.mix(opt,"sampling",c)] for c in range(11)],
        [RUST,OCHRE],"Real-test perplexity",[0,420],"Training cycle",[550,302],[4,4])
    arms=["real","mixed50","mixed80","mixed95","mixed99","mixed99p9","synthetic"]
    labels=["0%","50%","80%","95%","99%","99.9%","100%"]
    add("fraction","Cycle-10 perplexity relative to each model's starting point",
        "Seven discrete mixture settings, with categorical spacing. Every value is final perplexity divided by that model's pretrained baseline.",
        "COLUMN",["Synthetic share","OPT-125M","SmolLM2-135M"],
        [[label,d.mix(opt,a,10,"test_ppl_ratio"),d.mix(smol,a,10,"test_ppl_ratio")] for label,a in zip(labels,arms)],
        [BLUE,PURPLE],"Final / initial perplexity",[0,19],"Synthetic continuation rows",[610,330])
    add("loss","Real share of mean batch loss in the 99% synthetic run",
        "The gradient-step aggregation gives each of the 79 batches equal weight. The horizontal dashed line is the observed real share of rows per epoch.",
        "LINE",["Cycle","Real share of mean batch loss","Real share of rows"],
        [[c,100*d.step("mixed99",c,"real_share_of_mean_batch_loss"),1] for c in range(1,11)],
        [TEAL,MUTED],"Share (%)",[0,55],"Training cycle",[500,256],[4,0],{1:"MEDIUM_DASHED"})
    branches=["real","both","synthetic"]
    add("fork","Cycle-10 source-removal trajectories from M9",
        "Fixed 128-pair validation probe, after each independently evolved SGD step. All arms retain the original batch token denominator.",
        "LINE",["Update","Retain real","Retain both","Retain synthetic"],
        [[i]+[float(d.paths["10",b,str(i)]["probe_ppl"]) for b in branches] for i in range(80)],
        [TEAL,PURPLE,RUST],"Probe perplexity",[0,360],"Update within cycle 10",[590,320],[0,0,0])
    add("real20","Held-out perplexity when training on the same real chunk twenty times",
        "All-real OPT training on the first 10,000 pairs. The learning rate is constant at 0.000005. The plotted axis is expanded.",
        "LINE",["Epoch","Real-test perplexity"],
        [[c,d.early_value("fineweb_constant_lr","repeated_real",c)] for c in range(21)],
        [TEAL],"Real-test perplexity",[28,31.2],"Epoch on the same real data",[550,290],[4])
    add("mixture_zoom","SmolLM2 five-beam trajectories up to 99% synthetic",
        "Readable detail for five recorded AdamW mixtures. The 99.9% and 100% arms sit outside this selection.",
        "LINE",["Cycle","0%","50%","80%","95%","99%"],
        [[c]+[d.mix(smol,a,c) for a in arms[:5]] for c in range(11)],
        [TEAL,BLUE,OCHRE,PURPLE,RUST],"Real-test perplexity",[15,62],"Training cycle",[605,315],[3]*5)
    add("sgd_zoom","Lower-fraction constant-LR SGD mixtures",
        "Expanded linear scale for 0%, 50% and 80% synthetic real-test perplexity. Excludes the much larger 99% and 100% trajectories.",
        "LINE",["Cycle","0% synthetic","50% synthetic","80% synthetic"],
        [[c]+[d.step(a,c) for a in ["real","mixed50","mixed80"]] for c in range(11)],
        [TEAL,BLUE,OCHRE],"Real-test perplexity",[17,25],"Training cycle",[550,290],[4,4,4])
    return charts


def sheets_requests(figures, copied_tabs):
    requests = [{"addSheet":{"properties":{"sheetId":TAB,"title":"Research talk figures","index":0,
        "gridProperties":{"rowCount":450,"columnCount":16,"hideGridlines":True}}}}]
    # Only the new dedicated copy is changed. The original chart source retains all historical tabs.
    for tab in copied_tabs:
        if tab != TAB:
            requests.append({"deleteSheet":{"sheetId":tab}})
    cursor, chart_y = 0, 0
    for f in figures.values():
        requests.append({"updateCells":{"start":{"sheetId":TAB,"rowIndex":cursor,"columnIndex":0},
            "rows":[{"values":[{"userEnteredValue":{"stringValue":f["title"]},
                              "userEnteredFormat":{"textFormat":{"bold":True,"fontSize":13}}}]}],"fields":"userEnteredValue,userEnteredFormat"}})
        start=cursor+1
        table=[f["header"]]+f["rows"]
        rows=[]
        for row in table:
            rows.append({"values":[{"userEnteredValue":{"numberValue":v} if isinstance(v,(float,int))
                                   else {"stringValue":v}} for v in row]})
        end=start+len(rows)
        requests.extend([{"updateCells":{"start":{"sheetId":TAB,"rowIndex":start,"columnIndex":0},
            "rows":rows,"fields":"userEnteredValue"}},
            {"repeatCell":{"range":{"sheetId":TAB,"startRowIndex":start,"endRowIndex":start+1,
                "startColumnIndex":0,"endColumnIndex":len(f["header"])},
                "cell":{"userEnteredFormat":{"backgroundColor":rgb("#E2EBE3"),"textFormat":{"bold":True},
                "wrapStrategy":"WRAP"}},"fields":"userEnteredFormat"}}])

        def col(i):
            return {"sourceRange":{"sources":[{"sheetId":TAB,"startRowIndex":start,"endRowIndex":end,
                   "startColumnIndex":i,"endColumnIndex":i+1}]}}

        series=[]
        for i,color in enumerate(f["colors"]):
            s={"series":col(i+1),"targetAxis":"LEFT_AXIS","colorStyle":{"rgbColor":rgb(color)}}
            if f["kind"]=="LINE":
                s.update(lineStyle={"width":3,"type":f["dashes"].get(i,"SOLID")},
                         pointStyle={"shape":"CIRCLE","size":f["points"][i]})
            series.append(s)
        lo,hi=f["y_bounds"]
        axis=[{"position":"BOTTOM_AXIS","title":f["x_title"],"format":{"fontSize":15,"foregroundColor":rgb(INK)}},
              {"position":"LEFT_AXIS","title":f["y_title"],"format":{"fontSize":15,"foregroundColor":rgb(INK)},
               "viewWindowOptions":{"viewWindowMin":lo,"viewWindowMax":hi,"viewWindowMode":"EXPLICIT"}}]
        basic={"chartType":f["kind"],"legendPosition":"NO_LEGEND","headerCount":1,"axis":axis,
               "domains":[{"domain":col(0)}],"series":series}
        spec={"fontName":"Arial","backgroundColorStyle":{"rgbColor":rgb(PAPER)},
              "altText":f["description"],"basicChart":basic}
        width,height=f["pixels"]
        requests.append({"addChart":{"chart":{"chartId":f["id"],"spec":spec,
            "position":{"overlayPosition":{"anchorCell":{"sheetId":TAB,"rowIndex":chart_y,"columnIndex":8},
                                         "widthPixels":width,"heightPixels":height}}}}})
        f["sheet_range"]={"tab_id":TAB,"start_row_1based":start+1,"end_row_1based":end}
        cursor=end+3
        chart_y+=21
    requests.append({"updateDimensionProperties":{"range":{"sheetId":TAB,"dimension":"COLUMNS","startIndex":0,"endIndex":6},
        "properties":{"pixelSize":185},"fields":"pixelSize"}})
    return requests
