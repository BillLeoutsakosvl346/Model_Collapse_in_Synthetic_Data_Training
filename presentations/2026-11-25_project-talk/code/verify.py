"""Verify the saved export against native Slides, Sheets values and exported chart specifications."""
import argparse
import json
import math
import re
import shutil
import subprocess
import unicodedata
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import fitz
import numpy as np
from PIL import Image
from tokenizers import Tokenizer

from example import TOKENIZER
from figures import DATA, DECK, EDITION, LOW_TO_HIGH, ROOT, SHEET, lookup, read_csv, sha, write_json

NS = {"c": "http://schemas.openxmlformats.org/drawingml/2006/chart",
      "a": "http://schemas.openxmlformats.org/drawingml/2006/main"}


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def plain(shape):
    return "".join(t.get("textRun", {}).get("content", "") for t in shape["text"]["textElements"]).rstrip("\n")


def norm(text):
    s = re.sub(r"\s+", "", unicodedata.normalize("NFKC", text))
    return s.replace("\u00ad", "").translate(str.maketrans({"‘": "'", "’": "'", "ʼ": "'"}))


def check_test_passages():
    source = ROOT / "data/corpus_bank/cross_corpus_v1/fineweb_edu/test"
    bank = ROOT / "data/smollm2_completion64_v2"
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    with (source / "documents.jsonl").open(encoding="utf-8") as f:
        documents = [json.loads(line)["text"] for line in f]
    encoded = tokenizer.encode_batch(documents, add_special_tokens=False)
    block_counts = [len(doc.ids) // 128 for doc in encoded]
    usable = [count for count in block_counts if count]
    windows = np.load(bank / "test/windows.npy", allow_pickle=False)
    expected = [(doc, 128 * j) for doc, count in enumerate(usable) for j in range(count)]
    assert np.array_equal(windows, expected)
    assert len(documents) == load(source / "manifest.json")["documents"] == 1000
    assert len(usable) == 983 and len(windows) == 7303
    targets = np.load(bank / "test/targets.npy", mmap_mode="r", allow_pickle=False)
    assert targets.shape == (len(windows), 64) and targets.size == 467392
    validation = np.load(bank / "validation/windows.npy", allow_pickle=False)
    probe = np.load(bank / "probe_indices.npy", allow_pickle=False)
    assert len(probe) == len(set(validation[probe, 0])) == 256
    ids = load(EDITION / "data/paired_example.json")["token_ids"]["generated"][:3]
    assert [tokenizer.decode([i]).strip() for i in ids] == ["now", "a", "railway"]
    return {"reserved_documents": len(documents), "usable_documents": len(usable),
            "short_documents": block_counts.count(0), "passages": len(windows),
            "scored_ending_tokens": targets.size, "writing_probe_openings": len(probe)}


def check_grid(grid, tables):
    measurements = 0
    for table in tables.values():
        start, end = table["sheet_rows"]
        expected = [table["header"]] + table["rows"]
        for expected_row, actual in zip(expected, grid[start:end], strict=True):
            assert len(expected_row) == len(actual)
            for col, (a, b) in enumerate(zip(expected_row, actual)):
                if isinstance(a, (float, int)):
                    assert math.isclose(a, b, rel_tol=2e-13, abs_tol=1e-13), (a, b)
                    measurements += int(col != 0)
                else:
                    assert a == b
    return measurements


def check_greedy_diagram(items, page):
    shapes = {item["id"].removeprefix("iib25_method_"): item for item in items}
    assert "Illustrative" in shapes["probability_title"]["text"]
    assert "Transformer" in shapes["transformer"]["text"]
    words = [shapes[f"word_{i}"]["text"] for i in range(4)]
    values = [int(shapes[f"pct_{i}"]["text"].removesuffix("%")) for i in range(4)]
    assert sum(values) == 100 and min(values) > 0 and words[-1] == "all others"
    bars = np.asarray([shapes[f"bar_{i}"]["box_pt"] for i in range(4)])
    assert np.allclose(bars[:, 1] + bars[:, 3], bars[0, 1] + bars[0, 3])
    assert np.allclose(bars[:, 3] / values, bars[0, 3] / values[0])
    fills = [list(d["rect"]) for d in page.get_drawings() if d.get("fill")]
    for x, y, w, h in bars:
        assert any(np.allclose(box, [x, y, x+w, y+h], atol=.05) for box in fills)
    winner = words[values.index(max(values))]
    actual = load(EDITION / "data/paired_example.json")["excerpt"]["generated"].split()[0]
    assert winner == actual and winner in shapes["choice"]["text"]
    assert shapes["next_input"]["text"].endswith(" " + winner + "”")
    lines = ["".join(span["text"] for span in line["spans"])
             for block in page.get_text("dict")["blocks"] for line in block.get("lines", [])]
    assert any(norm(shapes["next_input"]["text"]) == norm(line) for line in lines)
    return {"illustrative_percentages": dict(zip(words, values)), "recorded_first_token": winner}


def check_chart_definitions(xlsx, figures, tables):
    with ZipFile(xlsx) as z:
        xmls = sorted((s for s in z.namelist() if re.fullmatch(r"xl/charts/chart\d+\.xml", s)),
                      key=lambda s: int(re.search(r"(\d+)\.xml", s).group(1)))
        assert len(xmls) == len(figures)
        for f, xml in zip(figures.values(), xmls, strict=True):
            root = ET.fromstring(z.read(xml))
            typ = "lineChart" if f["kind"] == "LINE" else "barChart"
            plot = root.find(".//c:plotArea", NS)
            ser = plot.findall("c:" + typ + "/c:ser", NS)
            assert len(ser) == len(f["columns"]), f["key"]
            if f.get("stacked"):
                assert plot.find("c:barChart/c:barDir", NS).get("val") == "col"
                assert plot.find("c:barChart/c:grouping", NS).get("val") == "stacked"
            start, end = tables[f["table"]]["sheet_rows"]
            for c, colour, item in zip(f["columns"], f["colours"], ser, strict=True):
                refs = [a.text.split("!")[-1] for a in item.findall(".//c:f", NS)]
                letter = chr(ord("A") + c)
                assert refs == [f"${letter}${start+1}", f"$A${start+2}:$A${end}",
                                f"${letter}${start+2}:${letter}${end}"], (f["key"], refs)
                assert item.find(".//a:srgbClr", NS).get("val") == colour.lstrip("#"), (f["key"], colour)
                if f["key"] in ("entropy_pooled", "entropy_within"):
                    assert item.find("c:marker/c:symbol", NS).get("val") == "circle"
                    assert int(item.find("c:marker/c:size", NS).get("val")) == 6
                    assert item.find("c:spPr/a:ln/a:prstDash", NS).get("val") == ("dash" if c == 5 else "solid")
            for axis, bounds in [("catAx", f["x"]), ("valAx", f["y"])]:
                if bounds is None:
                    continue
                scale = plot.find("c:" + axis + "/c:scaling", NS)
                actual = [float(scale.find("c:" + k, NS).get("val")) for k in ("min", "max")]
                assert actual == bounds, (f["key"], actual, bounds)
    for side in ("full", "zoom"):
        stages = [figures[side + str(n)] for n in range(1, 6)]
        for old, new in zip(stages, stages[1:]):
            for key in ("table", "x", "y", "pixels"):
                assert old[key] == new[key]
            for key in ("columns", "colours", "dashes"):
                assert new[key][:-1] == old[key]


def check_loss_shares(tables, items, doc):
    records = read_csv(DATA / "per_update.csv")
    sources = ("real", "synthetic")
    totals = {mix: split for mix, *split in tables["loss_split_all_cycles"]["rows"]}
    labels = {item["id"].removeprefix("iib_sgd23_09_"): item["text"] for item in items if item["type"] == "text"}
    chart_images = doc[11].get_image_info(xrefs=True)
    result = {}
    for (arm, mix), img in zip([("mixed99", "99% synthetic"), ("mixed50", "50% synthetic")], chart_images, strict=True):
        updates = [r for r in records if r["arm"] == arm]
        assert len(updates) == 790
        def percentages(batch):
            parts = [math.fsum(float(r[s + "_weighted_training_nll"]) for r in batch) for s in sources]
            return [100 * part / sum(parts) for part in parts]
        rows = tables["loss_split_" + arm]["rows"]
        assert [row[0] for row in rows] == list(range(1, 11))
        for cycle, *shares in rows:
            batch = [r for r in updates if int(r["cycle"]) == cycle]
            assert len(batch) == 79 and math.isclose(sum(shares), 100)
            assert np.allclose(shares, percentages(batch), rtol=0, atol=1e-10)
        assert np.allclose(totals[mix], percentages(updates), rtol=0, atol=1e-10)
        for i, amount in enumerate(totals[mix]):
            assert labels[f"{arm}_all_{i}"] == f"{amount:.1f}%"
            assert labels[f"{arm}_last_{i}"] == f"{rows[-1][i+1]:.1f}%"
        with Image.open(BytesIO(doc.extract_image(img["xref"])["image"])) as image:
            pixels = np.asarray(image.convert("RGB")).astype(int)
        real, synthetic = [np.abs(pixels - rgb).max(2) < 32 for rgb in [(8, 121, 109), (169, 68, 40)]]
        painted = real | synthetic
        columns = np.flatnonzero(painted.sum(0) > pixels.shape[0] * .48)
        bars = np.split(columns, np.flatnonzero(np.diff(columns) > 1) + 1)
        for bar, (_, real_share, _) in zip(bars, rows, strict=True):
            middle = bar[len(bar) // 2]
            assert np.flatnonzero(real[:, middle]).mean() > np.flatnonzero(synthetic[:, middle]).mean()
            drawn = 100 * real[:, middle].sum() / painted[:, middle].sum()
            assert abs(drawn - real_share) < 1.5, (arm, drawn, real_share)
        result[arm] = {"updates_checked": len(updates), "all_cycles_percent": dict(zip(sources, totals[mix])),
                       "cycle_10_percent": dict(zip(sources, rows[-1][1:]))}
    return result


def check_entropy_trajectories(tables, figures):
    observations = lookup("output_metrics.csv")
    assert len(observations) == 55
    assert {int(row["probe_count"]) for row in observations.values()} == {256}
    result = {}
    for key, metric in [("entropy_pooled", "token_entropy_nats"),
                        ("entropy_within", "mean_within_entropy_nats")]:
        table, figure = tables[key], figures[key]
        assert figure["kind"] == "LINE" and figure["x"] == [0, 10] and figure["y"] == [-0.5, 0.5]
        assert table["header"] == ["Training cycle", "0% synthetic", "50% synthetic", "80% synthetic", "99% synthetic", "100% synthetic"]
        assert [row[0] for row in table["rows"]] == list(range(11))
        for cycle, *changes in table["rows"]:
            for arm, change in zip(LOW_TO_HIGH, changes, strict=True):
                reference = float(observations[arm, 0][metric])
                observed = float(observations[arm, cycle][metric])
                assert math.isclose(change, observed - reference, abs_tol=1e-13)
                assert figure["y"][0] < change < figure["y"][1]
        result[key] = {"checkpoints_per_mixture": len(table["rows"]), "mixtures": len(LOW_TO_HIGH),
                       "cycle_10_change_50_percent_nats": table["rows"][-1][2]}
    return result


def grid_centres(image):
    pixels = np.array(image.convert("RGB")).astype(int)
    brightest = pixels.max(2)
    mask = (brightest - pixels.min(2) < 22) & (brightest > 100) & (brightest < 223)
    def centres(scores, threshold):
        ix = np.flatnonzero(scores > threshold)
        groups = np.split(ix, np.where(np.diff(ix) > 1)[0] + 1)
        return [int(np.mean(g)) for g in groups if len(g)]
    return {"vertical": centres(mask.sum(axis=0), image.height * .46),
            "horizontal": centres(mask.sum(axis=1), image.width * .48)}


def verify(work):
    native = load(work / "native-final.json")
    notes, outline = load(EDITION / "notes.json"), load(EDITION / "outline.json")
    geometry = load(work / "geometry.json")
    figures, tables = load(EDITION / "data/figures.json"), load(EDITION / "data/plot_values.json")
    pdfpath = EDITION / "presentation.pdf"
    pages = fitz.open(pdfpath)
    assert len(pages) == len(native["slides"]) == len(outline) == 16
    assert native["presentationId"] == DECK
    measurements = check_grid(load(work / "grid.json")["values"], tables)
    check_chart_definitions(work / "figures.xlsx", figures, tables)
    report = load(work / "native-issues-final.json")
    assert report["summary"]["totalIssues"] == 0
    renders = work / "render-final"
    renders.mkdir(parents=True, exist_ok=True)
    renderer = shutil.which("pdftoppm")
    if renderer:
        subprocess.run([renderer, "-r", "120", "-png", str(pdfpath), str(renders / "slide")], check=True)
    verified = []
    grids, bounds = {}, {}
    for i, (slide, plan, page) in enumerate(zip(native["slides"], outline, pages, strict=True), 1):
        sid = slide["objectId"]
        assert plan["page_id"] == sid and not slide["slideProperties"].get("isSkipped")
        assert page.rect.width == 720 and page.rect.height == 405
        els = {el["objectId"]: el for el in slide["pageElements"]}
        npg = slide["slideProperties"]["notesPage"]
        noteid = npg["notesProperties"]["speakerNotesObjectId"]
        body = next(n["shape"] for n in npg["pageElements"] if n["objectId"] == noteid)
        assert plain(body) == notes[sid]["native_text"], (i, "notes")
        visible = norm(page.get_text())
        for item in geometry[sid]:
            obj = els[item["id"]]
            transform = obj["transform"]
            def points(value):
                return value["magnitude"] / (12700 if value["unit"] == "EMU" else 1)
            factor = 12700 if transform["unit"] == "EMU" else 1
            actual_frame = [transform.get("translateX", 0) / factor, transform.get("translateY", 0) / factor,
                            points(obj["size"]["width"]) * transform.get("scaleX", 1),
                            points(obj["size"]["height"]) * transform.get("scaleY", 1)]
            assert max(abs(x-y) for x,y in zip(actual_frame, item["box_pt"], strict=True)) < .05, (i, item["id"], actual_frame)
            if item["type"] == "text":
                assert plain(obj["shape"]) == item["text"], (i, item["id"])
                if "native_bullets" in item:
                    paragraphs = [el["paragraphMarker"] for el in obj["shape"]["text"]["textElements"]
                                  if "paragraphMarker" in el]
                    assert len(paragraphs) == item["native_bullets"] == len(item["text"].splitlines())
                    assert all(para["bullet"].get("nestingLevel", 0) == 0 for para in paragraphs)
                    assert len({para["bullet"]["listId"] for para in paragraphs}) == 1
                    assert all(norm(line) in visible for line in item["text"].splitlines()), (i, item["id"])
                else:
                    assert norm(item["text"]) in visible, (i, item["text"])
            if item["type"] == "linked_chart":
                chart = obj["sheetsChart"]
                assert chart["spreadsheetId"] == SHEET and chart["chartId"] == figures[item["figure"]]["id"]
        imgs = page.get_image_info(xrefs=True)
        assert len(imgs) == len(plan["figures"])
        if 7 <= i <= 11:
            assert len(imgs) == 2
            for side, im in zip(("full", "zoom"), imgs):
                rect = tuple(round(n, 3) for n in im["bbox"])
                with Image.open(BytesIO(pages.extract_image(im["xref"])["image"])) as image:
                    current = grid_centres(image)
                if i == 7:
                    bounds[side], grids[side] = rect, current
                    assert len(current["vertical"]) == 5 and len(current["horizontal"]) >= 3
                else:
                    assert rect == bounds[side], (i, side, rect)
                    # Compression and curve antialiasing may add dark horizontal
                    # rows. All reference gridlines must remain on the same pixels.
                    for direction, locations in grids[side].items():
                        assert all(any(abs(a-b) <= 1 for b in current[direction]) for a in locations), (i, side, current)
        png = renders / f"slide-{i:02d}.png"
        if not renderer:
            page.get_pixmap(matrix=fitz.Matrix(120/72, 120/72), alpha=False).save(png)
        assert png.exists()
        verified.append(dict(page=i, page_id=sid, linked_charts=len(imgs), preview_sha256=sha(png)))
    chart_keys = {key for p in outline for key in p["figures"]}
    chart_count = sum(len(p["figures"]) for p in outline)
    included_tables = {figures[key]["table"] for key in chart_keys}
    plotted_measurements = sum(len(row)-1 for k, table in tables.items() if k in included_tables for row in table["rows"])
    assert len(chart_keys) == chart_count == 16 and plotted_measurements == 248 and measurements == 322
    assert outline[11]["figures"] == ["loss_split_mixed99", "loss_split_mixed50"]
    assert outline[13]["figures"] == ["entropy_pooled", "entropy_within"]
    assert outline[-1]["page_id"] == "iib26_future_research" and sum(s["seconds"] for s in outline) == 600
    test_set = check_test_passages()
    assert math.isclose(math.exp(-math.log(.25)), 4)
    tokens = "go home go home go home".split()
    groups = [[tuple(tokens[j:j+n]) for j in range(len(tokens)-n+1)] for n in (2, 3, 4)]
    assert [(len(set(g)), len(g)) for g in groups] == [(2,5), (2,4), (2,3)]
    assert sum(g in groups[2][:j] for j,g in enumerate(groups[2])) == 1
    assert 78 * 128 + 16 == 10000 and 79 * 10 == 790
    repeat_values = tables["repetition"]["rows"]
    assert [round(61*r[2]/100) for r in (repeat_values[0], repeat_values[-1])] == [20,28]
    assert -math.log(1) == 0 and math.isclose(-math.log(.5), math.log(2))
    receipt = {"deck_id": DECK, "revision_id": native["revisionId"], "pdf_sha256": sha(pdfpath),
               "pdf_bytes": pdfpath.stat().st_size, "slides": len(pages), "skipped": 0, "speaker_notes_pages": len(notes),
               "planned_seconds": sum(s["seconds"] for s in outline), "source_series_values_checked": measurements,
               "future_research_bullets": next(item["native_bullets"] for item in geometry[outline[-1]["page_id"]]
                                                if "native_bullets" in item),
               "linked_figures": chart_count, "workbook_chart_specifications": len(figures), "measurements_in_visible_series": plotted_measurements, "chart_workbook": SHEET, "native_issue_count": 0,
               "test_set": test_set, "training_loss_shares": check_loss_shares(tables, geometry[outline[11]["page_id"]], pages),
               "entropy_trajectories": check_entropy_trajectories(tables, figures),
               "greedy_decoding_diagram": check_greedy_diagram(geometry["iib25_sgd_method"], pages[4]),
               "reveal_pdf_rectangles_pt": bounds, "common_rendered_gridline_pixels": grids, "pages": verified}
    write_json(EDITION / "verification.json", receipt)
    print(f"Verified {len(pages)} slides, {chart_count} chart bindings, {plotted_measurements} visible source values and five fixed-axis builds.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, required=True)
    verify(ap.parse_args().work)

