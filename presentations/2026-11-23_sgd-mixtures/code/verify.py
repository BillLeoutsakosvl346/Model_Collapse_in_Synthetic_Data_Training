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

from figures import DECK, EDITION, SHEET, sha, write_json

NS = {"c": "http://schemas.openxmlformats.org/drawingml/2006/chart",
      "a": "http://schemas.openxmlformats.org/drawingml/2006/main"}


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def plain(shape):
    return "".join(t.get("textRun", {}).get("content", "") for t in shape["text"]["textElements"]).rstrip("\n")


def norm(text):
    s = re.sub(r"\s+", "", unicodedata.normalize("NFKC", text))
    return s.replace("\u00ad", "").translate(str.maketrans({"‘": "'", "’": "'", "ʼ": "'"}))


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
            start, end = tables[f["table"]]["sheet_rows"]
            for c, colour, item in zip(f["columns"], f["colours"], ser, strict=True):
                refs = [a.text.split("!")[-1] for a in item.findall(".//c:f", NS)]
                letter = chr(ord("A") + c)
                assert refs == [f"${letter}${start+1}", f"$A${start+2}:$A${end}",
                                f"${letter}${start+2}:${letter}${end}"], (f["key"], refs)
                assert item.find(".//a:srgbClr", NS).get("val") == colour.lstrip("#"), (f["key"], colour)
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
    assert len(pages) == len(native["slides"]) == len(outline) == 14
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
            if item["type"] == "text":
                assert plain(obj["shape"]) == item["text"], (i, item["id"])
                assert norm(item["text"]) in visible, (i, item["text"])
            if item["type"] == "linked_chart":
                chart = obj["sheetsChart"]
                assert chart["spreadsheetId"] == SHEET and chart["chartId"] == figures[item["figure"]]["id"]
        imgs = page.get_image_info(xrefs=True)
        assert len(imgs) == len(plan["figures"])
        if 4 <= i <= 8:
            assert len(imgs) == 2
            for side, im in zip(("full", "zoom"), imgs):
                rect = tuple(round(n, 3) for n in im["bbox"])
                with Image.open(BytesIO(pages.extract_image(im["xref"])["image"])) as image:
                    current = grid_centres(image)
                if i == 4:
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
    receipt = {"deck_id": DECK, "revision_id": native["revisionId"], "pdf_sha256": sha(pdfpath),
               "pdf_bytes": pdfpath.stat().st_size, "slides": len(pages), "skipped": 0, "speaker_notes_pages": len(notes),
               "planned_seconds": sum(s["seconds"] for s in outline), "source_series_values_checked": measurements,
               "linked_figures": len(figures), "chart_workbook": SHEET, "native_issue_count": 0,
               "reveal_pdf_rectangles_pt": bounds, "common_rendered_gridline_pixels": grids, "pages": verified}
    write_json(EDITION / "verification.json", receipt)
    print(f"Verified {len(pages)} slides, {len(figures)} chart bindings, {measurements} source values and five fixed-axis builds.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, required=True)
    verify(ap.parse_args().work)

