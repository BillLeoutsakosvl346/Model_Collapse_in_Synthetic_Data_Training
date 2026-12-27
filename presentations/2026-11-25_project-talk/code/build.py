"""Compile a fresh native deck, or a revision-guarded edit of the recorded 23 November deck."""
import argparse
import json
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from figures import DECK, EDITION, FILES, ROOT, SHEET, make_charts, make_tables, sha, sheet_requests, write_json
from talk import PREVIOUS, SOURCES, TITLE, author, previous

# Each retained native slide keeps its object ID, existing notes object and
# compatible page elements. Numbers in the second column are 23 November slots.
SLOTS = [
    ("iib17_s01", 1), ("iib17_s02", 2), ("iib17_s25", 13),
    ("iib17_s04", 3), ("iib25_sgd_method", None), ("iib25_perplexity", None), ("iib17_s03", 4), ("iib17_s29", 5),
    ("iib17_s23", 6), ("iib17_s19", 7), ("iib17_s24", 8), ("iib17_s11", 9),
    ("iib17_s20", 11), ("iib17_s30", 12), ("iib17_s21", 14), ("iib26_future_research", None),
]
NEW_PREFIX = {"iib25_perplexity": "iib25_ppl", "iib25_sgd_method": "iib25_method",
              "iib26_future_research": "iib26_future"}
PROPOSAL = ROOT / "docs/project/Project_Proposal.docx"


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def remap(obj, old, page, prefix):
    if isinstance(obj, str):
        if obj == old:
            return page
        return prefix + obj[len(old):] if obj.startswith(old + "_") else obj
    if isinstance(obj, list):
        return [remap(v, old, page, prefix) for v in obj]
    if isinstance(obj, dict):
        return {k: remap(v, old, page, prefix) for k, v in obj.items()}
    return obj


def group_by_object(requests):
    groups = {}
    for request in requests:
        op, = request.values()
        groups.setdefault(op["objectId"], []).append(request)
    return groups


def revised_objects(old, new, page):
    old, new = group_by_object(old), group_by_object(new)
    delta = [{"deleteObject": {"objectId": oid}} for oid in old if oid not in new]
    for oid, requests in new.items():
        baseline = old.get(oid)
        if baseline == requests:
            continue
        if oid == page:
            delta.extend([r for r in requests if not baseline or r not in baseline])
        elif baseline is None:
            delta.extend(requests)
        elif baseline[0] == requests[0] and "createShape" in requests[0] and "insertText" in requests[1]:
            # Keep a compatible editable native text shape and its original z-order.
            # Reapply its author-defined styles after replacement, including math subscripts.
            delta.append({"deleteText": {"objectId": oid, "textRange": {"type": "ALL"}}})
            delta.extend(requests[1:])
        else:
            delta.append({"deleteObject": {"objectId": oid}})
            delta.extend(requests)
    return delta


def notes_batch(native, notes):
    answer = []
    for slide in native["slides"]:
        sid = slide["objectId"]
        if sid not in notes:
            continue
        np = slide["slideProperties"]["notesPage"]
        oid = np["notesProperties"]["speakerNotesObjectId"]
        els = np.get("pageElements", [])
        shape = next((e.get("shape", {}) for e in els if e["objectId"] == oid), {})
        if any(t.get("textRun", {}).get("content", "").strip() for t in shape.get("text", {}).get("textElements", [])):
            answer.append({"deleteText": {"objectId": oid, "textRange": {"type": "ALL"}}})
        answer.append({"insertText": {"objectId": oid, "insertionIndex": 0, "text": notes[sid]["native_text"]}})
    assert len([r for r in answer if "insertText" in r]) == len(notes)
    return answer


def compile(work, bound=None, workbook=SHEET, fresh=False):
    work.mkdir(parents=True, exist_ok=True)
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    with ZipFile(PROPOSAL) as archive:
        doc = ET.fromstring(archive.read("word/document.xml"))
    official = "".join(t.text or "" for t in doc.find(".//w:body/w:p", ns).findall(".//w:t", ns)).strip()
    assert official == TITLE
    ref = load(EDITION / "data/native_reference.json")
    recorded = {p["id"]: p for p in ref["pages"]}
    tables, figures = make_tables(), make_charts()
    write_json(work / "sheet.json", sheet_requests(tables, figures, 26111721), True)
    write_json(EDITION / "data/plot_values.json", tables)
    write_json(EDITION / "data/figures.json", figures)
    pages, old = author(figures, tables), previous.author(figures)
    assert len(pages) == len(SLOTS) == len(set(s for s, _ in SLOTS)) == 16
    outline, notes, geometry = [], {}, {}
    bound_ids = {slide["objectId"] for slide in bound["slides"]} if bound else set()
    appended = []
    for i, (p, (sid, legacy)) in enumerate(zip(pages, SLOTS, strict=True), 1):
        prefix = f"iib_sgd23_{legacy:02d}" if legacy else NEW_PREFIX[sid]
        desired = remap(p.requests, p.id, sid, prefix)
        geometry[sid] = remap(p.items, p.id, sid, prefix)
        outline.append({"position": i, "page_id": sid, "title": p.title, "seconds": p.seconds, "role": p.role,
                        "skipped": False, "figures": [v["figure"] for v in p.items if v["type"] == "linked_chart"]})
        notes[sid] = {"narration": p.narration, "native_text": p.speaker_notes()}
        if fresh or (bound and legacy is None and sid not in bound_ids):
            if fresh:
                desired[0]["createSlide"]["insertionIndex"] = i-1
            else:
                appended.append(sid)
            for request in desired:
                if "createSheetsChart" in request:
                    request["createSheetsChart"]["spreadsheetId"] = workbook
            write_json(work / f"page-{i:02d}.json", desired, True)
        elif bound:
            live = next(s for s in bound["slides"] if s["objectId"] == sid)
            oid = live["slideProperties"]["notesPage"]["notesProperties"]["speakerNotesObjectId"]
            if legacy:
                op = old[legacy-1]
                orig = remap(op.requests[1:], op.id, sid, prefix)
                assert set(group_by_object(orig)) - {sid} == set(recorded[sid]["elements"])
                assert oid == recorded[sid]["note"]
            else:
                orig = []
            requests = revised_objects(orig, desired[1:], sid)
            if legacy and recorded[sid]["note_has_text"]:
                requests.append({"deleteText": {"objectId": oid, "textRange": {"type":"ALL"}}})
            requests.append({"insertText": {"objectId": oid, "text": p.speaker_notes(), "insertionIndex": 0}})
            write_json(work / f"page-{i:02d}.json", requests, True)
    if bound:
        present = [p["objectId"] for p in bound["slides"]] + appended
        order = [s for s, _ in SLOTS]
        retired = [sid for sid in present if sid not in order]
        assert set(retired) <= {"iib17_s13"} and set(order).issubset(present)
        requests = [{"deleteObject": {"objectId": sid}} for sid in retired]
        present = [sid for sid in present if sid in order]
        for i, sid in enumerate(order):
            j = present.index(sid)
            if j != i:
                assert j > i
                requests.append({"updateSlidesPosition": {"slideObjectIds": [sid], "insertionIndex": i}})
                present.insert(i, present.pop(j))
        assert present == order
        write_json(work / "reorder.json", requests, True)
    write_json(work / "geometry.json", geometry)
    write_json(EDITION / "outline.json", outline)
    write_json(EDITION / "notes.json", notes)
    markdown = ["# Speaker notes", ""]
    for p in pages:
        markdown += [f"## {p.index}. {p.title}", "", f"Speaking time {p.seconds//60}:{p.seconds%60:02d}", "",
                     p.narration, "", "**Evidence and method**", "", p.method, "", "**Sources**", ""]
        markdown += ["- " + s for s in p.sources] + [""]
    (EDITION / "speaker-notes.md").write_text("\n".join(markdown), encoding="utf-8")
    method_paths = [
        "runs/20261114T001352Z-full-completion64-mixtures/config.json",
        "runs/20261114T150912Z-full-completion64-mixtures/config.json",
        "runs/20261114T001352Z-full-completion64-mixtures/calibration/selection.json",
        "data/corpus_bank/cross_corpus_v1/fineweb_edu/test/manifest.json",
        "data/smollm2_completion64_v2/manifest.json",
        "data/smollm2_completion64_v2/test/manifest.json",
        "model_collapse/completion_data.py", "model_collapse/workflow/completion.py",
        "model_collapse/science/metrics.py", "model_collapse/science/completion_bank_v2.py",
        "model_collapse/science/decoding.py",
        "reports/20261114T150912Z-full-completion64-mixtures/generated/source-effects-20261114-v2/per_update.csv",
    ]
    digest = {p.relative_to(ROOT).as_posix(): sha(p)
              for p in [*FILES, PROPOSAL, PREVIOUS, *(ROOT / path for path in method_paths)]}
    for path in [EDITION / "data/paired_example.json", EDITION / "code/example.py"]:
        digest[path.relative_to(ROOT).as_posix()] = sha(path)
    write_json(EDITION / "data/sources.json", {"project_title": TITLE, "primary_public_sources": SOURCES,
               "native_presentation": DECK, "figure_workbook": SHEET, "source_sha256": digest})
    print(f"{len(pages)} pages, {sum(len(p['figures']) for p in outline)} linked charts, {sum(p.seconds for p in pages)} seconds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--bound", type=Path, help="Minimal readback after creating the new native slide, for the historic in-place edit")
    parser.add_argument("--fresh", action="store_true", help="Emit complete page construction batches for a blank presentation")
    parser.add_argument("--workbook", default=SHEET)
    parser.add_argument("--notes-for", type=Path, help="Full native readback for resolving notes on a fresh deck")
    args = parser.parse_args()
    if args.notes_for:
        write_json(args.work / "speaker-notes.json", notes_batch(load(args.notes_for), load(EDITION / "notes.json")), True)
    else:
        compile(args.work, load(args.bound) if args.bound else None, args.workbook, args.fresh)
