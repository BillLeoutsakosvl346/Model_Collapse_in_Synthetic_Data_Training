"""Rebuild all native requests, plotted values, provenance, speaker notes and outline offline."""
import argparse
import json
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from figures import (DECK, EDITION, FILES, MOTIVATION_SOURCES, ROOT, SHEET, make_charts,
                     make_tables, sha, sheet_requests, write_json)
from talk import TITLE, author

SLOTS = ["iib17_s01", "iib17_s02", "iib17_s04", "iib17_s03", "iib17_s29", "iib17_s23",
         "iib17_s19", "iib17_s24", "iib17_s11", "iib17_s13", "iib17_s20", "iib17_s30",
         "iib17_s25", "iib17_s21"]
PROPOSAL = ROOT / "docs/project/Project_Proposal.docx"


def remap(obj, old, new_slide, new_prefix):
    if isinstance(obj, str):
        if obj == old:
            return new_slide
        return new_prefix + obj[len(old):] if obj.startswith(old + "_") else obj
    if isinstance(obj, list):
        return [remap(v, old, new_slide, new_prefix) for v in obj]
    if isinstance(obj, dict):
        return {k: remap(v, old, new_slide, new_prefix) for k, v in obj.items()}
    return obj


def first_paragraph(docx):
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    with ZipFile(docx) as z:
        root = ET.fromstring(z.read("word/document.xml"))
    p = root.find(".//w:body/w:p", ns)
    return "".join(t.text or "" for t in p.findall(".//w:t", ns)).strip()


def fresh_notes(native_file, work):
    raw = json.loads(native_file.read_text(encoding="utf-8-sig"))
    source = raw.get("structuredContent", raw)
    notes = json.loads((EDITION / "notes.json").read_text(encoding="utf-8"))
    requests = []
    seen = set()
    for page in source["slides"]:
        sid = page["objectId"]
        if sid not in notes:
            continue
        np = page["slideProperties"]["notesPage"]
        oid = np["notesProperties"]["speakerNotesObjectId"]
        shape = next((e.get("shape", {}) for e in np.get("pageElements", []) if e["objectId"] == oid), {})
        if any(t.get("textRun", {}).get("content", "").strip() for t in shape.get("text", {}).get("textElements", [])):
            requests.append({"deleteText": {"objectId": oid, "textRange": {"type": "ALL"}}})
        requests.append({"insertText": {"objectId": oid, "insertionIndex": 0, "text": notes[sid]["native_text"]}})
        seen.add(sid)
    assert seen == set(notes)
    write_json(work / "speaker-notes.json", requests, True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True, help="Scratch directory for connector request batches")
    parser.add_argument("--proposal", type=Path, default=PROPOSAL)
    parser.add_argument("--fresh", action="store_true", help="Generate slides for a new blank native presentation")
    parser.add_argument("--workbook", default=SHEET, help="Chart spreadsheet ID for a fresh reconstruction")
    parser.add_argument("--starting-tab", type=int, default=26111721, help="Starting tab ID in a dedicated chart workbook copy")
    parser.add_argument("--notes-for", type=Path, help="Resolve native notes object IDs from a fresh presentation readback")
    a = parser.parse_args()
    work = a.work
    work.mkdir(parents=True, exist_ok=True)
    if a.notes_for:
        fresh_notes(a.notes_for, work)
        return
    if a.proposal.exists():
        assert first_paragraph(a.proposal) == TITLE, "Official project title changed"
    ref = json.loads((EDITION / "data/native_reference.json").read_text(encoding="utf-8-sig"))
    assert ref["presentation_id"] == DECK
    original = {p["id"]: p for p in ref["pages"]}
    tables, figures = make_tables(), make_charts()
    sheet = sheet_requests(tables, figures, a.starting_tab)
    write_json(work / "sheet.json", sheet, True)
    pages = author(figures)
    assert len(pages) == len(SLOTS) == 14
    if a.fresh:
        for i, (p, slot) in enumerate(zip(pages, SLOTS), 1):
            requests = remap(p.requests, p.id, slot, f"iib_sgd23_{i:02d}")
            requests[0]["createSlide"]["insertionIndex"] = i-1
            for request in requests:
                if "createSheetsChart" in request:
                    request["createSheetsChart"]["spreadsheetId"] = a.workbook
            write_json(work / f"page-{i:02d}.json", requests, True)
        return
    write_json(EDITION / "data/plot_values.json", tables)
    write_json(EDITION / "data/figures.json", figures)
    outline, geometry, notes = [], {}, {}
    for i, (p, slot) in enumerate(zip(pages, SLOTS), 1):
        old = original[slot]
        prefix = f"iib_sgd23_{i:02d}"
        def keyed(obj):
            return remap(obj, p.id, slot, prefix)
        # Reuse the native slide and its notes object to preserve slide-level links.
        requests = [{"deleteObject": {"objectId": v}} for v in old["elements"]]
        requests += keyed(p.requests[1:])
        if old["note_has_text"]:
            requests.append({"deleteText": {"objectId": old["note"], "textRange": {"type": "ALL"}}})
        requests.append({"insertText": {"objectId": old["note"], "text": p.speaker_notes(), "insertionIndex": 0}})
        write_json(work / f"page-{i:02d}.json", requests, True)
        outline.append({"position": i, "page_id": slot, "title": p.title, "seconds": p.seconds, "role": p.role,
                        "skipped": False, "figures": [v["figure"] for v in p.items if v["type"] == "linked_chart"]})
        notes[slot] = {"narration": p.narration, "native_text": p.speaker_notes()}
        geometry[slot] = keyed(p.items)
    current = list(original)
    finish = []
    for i, sid in enumerate(SLOTS):
        j = current.index(sid)
        if j != i:
            assert j > i
            finish.append({"updateSlidesPosition": {"slideObjectIds": [sid], "insertionIndex": i}})
            current.insert(i, current.pop(j))
    finish.extend({"deleteObject": {"objectId": sid}} for sid in current[len(SLOTS):])
    assert current[:14] == SLOTS and len(finish) > 0
    write_json(work / "finish.json", finish, True)
    write_json(work / "geometry.json", geometry)
    write_json(EDITION / "outline.json", outline)
    write_json(EDITION / "notes.json", notes)
    notes_md = []
    for p in pages:
        notes_md.extend([f"## {p.index}. {p.title}", "", f"Speaking time  {p.seconds//60}:{p.seconds%60:02d}",
                         "", p.narration, "", "**Measurement and scope**", "", p.method, "", "**Sources**", ""])
        notes_md.extend("- " + src for src in p.sources)
        notes_md.append("")
    (EDITION / "speaker-notes.md").write_text("# Speaker notes\n\n" + "\n".join(notes_md), encoding="utf-8")
    manifest = {path.relative_to(ROOT).as_posix(): sha(path) for path in FILES}
    if a.proposal.exists():
        manifest[PROPOSAL.relative_to(ROOT).as_posix()] = sha(a.proposal)
    elif (EDITION / "data/sources.json").exists():
        recorded = json.loads((EDITION / "data/sources.json").read_text(encoding="utf-8"))
        manifest[PROPOSAL.relative_to(ROOT).as_posix()] = recorded["source_sha256"][PROPOSAL.relative_to(ROOT).as_posix()]
    write_json(EDITION / "data/sources.json", {"project_title": TITLE, "motivation_sources": MOTIVATION_SOURCES,
                 "native_presentation": DECK, "figure_workbook": SHEET, "source_sha256": manifest})
    print(f"{len(pages)} slides, {len(figures)} linked figures, {sum(p.seconds for p in pages)} speaking seconds")


if __name__ == "__main__":
    main()

