"""Compile a native Google Sheets/Slides edition without accessing the network.

The output requests are staged so that edits can be checked before old slides
are removed. In the delivered edition 17 prior page IDs were retained.
"""
import argparse
import hashlib
import json
from pathlib import Path

from figures import Data, EDITION, make_figures, sheets_requests
from talk import pages

SLOTS = [1,4,3,29,23,11,13,19,21,22,2,6,30,20,25,24,31]
COPIED_TABS = [20261117,723310049,626191080,482214235]
SLIDES_ID = "1Y4hktQamSbHQcP5rRulqlTvYoPv051ROcUR7HMEA_vM"
SHEET_ID = "1XRm23ck5jFbuQmUrzGuJ_KSH5nnpzzeiptxP87RlQ4k"


def save_json(path, value):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def page_id_mapping(value, source, target):
    if isinstance(value,dict):
        return {k:page_id_mapping(v,source,target) for k,v in value.items()}
    if isinstance(value,list):
        return [page_id_mapping(v,source,target) for v in value]
    return target if value==source else value


def compact_reference(raw):
    raw=raw.get("structuredContent",raw)
    if "source_pages" in raw:
        return raw
    return {"presentation_id":raw["presentationId"],"revision":raw.get("revisionId"),
            "page_size":raw["pageSize"],"source_pages":[
                {"id":p["objectId"],"elements":[e["objectId"] for e in p.get("pageElements",[])],
                 "notes_id":p["slideProperties"]["notesPage"]["notesProperties"]["speakerNotesObjectId"]}
                for p in raw.get("slides",[])]}


def compile_edition(ref, sheet_id, outdir, copied_tabs, fresh=False):
    d=Data()
    figures=make_figures(d)
    sheet_requests=sheets_requests(figures,copied_tabs)
    outdir.mkdir(parents=True,exist_ok=True)
    save_json(outdir/"sheet.json",sheet_requests)
    save_json(EDITION/"data/figures.json",figures)
    pages_in={p["id"]:p for p in ref["source_pages"]}
    ordered,outline,notes,geometry=[],[],{},{}
    for p,slot in zip(pages(d,figures,sheet_id),SLOTS,strict=True):
        target=f"iib17_s{slot:02d}"
        source=pages_in.get(target)
        if fresh:
            if source:
                raise ValueError(f"Fresh build requires unused page IDs. Existing page {target} is present.")
            requests=page_id_mapping(p.requests,p.id,target)
        elif source:
            # The requested redesign replaces old slide contents. Keep the page
            # and its native notes object so existing links to the page survive.
            requests=[{"deleteObject":{"objectId":e}} for e in source["elements"]]
            requests.extend(page_id_mapping(p.requests[1:],p.id,target))
            notes_id=source["notes_id"]
            requests.extend([{"deleteText":{"objectId":notes_id,"textRange":{"type":"ALL"}}},
                             {"insertText":{"objectId":notes_id,"text":p.speaker_notes(),"insertionIndex":0}}])
        else:
            raise ValueError(f"Source page {target} is absent. Use a copy of the recorded reference deck.")
        ordered.append(target)
        save_json(outdir/f"page-{p.index:02d}.json",requests)
        outline.append({"page":p.index,"page_id":target,"title":p.title,"seconds":p.seconds,
                        "skipped":p.backup,"role":p.role,"figures":[e["figure"] for e in p.items if e["type"]=="linked_chart"],
                        "source_notes":p.sources})
        notes[target]={"title":p.title,"seconds":p.seconds,"narration":p.narration,"method":p.method,
                       "sources":p.sources,"native_text":p.speaker_notes()}
        geometry[target]=p.items
    assert len(set(ordered))==len(ordered)==17
    assert sum(s["seconds"] for s in outline)==574
    save_json(outdir/"order.json",[{"updateSlidesPosition":{"slideObjectIds":[sid],"insertionIndex":i}}
                                  for i,sid in enumerate(ordered)])
    save_json(outdir/"retire.json",[{"deleteObject":{"objectId":p["id"]}} for p in ref["source_pages"] if p["id"] not in ordered])
    save_json(outdir/"geometry.json",geometry)
    save_json(EDITION/"outline.json",outline)
    save_json(EDITION/"notes.json",notes)
    md=["# Speaker notes","", "Nine main slides, 9 minutes 34 seconds including reading pauses.",""]
    elapsed=0
    for i,item in enumerate(outline,1):
        n=notes[item["page_id"]]
        label=f"B{i-9}" if item["skipped"] else str(i)
        span="Discussion" if item["skipped"] else f"{elapsed//60}:{elapsed%60:02d}–{(elapsed+n['seconds'])//60}:{(elapsed+n['seconds'])%60:02d}"
        md.extend([f"## {label}. {n['title']}","",f"*{span}*","",n["narration"],"","**Method and interpretation**","",n["method"],"","**Sources**",""])
        md.extend("- "+s for s in n["sources"])
        md.append("")
        elapsed+=n["seconds"]
    (EDITION/"speaker_notes.md").write_text("\n".join(md),encoding="utf-8")
    inputs=sorted((EDITION/"data").glob("*.csv"))+[EDITION/"data/sample_excerpts.json"]
    save_json(EDITION/"data/plot_input_hashes.json",
              {p.relative_to(EDITION).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs})
    return outline


def notes_after_creation(path, outdir):
    raw=json.loads(path.read_text(encoding="utf-8-sig"))
    deck=raw.get("structuredContent",raw)
    notes=json.loads((EDITION/"notes.json").read_text(encoding="utf-8"))
    requests=[]
    for s in deck["slides"]:
        if s["objectId"] not in notes:
            continue
        page=s["slideProperties"]["notesPage"]
        oid=page["notesProperties"]["speakerNotesObjectId"]
        note=next(e for e in page["pageElements"] if e["objectId"]==oid)
        old=note.get("shape",{}).get("text",{}).get("textElements",[])
        if any(t.get("textRun",{}).get("content","").strip() for t in old):
            requests.append({"deleteText":{"objectId":oid,"textRange":{"type":"ALL"}}})
        requests.append({"insertText":{"objectId":oid,"text":notes[s["objectId"]]["native_text"],"insertionIndex":0}})
    assert len([q for q in requests if "insertText" in q])==len(notes)
    save_json(outdir/"speaker-notes.json",requests)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference",type=Path,default=EDITION/"data/native_reference.json")
    parser.add_argument("--sheet-id",default=SHEET_ID)
    parser.add_argument("--copied-tabs",type=int,nargs="*",default=COPIED_TABS)
    parser.add_argument("--requests-dir",type=Path,required=True)
    parser.add_argument("--fresh",action="store_true",
                        help="Create the pages in a blank Slides deck and resolve its generated notes IDs after creation.")
    parser.add_argument("--notes-from-live",type=Path,
                        help="Generate only speaker-notes.json from a full native readback after --fresh.")
    parser.add_argument("--record-reference",action="store_true",
                        help="Save only previous page, element and note IDs in the edition.")
    args=parser.parse_args()
    if args.notes_from_live:
        notes_after_creation(args.notes_from_live,args.requests_dir)
        return
    ref=compact_reference(json.loads(args.reference.read_text(encoding="utf-8-sig")))
    if args.record_reference:
        save_json(EDITION/"data/native_reference.json",ref)
    outline=compile_edition(ref,args.sheet_id,args.requests_dir,args.copied_tabs,args.fresh)
    print(f"{len(outline)} pages, 9 timed, {sum(s['seconds'] for s in outline)} seconds")


if __name__=="__main__":
    main()
