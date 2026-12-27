"""Check native text, notes, chart bindings, order, skips and a Google PDF export."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import unicodedata

import fitz
from PIL import Image, ImageOps

from figures import EDITION


def text_content(obj):
    return "".join(t.get("textRun",{}).get("content","") for t in obj.get("textElements",[])).rstrip("\n")


def norm(value):
    compact=re.sub(r"\s+","",unicodedata.normalize("NFKC",value)).replace("\u00ad","")
    return compact.translate(str.maketrans({"’":"'","‘":"'","ʼ":"'"}))


def hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native",type=Path,required=True)
    parser.add_argument("--pdf",type=Path,required=True)
    parser.add_argument("--geometry",type=Path,required=True)
    parser.add_argument("--renders",type=Path,required=True)
    parser.add_argument("--receipt",type=Path,required=True)
    a=parser.parse_args()
    a.renders.mkdir(parents=True,exist_ok=True)
    raw=json.loads(a.native.read_text(encoding="utf-8-sig"))
    native=raw.get("structuredContent",raw)
    outline=json.loads((EDITION/"outline.json").read_text(encoding="utf-8"))
    notes=json.loads((EDITION/"notes.json").read_text(encoding="utf-8"))
    figures=json.loads((EDITION/"data/figures.json").read_text(encoding="utf-8"))
    geometry=json.loads(a.geometry.read_text(encoding="utf-8"))
    pdf=fitz.open(a.pdf)
    assert len(pdf)==len(native["slides"])==len(outline)==17
    count=Counter()
    checks=[]
    render_tool=shutil.which("pdftoppm")
    if render_tool:
        subprocess.run([render_tool,"-r","120","-png",str(a.pdf),str(a.renders/"slide")],check=True)
    for i,(s,o,page) in enumerate(zip(native["slides"],outline,pdf),1):
        sid=s["objectId"]
        assert sid==o["page_id"] and bool(s["slideProperties"].get("isSkipped"))==o["skipped"],sid
        elements={v["objectId"]:v for v in s["pageElements"]}
        np=s["slideProperties"]["notesPage"]
        nid=np["notesProperties"]["speakerNotesObjectId"]
        nbody=next(e["shape"]["text"] for e in np["pageElements"] if e["objectId"]==nid)
        assert text_content(nbody)==notes[sid]["native_text"],(sid,"speaker notes differ")
        text_source=[]
        for item in geometry[sid]:
            el=elements[item["id"]]
            kind=item["type"]
            count[kind]+=1
            if kind=="text":
                assert text_content(el["shape"]["text"])==item["text"],item["id"]
                text_source.append(item["text"])
            elif kind=="linked_chart":
                assert el["sheetsChart"]["chartId"]==figures[item["figure"]]["id"],item["id"]
            elif kind=="table":
                for row,expected in zip(el["table"]["tableRows"],item["cells"],strict=True):
                    actual=[text_content(c["text"]) for c in row["tableCells"]]
                    assert actual==expected,(item["id"],actual,expected)
                    text_source.extend(expected)
        assert page.rect.width==720 and page.rect.height==405
        visible=norm(page.get_text())
        # PDF encoders can split subscripts into separate spans. Report any
        # unusual text order or glyph conversion for visual inspection.
        unmatched=[q for q in text_source if norm(q) not in visible]
        path=a.renders/f"slide-{i:02d}.png"
        if not render_tool:
            page.get_pixmap(matrix=fitz.Matrix(120/72,120/72),alpha=False).save(path)
        assert path.exists()
        checks.append({"page":i,"page_id":sid,"skipped":o["skipped"],"png_sha256":hash_file(path),
                       "pdf_text_spans_for_visual_inspection":unmatched})
    for start in range(0,len(checks),6):
        group=checks[start:start+6]
        sheet=Image.new("RGB",(1184,345*((len(group)+1)//2)),"#9DA6A1")
        for j,rec in enumerate(group):
            with Image.open(a.renders/f"slide-{rec['page']:02d}.png") as im:
                thumb=ImageOps.contain(im.convert("RGB"),(582,328))
                sheet.paste(thumb,((j%2)*592+5,(j//2)*345+6))
        sheet.save(a.renders/f"contact-{start//6+1}.jpg",quality=91)
    receipt={"presentation_id":native["presentationId"],"revision_id":native.get("revisionId"),
             "pdf_sha256":hash_file(a.pdf),"page_count":len(checks),
             "visible_pages":sum(not x["skipped"] for x in checks),"native_content":dict(count),
             "scheduled_seconds":sum(o["seconds"] for o in outline),
             "renderer":"Poppler pdftoppm" if render_tool else "PyMuPDF","resolution_dpi":120,
             "pages":checks}
    a.receipt.write_text(json.dumps(receipt,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(f"{len(checks)} pages, {dict(count)}, {sum(len(c['pdf_text_spans_for_visual_inspection']) for c in checks)} text groups for visual readback.")


if __name__=="__main__":
    main()
