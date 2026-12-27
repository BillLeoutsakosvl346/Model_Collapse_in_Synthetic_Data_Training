"""Small, offline authoring primitives for a 720 × 405 pt native Slides page."""
from __future__ import annotations

PAPER = "#FAF8F2"
INK = "#153A38"
NIGHT = "#103C3A"
MUTED = "#49615E"
RULE = "#C4CEC6"
TEAL = "#08796D"
RUST = "#A94428"
OCHRE = "#8B6212"
PURPLE = "#734D82"
BLUE = "#356777"
MINT = "#ABDECA"
PEACH = "#F4B49A"
WHITE = "#FFFFFF"
SANS = "Source Sans Pro"
SERIF = "Georgia"
ALL = {"type": "ALL"}


def rgb(hex_color):
    return {key: int(hex_color[i:i+2], 16) / 255 for key, i in
            (("red", 1), ("green", 3), ("blue", 5))}


def pt(x):
    return {"magnitude": x, "unit": "PT"}


def solid(color):
    return {"solidFill": {"color": {"rgbColor": rgb(color)}, "alpha": 1}}


def paint(color):
    return {"opaqueColor": {"rgbColor": rgb(color)}}


def element_position(slide, x, y, width, height):
    return {"pageObjectId": slide, "size": {"width": pt(width), "height": pt(height)},
            "transform": {"scaleX": 1, "scaleY": 1, "translateX": x, "translateY": y, "unit": "PT"}}


def text_style(size, color, font, bold=False, italic=False):
    return {"fontFamily": font, "fontSize": pt(size), "foregroundColor": paint(color),
            "bold": bold, "italic": italic}


def paragraph_style(align="START", spacing=100):
    return {"alignment": align, "lineSpacing": spacing, "spaceAbove": pt(0), "spaceBelow": pt(0)}


class Page:
    def __init__(self, index, title, seconds, role, backup=False, dark=False):
        self.index, self.title, self.seconds, self.role = index, title, seconds, role
        self.backup, self.dark = backup, dark
        self.id = f"iib_story26_{index:02d}"
        self.background = NIGHT if dark else PAPER
        self.elements, self.items, self.sources = [], [], []
        self.narration, self.method = "", ""
        self.requests = [{"createSlide": {"objectId": self.id, "slideLayoutReference": {"predefinedLayout": "BLANK"}}},
                         {"updateSlideProperties": {"objectId": self.id, "slideProperties": {"isSkipped": backup}, "fields": "isSkipped"}},
                         {"updatePageProperties": {"objectId": self.id, "pageProperties": {"pageBackgroundFill": solid(self.background)}, "fields": "pageBackgroundFill"}}]

    def _id(self, key):
        oid = self.id + "_" + key
        if oid in self.elements:
            raise ValueError(f"Repeated element {oid}")
        self.elements.append(oid)
        return oid

    def text(self, key, value, x, y, w, h, size=18, color=INK, font=SANS,
             bold=False, italic=False, align="START", spacing=100, spans=()):
        oid = self._id(key)
        style = text_style(size, color, font, bold, italic)
        para = paragraph_style(align, spacing)
        self.requests.extend([
            {"createShape": {"objectId": oid, "shapeType": "TEXT_BOX",
                             "elementProperties": element_position(self.id, x, y, w, h)}},
            {"insertText": {"objectId": oid, "text": value, "insertionIndex": 0}},
            {"updateTextStyle": {"objectId": oid, "textRange": ALL, "style": style, "fields": ",".join(style)}},
            {"updateParagraphStyle": {"objectId": oid, "textRange": ALL, "style": para, "fields": ",".join(para)}}])
        for start, end, extra in spans:
            self.requests.append({"updateTextStyle": {"objectId": oid,
                "textRange": {"type": "FIXED_RANGE", "startIndex": start, "endIndex": end},
                "style": extra, "fields": ",".join(extra)}})
        self.items.append({"type": "text", "id": oid, "text": value, "box_pt": [x,y,w,h], "font_pt": size})
        return oid

    def line(self, key, x1, y1, x2, y2, color=RULE, weight=1, arrow=False, dash="SOLID"):
        oid = self._id(key)
        # createLine uses the upper-left and bottom-right corners of its 1x1 base.
        eps = 0.001
        props = {"pageObjectId": self.id, "size": {"width": pt(1), "height": pt(1)},
                 "transform": {"scaleX": x2-x1 if x1 != x2 else eps,
                               "scaleY": y2-y1 if y1 != y2 else eps,
                               "translateX": x1, "translateY": y1, "unit": "PT"}}
        style = {"lineFill": solid(color), "weight": pt(weight), "dashStyle": dash}
        if arrow:
            style["endArrow"] = "FILL_ARROW"
        self.requests.extend([{"createLine": {"objectId": oid, "lineCategory": "STRAIGHT", "elementProperties": props}},
                              {"updateLineProperties": {"objectId": oid, "lineProperties": style, "fields": ",".join(style)}}])

    def chart(self, key, figure, spreadsheet_id, x, y, w, h):
        oid = self._id(key)
        self.requests.extend([{"createSheetsChart": {"objectId": oid, "spreadsheetId": spreadsheet_id,
            "chartId": figure["id"], "linkingMode": "LINKED", "elementProperties": element_position(self.id,x,y,w,h)}},
            {"updatePageElementAltText": {"objectId": oid, "title": figure["title"], "description": figure["description"]}}])
        self.items.append({"type":"linked_chart", "id":oid, "figure":figure["key"], "box_pt":[x,y,w,h]})

    def table(self, key, rows, x, y, widths, heights, sizes=None, colors=None):
        oid = self._id(key)
        nr, nc = len(rows), len(rows[0])
        self.requests.append({"createTable": {"objectId": oid, "rows": nr, "columns": nc,
            "elementProperties": element_position(self.id,x,y,sum(widths),sum(heights))}})
        for c, width in enumerate(widths):
            self.requests.append({"updateTableColumnProperties": {"objectId":oid,"columnIndices":[c],
                "tableColumnProperties":{"columnWidth":pt(width)},"fields":"columnWidth"}})
        for r, (row, height) in enumerate(zip(rows,heights)):
            self.requests.append({"updateTableRowProperties":{"objectId":oid,"rowIndices":[r],
                "tableRowProperties":{"minRowHeight":pt(height)},"fields":"minRowHeight"}})
            for c, value in enumerate(row):
                cell={"rowIndex":r,"columnIndex":c}
                ref={"objectId":oid,"cellLocation":cell}
                cellrange={"location":cell,"rowSpan":1,"columnSpan":1}
                bg=("#E2EBE3" if r==0 else self.background)
                self.requests.append({"updateTableCellProperties":{"objectId":oid,"tableRange":cellrange,
                    "tableCellProperties":{"tableCellBackgroundFill":solid(bg),"contentAlignment":"MIDDLE"},
                    "fields":"tableCellBackgroundFill,contentAlignment"}})
                style=text_style((sizes or {}).get((r,c), 13 if r==0 else 16),
                                 (colors or {}).get((r,c), INK), SANS,r==0 or c>0)
                para=paragraph_style("START" if c==0 else "CENTER")
                self.requests.extend([{"insertText":{**ref,"text":str(value),"insertionIndex":0}},
                    {"updateTextStyle":{**ref,"textRange":ALL,"style":style,"fields":",".join(style)}},
                    {"updateParagraphStyle":{**ref,"textRange":ALL,"style":para,"fields":",".join(para)}}])
        self.requests.append({"updateTableBorderProperties":{"objectId":oid,"tableRange":{
            "location":{"rowIndex":0,"columnIndex":0},"rowSpan":nr,"columnSpan":nc},"borderPosition":"ALL",
            "tableBorderProperties":{"tableBorderFill":solid(RULE),"weight":pt(.6),"dashStyle":"SOLID"},
            "fields":"tableBorderFill,weight,dashStyle"}})
        self.items.append({"type":"table","id":oid,"cells":rows,"box_pt":[x,y,sum(widths),sum(heights)]})

    def header(self, title=None, size=30):
        self.text("title", title or self.title, 28, 18, 666, 49, size, WHITE if self.dark else INK, SERIF)

    def footer(self, text):
        self.line("footrule",32,370,688,370, "#70948A" if self.dark else RULE,.7)
        self.text("foot",text,29,374,631,20,11, MINT if self.dark else MUTED)
        self.text("page",f"B{self.index-9}" if self.backup else str(self.index),654,374,37,20,11,
                  MINT if self.dark else MUTED, align="END")

    def legend(self, key, x, y, label, color, width, dash="SOLID"):
        self.line(key+"_swatch",x,y+11,x+18,y+11,color,2.7,dash=dash)
        self.text(key+"_label",label,x+20,y-1,width-20,23,13,color,bold=True)

    def notes(self, narration, method, sources):
        self.narration, self.method, self.sources = narration.strip(), method.strip(), sources

    def speaker_notes(self):
        opener="Discussion slide" if self.backup else f"Speaking time  {self.seconds//60}:{self.seconds%60:02d}"
        return "\n\n".join([opener,self.narration,"Method and interpretation\n"+self.method,
                             "Sources\n"+"\n".join(self.sources)])
