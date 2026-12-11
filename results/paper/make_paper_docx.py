"""Turn PAPER.md into a Word file on the Desktop. No extra packages."""
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "PAPER.md"
OUTS = [
    Path.home() / "Desktop" / "SignBridge_PAPER.docx",
    ROOT / "results" / "paper" / "SignBridge_PAPER.docx",
]

BORDERS = """<w:tblBorders>
<w:top w:val="single" w:sz="4" w:space="0" w:color="000000"/>
<w:left w:val="single" w:sz="4" w:space="0" w:color="000000"/>
<w:bottom w:val="single" w:sz="4" w:space="0" w:color="000000"/>
<w:right w:val="single" w:sz="4" w:space="0" w:color="000000"/>
<w:insideH w:val="single" w:sz="4" w:space="0" w:color="000000"/>
<w:insideV w:val="single" w:sz="4" w:space="0" w:color="000000"/>
</w:tblBorders>"""


def para(text, size="22", bold=False, center=False):
    b = "<w:b/>" if bold else ""
    jc = "<w:jc w:val=\"center\"/>" if center else ""
    return (
        f"<w:p><w:pPr>{jc}</w:pPr><w:r><w:rPr>{b}<w:sz w:val=\"{size}\"/>"
        f"<w:rFonts w:ascii=\"Times New Roman\" w:hAnsi=\"Times New Roman\"/></w:rPr>"
        f"<w:t xml:space=\"preserve\">{escape(text)}</w:t></w:r></w:p>"
    )


def cell(text, header=False):
    b = "<w:b/>" if header else ""
    return (
        "<w:tc><w:tcPr><w:tcW w:w=\"1200\" w:type=\"dxa\"/></w:tcPr>"
        f"<w:p><w:r><w:rPr>{b}<w:sz w:val=\"16\"/>"
        "<w:rFonts w:ascii=\"Times New Roman\" w:hAnsi=\"Times New Roman\"/></w:rPr>"
        f"<w:t xml:space=\"preserve\">{escape(text.strip())}</w:t></w:r></w:p></w:tc>"
    )


def table(rows):
    body = ["<w:tbl><w:tblPr><w:tblW w:w=\"5000\" w:type=\"pct\"/>", BORDERS, "</w:tblPr>"]
    for i, row in enumerate(rows):
        body.append("<w:tr>")
        body.extend(cell(c, header=(i == 0)) for c in row)
        body.append("</w:tr>")
    body.append("</w:tbl>")
    return "".join(body)


def parse(md: str):
    lines = md.splitlines()
    blocks = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                raw = lines[i].strip().strip("|")
                if not set(raw.replace("|", "").replace("-", "").replace(":", "").replace(" ", "")):
                    i += 1
                    continue
                rows.append([c.strip() for c in raw.split("|")])
                i += 1
            if rows:
                blocks.append(("table", rows))
            continue
        if line.startswith("### "):
            blocks.append(("h3", line[4:].strip()))
        elif line.startswith("## "):
            blocks.append(("h2", line[3:].strip()))
        elif line.startswith("# "):
            blocks.append(("h1", line[2:].strip()))
        elif line.strip():
            blocks.append(("p", line.strip()))
        i += 1
    return blocks


def main():
    blocks = parse(SRC.read_text(encoding="utf-8"))
    parts = []
    for kind, data in blocks:
        if kind == "h1":
            parts.append(para(data, "32", bold=True, center=True))
        elif kind == "h2":
            parts.append(para(data, "28", bold=True))
        elif kind == "h3":
            parts.append(para(data, "24", bold=True))
        elif kind == "table":
            parts.append(table(data))
            parts.append(para(""))
        else:
            parts.append(para(data, "22"))
    document = (
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>"
        "<w:document xmlns:w=\"http://schemas.openxmlformats.org/wordprocessingml/2006/main\">"
        f"<w:body>{''.join(parts)}"
        "<w:sectPr><w:pgSz w:w=\"12240\" w:h=\"15840\"/>"
        "<w:pgMar w:top=\"864\" w:right=\"864\" w:bottom=\"864\" w:left=\"864\"/></w:sectPr>"
        "</w:body></w:document>"
    )
    content_types = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
<Default Extension="xml" ContentType="application/xml"/>
<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
</Types>"""
    rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
</Relationships>"""
    for path in OUTS:
        path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("[Content_Types].xml", content_types)
            z.writestr("_rels/.rels", rels)
            z.writestr("word/document.xml", document)
        print(path)


if __name__ == "__main__":
    main()
