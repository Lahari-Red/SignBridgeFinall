"""Write the three Section 3 tables as a Word file. No extra packages."""
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

TABLES = [
    ("Table 1. Sign-to-text ablation", [
        ["Checkpoint", "Isolated exact", "1-4 word recall", "1-4 sequence exact", "iSign BLEU", "iSign chrF"],
        ["iSign only", "4.5 [3.3, 5.6]", "2.8 [2.3, 3.5]", "1.3 [0.7, 2.1]", "3.58 [3.41, 3.76]", "21.43 [21.24, 21.62]"],
        ["After adding stitched INCLUDE sentences", "6.1 [4.7, 7.6]", "35.4 [33.9, 37.0]", "0.4 [0.1, 0.8]", "3.60 [3.43, 3.76]", "21.79 [21.58, 21.99]"],
        ["v5's training changes", "69.0 [66.2, 71.7]", "70.2 [68.2, 71.9]", "40.7 [37.6, 43.7]", "3.67 [3.51, 3.86]", "20.80 [20.61, 20.99]"],
        ["Robustness fine-tuning", "67.5 [64.8, 70.4]", "69.6 [67.9, 71.4]", "39.2 [36.2, 42.2]", "3.84 [3.65, 4.02]", "21.24 [21.03, 21.43]"],
    ]),
    ("Table 2. Robustness", [
        ["Checkpoint", "Rest 1.5 s", "Half speed", "Held pose", "Paused word recall", "Paused exact"],
        ["iSign only", "0.6 [0.2, 1.1]", "1.3 [0.7, 2.0]", "2.9 [1.9, 3.9]", "2.8 [1.7, 3.9]", "0.0 [0.0, 0.0]"],
        ["After adding stitched INCLUDE sentences", "2.3 [1.5, 3.2]", "5.4 [4.1, 6.8]", "5.5 [4.2, 7.0]", "39.6 [36.3, 42.6]", "0.3 [0.0, 1.0]"],
        ["v5's training changes", "5.0 [3.9, 6.2]", "63.1 [60.3, 66.0]", "65.4 [62.8, 68.1]", "72.6 [69.2, 75.8]", "23.3 [18.7, 28.0]"],
        ["Robustness fine-tuning", "67.7 [65.1, 70.4]", "63.8 [61.2, 66.5]", "66.1 [63.3, 68.7]", "70.3 [66.9, 73.6]", "35.7 [30.7, 41.0]"],
    ]),
    ("Table 3. Back-translation", [
        ["Motion", "Top-1", "Top-5", "Median rank", "Wrist travel"],
        ["Real clip", "5.3 [3.0, 7.7]", "8.7 [5.7, 12.0]", "80 [64, 93]", "2.07 [1.90, 2.29]"],
        ["Mismatched real clip", "0.7 [0.0, 1.7]", "2.0 [0.7, 3.7]", "148 [137, 164]", "2.07 [1.90, 2.29]"],
        ["Frame regression", "0.0 [0.0, 0.0]", "2.0 [0.7, 3.7]", "150.5 [137.5, 168.0]", "0.30 [0.30, 0.31]"],
        ["Motion codes, greedy", "0.7 [0.0, 1.7]", "3.3 [1.7, 5.3]", "142 [122, 159]", "0.09 [0.08, 0.10]"],
        ["Motion codes, sampled", "1.0 [0.0, 2.3]", "3.3 [1.7, 5.7]", "138 [120.5, 146.5]", "0.54 [0.51, 0.56]"],
    ]),
]

BORDERS = """<w:tblBorders>
<w:top w:val="single" w:sz="4" w:space="0" w:color="000000"/>
<w:left w:val="single" w:sz="4" w:space="0" w:color="000000"/>
<w:bottom w:val="single" w:sz="4" w:space="0" w:color="000000"/>
<w:right w:val="single" w:sz="4" w:space="0" w:color="000000"/>
<w:insideH w:val="single" w:sz="4" w:space="0" w:color="000000"/>
<w:insideV w:val="single" w:sz="4" w:space="0" w:color="000000"/>
</w:tblBorders>"""


def cell(text, header=False):
    bold = "<w:b/>" if header else ""
    return (
        "<w:tc><w:tcPr><w:tcW w:w=\"1400\" w:type=\"dxa\"/></w:tcPr>"
        f"<w:p><w:r><w:rPr>{bold}<w:sz w:val=\"18\"/></w:rPr>"
        f"<w:t xml:space=\"preserve\">{escape(text)}</w:t></w:r></w:p></w:tc>"
    )


def table(rows):
    body = ["<w:tbl><w:tblPr><w:tblW w:w=\"5000\" w:type=\"pct\"/>", BORDERS, "</w:tblPr>"]
    for i, row in enumerate(rows):
        body.append("<w:tr>")
        body.extend(cell(c, header=(i == 0)) for c in row)
        body.append("</w:tr>")
    body.append("</w:tbl>")
    return "".join(body)


def heading(text):
    return (
        "<w:p><w:r><w:rPr><w:b/><w:sz w:val=\"24\"/></w:rPr>"
        f"<w:t>{escape(text)}</w:t></w:r></w:p>"
    )


parts = []
for title, rows in TABLES:
    parts.append(heading(title))
    parts.append(table(rows))
    parts.append("<w:p/>")

document = (
    "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>"
    "<w:document xmlns:w=\"http://schemas.openxmlformats.org/wordprocessingml/2006/main\">"
    f"<w:body>{''.join(parts)}<w:sectPr><w:pgSz w:w=\"15840\" w:h=\"12240\" w:orient=\"landscape\"/>"
    "<w:pgMar w:top=\"720\" w:right=\"720\" w:bottom=\"720\" w:left=\"720\"/></w:sectPr></w:body></w:document>"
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

out = Path(__file__).resolve().parent / "section3_tables.docx"
desktop = Path.home() / "Desktop" / "section3_tables.docx"
for path in (out, desktop):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", content_types)
        z.writestr("_rels/.rels", rels)
        z.writestr("word/document.xml", document)
    print(path)
