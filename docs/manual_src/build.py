"""Build the ShapeSpro PDF manual from content.html.

    python build.py            -> ..\\ShapeSpro_Documentation.pdf

content.html is the editable body (h1 = chapter, h2 = section, h3 = sub-heading, <section class="partpage"> = part
title page, <figure> with <figcaption> = numbered figure, <div class="eq"> = equation image). The build renders it
with headless Edge, then adds the footer, the page numbers of the table of contents and the PDF bookmarks with
PyMuPDF (two passes: the contents page is laid out first with placeholder numbers, which keeps its length).
"""
import html
import pathlib
import re
import subprocess
import sys
import tempfile

import pymupdf

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "ShapeSpro_Documentation.pdf"
VERSION = re.search(r'__version__ = "([^"]+)"', (ROOT / "shapespro" / "version.py").read_text()).group(1)
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
FONT = r"C:\Windows\Fonts\segoeui.ttf"

CSS = """
@page { size: A4; margin: 46pt 48pt 52pt 48pt; }
@page cover { margin: 0; }
* { box-sizing: border-box; }
html { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
body { font-family: 'Segoe UI', sans-serif; font-size: 10.3pt; line-height: 1.45; color: #1c2430; margin: 0; }
p { margin: 0 0 7pt; text-align: left; }
h1 { font-size: 21pt; color: #12306b; margin: 0 0 14pt; padding-bottom: 6pt; border-bottom: 1.6pt solid #2f5ed1;
     break-before: page; break-after: avoid; }
h2 { font-size: 13.5pt; color: #1d4ba8; margin: 16pt 0 6pt; break-after: avoid; }
h3 { font-size: 11pt; color: #12306b; margin: 12pt 0 4pt; break-after: avoid; }
ul, ol { margin: 0 0 8pt; padding-left: 17pt; }
li { margin: 0 0 3pt; }
ul li::marker { color: #1c2430; }
code { font-family: Consolas, monospace; font-size: 9pt; background: #edf1f5; padding: 0 2pt; border-radius: 2pt; }
pre { font-family: Consolas, monospace; font-size: 8.8pt; background: #f2f5f9; border: 0.6pt solid #d4dbe6;
      border-radius: 4pt; padding: 7pt 9pt; white-space: pre-wrap; margin: 0 0 9pt; break-inside: avoid; }
pre code { background: none; padding: 0; }
table { width: 100%; border-collapse: collapse; font-size: 9.2pt; margin: 4pt 0 10pt; }
th { background: #e6edfa; color: #12306b; text-align: left; font-weight: 600; }
th, td { border: 0.6pt solid #cfd8e8; padding: 4pt 6pt; vertical-align: top; }
tr { break-inside: avoid; }
thead { display: table-header-group; }
figure { margin: 8pt 0 10pt; text-align: center; break-inside: avoid; counter-increment: fig; }
figure img { max-width: 100%; border-radius: 3pt; margin: 0 2pt; vertical-align: top; }
figcaption { font-size: 8.6pt; color: #4a5568; margin-top: 4pt; text-align: center; }
figure:not(.right) figcaption::before { content: "Figure " counter(fig) ". "; font-weight: 600; }
figure.right { float: right; width: 180pt; margin: 2pt 0 8pt 14pt; counter-increment: none; }
figure.right img { width: 100% !important; margin: 0; border: 0.6pt solid #d4dbe6; }
h1, h2 { clear: both; }
.eq { text-align: center; margin: 6pt 0 9pt; break-inside: avoid; }
.eq img { max-width: 100%; display: block; margin: 0 auto 3pt; }
.m { font-family: 'Cambria Math', serif; }
.eqt { font-family: 'Cambria Math', 'Segoe UI', serif; text-align: center; background: #f4f6f9; border-radius: 4pt;
       padding: 6pt 10pt; margin: 4pt 0 9pt; line-height: 1.7; break-inside: avoid; }
ol.refs { padding-left: 20pt; font-size: 9.2pt; }
ol.refs li { margin-bottom: 3pt; }
.note { background: #f2f5f9; border-left: 3pt solid #2f5ed1; padding: 6pt 9pt; margin: 0 0 9pt; break-inside: avoid; }
.new { color: #1d4ba8; font-weight: 600; }
body { counter-reset: fig; }

.cover { page: cover; height: 297mm; width: 210mm; position: relative; color: #fff; overflow: hidden;
         background: linear-gradient(160deg, #0e2962 0%, #163f93 55%, #3b7adf 100%); padding: 108pt 68pt 0; }
.cover img.logo { width: 74pt; height: 74pt; border-radius: 16pt; }
.cover .t { font-size: 38pt; font-weight: 700; margin: 26pt 0 6pt; line-height: 1.1; }
.cover .s { font-size: 16pt; line-height: 1.4; }
.cover .v { font-size: 11pt; margin-top: 30pt; line-height: 1.5; }
.cover img.shot { position: absolute; left: 68pt; right: 68pt; width: calc(100% - 136pt); top: 494pt;
                  border-radius: 6pt; box-shadow: 0 8pt 30pt rgba(0,0,0,.35); }
.toc h1 { break-before: page; }
.toc .row { display: flex; font-size: 9.6pt; line-height: 1.5; }
.toc .row span:first-child { flex: 1; }
.toc .l1 { font-weight: 600; font-size: 10.3pt; margin-top: 5pt; }
.toc .l2 { padding-left: 17pt; }
.toc .part { font-weight: 700; font-size: 10.5pt; margin-top: 10pt; letter-spacing: .02em; }
.partpage { break-before: page; padding-top: 220pt; }
.partpage .kicker { font-size: 13pt; letter-spacing: .25em; text-transform: uppercase; color: #2f5ed1; }
.partpage .part { font-size: 30pt; font-weight: 700; color: #12306b; margin: 6pt 0 18pt; }
.partpage .lead { font-size: 11.5pt; color: #3a4556; max-width: 420pt; }
.partpage + h1 { break-before: page; }
"""


def toc_html(content, pages=None):
    """The contents page; pages maps heading text -> page number (None: placeholders)."""
    rows = []
    for m in re.finditer(r'<section class="partpage"><div class="kicker">(.*?)</div>\s*<div class="part">(.*?)</div>'
                         r'|<(h1|h2)>(.*?)</\3>', content, re.S):
        if m[1]:
            rows.append(f'<div class="row part"><span>{m[1].upper()}: {m[2].upper()}</span></div>')
            continue
        text = re.sub("<[^>]+>", "", m[4])
        n = (pages or {}).get(html.unescape(text), "000")
        rows.append(f'<div class="row l{m[3][1]}"><span>{m[4]}</span><span>{n}</span></div>')
    return '<div class="toc"><h1 style="border:0">Contents</h1>' + "\n".join(rows) + "</div>"


def page_html(content, pages=None):
    logo = (ROOT / "web" / "assets" / "logo_512.png").as_uri()
    cover = f"""<div class="cover"><img class="logo" src="{logo}">
<div class="t">ShapeSpro</div><div class="s">Lattice EM Simulation Studio<br>Complete documentation: physics, setup and features</div>
<div class="v">Version {VERSION} &nbsp;·&nbsp; Windows 10/11 &nbsp;·&nbsp; GNU GPL v3 or later<br>
DOI <a style="color:#fff" href="https://doi.org/10.5281/zenodo.24726703">10.5281/zenodo.24726703</a><br>
3-D finite element S-parameters, effective permittivity, absorption and RCS of lattice and TPMS samples</div>
<img class="shot" src="img/cover_shot.png"></div>"""
    # Part A has no title page of its own in the body: start it in the contents only
    body = content.replace("{VERSION}", VERSION)
    return (f'<!doctype html><html><head><meta charset="utf-8"><title>ShapeSpro documentation</title>'
            f'<base href="{HERE.as_uri()}/"><style>{CSS}</style></head><body>{cover}{toc_html(content, pages)}'
            f'{body}</body></html>')


def render(doc_html, pdf):
    with tempfile.TemporaryDirectory() as td:
        src = pathlib.Path(td) / "manual.html"
        src.write_text(doc_html, encoding="utf-8")
        subprocess.run([EDGE, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--user-data-dir={td}\\prof",
                        f"--print-to-pdf={pdf}", "--virtual-time-budget=20000", src.as_uri()],
                       check=True, capture_output=True, timeout=300)


def heading_pages(pdf, content):
    """Page number (1-based, as printed) of every h1/h2, found by the heading's font size in the PDF."""
    want = [html.unescape(re.sub("<[^>]+>", "", m[2])) for m in re.finditer(r"<(h1|h2)>(.*?)</\1>", content, re.S)]
    doc = pymupdf.open(pdf)
    found = {}
    k = 0
    for p in doc:
        for b in p.get_text("dict")["blocks"]:
            for l in b.get("lines", []):
                t = "".join(s["text"] for s in l["spans"]).strip()
                sz = max((s["size"] for s in l["spans"]), default=0)
                if sz < 13 or k >= len(want):
                    continue
                # a heading may wrap onto two lines: match its start
                if want[k].startswith(t) or t.startswith(want[k]) or want[k].replace(" ", "") == t.replace(" ", ""):
                    found[want[k]] = p.number + 1
                    k += 1
    missing = [w for w in want if w not in found]
    if missing:
        print("headings not found:", missing[:5], file=sys.stderr)
    return found, doc.page_count


def finish(pdf, out, pages):
    doc = pymupdf.open(pdf)
    font = pymupdf.Font(fontfile=FONT)
    for p in doc:
        n = p.number + 1
        if n == 1:
            continue
        w = p.rect.width
        left = f"ShapeSpro {VERSION} documentation"
        right = "Lattice EM Simulation Studio"
        y = p.rect.height - 24
        kw = dict(fontname="segoe", fontfile=FONT, color=(0.53, 0.53, 0.6))
        p.insert_text((48, y), left, fontsize=8.5, **kw)
        p.insert_text((w - 48 - font.text_length(right, 8.5), y), right, fontsize=8.5, **kw)
        p.insert_text(((w - font.text_length(str(n), 9)) / 2, y), str(n), fontsize=9, **kw)
    toc = [[1, "Contents", 2]]
    for lvl, text in pages:
        toc.append([lvl, text, pages[(lvl, text)]])
    doc.set_toc(toc)
    doc.set_metadata({"title": f"ShapeSpro {VERSION} documentation", "author": "ShapeSpro",
                      "subject": "Lattice EM Simulation Studio"})
    doc.save(out, garbage=4, deflate=True)


def main():
    content = (HERE / "content.html").read_text(encoding="utf-8")
    with tempfile.TemporaryDirectory() as td:
        p1 = pathlib.Path(td) / "pass1.pdf"
        render(page_html(content), p1)
        found, _ = heading_pages(p1, content)
        p2 = pathlib.Path(td) / "pass2.pdf"
        render(page_html(content, found), p2)
        found2, count = heading_pages(p2, content)
        if found2 != found:
            print("page numbers moved between passes; check the contents page", file=sys.stderr)
        heads = {}
        for m in re.finditer(r"<(h1|h2)>(.*?)</\1>", content, re.S):
            t = html.unescape(re.sub("<[^>]+>", "", m[2]))
            if t in found2:
                heads[(int(m[1][1]), t)] = found2[t]
        finish(p2, OUT, heads)
    print(f"{OUT}  {count} pages, version {VERSION}")


if __name__ == "__main__":
    main()
