#!/usr/bin/env python3
"""Print draft.md, its local SVGs and results-table.md to a standalone PDF.

Requires markdown_it, system google-chrome and the system libqpdf shared library.
From the repository root:
    python3 experiment-02-construction-history/manuscript-v1/render.py
    python3 experiment-02-construction-history/manuscript-v1/render.py --out-dir /tmp/paper-preview
    python3 experiment-02-construction-history/manuscript-v1/render.py --out /tmp/paper-preview.pdf

Default output is paper.pdf beside this script, independent of the working directory.
Only the requested PDF persists; Chrome uses a disposable profile and no user session.
"""

import argparse
import base64
import ctypes
from ctypes.util import find_library
import html
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from urllib.parse import unquote, urlsplit
import xml.etree.ElementTree as ET

from markdown_it import MarkdownIt


STYLE = """
@page {
  size: Letter; margin: 0.65in;
  @bottom-center { content: counter(page); font: 8.5pt "Liberation Serif", serif; color: #555; }
}
* { box-sizing: border-box; }
html { color: #202124; background: white; }
body { margin: 0; font: 10.7pt/1.38 "Liberation Serif", "Times New Roman", serif; }
h1 { margin: 0 0 8pt; font-size: 21pt; line-height: 1.14; font-weight: 700; }
.byline { margin: 0 0 12pt; font-size: 11pt; }
h2 { margin: 14pt 0 6pt; font-size: 13pt; line-height: 1.2; }
h3 { margin: 10pt 0 5pt; font-size: 11.2pt; line-height: 1.25; }
h1, h2, h3, h4 { break-after: avoid; page-break-after: avoid; }
p { margin: 0 0 6pt; orphans: 3; widows: 3; }
a[href] { color: #183e64; text-decoration: none; }
a { color: inherit; }
code, pre { font-family: "Liberation Mono", "Courier New", monospace; font-size: 0.86em; }
sub { font-size: 75%; line-height: 0; vertical-align: sub; }
code { overflow-wrap: anywhere; }
pre { white-space: pre-wrap; padding: 8pt; border: 0.5pt solid #ccc; break-inside: avoid; }
blockquote { margin: 8pt 12pt; padding-left: 10pt; border-left: 1.5pt solid #aaa; }
.box { margin: 10pt 0; padding: 8pt 10pt; border: 0.7pt solid #aab2ba; background: #f5f7f9; }
.box p:first-child { break-after: avoid; page-break-after: avoid; }
.box p:last-child, .box ul:last-child, .box ol:last-child { margin-bottom: 0; }
ul, ol { margin: 0 0 8pt; padding-left: 20pt; }
li { margin-bottom: 3pt; orphans: 2; widows: 2; }
figure { margin: 8pt 0; break-inside: avoid; page-break-inside: avoid; }
figure svg { display: block; width: 100%; height: auto; }
figcaption { margin-top: 5pt; font-size: 9.2pt; line-height: 1.3; orphans: 3; widows: 3; }
figcaption p { margin: 0; }
.table-caption { margin: 10pt 0 5pt; font-size: 9.5pt; line-height: 1.3; break-after: avoid; page-break-after: avoid; }
table { width: 100%; table-layout: fixed; border-collapse: collapse; margin: 0 0 9pt; font-size: 9pt; line-height: 1.28; }
thead { display: table-header-group; break-after: avoid; }
tfoot { display: table-footer-group; }
tr { break-inside: avoid; page-break-inside: avoid; }
th, td { padding: 4.5pt; text-align: left; vertical-align: top; overflow-wrap: break-word; hyphens: auto; }
th { border-top: 1pt solid #555; border-bottom: 0.8pt solid #777; background: #eef0f2; }
td { border-bottom: 0.4pt solid #d5d7d9; }
tbody tr:nth-child(even) { background: #f7f8f9; }
.references { font-size: 9.5pt; line-height: 1.35; }
.references li { break-inside: avoid; }
.supplement { margin-top: 14pt; padding-top: 10pt; border-top: 0.5pt solid #bbb; font-size: 10pt; }
.supplement > h2:first-child { margin-top: 0; }
.supplement table { font-size: 9pt; line-height: 1.28; }
.supplement table[aria-labelledby="table-s1"] th:nth-child(1),
.supplement table[aria-labelledby="table-s1"] th:nth-child(2) { width: 23%; }
.supplement table[aria-labelledby="table-s1"] th:nth-child(3) { width: 28%; }
.supplement table[aria-labelledby="table-s1"] th:nth-child(4) { width: 26%; }
hr { border: 0; border-top: 0.5pt solid #ccc; margin: 12pt 0; }
html { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
"""


PUBLIC_REPOSITORY = "https://github.com/XGenic/coding-history-replacement"
PUBLIC_LINKS = frozenset({
    PUBLIC_REPOSITORY,
    PUBLIC_REPOSITORY + "/releases/tag/v1.0.0",
    *(PUBLIC_REPOSITORY + "/releases/download/v1.0.0/" + name
      for name in ("reanalysis.zip", "stimuli.zip", "paper.pdf")),
})


def standalone_href(href, draft, destinations, external_links):
    """Retain exact public-artifact/reference URLs and destinations in this PDF."""
    if href in PUBLIC_LINKS or href in external_links:
        return href
    url = urlsplit(href)
    if url.scheme or url.netloc or url.query:
        return None
    path, fragment = unquote(url.path), unquote(url.fragment)
    if path in {"results-table.md", "./results-table.md"}:
        target = fragment or "supplement"
    elif path in {"", draft.name, "./" + draft.name}:
        target = fragment
    else:
        return None
    return "#" + target if target in destinations else None


def svg_html(src, draft, destinations, external_links):
    name = src.removeprefix("./")
    if name not in {"decision-profile.svg", "figure1.svg"}:
        raise ValueError("Images must be the adjacent decision-profile.svg or figure1.svg")
    ET.register_namespace("", "http://www.w3.org/2000/svg")
    root = ET.fromstring((draft.parent / name).read_text(encoding="utf-8"))
    for parent in root.iter():
        for child in list(parent):
            if child.tag.rsplit("}", 1)[-1] == "metadata":
                parent.remove(child)
    svg_destinations = destinations | {element.attrib["id"] for element in root.iter() if "id" in element.attrib}
    for element in root.iter():
        for key, value in list(element.attrib.items()):
            if key.rsplit("}", 1)[-1] == "href":
                target = standalone_href(value, draft, svg_destinations, external_links)
                if target:
                    element.attrib[key] = target
                else:
                    del element.attrib[key]
        if element.tag.rsplit("}", 1)[-1] == "a" and not any(
                key.rsplit("}", 1)[-1] == "href" for key in element.attrib):
            element.tag = "{http://www.w3.org/2000/svg}g"
    return ET.tostring(root, encoding="unicode")


FIGURE_CAPTION = re.compile(r"^\s*(?:\*\*)?(?:Supplementary\s+)?(?:Figure|Fig\.)\s+(S?\d+)\b")


def figure_at(tokens, index):
    if tokens[index].type != "paragraph_open" or index + 2 >= len(tokens):
        return None
    inline = tokens[index + 1]
    children = [child for child in inline.children or [] if child.type != "text" or child.content.strip()]
    if len(children) != 1 or children[0].type != "image":
        return None
    caption = None
    if index + 5 < len(tokens) and tokens[index + 3].type == "paragraph_open":
        candidate = tokens[index + 4]
        if FIGURE_CAPTION.match(candidate.content):
            caption = candidate
    return inline, caption


def annotate_tokens(tokens, seen):
    """Assign stable IDs without relying on manuscript-specific wording."""
    title, caption_id = None, None
    for index, token in enumerate(tokens):
        if token.type == "heading_open":
            text = tokens[index + 1].content
            slug = re.sub(r"[^\w\s-]", "", text.lower())
            slug = re.sub(r"\s+", "-", slug).strip("-") or "section"
            count = seen.get(slug, 0)
            seen[slug] = count + 1
            token.attrSet("id", slug + (f"-{count}" if count else ""))
            if token.tag == "h1" and title is None:
                title = text
            caption_id = None
        if token.type == "blockquote_open" and index + 2 < len(tokens):
            match = re.match(r"^\s*(?:\*\*)?Box\s+(\d+)\b", tokens[index + 2].content)
            if match:
                token.attrSet("class", "box")
                token.attrSet("id", "box-" + match.group(1))
        if token.type == "paragraph_open" and index + 1 < len(tokens):
            match = re.match(r"^\s*(?:\*\*)?(?:Supplementary\s+)?Table\s+(S?\d+)\b", tokens[index + 1].content)
            caption_id = "table-" + match.group(1).lower() if match else None
            if caption_id:
                token.attrSet("class", "table-caption")
                token.attrSet("id", caption_id)
            figure = figure_at(tokens, index)
            if figure and figure[1]:
                number = FIGURE_CAPTION.match(figure[1].content).group(1).lower()
                token.attrSet("id", "figure-" + number)
        if token.type == "table_open" and caption_id:
            token.attrSet("aria-labelledby", caption_id)
            caption_id = None
    return title


def manuscript_author(tokens):
    """Use the plain paragraph immediately after the title as the author."""
    for index, token in enumerate(tokens):
        if token.type == "heading_open" and token.tag == "h1":
            byline = tokens[index + 3:index + 6]
            if (len(byline) == 3 and byline[0].type == "paragraph_open"
                    and byline[1].type == "inline" and byline[2].type == "paragraph_close"
                    and byline[1].content.strip()
                    and all(child.type == "text" for child in byline[1].children or [])):
                byline[0].attrSet("class", "byline")
                return byline[1].content.strip()
            break
    raise ValueError("Put a plain author byline immediately after the manuscript H1")


def bibliography_links(tokens):
    """Retain exact HTTPS URLs cited in the author's References section."""
    approved = set()
    reference_level = None
    for index, token in enumerate(tokens):
        if token.type == "heading_open":
            level = int(token.tag[1:])
            if tokens[index + 1].content.strip().lower() == "references":
                reference_level = level
            elif reference_level is not None and level <= reference_level:
                reference_level = None
        if reference_level is not None:
            for child in token.children or []:
                if child.type == "link_open":
                    href = child.attrGet("href") or ""
                    url = urlsplit(href)
                    if url.scheme.lower() == "https" and url.hostname and not url.username and not url.password:
                        approved.add(href)
    return approved


def normalize_links(tokens, draft, destinations, external_links):
    for token in tokens:
        retained = False
        for child in token.children or []:
            if child.type == "link_open":
                target = standalone_href(child.attrGet("href") or "", draft, destinations, external_links)
                retained = target is not None
                if retained:
                    child.attrSet("href", target)
            if child.type in {"link_open", "link_close"} and not retained:
                child.type, child.tag, child.nesting, child.content = "text", "", 0, ""
                child.attrs.clear()


def inline_html(tokens, index, options, env):
    """Allow only attribute-free line breaks and scientific subscripts."""
    value = tokens[index].content
    if re.fullmatch(r"<br\s*/?>", value, re.IGNORECASE):
        return "<br>"
    if re.fullmatch(r"</?sub>", value, re.IGNORECASE):
        return value.lower()
    return html.escape(value)


def render_tokens(md, tokens):
    """Keep each image with its caption in either manuscript or supplement."""
    pieces = []
    reference_level = None
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token.type == "heading_open":
            level = int(token.tag[1:])
            if reference_level is not None and level <= reference_level:
                pieces.append("</section>")
                reference_level = None
            if tokens[index + 1].content.strip().lower() == "references":
                pieces.append('<section class="references">')
                reference_level = level
        figure = figure_at(tokens, index)
        if figure:
            inline, caption = figure
            identifier = f' id="{html.escape(token.attrGet("id"), quote=True)}"' if token.attrGet("id") else ""
            pieces.append(f"<figure{identifier}>" + md.renderer.render([inline], md.options, {}))
            if caption:
                pieces.append("<figcaption>" + md.renderer.render([caption], md.options, {}) + "</figcaption>")
            pieces.append("</figure>")
            index += 6 if caption else 3
            continue
        pieces.append(md.renderer.render([token], md.options, {}))
        index += 1
    if reference_level is not None:
        pieces.append("</section>")
    return "".join(pieces)


def document_html(draft):
    md = MarkdownIt("commonmark", {"html": True}).enable("table")
    md.renderer.rules["html_inline"] = inline_html
    md.renderer.rules["html_block"] = lambda tokens, index, options, env: html.escape(tokens[index].content)
    tokens = md.parse(draft.read_text(encoding="utf-8"))
    supplement = md.parse((draft.parent / "results-table.md").read_text(encoding="utf-8"))
    for token in supplement:
        if token.type in {"heading_open", "heading_close"}:
            token.tag = f"h{min(int(token.tag[1:]) + 1, 6)}"
    seen = {}
    title = annotate_tokens(tokens, seen) or "Manuscript"
    author = manuscript_author(tokens)
    annotate_tokens(supplement, seen)
    destinations = {"supplement"}
    for document in (tokens, supplement):
        destinations.update(token.attrGet("id") for token in document if token.attrGet("id"))
    external_links = bibliography_links(tokens)
    normalize_links(tokens, draft, destinations, external_links)
    normalize_links(supplement, draft, destinations, external_links)
    md.renderer.rules["image"] = lambda tokens, index, options, env: svg_html(
        tokens[index].attrGet("src") or "", draft, destinations, external_links)
    body = (render_tokens(md, tokens) + '<section id="supplement" class="supplement">'
            + render_tokens(md, supplement) + "</section>")
    policy = "default-src 'none'; style-src 'unsafe-inline'; img-src data:; base-uri 'none'; form-action 'none'"
    return ('<!doctype html><html lang="en"><head><meta charset="utf-8">'
            f'<meta http-equiv="Content-Security-Policy" content="{policy}">'
            f'<meta name="author" content="{html.escape(author, quote=True)}">'
            f"<title>{html.escape(title)}</title><style>{STYLE}</style></head>"
            "<body><main><article>" + body + "</article></main></body></html>"), author


def write_pdf_author(source, destination, author):
    """Set Info/Author through QPDF, retaining the document's links and outlines."""
    library = find_library("qpdf")
    if not library:
        raise RuntimeError("system libqpdf is required for PDF author metadata")
    qpdf = ctypes.CDLL(library)
    pointer, string, integer = ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int
    signatures = (
        ("qpdf_init", [], pointer),
        ("qpdf_cleanup", [ctypes.POINTER(pointer)], None),
        ("qpdf_silence_errors", [pointer], None),
        ("qpdf_has_error", [pointer], integer),
        ("qpdf_get_error", [pointer], pointer),
        ("qpdf_get_error_full_text", [pointer, pointer], string),
        ("qpdf_read", [pointer, string, string], integer),
        ("qpdf_set_info_key", [pointer, string, string], None),
        ("qpdf_init_write", [pointer, string], integer),
        ("qpdf_write", [pointer], integer),
    )
    for name, arguments, result in signatures:
        function = getattr(qpdf, name)
        function.argtypes, function.restype = arguments, result
    document = pointer(qpdf.qpdf_init())
    if not document:
        raise RuntimeError("QPDF could not allocate a document")

    def checked(function, *arguments):
        function(document, *arguments)
        if qpdf.qpdf_has_error(document):
            error = qpdf.qpdf_get_error(document)
            message = qpdf.qpdf_get_error_full_text(document, error).decode("utf-8", errors="replace")
            raise RuntimeError("QPDF metadata update failed: " + message)

    try:
        checked(qpdf.qpdf_silence_errors)
        checked(qpdf.qpdf_read, os.fsencode(source), None)
        checked(qpdf.qpdf_set_info_key, b"/Author", author.encode("utf-8"))
        checked(qpdf.qpdf_init_write, os.fsencode(destination))
        checked(qpdf.qpdf_write)
    finally:
        qpdf.qpdf_cleanup(ctypes.byref(document))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    outputs = parser.add_mutually_exclusive_group()
    outputs.add_argument("--out", type=Path, help="output PDF path (replaces an existing PDF)")
    outputs.add_argument("--out-dir", type=Path, help="output directory; writes paper.pdf there")
    args = parser.parse_args()
    base = Path(__file__).resolve().parent
    output = (args.out or ((args.out_dir or base) / "paper.pdf")).resolve()
    if output.suffix.lower() != ".pdf":
        parser.error("--out must have a .pdf extension")
    chrome = shutil.which("google-chrome")
    if not chrome:
        parser.error("system google-chrome is required")
    try:
        page, author = document_html(base / "draft.md")
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".paper-render-", dir=output.parent) as directory:
            work = Path(directory)
            pdf = work / "paper.pdf"
            source = "data:text/html;base64," + base64.b64encode(page.encode("utf-8")).decode("ascii")
            command = [
                chrome, "--headless=new", "--disable-gpu", "--no-first-run", "--no-default-browser-check",
                "--disable-background-networking", "--disable-component-update", "--disable-sync",
                "--disable-extensions", "--disable-default-apps", "--disable-domain-reliability",
                "--safebrowsing-disable-auto-update", "--host-resolver-rules=MAP * ~NOTFOUND",
                "--disable-features=OptimizationHints,MediaRouter,AutofillServerCommunication",
                f"--user-data-dir={work / 'profile'}", "--no-pdf-header-footer",
                f"--print-to-pdf={pdf}", source,
            ]
            result = subprocess.run(command, capture_output=True, text=True, timeout=120)
            if result.returncode or not pdf.is_file():
                raise RuntimeError("Chrome did not produce the PDF: " + (result.stderr.strip() or str(result.returncode)))
            with pdf.open("rb") as stream:
                if stream.read(5) != b"%PDF-":
                    raise RuntimeError("Chrome output is not a PDF")
            authored = work / "authored.pdf"
            write_pdf_author(pdf, authored, author)
            os.replace(authored, output)
        print(f"Wrote {output}")
    except (OSError, ValueError, ET.ParseError, RuntimeError, subprocess.TimeoutExpired) as error:
        parser.exit(1, f"render.py: {error}\n")


if __name__ == "__main__":
    main()
