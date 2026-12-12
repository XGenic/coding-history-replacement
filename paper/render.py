#!/usr/bin/env python3
"""Build the manuscript PDF from its Markdown sources and local SVG figures.

From the public repository root:
    pip install -r paper/requirements.txt
    python3 paper/render.py

In the author manuscript-v1 directory, run python3 render.py instead.
Inputs and the default paper.pdf output resolve relative to this script, not the
working directory. Only the pinned packages' bundled fonts are used. The fixed
PDF date and compilation timestamp make repeated builds byte-identical.
"""

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

from markdown_it import MarkdownIt
from markdown_it.token import Token
import typst


CAPTION = re.compile(r"^(?:Supplementary )?(?:Table|Figure|Box) S?\d+\.")
BACK_MATTER = (
    "Data and code availability",
    "Compute, funding",
    "References",
)
BUILD_TIMESTAMP = int(datetime(2026, 12, 12, 12, tzinfo=timezone.utc).timestamp())


@dataclass
class Block:
    kind: str
    token: Token | None = None
    children: list["Block"] = field(default_factory=list)


def parse_blocks(markdown):
    """Keep the Markdown block hierarchy; inline tokens retain their own tree."""
    root = Block("root")
    stack = [root]
    for token in MarkdownIt("commonmark", {"html": True}).enable("table").parse(markdown):
        if token.nesting == -1:
            stack.pop()
        else:
            block = Block(token.type.removesuffix("_open"), token)
            stack[-1].children.append(block)
            if token.nesting == 1:
                stack.append(block)
    return root.children


def string(value):
    """JSON strings are also Typst strings; never interpret source text as markup."""
    return json.dumps(value, ensure_ascii=False)


def inline_tokens(block):
    if block.kind == "inline":
        return block.token.children or []
    if len(block.children) == 1 and block.children[0].kind == "inline":
        return block.children[0].token.children or []
    return []


def plain_text(block):
    return "".join(token.content for token in inline_tokens(block)
                   if token.type in {"text", "code_inline"})


def is_caption(block):
    tokens = [token for token in inline_tokens(block)
              if token.type != "text" or token.content.strip()]
    return (block.kind == "paragraph" and tokens and tokens[0].type == "strong_open"
            and CAPTION.match(plain_text(block)))


def is_image(block):
    tokens = inline_tokens(block)
    return block.kind == "paragraph" and len(tokens) == 1 and tokens[0].type == "image"


class Converter:
    def __init__(self, base):
        self.base = base
        self.supplement = False

    def inline(self, tokens):
        result = []
        links = []
        for token in tokens:
            kind = token.type
            if kind == "text":
                result.append("#text(" + string(token.content) + ")")
            elif kind == "code_inline":
                result.append("#raw(" + string(token.content) + ")")
            elif kind in {"strong_open", "em_open"}:
                result.append("#" + ("strong" if kind == "strong_open" else "emph") + "[")
            elif kind in {"strong_close", "em_close"}:
                result.append("]")
            elif kind == "softbreak":
                result.append(" ")
            elif kind == "hardbreak":
                result.append("#linebreak()")
            elif kind == "link_open":
                href = token.attrGet("href") or ""
                external = href.startswith(("https://", "http://"))
                links.append(external)
                if external:
                    result.append("#link(" + string(href) + ")[")
            elif kind == "link_close":
                if links.pop():
                    result.append("]")
            elif kind == "html_inline":
                html = token.content.lower()
                if html == "<sub>":
                    result.append("#sub[")
                elif html == "</sub>":
                    result.append("]")
                elif html in {"<br>", "<br/>", "<br />"}:
                    result.append("#linebreak()")
                else:
                    raise ValueError(f"Unsupported inline HTML: {token.content}")
            elif kind == "image":
                result.append(self.image(token))
            else:
                raise ValueError(f"Unsupported inline token: {kind}")
        return "".join(result)

    def image(self, token):
        path = (self.base / (token.attrGet("src") or "")).resolve()
        if path.suffix.lower() == ".svg":
            root = ET.fromstring(path.read_bytes())
            # The original SVGs remain untouched. Typst's bundled fonts supply
            # all figure glyphs, including mathematical minus and inequalities.
            for element in root.iter():
                if "font-family" in element.attrib:
                    element.set("font-family", "Libertinus Serif")
                if "style" in element.attrib:
                    element.set("style", re.sub(r"font-family\s*:[^;]+",
                                               "font-family: Libertinus Serif",
                                               element.attrib["style"]))
            svg = ET.tostring(root, encoding="unicode")
            source = "bytes(" + string(svg) + "), format: \"svg\""
        else:
            source = string(path.relative_to(self.base).as_posix())
        return "#image(" + source + ", width: 100%, alt: " + string(token.content) + ")"

    def caption(self, block):
        return "[" + self.inline(inline_tokens(block)) + "]" if block else "none"

    def table(self, block, caption):
        rows = [row for section in block.children for row in section.children]
        header = rows[0].children
        count = len(header)
        numeric = plain_text(header[0]) == "Observed G"
        if numeric:
            columns = "(1.25fr, 0.8fr, 1fr, 1.2fr, 1.2fr, 1.1fr)"
            alignments = "(left, right, right, right, right, right)"
        elif count == 6:
            columns = "(1.15fr, 0.9fr, 1.2fr, 1.12fr, 1.15fr, 1.6fr)"
            alignments = "(left,) * 6"
        elif count == 4:
            columns = ("(1.6fr, 1.3fr, 1.7fr, 1.9fr)" if self.supplement
                       else "(1.3fr, 1.5fr, 1.25fr, 1.9fr)")
            alignments = "(left,) * 4"
        else:
            columns = "(" + ", ".join("1fr" for _ in header) + ",)"
            alignments = f"(left,) * {count}"
        cells = []
        for row in rows[1:]:
            for cell in row.children:
                cells.append("table.cell(breakable: false)[" + self.render(cell.children) + "]")
        headings = ",".join("[" + self.render(cell.children) + "]" for cell in header)
        return (f"#paper-table(columns: {columns}, alignments: {alignments}, "
                f"header: ({headings},), caption: {self.caption(caption)},\n"
                + ",\n".join(cells) + ",\n)\n\n")

    def object(self, block, caption=None):
        if block.kind == "table":
            return self.table(block, caption)
        if is_image(block):
            return ("#paper-figure(caption: " + self.caption(caption) + ")["
                    + self.inline(inline_tokens(block)) + "]\n\n")
        if block.kind == "blockquote":
            children = block.children
            if children and is_caption(children[0]):
                if caption:
                    raise ValueError("A box cannot have two captions")
                caption, children = children[0], children[1:]
            return ("#paper-box(caption: " + self.caption(caption) + ")[\n"
                    + self.render(children) + "]\n\n")
        raise ValueError(f"Cannot attach a caption to {block.kind}")

    def render(self, blocks):
        pieces = []
        index = 0
        while index < len(blocks):
            block = blocks[index]
            following = blocks[index + 1] if index + 1 < len(blocks) else None
            if is_caption(block) and following and (
                    following.kind in {"table", "blockquote"} or is_image(following)):
                pieces.append(self.object(following, block))
                index += 2
                continue
            if block.kind in {"table", "blockquote"} or is_image(block):
                caption = following if following and is_caption(following) else None
                pieces.append(self.object(block, caption))
                index += 2 if caption else 1
                continue
            kind = block.kind
            if kind == "inline":
                pieces.append(self.inline(block.token.children or []))
            elif kind == "paragraph":
                tokens = inline_tokens(block)
                # The source's display definition has a terminal full stop
                # outside its code span; preserve it in the serif display.
                if tokens and tokens[0].type == "code_inline" and all(
                        token.type == "text" and token.content.strip() in {"", "."}
                        for token in tokens[1:]):
                    text = "".join(token.content for token in tokens)
                    pieces.append("#display-line[#text(" + string(text) + ")]\n\n")
                else:
                    pieces.append(self.render(block.children) + "\n\n")
            elif kind == "heading":
                title = plain_text(block)
                level = int(block.token.tag[1:]) - 1
                if self.supplement:
                    level = max(1, int(block.token.tag[1:]))
                unnumbered = self.supplement or title.startswith(BACK_MATTER)
                numbering = ", numbering: none" if unnumbered else ""
                pieces.append(f"#heading(level: {level}{numbering})["
                              + self.render(block.children) + "]\n\n")
            elif kind in {"ordered_list", "bullet_list"}:
                items = ",\n".join("[" + self.render(item.children) + "]"
                                     for item in block.children)
                if kind == "ordered_list":
                    start = block.token.attrGet("start") or 1
                    pieces.append(f"#enum(start: {start},\n{items},\n)\n\n")
                else:
                    pieces.append("#list(\n" + items + ",\n)\n\n")
            elif kind in {"fence", "code_block"}:
                pieces.append("#raw(" + string(block.token.content)
                              + ", block: true)\n\n")
            elif kind == "hr":
                pieces.append("#line(length: 100%)\n\n")
            else:
                raise ValueError(f"Unsupported block token: {kind}")
            index += 1
        return "".join(pieces)


def document_typst(base):
    blocks = parse_blocks((base / "draft.md").read_text(encoding="utf-8"))
    if not blocks or blocks[0].kind != "heading" or blocks[0].token.tag != "h1":
        raise ValueError("draft.md must begin with its title as H1")
    converter = Converter(base)
    title = plain_text(blocks[0])
    abstract_index = next(index for index, block in enumerate(blocks)
                          if block.kind == "heading" and plain_text(block) == "Abstract")
    body_index = next(index for index in range(abstract_index + 1, len(blocks))
                      if blocks[index].kind == "heading")
    front = ",".join("[" + converter.render([block]) + "]"
                     for block in blocks[1:abstract_index])
    abstract = converter.render(blocks[abstract_index + 1:body_index])
    references_index = next(index for index, block in enumerate(blocks)
                            if block.kind == "heading" and plain_text(block) == "References")
    body = converter.render(blocks[body_index:references_index + 1])
    references = converter.render(blocks[references_index + 1:])
    converter.supplement = True
    supplement = converter.render(parse_blocks((base / "results-table.md").read_text(encoding="utf-8")))
    return ("#import \"template.typ\": *\n"
            + "#show: manuscript.with(title: " + string(title) + ", front: (" + front
            + ",), abstract: [" + abstract + "])\n\n" + body
            + "#references[\n" + references + "]\n\n#pagebreak()\n\n" + supplement)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    outputs = parser.add_mutually_exclusive_group()
    outputs.add_argument("--out", type=Path, help="output PDF path (default: paper.pdf beside this script)")
    outputs.add_argument("--out-dir", type=Path, help="output directory; writes paper.pdf there")
    parser.add_argument("--write-typ", type=Path, metavar="PATH", help="also save generated Typst for inspection")
    args = parser.parse_args()
    base = Path(__file__).resolve().parent
    output = (args.out or ((args.out_dir or base) / "paper.pdf")).resolve()
    if output.suffix.lower() != ".pdf":
        parser.error("--out must have a .pdf extension")
    try:
        source = document_typst(base)
        pdf = typst.compile(source.encode("utf-8"), root=str(base),
                            ignore_system_fonts=True, timestamp=BUILD_TIMESTAMP)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(pdf)
        if args.write_typ:
            args.write_typ.write_text(source, encoding="utf-8")
        print(f"Wrote {output}")
    except (OSError, ValueError, ET.ParseError, typst.TypstError) as error:
        parser.exit(1, f"render.py: {error}\n")


if __name__ == "__main__":
    main()
