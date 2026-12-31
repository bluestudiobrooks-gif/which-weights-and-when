"""Build paper/which_weights_and_when.pdf from the text in paper/source/text and the numbers in results/.

    python paper/source/build.py [--draft]

Every number in the text that comes from a file is written {{expression}} and is computed
here with the names defined in values.py.  Other marks:

    $x^2$                       mathematics
    <eq id=peak>...</eq>        numbered equation
    <fig id=plan>caption</fig>  figures/plan.svg
    {{table(id, caption, header, rows)}}
    [@lora;@qlora]              citation, from references.json
    {@fig:plan}  {@sec:method}  cross-reference

Needs Google Chrome (or Chromium), which turns the page into a PDF, and fontTools.
--draft replaces the numbers that have not been measured yet by a visible mark.
"""
from __future__ import annotations

import argparse
import html
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import values
from build_helpers import table
from fonts import prepare
from mathml import mathml

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
FIGURES = PAPER.parent / "figures"
CHROME = os.environ.get("CHROME") or shutil.which("chromium") or "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
NAMES = dict(fig="Figure", tab="Table", eq="Equation", sec="Section", app="Appendix")
PLURALS = dict(Figure="Figures", Table="Tables", Equation="Equations", Section="Sections", Appendix="Appendices")


class Document:
    def __init__(self, draft: bool):
        self.draft = draft
        self.numbers: dict[str, tuple[str, str]] = {}
        self.cited: list[str] = []
        self.references = json.loads((HERE / "references.json").read_text(encoding="utf-8"))
        self.missing = 0

    # -- steps -----------------------------------------------------------------------
    def evaluate(self, source, text):
        scope = {k: v for k, v in vars(values).items() if not k.startswith("_")} | dict(table=table)

        def value(match):
            try:
                return str(eval(match.group(1).strip(), scope))
            except Exception as error:
                if self.draft and isinstance(error, (KeyError, TypeError)):
                    self.missing += 1
                    return '<mark>[to be measured]</mark>'
                raise SystemExit(f"{source}: {{{{{match.group(1)}}}}}: {type(error).__name__}: {error}")

        return re.sub(r"\{\{(.+?)\}\}", value, text, flags=re.S)

    def headings(self, text):
        chapter, section, appendix = 0, 0, 0
        label = ""

        def number(match):
            nonlocal chapter, section, appendix, label
            level, attributes, title = match.groups()
            name = re.search(r'id="([\w-]+)"', attributes)
            if 'class="plain"' in attributes:
                return match.group(0)
            if level == "2":
                section = 0
                if "appendix" in attributes:
                    appendix += 1
                    label = chr(64 + appendix)
                    kind, shown = "Appendix", f"Appendix {label}."
                else:
                    chapter += 1
                    label = str(chapter)
                    kind, shown = "Section", label
                full = label
            else:
                section += 1
                full = f"{label}.{section}"
                kind, shown = ("Section" if label.isdigit() else "Appendix"), full
            if name:
                self.numbers["sec:" + name.group(1)] = (kind, full)
            return f'<h{level}{attributes}><span class="number">{shown}</span> {title}</h{level}>'

        return re.sub(r"<h([23])([^>]*)>(.*?)</h[23]>", number, text, flags=re.S)

    def figures(self, text):
        count = 0

        def place(match):
            nonlocal count
            count += 1
            name, caption = match.groups()
            self.numbers["fig:" + name] = ("Figure", str(count))
            source = FIGURES / f"{name}.svg"
            if not source.exists():
                if not self.draft:
                    raise SystemExit(f"{source.name} is missing")
                self.missing += 1
                picture = '<p class="absent">[figure to be measured]</p>'
            else:
                svg = source.read_text(encoding="utf-8")
                svg = svg[svg.index("<svg") :]
                svg = re.sub(r'(id="|href="#|url\(#)', rf"\1{name}-", svg)
                picture = re.sub(r"<svg ", f'<svg role="img" aria-label="Figure {count}, described in its caption" ', svg, count=1)
            return f'<figure id="fig:{name}">{picture}<figcaption><b>Figure {count}.</b> {caption}</figcaption></figure>'

        return re.sub(r"<fig id=([\w-]+)>(.*?)</fig>", place, text, flags=re.S)

    def tables(self, text):
        for count, name in enumerate(re.findall(r"¤([\w-]+)¤", text), 1):
            self.numbers["tab:" + name] = ("Table", str(count))
            text = text.replace(f"¤{name}¤", str(count))
        return text

    def equations(self, text):
        count = 0

        def place(match):
            nonlocal count
            count += 1
            self.numbers["eq:" + match.group(1)] = ("Equation", str(count))
            formula = mathml(html.unescape(match.group(2).strip()), block=True)
            return f'<div class="equation" id="eq:{match.group(1)}"><div>{formula}</div><span>({count})</span></div>'

        text = re.sub(r"<eq id=([\w-]+)>(.*?)</eq>", place, text, flags=re.S)
        return re.sub(r"\$(.+?)\$", lambda m: mathml(html.unescape(m.group(1))), text, flags=re.S)

    def links(self, text):
        def point(match):
            keys = [k.strip().lstrip("@") for k in match.group(1).split(",")]
            kind = self.numbers[keys[0]][0]
            shown = [f'<a href="#{k}">{self.numbers[k][1]}</a>' for k in keys]
            if len(shown) == 1:
                return f"{kind}\u00a0{shown[0]}"
            return f"{PLURALS[kind]}\u00a0{', '.join(shown[:-1])} and {shown[-1]}"

        def cite(match):
            keys = re.findall(r"@(\w+)", match.group(0))
            for key in keys:
                if key not in self.references:
                    raise SystemExit(f"unknown reference: {key}")
                if key not in self.cited:
                    self.cited.append(key)
            order = sorted(self.cited.index(k) + 1 for k in keys)
            return "[" + ", ".join(f'<a href="#ref:{self.cited[i - 1]}">{i}</a>' for i in order) + "]"

        text = re.sub(r"\{(@[\w:-]+(?:,\s*@[\w:-]+)*)\}", point, text)
        return re.sub(r"\[@\w+(?:;\s*@\w+)*\]", cite, text)

    def bibliography(self):
        items = []
        for i, key in enumerate(self.cited, 1):
            r = self.references[key]
            names = r["authors"]
            people = ", ".join(names[:3]) + (f", and {len(names) - 3} others" if len(names) > 4 else f", {names[3]}" if len(names) == 4 else "")
            where = f"{html.escape(r['venue'])}. " if "doi" in r and r.get("venue") else ""
            link = f"https://arxiv.org/abs/{r['arxiv']}" if "arxiv" in r else f"https://doi.org/{r['doi']}"
            shown = f"arXiv:{r['arxiv']}" if "arxiv" in r else f"doi:{r['doi']}"
            items.append(
                f'<li id="ref:{key}"><span>[{i}]</span>{html.escape(people)}. {html.escape(r["title"].rstrip("."))}. '
                f'{where}{r["year"]}. <a href="{link}">{shown}</a></li>'
            )
        return f'<ol class="references">{"".join(items)}</ol>'

    # -- all together ----------------------------------------------------------------
    def assemble(self, fonts):
        text = ""
        for source in sorted((HERE / "text").glob("*.html")):
            text += self.evaluate(source.name, source.read_text(encoding="utf-8")) + "\n"
        text = self.headings(text)
        text = self.figures(text)
        text = self.tables(text)
        text = self.equations(text)
        text = self.links(text)
        text = text.replace("<!--REFERENCES-->", self.bibliography())
        text = re.sub(r"(?<=\d) (?=(?:GiB|MiB|MB|KB|GB|s|ms|min|M|K|%)(?![\w-]))", "\u00a0", text)
        # long names in monospace may break after a dot or an underscore
        text = re.sub(r"<code>([^<]{16,})</code>", lambda m: "<code>" + re.sub(r"([._])(?=\w)", r"\1<wbr>", m[1]) + "</code>", text)
        for mark in ("{{", "}}", "¤", "{@", "[@"):
            if mark in text:
                raise SystemExit(f"mark left in the text: {text[text.index(mark) - 60:][:140]}")
        style = (HERE / "style.css").read_text(encoding="utf-8")
        return (
            f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>{values.TITLE}</title>'
            f'<meta name="author" content="{values.AUTHOR}"><style>{fonts}\n{style}</style></head><body>{text}</body></html>'
        )


def print_pdf(page: Path, out: Path):
    with tempfile.TemporaryDirectory() as profile:
        subprocess.run(
            [CHROME, "--headless=new", "--disable-gpu", "--no-first-run", "--no-default-browser-check", "--disable-extensions",
             "--disable-background-networking", "--disable-sync", f"--user-data-dir={profile}", "--allow-file-access-from-files",
             "--no-pdf-header-footer", "--generate-pdf-document-outline", f"--print-to-pdf={out}", page.as_uri()],
            check=True, capture_output=True, timeout=180,
        )


def sign(out: Path, author: str):
    """Write the author in the PDF, in the space where Chrome describes itself.  No byte changes its position."""
    data = out.read_bytes()
    start = data.index(b"/Creator (")
    end = data.index(b"\n/Producer", start)
    entry = b"/Author (" + author.encode("latin-1") + b")\n/Creator (Google Chrome)"
    if len(entry) > end - start:
        raise ValueError("the entry does not fit")
    out.write_bytes(data[:start] + entry.ljust(end - start) + data[end:])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--draft", action="store_true")
    parser.add_argument("--out", type=Path, default=PAPER / "which_weights_and_when.pdf")
    arguments = parser.parse_args()
    work = Path(tempfile.gettempdir()) / "lowmem-paper"
    document = Document(arguments.draft)
    page = work / "paper.html"
    work.mkdir(exist_ok=True)
    page.write_text(document.assemble(prepare(work / "fonts")), encoding="utf-8")
    print_pdf(page, arguments.out)
    sign(arguments.out, values.AUTHOR)
    words = len(re.sub(r"<[^>]+>", " ", page.read_text(encoding="utf-8").split("<body>")[1]).split())
    unused = sorted(set(document.references) - set(document.cited))
    print(f"{arguments.out.name}: {arguments.out.stat().st_size / 1024:.0f} KB, about {words} words, {len(document.cited)} references")
    if unused:
        print("not cited:", ", ".join(unused))
    if document.missing:
        print(f"DRAFT: {document.missing} values or figures are not measured yet")


if __name__ == "__main__":
    main()
