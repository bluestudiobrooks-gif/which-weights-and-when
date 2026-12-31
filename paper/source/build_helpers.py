"""Table markup, shared by build.py and values.py."""
from __future__ import annotations

import re

NUMBER = re.compile(r"^(?:<b>)?[−+≈<>≥≤]?\s?[\d,]+(?:\.\d+)?(?:\s?[%×]|\s?±\s?[\d.]+)?(?:</b>)?$|^<mark>\?</mark>$")
EMPTY = ("—", "", "&nbsp;")


def table(name, caption, header, rows, notes="", kind="", align=None):
    """A numbered table.  A row given as a string becomes a heading inside the table.

    align: one letter per column, l or r.  By default a column is aligned to the right when all
    its cells are numbers, and to the left otherwise.
    """
    cells = [[str(c) for c in row] for row in rows if not isinstance(row, str)]
    if align is None:
        align = "".join("r" if all(NUMBER.match(r[i]) or r[i] in EMPTY for r in cells) and any(NUMBER.match(r[i]) for r in cells) else "l" for i in range(len(header)))
    mark = lambda i: ' class="number"' if align[i] == "r" else ""
    body = []
    for row in rows:
        if isinstance(row, str):
            body.append(f'<tr class="heading"><td colspan="{len(header)}">{row}</td></tr>')
        else:
            body.append("<tr>" + "".join(f"<td{mark(i)}>{c}</td>" for i, c in enumerate(row)) + "</tr>")
    head = "".join(f"<th{mark(i)}>{h}</th>" for i, h in enumerate(header))
    notes = f'<p class="notes">{notes}</p>' if notes else ""
    return (
        f'<div class="table {kind}" id="tab:{name}"><p class="caption"><b>Table ¤{name}¤.</b> {caption}</p>'
        f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>{notes}</div>"
    )
