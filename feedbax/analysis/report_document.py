"""Render ordered reports from saved figures and formatted tables."""

from __future__ import annotations

from base64 import b64encode
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from hashlib import sha256
from html import escape
import json
import re

from markdown_it import MarkdownIt

from feedbax.contracts.figure_document import PlotlyFigureProduct
from feedbax.contracts.report_document import ReportDocument, ReportTable, ReportText
from feedbax.contracts.request_refs import ContentRef
from feedbax.contracts.table_document import TableContent


REPORT_HTML_NAME = "report.html"
PLOTLY_SCRIPT_NAME = "plotly.min.js"
_DRAW_FIGURES = """
<script>
  const sources = JSON.parse(document.getElementById("report-figure-sources").textContent);
  const loaded = new Map();
  for (const target of document.querySelectorAll("[data-report-source]")) {
    const source = sources[Number(target.dataset.reportSource)];
    if (!loaded.has(source)) {
      loaded.set(source, fetch(source).then(response => {
        if (!response.ok) throw new Error("Figure returned HTTP " + response.status);
        return response.json();
      }));
    }
    loaded.get(source).then(spec => {
      const figure = structuredClone(spec);
      if (!Array.isArray(figure.data)) throw new Error("Saved figure has no Plotly data.");
      return Plotly.newPlot(target, figure);
    }).catch(error => {
      target.setAttribute("role", "alert");
      target.textContent = "Could not load the saved figure.";
      console.error(error);
    });
  }
</script>
""".strip()
_DRAW_SCRIPT = _DRAW_FIGURES.removeprefix("<script>").removesuffix("</script>")


def _integrity(digest: str) -> str:
    return "sha256-" + b64encode(bytes.fromhex(digest)).decode("ascii")


_DRAW_SCRIPT_INTEGRITY = _integrity(sha256(_DRAW_SCRIPT.encode()).hexdigest())


def report_content_security_policy(plotly_script_sha256: str | None) -> str:
    scripts = "'none'" if plotly_script_sha256 is None else (
        f"'{_DRAW_SCRIPT_INTEGRITY}' '{_integrity(plotly_script_sha256)}'"
    )
    return (
        f"default-src 'none'; script-src {scripts}; connect-src 'self'; "
        "style-src 'unsafe-inline'; img-src data: blob:; base-uri 'none'; form-action 'none'"
    )


@dataclass(frozen=True)
class ReportRender:
    """Companion report.html and Markdown, with relative paths for saved figure objects.

    Serve the HTML with the referenced assets and one sibling plotly.min.js.
    """

    html: str
    markdown: str
    figures: dict[str, ContentRef]


def _literal_markdown(value: str) -> str:
    return re.sub(r"([\\\x60*_~\[\]()#<>&])", r"\\\1", " ".join(value.splitlines()))


# The report draws its text and figures in the browser's own type; a table keeps that type and adds only the rules and
# spacing that make its columns legible.
_TABLE_STYLE = (
    "table{border-collapse:collapse}"
    "th,td{padding:.25em .75em;text-align:left}"
    "th{font-weight:600;border-bottom:1px solid}"
    "table .numeric{text-align:right;font-variant-numeric:tabular-nums}"
)


def _table_html(table: TableContent, caption: str | None) -> list[str]:
    def cells(tag: str, values: tuple[str, ...]) -> str:
        entries = []
        for value, column in zip(values, table.columns, strict=True):
            align = ' class="numeric"' if column.numeric else ""
            entries.append(f"<{tag}{align}>{escape(value)}</{tag}>")
        return "<tr>" + "".join(entries) + "</tr>"

    return [
        "<figure><table>",
        "<thead>" + cells("th", tuple(column.header for column in table.columns)) + "</thead>",
        "<tbody>", *(cells("td", row) for row in table.rows), "</tbody>",
        "</table>",
        *([f"<figcaption>{escape(caption)}</figcaption>"] if caption is not None else []),
        "</figure>",
    ]


def _table_markdown(table: TableContent) -> str:
    def row(values: tuple[str, ...]) -> str:
        return "| " + " | ".join(_literal_markdown(value).replace("|", r"\|") for value in values) + " |"

    return "\n".join((
        row(tuple(column.header for column in table.columns)),
        row(tuple("---:" if column.numeric else ":---" for column in table.columns)),
        *(row(values) for values in table.rows),
    ))


def render(
    document: ReportDocument, figures: Mapping[str, PlotlyFigureProduct],
    tables: Mapping[str, TableContent] = MappingProxyType({}), *, plotly_script_sha256: str | None,
) -> ReportRender:
    """Render using exact figure references and already formatted table contents."""
    roles = [role for role, kind in document.product_roles.items() if kind == "figure"]
    table_roles = [role for role, kind in document.product_roles.items() if kind == "table"]
    if missing := [role for role in table_roles if role not in tables]:
        raise ValueError(f"Missing saved report tables: {', '.join(missing)}")
    missing = [role for role in roles if role not in figures]
    if missing:
        raise ValueError(f"Missing saved report figures: {', '.join(missing)}")
    if roles and plotly_script_sha256 is None:
        raise ValueError("A Report with figures requires its exact Plotly script digest")
    if document.completeness == "complete":
        omissions = [
            f"{role}/{item.layer}: {item.reason}"
            for role in roles
            for item in figures[role].omitted_layers
        ]
        if omissions:
            raise ValueError("Complete report has omitted figure layers: " + "; ".join(omissions))

    assets: dict[str, ContentRef] = {}
    indexes: dict[str, int] = {}
    source_by_role: dict[str, int] = {}
    for role in roles:
        content = figures[role].content
        path = f"figures/{content.sha256}.json"
        if path in assets and assets[path] != content:
            raise ValueError(f"Conflicting saved figure identities for {path}.")
        indexes.setdefault(path, len(indexes))
        assets[path] = content
        source_by_role[role] = indexes[path]

    markdown = [f"# {_literal_markdown(document.title)}"]
    title = escape(document.title)
    html = [
        "<!DOCTYPE html>",
        '<html lang="en"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>{title}</title>"
        + (f"<style>{_TABLE_STYLE}</style>" if table_roles else "")
        + "</head><body>",
        f"<main><h1>{title}</h1>",
    ]
    parser = MarkdownIt("js-default")
    for index, block in enumerate(document.blocks, start=1):
        if isinstance(block, ReportText):
            markdown.append(block.markdown)
            html.append(parser.render(block.markdown).rstrip())
            continue
        if isinstance(block, ReportTable):
            table = tables[block.table]
            html.extend(_table_html(table, block.caption))
            markdown.append(_table_markdown(table))
            if block.caption is not None:
                markdown.append(_literal_markdown(block.caption))
            continue

        caption = block.caption or block.figure
        anchor = f"report-figure-{index}"
        source = source_by_role[block.figure]
        markdown.append(f"[{_literal_markdown(caption)}]({REPORT_HTML_NAME}#{anchor})")
        html.extend(
            [
                f'<figure id="{anchor}">',
                f'<div data-report-source="{source}"></div>',
                f"<figcaption>{escape(caption)}</figcaption>",
            ]
        )
        omitted = figures[block.figure].omitted_layers
        if omitted:
            reasons = [f"Omitted layer {item.layer}: {item.reason}" for item in omitted]
            markdown.append("\n".join(f"- {_literal_markdown(reason)}" for reason in reasons))
            html.extend(["<ul>", *(f"<li>{escape(reason)}</li>" for reason in reasons), "</ul>"])
        html.append("</figure>")

    html.append("</main>")
    if assets:
        assert plotly_script_sha256 is not None
        html.extend(
            [
                '<script type="application/json" id="report-figure-sources">'
                f"{json.dumps(list(assets), separators=(',', ':'))}</script>",
                f'<script src="{PLOTLY_SCRIPT_NAME}" integrity="{_integrity(plotly_script_sha256)}"></script>',
                _DRAW_FIGURES,
            ]
        )
    html.append("</body></html>")
    return ReportRender(
        html="\n".join(html) + "\n",
        markdown="\n\n".join(markdown) + "\n",
        figures=assets,
    )
