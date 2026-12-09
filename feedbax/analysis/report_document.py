"""Render ordered reports from saved figures and formatted tables."""

from __future__ import annotations

from base64 import b64encode
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from html import escape
import json
import re

from markdown_it import MarkdownIt

from feedbax.contracts.figure_document import PlotlyFigureProduct
from feedbax.contracts.report_document import ReportDocument, ReportTable, ReportText
from feedbax.contracts.request_refs import ContentRef
from feedbax.contracts.strict_json import strict_json_loads
from feedbax.contracts.table_document import TableContent


REPORT_HTML_NAME = "report.html"
PLOTLY_SCRIPT_NAME = "plotly.min.js"
# The height Plotly gives a figure that states none.
_DEFAULT_FIGURE_HEIGHT = 450
_DRAW_FIGURES = """
<script>
  const sources = JSON.parse(document.getElementById("report-figure-sources").textContent);
  const undrawn = new Set(document.querySelectorAll("[data-report-source]"));
  const loads = new Map();
  const loaded = new Map();
  const sourceOf = target => sources[Number(target.dataset.reportSource)];
  function load(source) {
    if (!loads.has(source)) {
      loads.set(source, fetch(source).then(async response => {
        if (!response.ok) throw new Error("Figure returned HTTP " + response.status);
        loaded.set(source, await response.text());
      }));
    }
    return loads.get(source);
  }
  function failed(target, error) {
    target.setAttribute("role", "alert");
    target.textContent = "Could not load the saved figure.";
    console.error(error);
  }
  function plot(target) {
    if (!undrawn.delete(target)) return;
    const figure = JSON.parse(loaded.get(sourceOf(target)));
    if (!Array.isArray(figure.data)) throw new Error("Saved figure has no Plotly data.");
    return Plotly.newPlot(target, figure);
  }
  const draw = target => load(sourceOf(target)).then(() => plot(target)).catch(error => failed(target, error));
  let first = true;
  const observer = new IntersectionObserver(async entries => {
    const opening = first;
    first = false;
    const shown = entries.filter(entry => entry.isIntersecting).map(entry => entry.target);
    shown.forEach(target => observer.unobserve(target));
    await Promise.all(shown.map(draw));
    // Printing cannot wait for a fetch. A load that fails is reported on its figure when that is drawn.
    if (opening) for (const source of sources) await load(source).catch(() => {});
  });
  undrawn.forEach(target => observer.observe(target));
  addEventListener("beforeprint", () => {
    for (const target of undrawn) {
      if (!loaded.has(sourceOf(target))) continue;
      observer.unobserve(target);
      try {
        plot(target);
      } catch (error) {
        failed(target, error);
      }
    }
  });
</script>
""".strip()

# The digest of every script above that a saved Report may hold. Append a changed script's digest and keep the others:
# a Report keeps the script it was saved with, and the policy blocks any script not listed here.
_DRAW_SCRIPTS = (
    "TCwTcopqEys0e+BMjBIqpsgu7PZ+SiMXwqXBHhBh+0Y=",
    "7DBcnaRW75UZJojtsdW1UewPftJTFI34wqSdB33G7xE=",
)


def _integrity(digest: str) -> str:
    return "sha256-" + b64encode(bytes.fromhex(digest)).decode("ascii")


def report_content_security_policy(plotly_script_sha256: str | None) -> str:
    scripts = "'none'" if plotly_script_sha256 is None else " ".join(
        f"'{digest}'" for digest in (
            *(f"sha256-{script}" for script in _DRAW_SCRIPTS), _integrity(plotly_script_sha256),
        )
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


def figure_height(figure: bytes) -> float:
    """The height in pixels at which Plotly draws a saved figure."""
    height = strict_json_loads(figure).get("layout", {}).get("height")
    return height if isinstance(height, int | float) else _DEFAULT_FIGURE_HEIGHT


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


def _table_html(table: TableContent, caption: str | None, *, cell: bool = False) -> list[str]:
    def cells(tag: str, values: tuple[str, ...]) -> str:
        entries = []
        for value, column in zip(values, table.columns, strict=True):
            align = ' class="numeric"' if column.numeric else ""
            entries.append(f"<{tag}{align}>{escape(value)}</{tag}>")
        return "<tr>" + "".join(entries) + "</tr>"

    return [
        '<figure style="min-width:0;margin:0"><table>' if cell else "<figure><table>",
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


@dataclass(frozen=True)
class FigureView:
    """One saved figure a block draws, the height to keep for it, and its value name when its block repeats."""

    figure: PlotlyFigureProduct
    height: float
    name: str | None = None


@dataclass(frozen=True)
class TableView:
    """One formatted table a block shows, and its value name when its block repeats."""

    table: TableContent
    name: str | None = None


_SIDE_BY_SIDE = "display:grid;grid-template-columns:repeat(auto-fit,minmax(20rem,1fr));gap:1rem"


def _omissions(view: FigureView) -> list[str]:
    return [f"Omitted layer {item.layer}: {item.reason}" for item in view.figure.omitted_layers]


def render(
    document: ReportDocument, figures: Mapping[str, tuple[FigureView, ...]],
    tables: Mapping[str, tuple[TableView, ...]] = MappingProxyType({}), *, plotly_script_sha256: str | None,
) -> ReportRender:
    """Render each role's views in order: one for a block that does not repeat, one per run for one that does."""
    roles = [role for role, kind in document.product_roles.items() if kind == "figure"]
    table_roles = [role for role, kind in document.product_roles.items() if kind == "table"]
    if missing := [role for role in table_roles if not tables.get(role)]:
        raise ValueError(f"Missing saved report tables: {', '.join(missing)}")
    missing = [role for role in roles if not figures.get(role)]
    if missing:
        raise ValueError(f"Missing saved report figures: {', '.join(missing)}")
    repeats = document.repeats
    if several := [role for role in (*roles, *table_roles) if role not in repeats and len(
        figures[role] if role in figures else tables[role]
    ) != 1]:
        raise ValueError(f"Report views that do not repeat have one run: {', '.join(several)}")
    if roles and plotly_script_sha256 is None:
        raise ValueError("A Report with figures requires its exact Plotly script digest")
    if document.completeness == "complete":
        omissions = [
            f"{role}/{item.layer}: {item.reason}"
            for role in roles
            for view in figures[role]
            for item in view.figure.omitted_layers
        ]
        if omissions:
            raise ValueError("Complete report has omitted figure layers: " + "; ".join(omissions))

    assets: dict[str, ContentRef] = {}
    indexes: dict[str, int] = {}
    sources: dict[tuple[str, int], int] = {}
    for role in roles:
        for number, view in enumerate(figures[role]):
            content = view.figure.content
            path = f"figures/{content.sha256}.json"
            if path in assets and assets[path] != content:
                raise ValueError(f"Conflicting saved figure identities for {path}.")
            indexes.setdefault(path, len(indexes))
            assets[path] = content
            sources[role, number] = indexes[path]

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
        if block.repeat is not None:
            anchor = f"report-figure-{index}"
            grid = f' style="{_SIDE_BY_SIDE}"' if block.repeat.layout == "side_by_side" else ""
            html.append(f'<figure id="{anchor}"><div{grid}>')
            if block.caption is not None:
                markdown.append(_literal_markdown(block.caption))
            if isinstance(block, ReportTable):
                for view in tables[block.table]:
                    html.extend(_table_html(view.table, view.name, cell=bool(grid)))
                    markdown.extend((_literal_markdown(view.name or ""), _table_markdown(view.table)))
            else:
                for number, view in enumerate(figures[block.figure], start=1):
                    inner = f"{anchor}-{number}"
                    name = view.name or ""
                    markdown.append(f"[{_literal_markdown(name)}]({REPORT_HTML_NAME}#{inner})")
                    html.extend([
                        f'<figure id="{inner}"' + (' style="min-width:0;margin:0"' if grid else "") + ">",
                        f'<div data-report-source="{sources[block.figure, number - 1]}" '
                        f'style="min-height:{view.height}px"></div>',
                        f"<figcaption>{escape(name)}</figcaption>",
                    ])
                    if reasons := _omissions(view):
                        markdown.append("\n".join(f"- {_literal_markdown(reason)}" for reason in reasons))
                        html.extend(["<ul>", *(f"<li>{escape(reason)}</li>" for reason in reasons), "</ul>"])
                    html.append("</figure>")
            html.append("</div>")
            if block.caption is not None:
                html.append(f"<figcaption>{escape(block.caption)}</figcaption>")
            html.append("</figure>")
            continue
        if isinstance(block, ReportTable):
            (view,) = tables[block.table]
            html.extend(_table_html(view.table, block.caption))
            markdown.append(_table_markdown(view.table))
            if block.caption is not None:
                markdown.append(_literal_markdown(block.caption))
            continue

        caption = block.caption or block.figure
        anchor = f"report-figure-{index}"
        (view,) = figures[block.figure]
        source = sources[block.figure, 0]
        markdown.append(f"[{_literal_markdown(caption)}]({REPORT_HTML_NAME}#{anchor})")
        html.extend(
            [
                f'<figure id="{anchor}">',
                f'<div data-report-source="{source}" style="min-height:{view.height}px"></div>',
                f"<figcaption>{escape(caption)}</figcaption>",
            ]
        )
        if reasons := _omissions(view):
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
