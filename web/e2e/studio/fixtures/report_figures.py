"""A saved Report of figures with different heights, as the files and script policy Studio serves."""

from hashlib import sha256
import json

from feedbax.analysis.report_document import (
    PLOTLY_SCRIPT_NAME, REPORT_HTML_NAME, FigureView, figure_height, render, report_content_security_policy,
)
from feedbax.contracts.figure_document import PLOTLY_MEDIA_TYPE, PlotlyFigureProduct
from feedbax.contracts.report_document import ReportDocument
from feedbax.contracts.request_refs import ContentRef
from tests.support.browser_seed_actions import NonSeed, print_action


def render_files():
    from plotly.offline import get_plotlyjs

    layouts = [{"height": height} if height else {} for height in (None, 900, 300, None, 700, 450)]
    raw = [json.dumps({"data": [{"y": [0, index]}], "layout": layout}) for index, layout in enumerate(layouts)]
    figures = {f"figure_{index}": figure.encode() for index, figure in enumerate(raw)}
    script = get_plotlyjs()
    digest = sha256(script.encode()).hexdigest()
    report = render(
        ReportDocument.model_validate({"title": "Figures", "blocks": [
            {"markdown": f"[Last figure](#report-figure-{len(figures) + 1})"}, *({"figure": role} for role in figures),
        ]}),
        {role: (FigureView(PlotlyFigureProduct(content=ContentRef(
            sha256=sha256(figure).hexdigest(), size=len(figure), media_type=PLOTLY_MEDIA_TYPE,
        )), figure_height(figure)),) for role, figure in figures.items()},
        plotly_script_sha256=digest,
    )
    return {
        "policy": report_content_security_policy(digest),
        "files": {
            REPORT_HTML_NAME: report.html, PLOTLY_SCRIPT_NAME: script,
            **{f"figures/{sha256(figure.encode()).hexdigest()}.json": figure for figure in raw},
        },
    }


def render_repeated():
    """A Report whose one block draws a tall figure once per value, so that the last value is below the fold."""
    from plotly.offline import get_plotlyjs

    names = ("Discrete", "Continuous")
    raw = [json.dumps({"data": [{"y": [0, index]}], "layout": {"height": 1200}}) for index, _ in enumerate(names)]
    script = get_plotlyjs()
    digest = sha256(script.encode()).hexdigest()
    report = render(
        ReportDocument.model_validate({"title": "Gains", "blocks": [
            {"figure": "gains", "caption": "Controller gains", "repeat": {"axis": "ensemble"}},
        ]}),
        {"gains": tuple(FigureView(PlotlyFigureProduct(content=ContentRef(
            sha256=sha256(figure.encode()).hexdigest(), size=len(figure), media_type=PLOTLY_MEDIA_TYPE,
        )), 1200, name) for figure, name in zip(raw, names, strict=True))},
        plotly_script_sha256=digest,
    )
    return {
        "policy": report_content_security_policy(digest),
        "names": names,
        "files": {
            REPORT_HTML_NAME: report.html, PLOTLY_SCRIPT_NAME: script,
            **{f"figures/{sha256(figure.encode()).hexdigest()}.json": figure for figure in raw},
        },
    }


ACTIONS = {
    "render": NonSeed(render_files, "renders a Report without a project"),
    "render_repeated": NonSeed(render_repeated, "renders a repeated Report without a project"),
}


if __name__ == "__main__":
    print_action(ACTIONS)
