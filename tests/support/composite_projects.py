"""Projects whose Analyze step places composites: Analysis documents used as elements of another."""

from copy import deepcopy

from feedbax.contracts.analysis_document import ANALYSIS_SCHEMA
from feedbax.contracts.project import Project, RootDocument
from tests.support.project_report_plan import report_project

STATES = {"states": {"input": "states"}}


def flat_analysis():
    """The Report project's Analysis."""
    return deepcopy(report_project().documents["velocity-analysis"].payload)


def interior():
    """The Report project's Analysis operations as a document that gives the summary."""
    flat = flat_analysis()
    return {
        "inputs": flat["inputs"], "operations": flat["operations"],
        "outputs": {"summary": {"element": "summarize", "product": "summary"}},
    }


def composite_project(analysis, **documents) -> Project:
    """The Report project with its Analysis ``analysis`` and the further Analysis documents ``documents``."""
    project = report_project()
    for name, payload in {"velocity-analysis": analysis, **documents}.items():
        project.documents[name] = RootDocument(schema=ANALYSIS_SCHEMA, label=name, payload=payload)
    return project


def placed(**elements):
    """The step's Analysis with ``elements`` placed, and its figure reading the first one's summary."""
    flat = flat_analysis()
    view = flat["views"]["profile"] | {"inputs": {"summary": {"element": next(iter(elements)), "product": "summary"}}}
    return {"inputs": flat["inputs"], "operations": elements, "views": {"profile": view}}
