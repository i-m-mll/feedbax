"""Group, Ungroup and Save As Document change the stored form of an Analyze card's document, and no request."""

import pytest

from feedbax.contracts.analysis_document import ANALYSIS_SCHEMA
from feedbax.contracts.project import BasedDocument, Project, RootDocument
from feedbax.contracts.studio_analyze import StudioAnalyzeGroup, StudioAnalyzeSaveAsDocument, StudioAnalyzeUngroup
from feedbax.contracts.studio_project import StudioMemberName
from feedbax.planner.project_plan import compile_project
from feedbax.project_members import split_card
from feedbax.web.services.analysis_groups import stored_regroup
from feedbax.web.services.trial_scope import preview_stored
from tests.support.application_registry import application_regions, application_registries
from tests.support.project_analyze_plan import _operations
from tests.support.project_parsimony import verify_parsimony
from tests.support.project_report_plan import report_project


@pytest.fixture(scope="module")
def registries():
    return application_registries(operations=_operations())


def _split() -> Project:
    """The Report project with Summarize and the figure on a second card, `later`, that reads Align's output."""
    project, _ = split_card(
        report_project().model_dump(mode="json", by_alias=True, exclude_unset=True), {}, "analyze",
        {"summarize", "profile"}, StudioMemberName(id="later-analysis", label="Later"),
        StudioMemberName(id="later", label="Later"), application_regions(),
    )
    return Project.model_validate(project)


def _requests(project: Project, registries) -> dict:
    plan = compile_project(project, registries)
    assert not plan.diagnostics, plan.diagnostics
    return {run.key: run.request_id for run in plan.runs} | {
        (key.run, key.member): element.request_id for key, element in plan.elements.items()
    }


def _change(project: Project, registries, change, step="analyze", chosen=None) -> Project:
    plan = compile_project(project, registries)
    document = project.steps[step].base.document
    stored = stored_regroup(
        project, document, change, frozenset(chosen or {step}),
        lambda name: plan.document_users("default", name), application_regions(),
    ).stored
    return preview_stored(project, stored)


def _stored(project: Project) -> dict:
    return project.model_dump(mode="json", by_alias=True, exclude_unset=True)


def test_group_then_ungroup_changes_no_request_and_returns_the_same_content(registries, tmp_path):
    """Caught: a grouped operation planned under new settings or inputs, a step that read its output left reading
    nothing, or an Ungroup that does not give back what Group took."""
    project = _split()
    before = _requests(project, registries)
    grouped = _change(project, registries, StudioAnalyzeGroup(kind="group", elements=["align"]))
    payload = grouped.documents["velocity-analysis"].payload
    (key,) = payload["operations"]
    assert payload["operations"][key]["base"]["inline"]["operations"].keys() == {"align"}
    assert grouped.steps["later"].inputs["velocity"].model_dump(exclude_none=True) == {
        "step": "analyze", "element": key, "product": "velocity",
    }
    assert _requests(grouped, registries) == before
    verify_parsimony(tmp_path / "grouped", grouped)

    ungrouped = _change(grouped, registries, StudioAnalyzeUngroup(kind="ungroup", element=key))
    assert _stored(ungrouped) == _stored(project)


def test_grouping_in_a_shared_document_stores_a_difference_for_the_chosen_step(registries, tmp_path):
    """Caught: Group refused on a document two steps read, or applied to the step that was not chosen."""
    project = report_project()
    project.steps["copy"] = project.steps["analyze"].model_copy(update={"label": "Copy"})
    before = _requests(project, registries)
    grouped = _change(project, registries, StudioAnalyzeGroup(kind="group", elements=["align", "summarize"], label="Reach"))
    assert grouped.steps["copy"] == project.steps["copy"]
    forked = grouped.documents[grouped.steps["analyze"].base.document]
    assert isinstance(forked, BasedDocument) and forked.base.document == "velocity-analysis"
    assert _requests(grouped, registries) == before
    verify_parsimony(tmp_path / "forked", grouped)


def test_save_as_document_names_an_inline_composite_with_no_request_changed(registries, tmp_path):
    """Caught: Save As Document that changes the composite's content, keeps its inline copy, or restates its label
    beside the document's."""
    project = report_project()
    before = _requests(project, registries)
    grouped = _change(project, registries, StudioAnalyzeGroup(kind="group", elements=["align", "summarize"], label="Reach"))
    (key,) = grouped.documents["velocity-analysis"].payload["operations"]
    inline = grouped.documents["velocity-analysis"].payload["operations"][key]["base"]["inline"]
    saved = _change(grouped, registries, StudioAnalyzeSaveAsDocument(kind="save_as_document", element=key))
    element = saved.documents["velocity-analysis"].payload["operations"][key]
    document = saved.documents[element["base"]["document"]]
    assert isinstance(document, RootDocument) and document.schema_id == ANALYSIS_SCHEMA
    assert (document.payload, document.label, "label" in element) == (inline, "Reach", False)
    assert _requests(saved, registries) == before
    verify_parsimony(tmp_path / "saved", saved)

    ungrouped = _change(saved, registries, StudioAnalyzeUngroup(kind="ungroup", element=key))
    assert _stored(ungrouped).get("documents", {})["velocity-analysis"] == _stored(project)["documents"]["velocity-analysis"]


def test_the_commands_group_ungroup_and_save_from_the_command_line(tmp_path, monkeypatch, backend_at):
    """Caught: Group, Ungroup or Save As Document reachable only from the window."""
    import json

    from feedbax.host import HostClient
    from tests.support.commands import command
    from tests.support.saved_project import save_project

    root = tmp_path / "reaching"
    save_project(root, report_project(), name="reaching")
    monkeypatch.setattr(
        HostClient, "jobs_snapshot", lambda self, **_: {"cursor": {"instance": "one", "position": 0}, "jobs": []},
    )
    monkeypatch.setenv("FEEDBAX_HOME", str(tmp_path / "home"))
    state = backend_at(tmp_path)
    analysis = root / "documents/velocity-analysis.json"
    before = analysis.read_bytes()

    code, out, err = command(state, "analysis", "group", "analyze", "align", "summarize", "--label", "Reach",
                             "--project-dir", root, "--json")
    assert code == 0, err
    key = json.loads(out)["element"]
    code, out, err = command(state, "analysis", "save-as", "analyze", key, "--project-dir", root)
    assert code == 0, err
    document = out.split()[-1]
    assert json.loads((root / f"documents/{document}.json").read_bytes())["label"] == "Reach"
    code, out, err = command(state, "analysis", "ungroup", "analyze", key, "--project-dir", root)
    assert (code, out) == (0, f"ungrouped analyze/{key}\n"), err
    assert json.loads(analysis.read_bytes()) == json.loads(before)
    code, _, err = command(state, "analysis", "ungroup", "analyze", "align", "--project-dir", root)
    assert code == 2 and "composite" in err


def test_a_sweep_of_a_grouped_operation_follows_it_into_the_composite_and_back(registries):
    """Caught: a step's sweep left addressing an operation that Group moved, so its rows lose their values."""
    from feedbax.contracts.project import Step

    project = report_project()
    authored = project.steps["analyze"].model_dump(mode="json", by_alias=True, exclude_unset=True)
    swept = {"sweep": {"axes": {"ddof": {"path": "operations.summarize.params.ddof", "values": [0, 1]}}}}
    project.steps["analyze"] = Step.model_validate(authored | swept)
    del project.steps["report"]
    before = _requests(project, registries)
    grouped = _change(project, registries, StudioAnalyzeGroup(kind="group", elements=["align", "summarize"]))
    (key,) = grouped.documents["velocity-analysis"].payload["operations"]
    assert grouped.steps["analyze"].sweep.axes["ddof"].path == f"operations.{key}.base.inline.operations.summarize.params.ddof"
    assert _requests(grouped, registries) == before
    ungrouped = _change(grouped, registries, StudioAnalyzeUngroup(kind="ungroup", element=key))
    assert _stored(ungrouped) == _stored(project)
