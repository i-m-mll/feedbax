"""An edit inside a composite is stored where the composite's content lives: in the interior of an inline composite,
and as a difference on the placement of a composite that names a document, which leaves the document and its other
placements as they were."""

from copy import deepcopy

import pytest

from feedbax.contracts.studio_analyze import (
    StudioAnalyzeEdit, StudioAnalyzeGroup, StudioAnalyzeRemove, StudioAnalyzeUngroup, StudioAnalyzeWire,
)
from feedbax.contracts.project import RemoveProjectValue, SetProjectValue
from feedbax.planner.project_plan import PlannedAnalyzeRun
from feedbax.web.services.analyze_authoring import analyze_edit
from feedbax.web.services.trial_scope import preview_stored
from tests.support.application_registry import application_regions
from tests.support.composite_projects import STATES, composite_project, flat_analysis, interior, placed
from tests.support.project_analyze_plan import _operations
from tests.support.project_parsimony import verify_parsimony
from tests.support.project_report_plan import _compile

INSIDE = "/operations/first/base/inline/operations/summarize/params/ddof"
NAMED = {"base": {"document": "reach-frame"}, "inputs": STATES}


@pytest.fixture(scope="module")
def operations():
    return _operations()


def _elements(plan) -> dict[str, str]:
    assert not plan.diagnostics, plan.diagnostics
    return {
        key.name: element.request_id
        for row in plan.rows if isinstance(row, PlannedAnalyzeRun) for key, element in row.elements.items()
    }


def _edit(project, operations, change):
    plan = _compile(project, operations)
    key = next(row.key for row in plan.rows if row.key.step == "analyze")
    stored, _ = analyze_edit(
        project, plan, key, "velocity-analysis", change, frozenset(), operations, None, application_regions(),
        compile_candidate=lambda candidate: _compile(candidate, operations),
    )
    return preview_stored(project, stored)


def _flat_twice(ddof_first: int | None = None):
    """The two placements written flat, the first with ``ddof_first`` when given."""
    flat = flat_analysis()
    first = deepcopy(flat["operations"])
    if ddof_first is not None:
        first["summarize"]["params"]["ddof"] = ddof_first
    second = deepcopy(flat["operations"])
    second["summarize"]["inputs"] = {"dataset": {"element": "align-2", "product": "velocity"}}
    return {**flat, "operations": {**first, "align-2": second["align"], "summarize-2": second["summarize"]}}


def test_an_edit_inside_a_named_placement_is_a_difference_on_it_alone(operations, tmp_path):
    """Caught: an edit inside a placement written into the document it names, so every placement changes; or stored
    beside the placement where nothing reads it."""
    project = composite_project(placed(first=NAMED, second=NAMED), **{"reach-frame": interior()})
    edited = _edit(project, operations, StudioAnalyzeEdit(kind="edit", edits=[
        SetProjectValue(op="replace", path=INSIDE, value=0),
    ]))
    assert edited.documents["reach-frame"] == project.documents["reach-frame"]
    placements = edited.documents["velocity-analysis"].payload["operations"]
    assert placements["first"]["differences"] == {"/operations/summarize/params/ddof": {"value": 0}}
    assert "differences" not in placements["second"]
    after = _elements(_compile(edited, operations))
    flat = _elements(_compile(composite_project(_flat_twice(ddof_first=0)), operations))
    assert (after["first/summarize"], after["second/summarize"]) == (flat["summarize"], flat["summarize-2"])
    verify_parsimony(tmp_path, edited)

    again = _edit(edited, operations, StudioAnalyzeEdit(kind="edit", edits=[
        SetProjectValue(op="replace", path=INSIDE, value=1),
    ]))
    assert again.documents["velocity-analysis"] == project.documents["velocity-analysis"]


def test_an_edit_inside_an_inline_composite_is_stored_in_its_interior(operations, tmp_path):
    """Caught: an inline composite's edit written as a difference, which states its content twice."""
    project = composite_project(placed(first={"base": {"inline": interior()}, "inputs": STATES}))
    edited = _edit(project, operations, StudioAnalyzeEdit(kind="edit", edits=[
        SetProjectValue(op="replace", path=INSIDE, value=0),
    ]))
    first = edited.documents["velocity-analysis"].payload["operations"]["first"]
    assert "differences" not in first and first["base"]["inline"]["operations"]["summarize"]["params"]["ddof"] == 0
    verify_parsimony(tmp_path, edited)


@pytest.mark.parametrize("base", ["document", "inline"])
def test_group_and_ungroup_inside_a_composite_change_no_request(operations, base, tmp_path):
    """Caught: Group or Ungroup inside a composite refused, writing into the named document, or changing a request."""
    first = NAMED if base == "document" else {"base": {"inline": interior()}, "inputs": STATES}
    project = composite_project(placed(first=first, second=NAMED), **{"reach-frame": interior()})
    before = _elements(_compile(project, operations))
    grouped = _edit(project, operations, StudioAnalyzeGroup(kind="group", elements=["first/align", "first/summarize"]))
    assert grouped.documents["reach-frame"] == project.documents["reach-frame"]
    after = _elements(_compile(grouped, operations))
    assert sorted(after.values()) == sorted(before.values())
    assert after["first/composite/summarize"] == before["first/summarize"]
    verify_parsimony(tmp_path, grouped)
    ungrouped = _edit(grouped, operations, StudioAnalyzeUngroup(kind="ungroup", element="first/composite"))
    assert ungrouped.documents["velocity-analysis"] == project.documents["velocity-analysis"]


def test_removing_an_interior_output_unwires_its_readers_outside(operations):
    """Caught: an operation removed inside a composite leaving the composite's output, and the figure reading it,
    naming an operation that is gone."""
    project = composite_project(placed(first=NAMED), **{"reach-frame": interior()})
    removed = _edit(project, operations, StudioAnalyzeRemove(kind="remove", element="first/summarize"))
    payload = removed.documents["velocity-analysis"].payload
    assert payload["operations"]["first"]["differences"] == {"/operations/summarize": {"op": "remove"}, "/outputs/summary": {"op": "remove"}}
    assert "summary" not in payload["views"]["profile"]["inputs"]


def test_keeping_an_operation_inside_a_named_placement_is_a_difference_on_it(operations, tmp_path):
    """Caught: Keep Result on an operation inside a composite refused, written into the named document so every
    placement keeps it, or written where it restates what the operation already takes."""
    from feedbax.web.services.result_keeping import ResultKeeping, _operation_at

    project = composite_project(placed(first=NAMED, second=NAMED), **{"reach-frame": interior()})
    regions = application_regions()
    assert _operation_at(project, regions, "velocity-analysis", "first/align")[1] is False
    assert _operation_at(project, regions, "velocity-analysis", "first/summarize")[1] is None
    kept = preview_stored(project, ResultKeeping._node_edit(project, regions, "velocity-analysis", "first/align", True, ()))
    assert kept.documents["reach-frame"] == project.documents["reach-frame"]
    assert kept.documents["velocity-analysis"].payload["operations"]["first"]["differences"] == {
        "/operations/align/keep": {"value": True},
    }
    plan = _compile(kept, operations)
    keeps = {key.name: element.keep for row in plan.rows if isinstance(row, PlannedAnalyzeRun) for key, element in row.elements.items()}
    assert (keeps["first/align"], keeps["second/align"]) == (True, False)
    verify_parsimony(tmp_path, kept)


def test_a_wire_inside_a_named_placement_is_a_difference_that_goes_when_the_wire_is_restored(operations):
    """Caught: a wire inside a composite refused, checked against the card's elements instead of the composite's, or
    written into the document the composite names."""
    project = composite_project(placed(first=NAMED, second=NAMED), **{"reach-frame": interior()})
    unwired = _edit(project, operations, StudioAnalyzeEdit(kind="edit", edits=[
        RemoveProjectValue(op="remove", path="/operations/first/base/inline/operations/summarize/inputs/dataset"),
    ]))
    assert "differences" in unwired.documents["velocity-analysis"].payload["operations"]["first"]
    rewired = _edit(unwired, operations, StudioAnalyzeWire(
        kind="wire", element="first/summarize", role="dataset", source={"element": "align", "product": "velocity"},
    ))
    assert rewired.documents["velocity-analysis"] == project.documents["velocity-analysis"]


def test_a_declared_input_inside_a_composite_is_passed_in_by_the_composite():
    """Caught: choosing a Model or Task for an operation inside a composite refused, or declared on the card's document
    with nothing wiring it into the composite."""
    from feedbax.contracts.project import Project
    from feedbax.contracts.studio_analyze import StudioAnalyzeDeclare
    from feedbax.planner.project_plan import compile_project
    from tests.support.application_registry import application_registries
    from tests.support.managed_dynamics_operations import dynamics_project

    operations = _operations()
    registries = application_registries(operations=operations)
    definition = dynamics_project()
    analysis = definition["documents"]["dynamics-analysis"]["payload"]
    analysis["inputs"] = {"states": {"kind": "dataset"}}
    roots = analysis["operations"].pop("roots") | {"inputs": {}}
    analysis["operations"]["frame"] = {
        "base": {"inline": {"inputs": {"states": {"kind": "dataset"}}, "operations": {"roots": roots}}},
        "inputs": {"states": {"input": "states"}},
    }
    definition["steps"]["analyze"]["inputs"] = {"states": {"step": "rollout"}}
    project = Project.model_validate(definition)

    def declare(project, role, binding):
        plan = compile_project(project, registries)
        key = next(row.key for row in plan.rows if row.key.step == "analyze")
        stored, _ = analyze_edit(
            project, plan, key, "dynamics-analysis",
            StudioAnalyzeDeclare(kind="declare", element="frame/roots", role=role, binding=binding),
            frozenset(), operations, None, application_regions(),
            compile_candidate=lambda candidate: compile_project(candidate, registries),
        )
        return preview_stored(project, stored)

    project = declare(project, "model", {"step": "train"})
    project = declare(project, "task", {"kind": "task", "source": {"document": "simple-reaches-task"}})
    plan = compile_project(project, registries)
    assert not [problem.detail for problem in plan.diagnostics if problem.element == "frame/roots"]
    frame = project.documents["dynamics-analysis"].payload["operations"]["frame"]
    assert set(frame["inputs"]) == {"states", "model", "task"}
    assert frame["base"]["inline"]["operations"]["roots"]["inputs"] == {
        "model": {"input": "model"}, "task": {"input": "task"},
    }
