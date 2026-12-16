"""An Analysis document placed as an element of another plans as the operations it is made of, written flat."""

from copy import deepcopy

import pytest

from feedbax.contracts.project import Step
from feedbax.planner.project_plan import PlannedAnalyzeRun
from tests.support.composite_projects import STATES, composite_project, flat_analysis, interior, placed
from tests.support.project_analyze_plan import _operations
from tests.support.project_report_plan import _compile


@pytest.fixture(scope="module")
def operations():
    return _operations()


def _elements(plan):
    """Each Analyze element's request and whether it is kept, by its flat key."""
    return {
        key.name: (element.request_id, element.keep)
        for row in plan.rows if isinstance(row, PlannedAnalyzeRun) for key, element in row.elements.items()
    }


def _twice_flat():
    flat = flat_analysis()
    flat["operations"]["align-2"] = deepcopy(flat["operations"]["align"])
    flat["operations"]["summarize-2"] = deepcopy(flat["operations"]["summarize"]) | {
        "inputs": {"dataset": {"element": "align-2", "product": "velocity"}},
    }
    return flat


def test_a_composite_placed_twice_plans_the_requests_of_its_operations_written_flat(operations):
    """Caught: placing operations in a composite, inline or by document, changes a request, so grouping or ungrouping
    computes results again; or an interior operation is kept by default, so saved results grow with every
    composite."""
    flat = _compile(composite_project(_twice_flat()), operations)
    grouped = _compile(composite_project(
        placed(first={"base": {"document": "reach-frame"}, "inputs": STATES},
                second={"base": {"inline": interior()}, "inputs": STATES, "label": "Second"}),
        **{"reach-frame": interior()},
    ), operations)
    assert not flat.diagnostics and not grouped.diagnostics
    assert sorted(run.request_id for run in grouped.runs) == sorted(run.request_id for run in flat.runs)
    before, after = _elements(flat), _elements(grouped)
    assert {name: request for name, (request, _) in after.items()} == {
        "first/align": before["align"][0], "first/summarize": before["summarize"][0],
        "second/align": before["align-2"][0], "second/summarize": before["summarize-2"][0],
        "profile": before["profile"][0],
    }
    assert {name: keep for name, (_, keep) in after.items()} == {
        "first/align": False, "second/align": False, "first/summarize": True, "second/summarize": True, "profile": True,
    }


def test_an_edit_to_a_composite_document_reaches_every_placement_and_a_difference_only_its_own(operations):
    """Caught: a placement that copies its document, so an edit to the document misses it; or a difference on one
    placement that reaches another."""
    ddof = "/operations/summarize/params/ddof"
    edited = interior()
    edited["operations"]["summarize"]["params"]["ddof"] = 0
    placements = {"first": {"base": {"document": "reach-frame"}, "inputs": STATES},
                  "second": {"base": {"document": "reach-frame"}, "inputs": STATES}}
    before = _elements(_compile(composite_project(placed(**placements), **{"reach-frame": interior()}), operations))
    after = _elements(_compile(composite_project(placed(**placements), **{"reach-frame": edited}), operations))
    different = placements | {"second": placements["second"] | {"differences": {ddof: {"value": 0}}}}
    differed = _elements(_compile(composite_project(placed(**different), **{"reach-frame": interior()}), operations))
    assert after["first/summarize"] == after["second/summarize"] != before["first/summarize"]
    assert differed["first/summarize"] == before["first/summarize"]
    assert differed["second/summarize"] == after["second/summarize"]


def test_a_sweep_and_a_problem_inside_a_composite_name_its_path(operations):
    """Caught: a step that cannot sweep a value inside a composite, or a Problem placed on the composite or on no
    element, so the author cannot find the operation that caused it."""
    inner = "operations.first.base.inline.operations.summarize.params.ddof"
    project = composite_project(placed(first={"base": {"document": "reach-frame"}, "inputs": STATES}),
                       **{"reach-frame": interior()})
    authored = project.steps["analyze"].model_dump(mode="json", by_alias=True, exclude_unset=True)
    project.steps["analyze"] = Step.model_validate(authored | {"sweep": {"axes": {"ddof": {"path": inner, "values": [0, 1]}}}})
    del project.steps["report"]
    swept = _compile(project, operations)
    assert not swept.diagnostics
    assert len({
        element.request_id for row in swept.rows if isinstance(row, PlannedAnalyzeRun)
        for key, element in row.elements.items() if key.name == "first/summarize"
    }) == 2

    broken = interior()
    broken["operations"]["summarize"]["params"]["ddof"] = "one"
    plan = _compile(composite_project(placed(first={"base": {"inline": broken}, "inputs": STATES})), operations)
    problems = {(problem.path, problem.element) for problem in plan.diagnostics if problem.step == "analyze"}
    assert (f"payload.{inner}", "first/summarize") in problems
    assert not any(element == "first" for _, element in problems)
