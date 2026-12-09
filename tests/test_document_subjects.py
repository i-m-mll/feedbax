"""An Evaluate whose subject is one or several Model documents, listed or set by a sweep."""

from copy import deepcopy

from pydantic import ValidationError
import pytest

from feedbax.contracts.project import Project
from feedbax.contracts.project_resolution import ResolutionCode
from feedbax.examples import load_shipped_projects
from feedbax.planner.project_plan import PlannedAnalyzeRun, compile_project
from tests.test_project_analyze_plan import _operations
from tests.test_project_report_plan import _report_project


def _subject(document: str) -> dict:
    return {"kind": "initial_model", "source": {"document": document}}


def _evaluate(subject, sweep=None) -> dict:
    step = {
        "label": "Reaches", "kind": "evaluate",
        "base": {"inline": {"evaluation_type": "feedbax.rollout", "params": {
            "seed": 17, "trial_policy": "paired", "variation": [],
            "trial_set": {"kind": "every_condition"}, "input_bindings": {"target_pos": "target_pos"},
        }}},
        "inputs": {"subject": subject, "task": {"kind": "task", "source": {"document": "task"}}},
    }
    return step | ({"sweep": sweep} if sweep is not None else {})


def _project(**steps) -> dict:
    """Two Model documents, ``point-mass`` and ``heavy``, and a short Task, with ``steps``."""
    shipped = load_shipped_projects()["point-mass-reaching"].model_dump(mode="json", by_alias=True, exclude_unset=True)
    task = shipped["documents"]["simple-reaches-task"]
    task["payload"]["fixed_steps"] = 8
    task["payload"]["epochs"]["move"]["end"]["length"] = "8 st"
    model = shipped["documents"]["point-mass"]
    heavy = {
        "label": "Heavy point mass", "schema": model["schema"], "base": {"document": "point-mass"},
        "differences": {"/interior/components/plant/fields/mass": {"value": 2.0}},
    }
    return {"documents": {"point-mass": model, "heavy": heavy, "task": task}, "steps": steps}


_LISTED = [_subject("point-mass"), _subject("heavy")]
_AXIS = {"axes": {"ensemble": {"input": "subject", "label": "Ensemble"}}}
_PATCHED = {"axes": {"ensemble": {"label": "Ensemble", "values": {
    "light": {}, "heavy": {"patches": {"inputs.subject": {"value": _subject("heavy")}}},
}}}}


def _plan(raw: dict):
    return compile_project(Project.model_validate(raw), operations=_operations())


def _requests(plan, step: str) -> dict[str, str]:
    return {run.key.row: run.request_id for run in plan.runs if run.key.step == step}


def test_listed_and_patched_documents_plan_the_requests_of_the_steps_they_replace():
    """Caught: a run's row ID or list position enters its request, or the patched run takes the step's subject."""
    plan = _plan(_project(
        one=_evaluate(_subject("point-mass")), two=_evaluate(_subject("heavy")),
        listed=_evaluate(_LISTED, _AXIS), patched=_evaluate(_subject("point-mass"), _PATCHED),
    ))
    assert not plan.diagnostics, plan.diagnostics
    single = {**_requests(plan, "one"), **{"heavy": _requests(plan, "two")["default"]}}
    assert single["default"] != single["heavy"]
    assert _requests(plan, "listed") == {"ensemble=point-mass": single["default"], "ensemble=heavy": single["heavy"]}
    assert _requests(plan, "patched") == {"ensemble=light": single["default"], "ensemble=heavy": single["heavy"]}
    labels = {row.key.row: row.label for row in plan.rows if row.key.step == "listed"}
    assert labels == {"ensemble=point-mass": "Point mass", "ensemble=heavy": "Heavy point mass"}


def test_a_second_selection_of_one_document_takes_the_next_suffix():
    plan = _plan(_project(listed=_evaluate([_subject("heavy"), _subject("heavy") | {"seed": 1}], _AXIS)))
    assert not plan.diagnostics, plan.diagnostics
    assert set(_requests(plan, "listed")) == {"ensemble=heavy", "ensemble=heavy-2"}


def test_unbound_mixed_and_retyping_subjects_are_refused_once():
    """Caught: several documents without an input axis plan one of them, a list mixes steps and documents, or a
    sweep turns a document subject into a step's runs."""
    (problem,) = _plan(_project(listed=_evaluate(_LISTED, {"axes": {"seed": {"values": {
        str(seed): {"patches": {"params.seed": {"value": seed}}} for seed in (1, 2)
    }}}}))).diagnostics
    assert (problem.step, problem.path) == ("listed", "inputs.subject")
    assert "point-mass" in problem.detail and "heavy" in problem.detail

    with pytest.raises(ValidationError):
        Project.model_validate(_project(mixed=_evaluate([{"step": "one"}, _subject("heavy")], _AXIS)))

    retyped = deepcopy(_PATCHED)
    retyped["axes"]["ensemble"]["values"]["heavy"]["patches"]["inputs.subject"]["value"] = {"step": "one"}
    retyped["axes"]["seed"] = {"values": {str(seed): {"patches": {"params.seed": {"value": seed}}} for seed in (1, 2)}}
    (problem,) = _plan(_project(
        one=_evaluate(_subject("point-mass")), patched=_evaluate(_subject("point-mass"), retyped),
    )).diagnostics
    assert (problem.step, problem.code) == ("patched", ResolutionCode.INVALID_SWEEP)
    assert problem.path == "inputs.subject"


def test_an_analyze_gathers_listed_documents_keyed_by_run_along_the_input_axis():
    """Caught: a consumer of a listed-document Evaluate sees one member, or members keyed by list position."""
    report = _report_project().model_dump(mode="json", by_alias=True, exclude_unset=True)
    raw = _project(reaches=_evaluate(_LISTED, _AXIS))
    raw["documents"]["velocity-analysis"] = report["documents"]["velocity-analysis"]
    del raw["documents"]["velocity-analysis"]["payload"]["views"]
    raw["steps"]["analyze"] = report["steps"]["analyze"] | {"inputs": {"states": {"step": "reaches"}}}
    plan = _plan(raw)
    assert not plan.diagnostics, plan.diagnostics
    (run,) = (run for run in plan.rows if isinstance(run, PlannedAnalyzeRun))
    members = {binding.member.key: binding.member.labels["ensemble"].value_id for binding in run.inputs["states"]}
    assert members == {"ensemble=point-mass": "point-mass", "ensemble=heavy": "heavy"}


def test_listed_documents_of_one_model_plan_a_set_in_trials():
    """Caught: an Evaluate whose listed documents read one Model refuses or drops a Set in its trials."""
    raw = _project(listed=_evaluate([_subject("point-mass"), _subject("point-mass")], _AXIS))
    raw["documents"]["masses"] = {"label": "Masses", "schema": "feedbax.set_document.v2", "payload": {"entries": {
        "light": {"label": "Light", "differences": {"/interior/components/plant/fields/mass": {"value": 0.5}}},
        "heavier": {"label": "Heavier", "differences": {"/interior/components/plant/fields/mass": {"value": 3.0}}},
    }}}
    raw["steps"]["listed"]["set_fields"] = {"masses": {"axis": {"set": "masses"}, "sampling": {"kind": "listed"}}}
    plan = _plan(raw)
    assert not [problem for problem in plan.diagnostics if problem.step == "listed"]
    assert sorted(row.key.row for row in plan.rows if row.key.step == "listed") == [
        "ensemble=point-mass", "ensemble=point-mass-2",
    ]
