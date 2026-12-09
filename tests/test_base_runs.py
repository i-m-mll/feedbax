"""A step based on some runs of another: ``base.where`` keeps the inherited runs its run rule chooses."""

from __future__ import annotations

from copy import deepcopy

import pytest
from pydantic import ValidationError

from feedbax.contracts.project import Project
from feedbax.contracts.project_resolution import ResolutionCode, ResolvedStep, resolve_step
from feedbax.contracts.project_sweep import SetValue, SweepInputMember, count_sweep, expand_sweep
from feedbax.planner.project_plan import compile_project
from tests.support.managed_train_fixture import managed_train_project


LEARNING_RATE = "settings.optimizer.learning_rate.value"


def _arms(*names: str, path: str = "seed") -> dict:
    return {"values": {name: {"patches": {path: {"value": number}}} for number, name in enumerate(names, 1)}}


def _train(base: dict, **fields) -> dict:
    return {"label": "Step", "kind": "train", "base": base, **fields}


def _project(arms: tuple[str, ...] = ("a", "b"), **steps: dict) -> dict:
    data = managed_train_project().model_dump(mode="json", by_alias=True, exclude_unset=True)
    fit = data["steps"].pop("train")
    fit["base"]["inline"]["seed"] = 0
    fit["sweep"] = {"axes": {"arm": _arms(*arms)}}
    return data | {"steps": {"fit": fit, **steps}}


_RATES = {"lr": {"values": {"slow": {"patches": {LEARNING_RATE: {"value": 0.01}}},
                            "fast": {"patches": {LEARNING_RATE: {"value": 0.1}}}}}}
_KEEP_B = _train({"step": "fit", "where": {"rule": "arm=b"}}, sweep={"axes": _RATES})


def _runs(plan, step: str) -> dict[str, str]:
    return {run.key.row: run.request_id for run in plan.runs if run.key.step == step}


def test_a_value_added_to_the_base_does_not_join_a_step_that_keeps_one_value():
    """Caught: a new arm of the base joins the based step silently, or changes its runs."""
    before = compile_project(Project.model_validate(_project(child=_KEEP_B)))
    after = compile_project(Project.model_validate(_project(("a", "b", "c"), child=_KEEP_B)))
    assert not before.diagnostics and not after.diagnostics
    runs = _runs(before, "child")
    assert sorted(runs) == ["arm=b--lr=fast", "arm=b--lr=slow"]
    assert _runs(after, "child") == runs


def test_the_kept_runs_carry_the_input_members_their_base_runs_pair_with():
    """Caught: an input axis of the base is dropped, or pairs with runs the rule did not keep."""
    project = Project.model_validate({"steps": {
        "base": _train({"inline": {"seed": 0}}, sweep={"axes": {
            "arm": _arms("a", "b"), "calibration": {"input": "budget"},
        }}),
        "child": _train({"step": "base", "where": {"rule": "arm=b"}}, sweep={"axes": {"modulation": _arms("low", "high", path="gain")}}),
    }})
    child = resolve_step(project, "child")
    assert isinstance(child, ResolvedStep)
    rows = expand_sweep(child.sweep, inputs={"budget": [SweepInputMember("first"), SweepInputMember("second")]})
    assert [(row.axis_value_ids["arm"], row.input_keys["budget"], row.axis_value_ids["modulation"]) for row in rows] == [
        ("b", "first", "low"), ("b", "first", "high"), ("b", "second", "low"), ("b", "second", "high"),
    ]


def test_a_constant_coordinate_kept_by_the_rule_does_not_enter_a_train_request():
    """Caught: keeping dose 1 of a base that gained a dose axis changes the based step's requests."""
    plain = _train({"step": "fit"}, sweep={"axes": _RATES})
    before = compile_project(Project.model_validate(_project(child=plain)))
    dosed = _project(child=_train({"step": "fit", "where": {"rule": "dose=4"}}, sweep={"axes": _RATES}))
    dosed["steps"]["fit"]["sweep"]["axes"]["dose"] = {"path": "training_config.batch_size", "values": [4, 8]}
    after = compile_project(Project.model_validate(dosed))
    assert not before.diagnostics and not after.diagnostics
    requests = {
        "--".join(part for part in row.split("--") if not part.startswith("dose=")): request
        for row, request in _runs(after, "child").items()
    }
    assert requests == _runs(before, "child")


def test_rules_conjoin_down_a_chain_and_drop_only_the_explicit_rows_a_rule_inherits():
    """Caught: a based step widens its base, keeps an explicit row it inherited, or drops one it wrote."""
    project = Project.model_validate({"steps": {
        "a": _train({"inline": {"seed": 0}}, sweep={"axes": {"x": _arms("p", "q", "r")}, "rows": {"from_a": {}}}),
        "b": _train({"step": "a", "where": {"rule": "x=p,q"}}, sweep={"rows": {"from_b": {}}}),
        "c": _train({"step": "b", "where": {"rule": "x=q"}}, sweep={"rows": {"from_c": {}}}),
    }})
    rows = {name: [row.id for row in expand_sweep(resolved.sweep)] for name in "bc"
            if isinstance(resolved := resolve_step(project, name), ResolvedStep)}
    assert rows == {"b": ["from_b", "x=p", "x=q"], "c": ["from_c", "x=q"]}


@pytest.mark.parametrize("rule", ["arm=z", "nope=1", "arm=a arm=b", "lowest 1 loss", "arm="])
def test_a_refused_rule_is_one_problem_on_the_step_that_wrote_it(rule):
    """Caught: a refusal that is silent, restated on the steps based on the author, or placed off the rule."""
    data = _project(child=_train({"step": "fit", "where": {"rule": rule}}),
                    grandchild=_train({"step": "child"}))
    plan = compile_project(Project.model_validate(data))
    problems = [problem for problem in plan.diagnostics if problem.step in ("child", "grandchild")]
    assert len(problems) == 1
    (problem,) = problems
    assert (problem.code, problem.path, problem.step) == (ResolutionCode.INVALID_SWEEP, "base.where.rule", "child")
    assert problem.span is not None and problem.authored_path == "/base/where/rule"
    assert not _runs(plan, "child") and not _runs(plan, "grandchild")


def test_the_bases_exceptions_select_before_the_rule_and_write_to_the_runs_it_keeps():
    """Caught: a base exception naming a dropped run refuses the based step, or no longer writes its kept runs."""
    project = Project.model_validate({"steps": {
        "base": _train({"inline": {"seed": 0, "gain": 1}}, sweep={"axes": {"arm": _arms("a", "b")}, "exceptions": {
            "dropped": {"where": {"rows": ["arm=a"]}, "patches": {"gain": {"value": 2}}},
            "kept": {"where": {"rule": "arm=b"}, "patches": {"gain": {"value": 3}}},
        }}),
        "child": _train({"step": "base", "where": {"rule": "arm=b"}}),
    }})
    child = resolve_step(project, "child")
    assert isinstance(child, ResolvedStep)
    (row,) = expand_sweep(child.sweep)
    assert row.id == "arm=b" and row.patches["gain"] == SetValue(value=3)


def test_a_continuation_with_a_rule_pairs_each_kept_run_with_its_base_run():
    """Caught: a kept run continues from the wrong base checkpoint, or from none."""
    continued = deepcopy(_KEEP_B) | {
        "inputs": {"checkpoint": {"step": "fit", "checkpoint": "last"}},
        "deltas": [{"layer_id": "initialize", "patches": [
            {"path": "checkpoint_initialization", "op": "add", "value": "initialize_from"},
        ]}],
    }
    plan = compile_project(Project.model_validate(_project(child=continued)))
    assert not plan.diagnostics
    pairs = {run.key.row: run.inputs["checkpoint"].producer.row for run in plan.runs if run.key.step == "child"}
    assert pairs == {"arm=b--lr=slow": "arm=b", "arm=b--lr=fast": "arm=b"}


@pytest.mark.parametrize("base", [{"step": "fit", "row": "arm=b"}, {"step": "fit", "row": "kept", "where": {"rule": "arm=b"}}])
def test_a_base_names_an_explicit_row_or_a_rule_never_a_generated_key(base):
    """Caught: a generated row key or a row beside a rule reads as a base."""
    with pytest.raises(ValidationError):
        Project.model_validate(_project(child=_train(base)))


def test_counting_expanding_and_planning_a_based_step_give_the_same_runs():
    """Caught: the run count of a based step disagrees with its runs."""
    project = Project.model_validate(_project(("a", "b", "c"), child=_KEEP_B))
    child = resolve_step(project, "child")
    assert isinstance(child, ResolvedStep)
    rows = [row.id for row in expand_sweep(child.sweep)]
    assert count_sweep(child.sweep) == len(rows) == 2
    assert sorted(rows) == sorted(_runs(compile_project(project), "child"))
