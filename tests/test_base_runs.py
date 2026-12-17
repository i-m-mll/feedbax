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
from tests.support.saved_project import save_project
from tests.support.application_registry import application_regions, application_registries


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
    before = compile_project(Project.model_validate(_project(child=_KEEP_B)), application_registries())
    after = compile_project(Project.model_validate(_project(("a", "b", "c"), child=_KEEP_B)), application_registries())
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
    before = compile_project(Project.model_validate(_project(child=plain)), application_registries())
    dosed = _project(child=_train({"step": "fit", "where": {"rule": "dose=4"}}, sweep={"axes": _RATES}))
    dosed["steps"]["fit"]["sweep"]["axes"]["dose"] = {"path": "training_config.batch_size", "values": [4, 8]}
    after = compile_project(Project.model_validate(dosed), application_registries())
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
    plan = compile_project(Project.model_validate(data), application_registries())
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
    plan = compile_project(Project.model_validate(_project(child=continued)), application_registries())
    assert not plan.diagnostics
    pairs = {run.key.row: run.inputs["checkpoint"].producer.row for run in plan.runs if run.key.step == "child"}
    assert pairs == {"arm=b--lr=slow": "arm=b", "arm=b--lr=fast": "arm=b"}


@pytest.mark.parametrize("base", [
    {"step": "fit", "row": "arm=b"}, {"step": "fit", "row": "kept", "where": {"rule": "arm=b"}},
    {"step": "fit", "row": "kept", "optional": True},
])
def test_a_base_names_an_explicit_row_or_a_rule_never_a_generated_key(base):
    """Caught: a generated row key, or a row beside a rule or beside the base's optional runs, reads as a base."""
    with pytest.raises(ValidationError):
        Project.model_validate(_project(child=_train(base)))


def test_counting_expanding_and_planning_a_based_step_give_the_same_runs():
    """Caught: the run count of a based step disagrees with its runs."""
    project = Project.model_validate(_project(("a", "b", "c"), child=_KEEP_B))
    child = resolve_step(project, "child")
    assert isinstance(child, ResolvedStep)
    rows = [row.id for row in expand_sweep(child.sweep)]
    assert count_sweep(child.sweep) == len(rows) == 2
    assert sorted(rows) == sorted(_runs(compile_project(project, application_registries()), "child"))


_BATCH = "training_config.batch_size"


def _optional(*names: str, path: str = _BATCH) -> dict:
    """An optional axis whose values are copies of a run, each writing ``path``."""
    return {"optional": True, "values": {name: {"patches": {path: {"value": number}}} for number, name in enumerate(names, 2)}}


def _with_optional(data: dict, step: str = "fit", **axes: dict) -> dict:
    data = deepcopy(data)
    data["steps"][step]["sweep"]["axes"] |= axes
    return data


def _rows(project: Project, step: str) -> list[tuple[str, str | None]]:
    resolved = resolve_step(project, step)
    assert isinstance(resolved, ResolvedStep)
    return [(row.id, row.label) for row in expand_sweep(resolved.sweep)]


_PLAIN = _train({"step": "fit"}, sweep={"axes": _RATES})


def test_a_based_step_takes_its_bases_own_runs_and_a_new_optional_axis_does_not_join():
    """Caught: a copy of a base run, or a new optional axis of the base, joins the based step or renames its runs."""
    plain = _project(child=_PLAIN)
    copied = _with_optional(plain, copy=_optional("copy"))
    dosed = _with_optional(copied, dose=_optional("double", path="training_config.n_batches"))
    plans = [compile_project(Project.model_validate(data), application_registries()) for data in (plain, copied, dosed)]
    assert not any(plan.diagnostics for plan in plans)
    assert len({frozenset(_runs(plan, "child").items()) for plan in plans}) == 1
    assert len({tuple(_rows(Project.model_validate(data), "child")) for data in (plain, copied, dosed)}) == 1
    assert len(_runs(plans[0], "fit")) < len(_runs(plans[1], "fit")) < len(_runs(plans[2], "fit"))


def test_an_optional_axis_a_based_step_does_not_take_cannot_conflict_with_its_own_axes():
    """Caught: an untaken optional axis of the base still crosses the based step's axes, so a field both write
    refuses every run of the based step."""
    child = _train({"step": "fit"}, sweep={"axes": {"batch": {"values": {
        "small": {"patches": {_BATCH: {"value": 16}}}, "large": {"patches": {_BATCH: {"value": 64}}},
    }}}})
    plain = _project(child=child)
    dosed = _with_optional(plain, dose=_optional("double"))
    before, after = (compile_project(Project.model_validate(data), application_registries()) for data in (plain, dosed))
    assert not before.diagnostics and not after.diagnostics
    assert _runs(after, "child") == _runs(before, "child")
    assert sorted(_runs(after, "child")) == ["arm=a--batch=large", "arm=a--batch=small", "arm=b--batch=large", "arm=b--batch=small"]


def test_a_based_step_that_asks_takes_every_run_of_its_base():
    """Caught: `optional` drops or renames the base's optional runs."""
    data = _with_optional(_project(child=_train({"step": "fit", "optional": True}, sweep={"axes": _RATES})),
                          copy=_optional("copy"))
    plan = compile_project(Project.model_validate(data), application_registries())
    assert not plan.diagnostics
    assert sorted(_runs(plan, "child")) == sorted(
        f"{arm}--{copy}lr={rate}" for arm in ("arm=a", "arm=b") for copy in ("", "copy=copy--") for rate in ("fast", "slow")
    )


def test_what_a_step_did_not_take_is_not_there_for_the_steps_based_on_it():
    """Caught: a step that asks for its base's optional runs gets those its base did not take, or loses its base's own."""
    project = Project.model_validate({"steps": {
        "a": _train({"inline": {"seed": 0}}, sweep={"axes": {"x": _arms("p", "q"), "o": _optional("copy", path="gain")}}),
        "b": _train({"step": "a"}, sweep={"axes": {"own": _optional("again", path="bias")}}),
        "c": _train({"step": "b", "optional": True}),
    }})
    assert [row for row, _ in _rows(project, "c")] == ["x=p", "own=again--x=p", "x=q", "own=again--x=q"]


def test_a_rule_naming_an_axis_the_step_did_not_take_is_refused_and_the_bases_exceptions_are_not():
    """Caught: a step can choose by an optional axis it did not take, or a base exception naming one refuses it."""
    data = _with_optional(_project(child=_train({"step": "fit", "where": {"rule": "copy=copy"}})), copy=_optional("copy"))
    plan = compile_project(Project.model_validate(data), application_registries())
    (problem,) = [problem for problem in plan.diagnostics if problem.step == "child"]
    assert problem.path == "base.where.rule" and problem.detail.endswith("copy is not swept in this step")

    data = _with_optional(_project(child=_PLAIN), copy=_optional("copy"))
    data["steps"]["fit"]["sweep"]["exceptions"] = {
        "copied": {"where": {"rule": "copy=copy"}, "patches": {LEARNING_RATE: {"value": 0.5}}},
    }
    plan = compile_project(Project.model_validate(data), application_registries())
    assert not plan.diagnostics
    assert len(_runs(plan, "child")) == 4


def test_an_optional_axis_the_step_authors_applies_even_when_it_redefines_the_bases():
    """Caught: the step's own optional axis is dropped as one it did not take from its base.

    An axis that redefines the base's by name refines it, so the base's value is among its values."""
    data = _with_optional(_project(child=_train({"step": "fit"}, sweep={"axes": {
        "copy": _optional("mine"), "extra": _optional("more", path="training_config.n_batches"),
    }})), copy=_optional("copy"))
    plan = compile_project(Project.model_validate(data), application_registries())
    assert not plan.diagnostics
    assert sorted(_runs(plan, "child")) == sorted(
        f"{arm}{copy}{extra}" for arm in ("arm=a", "arm=b")
        for copy in ("", "--copy=copy", "--copy=mine") for extra in ("", "--extra=more")
    )


def test_starting_a_train_from_another_trains_checkpoint_continues_every_run_of_it(tmp_path):
    """Caught: a continuation made by Train Start loses the copies of its source's runs."""
    from feedbax.contracts.project_inputs import StepReference
    from feedbax.contracts.studio_authoring import StudioTrainStartRequest
    from feedbax.web.services.project_folder import ProjectFolderService
    from feedbax.web.services.train_start import prepare_train_start

    data = _with_optional(_project(), copy=_optional("copy"))
    data["steps"]["next"] = deepcopy(data["steps"]["fit"]) | {"label": "Next"}
    folders = ProjectFolderService(tmp_path, application_registries())
    save_project(folders.root / "continued", Project.model_validate(data))
    edit = prepare_train_start(folders, "continued", "next", StudioTrainStartRequest(
        step="next", revision=folders.read("continued").revision, source=StepReference(step="fit", checkpoint="last"),
    ))
    assert not edit.problems
    step = data["steps"]["next"]
    for patch in edit.files[0].patches:
        key = patch.path.removeprefix("/")
        if patch.op == "remove":
            del step[key]
        else:
            step[key] = patch.value
    assert step["base"] == {"step": "fit", "optional": True}
    plan = compile_project(Project.model_validate(data), application_registries())
    assert not plan.diagnostics
    pairs = {run.key.row: run.inputs["checkpoint"].producer.row for run in plan.runs if run.key.step == "next"}
    assert pairs == {row: row for row in ("arm=a", "arm=b", "arm=a--copy=copy", "arm=b--copy=copy")}


def test_a_step_that_takes_the_optional_runs_can_leave_them_by_rule_and_one_that_did_not_cannot_name_them():
    """Caught: `without copy` keeps a copy run, drops an own run, or names an optional axis the step did not take."""
    plain = compile_project(Project.model_validate(_with_optional(_project(child=_PLAIN), copy=_optional("copy"))), application_registries())
    taken = _with_optional(_project(child=_train(
        {"step": "fit", "optional": True, "where": {"rule": "without copy"}}, sweep={"axes": _RATES},
    )), copy=_optional("copy"))
    plan = compile_project(Project.model_validate(taken), application_registries())
    assert not plain.diagnostics and not plan.diagnostics
    assert sorted(_runs(plan, "child")) == sorted(_runs(plain, "child"))

    untaken = deepcopy(taken)
    del untaken["steps"]["child"]["base"]["optional"]
    plan = compile_project(Project.model_validate(untaken), application_registries())
    (problem,) = [problem for problem in plan.diagnostics if problem.step == "child"]
    assert problem.path == "base.where.rule" and problem.detail.endswith("copy is not swept in this step")


def test_a_copied_run_of_a_step_that_takes_its_bases_optional_runs_leaves_them_there():
    """Caught: Duplicate Run on a based step names its new axis after one the step takes from its base, which redefines
    that axis and drops the base's copies."""
    from feedbax.planner.project_plan import RunKey
    from feedbax.web.services.set_authoring import copied_runs
    from feedbax.web.services.trial_scope import preview_stored

    data = _with_optional(_project(child=_train({"step": "fit", "optional": True}, sweep={"axes": _RATES})),
                          run=_optional("again"))
    project = Project.model_validate(data)
    plan = compile_project(project, application_registries())
    before = _runs(plan, "child")
    stored, value, copies = copied_runs(project, plan, RunKey("default", "child", "arm=a--lr=fast"), regions=application_regions())
    edited = compile_project(preview_stored(project, stored), application_registries())
    assert not edited.diagnostics
    after = _runs(edited, "child")
    assert value.axis != "run" and before.items() <= after.items() and copies["arm=a--lr=fast"] in after
