"""A step reads what its input's producer states: a followed input, a followed value, a role read only for its
definition, and an input a sweep patch binds."""

from copy import deepcopy

from feedbax.contracts.analysis_document import ANALYSIS_SCHEMA
from feedbax.contracts.project import Project
from feedbax.contracts.request_identity import decode_request
from feedbax.desktop.release import AppPaths
from feedbax.web.services.project_folder import ProjectFolderService
from tests.support.inline_host import inline_host_at
from tests.test_canonical_evaluate_admission import _save_project
from tests.test_train_dataset_inputs import CALIBRATIONS, _run_budgets, budget_project, compile_budget

_ARMS = {"a-low": "low", "a-high": "high"}
_CLIPS = {"a-low": 0.25, "a-high": 0.75}


def _campaign(arms: dict[str, str] = _ARMS) -> dict:
    """The budget fixture whose arms also set a training setting each, which a follower may read."""
    raw = budget_project(arms=arms)
    raw["steps"]["campaign"]["sweep"]["axes"]["arm"]["values"] = {
        arm: {"label": arm, "patches": {"settings.grad_clip": {"value": _CLIPS.get(arm, 0.5)}}} for arm in arms
    }
    return raw


def _replay(raw: dict, inputs: dict, bindings: dict, sweep: dict | None, scale: object = 1.0) -> dict:
    """An Analyze step that replays a budget, scaled by ``scale``."""
    raw["documents"]["replay-analysis"] = {"label": "Replay", "schema": ANALYSIS_SCHEMA, "payload": {
        "inputs": inputs | {"budget": {"kind": "dataset", "cardinality": "one"}},
        "operations": {"replay": {
            "label": "Replay", "operation": "budget_input.replay", "params": {"scale": scale},
            "inputs": {"budget": {"input": "budget"}},
        }},
    }}
    raw["steps"]["replay"] = {
        "label": "Replay", "kind": "analyze", "base": {"document": "replay-analysis"}, "inputs": bindings,
        **({"sweep": sweep} if sweep is not None else {}),
    }
    return raw


def _following(raw: dict, scale: object = 1.0) -> dict:
    """Replay each campaign network's adversary at the budget and clip its row trained with."""
    return _replay(
        raw, {"model": {"kind": "model"}, "adversary": {"kind": "definition"}},
        {
            "model": {"step": "campaign"}, "adversary": {"of": "model"},
            "budget": {"of": "adversary", "input": "budget"},
        },
        {"axes": {"model": {"input": "model"}}}, scale,
    )


def _definition_only(raw: dict) -> dict:
    """Replay each campaign row's adversary without reading any campaign network."""
    return _replay(
        raw, {"adversary": {"kind": "definition"}},
        {"adversary": {"step": "campaign"}, "budget": {"of": "adversary", "input": "budget"}},
        {"axes": {"adversary": {"input": "adversary"}}},
        {"of": "adversary", "value": "settings.grad_clip"},
    )


def _problems(plan, step="replay"):
    return [problem for problem in plan.diagnostics if problem.step == step]


def _by_arm(plan, step="replay"):
    return {run.coordinates["arm"].value_id: run for run in plan.rows if run.key.step == step}


def _request(plan, run):
    (element,) = run.elements.values()
    return element.request_id, decode_request(plan.requests[element.request_id], plan.documents.__getitem__)


def _budget_step(plan, request) -> str:
    (member,) = request.inputs["budget"]
    return next(
        element.key.run.step for element in plan.elements.values() if element.request_id == member.reference.request_id
    )


def test_a_followed_budget_gives_each_row_the_budget_its_network_trained_with(budget_bundle):
    plan = compile_budget(budget_bundle, _following(_campaign()))
    assert not _problems(plan), _problems(plan)
    rows = _by_arm(plan)
    assert {arm: _budget_step(plan, _request(plan, run)[1]) for arm, run in rows.items()} == {
        arm: f"calibration-{name}" for arm, name in _ARMS.items()
    }


def test_rebinding_one_train_row_changes_only_that_rows_request(budget_bundle):
    raw = _following(_campaign())
    before = {arm: _request(plan, run)[0] for plan in [compile_budget(budget_bundle, raw)] for arm, run in _by_arm(plan).items()}
    rebound = deepcopy(raw)
    rebound["steps"]["campaign"]["inputs"]["budget"].append(
        {"step": "calibration-side", "element": "crossing", "product": "budget"},
    )
    rebound["steps"]["calibration-side"] = deepcopy(rebound["steps"]["calibration-high"]) | {"label": "Side"}
    rebound["steps"]["calibration-side"]["deltas"][0]["patches"][0]["value"] = CALIBRATIONS["side"]
    for pair in rebound["steps"]["campaign"]["sweep"]["combination"]["manual"]:
        if pair["arm"] == "a-high":
            pair["calibration"] = "calibration-side/default"
    assert rebound["steps"]["replay"] == raw["steps"]["replay"]
    plan = compile_budget(budget_bundle, rebound)
    after = {arm: _request(plan, run) for arm, run in _by_arm(plan).items()}
    assert after["a-low"][0] == before["a-low"]
    assert after["a-high"][0] != before["a-high"]
    assert _budget_step(plan, after["a-high"][1]) == "calibration-side"


def test_a_producer_without_the_followed_role_is_refused_by_name(budget_bundle):
    raw = _following(_campaign())
    raw["steps"]["replay"]["inputs"]["budget"] = {"of": "adversary", "input": "tuning"}
    problems = _problems(compile_budget(budget_bundle, raw))
    assert problems and {problem.path for problem in problems} == {"inputs.budget"}, problems
    assert all("'tuning'" in problem.detail for problem in problems)
    assert not [run for run in compile_budget(budget_bundle, raw).runs if run.key.step == "replay"]


def test_a_followed_value_resolves_is_type_checked_and_is_refused_when_absent(budget_bundle):
    plan = compile_budget(budget_bundle, _following(_campaign(), {"of": "adversary", "value": "settings.grad_clip"}))
    assert not _problems(plan), _problems(plan)
    scales = {arm: _request(plan, run)[1].spec.params for arm, run in _by_arm(plan).items()}
    assert {arm: params["scale"] for arm, params in scales.items()} == _CLIPS

    defaulted = _campaign()
    del defaulted["steps"]["campaign"]["sweep"]["axes"]["arm"]["values"]["a-low"]["patches"]
    plan = compile_budget(budget_bundle, _following(defaulted, {"of": "adversary", "value": "settings.grad_clip"}))
    assert _request(plan, _by_arm(plan)["a-low"])[1].spec.params["scale"] == 1.0

    for path in ("settings.optimizer", "settings.momentum"):
        plan = compile_budget(budget_bundle, _following(_campaign(), {"of": "adversary", "value": path}))
        problems = _problems(plan)
        assert problems, path
        assert {problem.element for problem in problems} == {"replay"}, problems
        assert all(path in problem.detail for problem in problems), problems


def test_an_exception_that_binds_an_input_changes_only_its_rows(budget_bundle):
    raw = budget_project(arms=_ARMS)
    raw["steps"]["source-2"] = deepcopy(raw["steps"]["source"]) | {"label": "Second source"}
    raw["steps"]["source-2"]["base"]["inline"]["settings"] = {"value": 0.5}
    raw["documents"]["probe-task"] = deepcopy(raw["documents"]["simple-reaches-task"]) | {"label": "Probe"}
    raw["documents"]["reading-analysis"] = {"label": "Reading", "schema": ANALYSIS_SCHEMA, "payload": {
        "inputs": {"source": {"kind": "dataset", "cardinality": "one"}, "task": {"kind": "task"}},
        "operations": {"crossing": {
            "label": "Crossing", "operation": "budget_input.budget", "params": {"scale": 1.0},
            "inputs": {"source": {"input": "source"}},
        }},
    }}
    task = {"kind": "task", "source": {"document": "simple-reaches-task"}}
    raw["steps"]["reading"] = {
        "label": "Reading", "kind": "analyze", "base": {"document": "reading-analysis"},
        "inputs": {"source": {"step": "source", "product": "diagnostic"}, "task": task},
        "sweep": {"axes": {"x": {"values": {"a": {"label": "a"}, "b": {"label": "b"}, "c": {"label": "c"}}}}},
    }
    plain = compile_budget(budget_bundle, raw)
    assert not _problems(plain, "reading"), _problems(plain, "reading")
    raw["steps"]["reading"]["sweep"]["exceptions"] = {
        "second": {"where": {"rule": "x=b"}, "patches": {
            "inputs.source": {"value": {"step": "source-2", "product": "diagnostic"}},
        }},
        "probe": {"where": {"rule": "x=c"}, "patches": {
            "inputs.task": {"value": {"kind": "task", "source": {"document": "probe-task"}}},
        }},
    }
    plan = compile_budget(budget_bundle, raw)
    assert not _problems(plan, "reading"), _problems(plan, "reading")

    def requests(plan):
        return {run.key.row: _request(plan, run)[0] for run in plan.rows if run.key.step == "reading"}

    assert requests(plan)["x=a"] == requests(plain)["x=a"] == requests(plan)["x=c"]
    assert requests(plan)["x=b"] != requests(plain)["x=b"]
    tasks = {run.key.row: run.document_ids["inputs.task"] for run in plan.rows if run.key.step == "reading"}
    assert tasks == {"x=a": "simple-reaches-task", "x=b": "simple-reaches-task", "x=c": "probe-task"}


def test_an_input_axis_role_cannot_also_be_set_by_a_sweep(budget_bundle):
    raw = _following(_campaign())
    raw["steps"]["replay"]["sweep"]["exceptions"] = {"other": {"where": {"rule": "arm=a-low"}, "patches": {
        "inputs.model": {"value": {"step": "campaign"}},
    }}}
    problems = _problems(compile_budget(budget_bundle, raw))
    assert [problem.path for problem in problems] == ["inputs.model"], problems


def test_a_definition_role_reads_no_request_of_its_producer(budget_bundle):
    raw = _definition_only(_campaign())
    plan = compile_budget(budget_bundle, raw)
    assert not _problems(plan), _problems(plan)
    rows = _by_arm(plan)
    assert set(rows) == set(_ARMS)
    trains = {run.request_id for run in plan.runs if run.key.step == "campaign"}
    for arm, run in rows.items():
        request_id, request = _request(plan, run)
        encoded = plan.requests[request_id].decode()
        assert not any(train.partition(":")[2] in encoded for train in trains)
        assert _budget_step(plan, request) == f"calibration-{_ARMS[arm]}"
        assert request.spec.params["scale"] == _CLIPS[arm]


def test_a_train_change_nothing_follows_leaves_every_analyze_request(budget_bundle):
    raw = _definition_only(_campaign())
    before = {run.key.row: _request(plan, run)[0] for plan in [compile_budget(budget_bundle, raw)] for run in plan.rows
              if run.key.step == "replay"}
    raw["steps"]["campaign"]["base"]["inline"]["training_config"]["n_batches"] = 3
    plan = compile_budget(budget_bundle, raw)
    trains_changed = {run.key.row for run in plan.runs if run.key.step == "campaign"}
    assert trains_changed
    assert {run.key.row: _request(plan, run)[0] for run in plan.rows if run.key.step == "replay"} == before


def test_a_definition_role_wired_to_an_operation_port_is_refused(budget_bundle):
    raw = _definition_only(_campaign())
    raw["documents"]["replay-analysis"]["payload"]["operations"]["replay"]["inputs"]["budget"] = {"input": "adversary"}
    problems = _problems(compile_budget(budget_bundle, raw))
    assert problems and all(problem.element == "replay" for problem in problems), problems


def test_following_a_model_gives_each_row_its_own_models_row(budget_bundle):
    plan = compile_budget(budget_bundle, _following(_campaign()))
    for run in plan.rows:
        if run.key.step != "replay":
            continue
        (model,) = run.inputs["model"]
        (adversary,) = run.inputs["adversary"]
        assert adversary.producer == model.producer
        assert not adversary.sources


def test_a_definition_role_is_admitted_and_runs_with_its_producer_not_run(budget_bundle, tmp_path):
    projects = tmp_path / "projects"
    folders = ProjectFolderService(projects, operations=budget_bundle.operations, training_methods=budget_bundle.training_methods)
    _save_project(folders, "budgets", Project.model_validate(_definition_only(_campaign())))
    review = folders.read_plan("budgets", revision=None)
    assert not review.plan.diagnostics, review.plan.diagnostics
    with inline_host_at(AppPaths.resolve(instance_root=tmp_path / "host").host) as host:
        host.policy(compute=1, light=1)
        jobs = _run_budgets(host, folders, review, "replay")
    assert all(job["state"] == "succeeded" for job in jobs), [job["outcome"] for job in jobs]
    replays = {element.request_id for element in review.plan.elements.values() if element.key.run.step == "replay"}
    assert replays <= {job["request"] for job in jobs}
    assert not [job for job in jobs if job["request"].startswith("train:")]


def test_check_advises_following_where_steps_restate_what_their_producer_runs_state(budget_bundle):
    from feedbax.bin.family_advice import followable_step_advice, sibling_step_advice

    raw = _campaign()
    for arm, calibration in _ARMS.items():
        _replay(raw, {"model": {"kind": "model"}}, {
            "model": {"step": "campaign", "where": {"rule": f"arm={arm}"}},
            "budget": {"step": f"calibration-{calibration}", "element": "crossing", "product": "budget"},
        }, None)
        raw["steps"][f"replay-{arm}"] = raw["steps"].pop("replay") | {"label": f"Replay {arm}"}
    project = Project.model_validate(raw)
    (advice,) = followable_step_advice(project)
    assert set(advice.members) == {"replay-a-low", "replay-a-high"} and advice.path == "/inputs/model"
    assert "input budget" in advice.detail
    assert not [item for item in sibling_step_advice(project) if set(item.members) == set(advice.members)]

    raw["steps"]["replay-a-high"]["inputs"]["budget"]["step"] = "source"
    assert not followable_step_advice(Project.model_validate(raw))


def test_rows_that_follow_one_producer_row_share_its_resolution(budget_bundle):
    from feedbax.planner.compile_counts import counting
    from feedbax.planner.project_plan import _Compiler

    clip = {"of": "adversary", "value": "settings.grad_clip"}
    raw = _following(_campaign(), clip)
    raw["steps"]["replay-again"] = deepcopy(raw["steps"]["replay"]) | {"label": "Replay again"}
    with counting(_Compiler.resolve_row, _Compiler.compose_followed) as counts:
        plan = compile_budget(budget_bundle, raw)
    assert not _problems(plan) and not _problems(plan, "replay-again")
    trains = sum(1 for row in plan.rows if row.key.step == "campaign")
    followers = sum(1 for row in plan.rows if row.key.step.startswith("replay"))
    calls = {name.rsplit(".", 1)[-1]: count.calls for name, count in counts.derivations.items()}
    assert calls["compose_followed"] == 0
    with counting(_Compiler.resolve_row) as single:
        compile_budget(budget_bundle, _following(_campaign(), clip))
    (alone,) = (count.calls for count in single.derivations.values())
    assert trains == 2 and calls["resolve_row"] - alone == followers // 2


def test_the_plan_map_shows_followed_definition_and_patched_bindings(budget_bundle, tmp_path):
    from feedbax.web.services.project_plan import plan_map

    raw = _following(_campaign())
    raw["steps"]["replay"]["sweep"]["exceptions"] = {"fixed": {"where": {"rule": "model=a-high"}, "patches": {
        "inputs.budget": {"value": {"step": "calibration-low", "element": "crossing", "product": "budget"}},
    }}}
    folders = ProjectFolderService(tmp_path, operations=budget_bundle.operations, training_methods=budget_bundle.training_methods)
    _save_project(folders, "budgets", Project.model_validate(raw))
    (step,) = (step for step in plan_map(folders.read_plan("budgets", revision=None)).steps if step.step_id == "replay")
    assert {(item.id, item.of, item.input, item.definition) for item in step.followed} == {
        ("adversary", "model", None, True), ("budget", "adversary", "budget", False),
    }
    assert {(item.id, item.source_step_id, item.patched) for item in step.inputs} == {
        ("model", "campaign", False), ("budget:1", "calibration-low", True),
    }

    definition = _definition_only(_campaign())
    folders = ProjectFolderService(tmp_path / "definition", operations=budget_bundle.operations, training_methods=budget_bundle.training_methods)
    _save_project(folders, "budgets", Project.model_validate(definition))
    (step,) = (step for step in plan_map(folders.read_plan("budgets", revision=None)).steps if step.step_id == "replay")
    assert [(item.source_step_id, item.definition) for item in step.inputs] == [("campaign", True)]


def test_removing_a_step_leaves_a_patch_that_names_it_unresolved_and_a_followed_role_alone():
    from feedbax.project_members import preserve_dangling_member

    project = {"steps": {"replay": {
        "inputs": {"adversary": {"of": "campaign"}},
        "sweep": {"exceptions": {"fixed": {"patches": {"inputs.budget": {"value": {"step": "campaign"}}}}}},
    }}}
    kept = preserve_dangling_member(project, "steps", "campaign")["steps"]["replay"]
    assert kept["sweep"]["exceptions"]["fixed"]["patches"]["inputs.budget"]["value"] == {
        "step": "campaign", "unresolved": True,
    }
    assert kept["inputs"]["adversary"] == {"of": "campaign"}


def test_a_run_reports_the_runs_and_values_it_followed(budget_bundle, tmp_path):
    from feedbax.web.services.project_plan import ProjectPlanService

    raw = _following(_campaign(), {"of": "adversary", "value": "settings.grad_clip"})
    folders = ProjectFolderService(tmp_path, operations=budget_bundle.operations, training_methods=budget_bundle.training_methods)
    _save_project(folders, "budgets", Project.model_validate(raw))
    review = folders.read_plan("budgets", revision=None)
    service = ProjectPlanService(folders, None)
    for arm, run in _by_arm(review.plan).items():
        followed = service.run_followed(
            "budgets", revision=review.revision, variant=run.key.variant, step="replay", row=run.key.row,
        )
        (adversary,) = followed.roles["adversary"]
        (budget,) = followed.roles["budget"]
        assert adversary.run.step == "campaign" and adversary.element is None
        assert budget.run.step == f"calibration-{_ARMS[arm]}"
        assert "model" not in followed.roles
        assert followed.values == {"operations.replay.params.scale": _CLIPS[arm]}


def test_an_input_bound_for_selected_runs_binds_only_those_runs(budget_bundle, tmp_path):
    from feedbax.contracts.studio_authoring import StudioInputBindingRequest
    from feedbax.contracts.studio_project import StudioProjectPatchBatch
    from feedbax.web.services.input_binding import input_binding_edit
    from feedbax.web.services.project_plan import ProjectPlanService

    folders = ProjectFolderService(tmp_path, operations=budget_bundle.operations, training_methods=budget_bundle.training_methods)
    _save_project(folders, "budgets", Project.model_validate(_following(_campaign())))
    review = folders.read_plan("budgets", revision=None)
    high = _by_arm(review.plan)["a-high"].key
    edit = input_binding_edit(folders, "budgets", "replay", StudioInputBindingRequest.model_validate({
        "revision": review.revision, "run": {"variant": high.variant, "step": "replay", "row": high.row},
        "rows": [high.row], "role": "budget",
        "binding": {"step": "calibration-low", "element": "crossing", "product": "budget"},
    }))
    snapshot = folders.patch("budgets", StudioProjectPatchBatch(revision=edit.revision, files=edit.files))
    assert snapshot.project.steps["replay"].inputs["budget"].model_dump(exclude_none=True) == {"of": "adversary", "input": "budget"}
    plan = folders.read_plan("budgets", revision=snapshot.revision).plan
    assert not _problems(plan), _problems(plan)
    assert {arm: _budget_step(plan, _request(plan, run)[1]) for arm, run in _by_arm(plan).items()} == {
        "a-low": "calibration-low", "a-high": "calibration-low",
    }
    service = ProjectPlanService(folders, None)
    low = _by_arm(plan)["a-low"].key
    followed = service.run_followed("budgets", revision=snapshot.revision, variant=low.variant, step="replay", row=low.row)
    assert [member.run.step for member in followed.roles["budget"]] == ["calibration-low"]


def _collapsed(raw: dict) -> dict:
    """The budget fixture with its calibrations one step, whose members carry their ``class``."""
    steps = raw["steps"]
    calibration = steps.pop("calibration-low") | {"label": "Calibration"}
    del steps["calibration-high"]
    del calibration["deltas"]
    calibration["sweep"] = {"axes": {"class": {"values": {
        name: {"label": name, "patches": {"operations.crossing.params.scale": {"value": CALIBRATIONS[name]}}}
        for name in dict.fromkeys(_ARMS.values())
    }}}}
    steps["calibration"] = calibration
    campaign = steps["campaign"]
    campaign["inputs"]["budget"] = {"step": "calibration", "element": "crossing", "product": "budget"}
    campaign["sweep"]["combination"]["manual"] = [
        {"calibration": f"class={name}", "arm": arm} for arm, name in _ARMS.items()
    ]
    return raw


def _across(raw: dict, replays: tuple[str, ...] = ("training", "nominal")) -> dict:
    """A step that gathers the replays of ``training`` and ``nominal``, each made here, unless already made, as an
    Analyze that replays every campaign adversary at its followed budget."""
    for name in replays:
        _definition_only(raw)
        raw["steps"][name] = raw["steps"].pop("replay") | {"label": name}
    raw["documents"]["across-analysis"] = {"label": "Across", "schema": ANALYSIS_SCHEMA, "payload": {
        "inputs": {"training": {"kind": "dataset"}, "nominal": {"kind": "dataset"}},
        "operations": {name: {
            "label": name, "operation": "budget_input.replay", "inputs": {"budget": {"input": name}},
        } for name in ("training", "nominal")},
    }}
    raw["steps"]["across"] = {
        "label": "Across", "kind": "analyze", "base": {"document": "across-analysis"},
        "inputs": {name: [{"step": name, "element": "replay", "product": "budget"}] for name in ("training", "nominal")},
    }
    return raw


def test_a_followed_budget_is_a_single_binding_whatever_its_producer_listed(budget_bundle):
    for raw in (_across(_campaign()), _across(_collapsed(_campaign()))):
        plan = compile_budget(budget_bundle, raw)
        problems = [problem for problem in plan.diagnostics if problem.step in {"training", "nominal", "across"}]
        assert not problems, problems
        for run in plan.rows:
            if run.key.step in {"training", "nominal"}:
                (budget,) = run.inputs["budget"]
                assert not budget.member.labels, budget.member.labels


def test_a_coordinate_that_reaches_a_gathered_member_by_two_paths_labels_it_once(budget_bundle):
    """Each Analyze row carries its network's ``class``, and so does the budget it reads; the gathering step stacks
    them by one ``class``, and refuses a member whose two paths give ``class`` different values."""
    raw = _collapsed(_campaign())
    for name in ("training", "nominal"):
        _replay(raw, {"model": {"kind": "model"}}, {
            "model": {"step": "campaign", "where": {"rule": "arm=a-low"}},
            "budget": {"step": "calibration", "element": "crossing", "product": "budget", "where": {"rule": "class=low"}},
        }, {"axes": {"model": {"input": "model"}}})
        raw["steps"][name] = raw["steps"].pop("replay") | {"label": name}
    raw = _across(raw, replays=())
    plan = compile_budget(budget_bundle, raw)
    assert not _problems(plan, "across"), _problems(plan, "across")

    raw["steps"]["nominal"]["inputs"]["model"]["where"]["rule"] = "arm=a-high"
    problems = _problems(compile_budget(budget_bundle, raw), "across")
    assert problems and all("'class'" in problem.detail for problem in problems), problems
