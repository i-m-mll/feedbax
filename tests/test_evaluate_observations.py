"""Saved Evaluate samples its declared outputs at the right boundary."""

from functools import partial

import numpy as np

from tests.support.application_registry import new_application_registry_bundle
from feedbax.builtins.operations import TrialSpeedParameters, trial_speed
from feedbax.contracts.model_input import InitialModelSource, encode_document_input
from feedbax.contracts.objective_document import StoredObjectiveDocument
from feedbax.contracts.dataset import FieldDescriptor
from feedbax.contracts.operation import chosen_axis, chosen_field, stacking_dimensions
from feedbax.contracts.outputs import EVALUATE_STATES, Custody, custody
from feedbax.contracts.project import Project
from feedbax.contracts.rollout import RolloutParameters
from feedbax.contracts.semantic_values import semantic_key
from feedbax.contracts.stored_model import StoredModelDocument
from feedbax.contracts.task_document import StoredTaskDocument
from feedbax.host.evaluate_worker import _prepare_initial_rollout, rollout_dataset
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.evaluation_trial_records import read_trial_layout
from feedbax.planner.project_plan import ElementKey, RunKey, compile_project
from tests.support.environment_project import rollout_project
from tests.support.model_input_defaults import _wire
from tests.support.evaluate_observations import _STATE, _model, _output, _task
from tests.support.saved_project import save_project
from tests.support.rollout_evaluation import evaluate
from tests.support.incremental_compile import Incremental


_HIDDEN = semantic_key("model", "carry", (), "hidden-register", wire="recur")


def _recurrent_model():
    """The fixture Model with a recurrent network whose hidden state reaches the next step only through its carry."""
    model = _model()
    model["interior"]["components"]["cell"] = {
        "kind": "leaf", "label": "Network", "type": "feedbax.GRU", "fields": {"hidden_size": 3},
    }
    model["interior"]["wires"] |= {
        "encode": _wire("inputs.drive", "cell.input"),
        "recur": _wire("cell.hidden", "cell.hidden") | {"attachments": {"hidden-register": {
            "kind": "delay", "delay": "1 st", "initial_source": {"kind": "value", "value": 0},
        }}},
    }
    return model


_OUTPUTS = {"/v1/model/state/": False, "/v1/model/carry/": False, "/v1/model/output/": True}
"""Keeps the Model's outputs in place of its states."""


def _only(fields):
    """The keep setting that keeps ``fields`` and ``summary`` only."""
    return {"keep": False, "keep_outputs": dict.fromkeys(fields, True)}


def _recorded(run):
    """The variables of an Evaluate run's port that a run its readers ask nothing of records: those of ``summary`` and
    of the outputs its step keeps."""
    return {
        name: field for name, field in run.dataset_port.variables.items()
        if any(output == "summary" or custody(run.produces, output) is Custody.KEPT for output in run.field_items.holders[name])
    }


def _summary(variables):
    return {key for key, field in variables.items() if not {"trial", "transition", "state_time"} & set(field.dims)}


def _evaluate(tmp_path, *selections, model=None):
    for keep in ({}, {"keep_outputs": _OUTPUTS}, *map(_only, selections)):
        prepared, params, evaluation = _rollout(tmp_path, **keep, model=model)
        yield prepared.layout, evaluation, rollout_dataset(prepared, evaluation, params, update_axis=None)


def _rollout(tmp_path, keep=None, keep_outputs=None, model=None):
    registry = new_application_registry_bundle()
    store = ImmutableArtifactBlobProvider(tmp_path)
    model = StoredModelDocument.model_validate(model or _model()).lower(registry.components)
    task = StoredTaskDocument.model_validate(_task()).lower()
    objective = StoredObjectiveDocument.model_validate({
        "id": "last-speed",
        "terms": {
            "speed": {
                "measure": "sqnorm(outputs.velocity)",
                "measure_type": {"base": "real", "dimensions": {"length": 2, "time": -2}},
                "reduction": "last",
            },
        },
    }).lower()
    refs = {}
    for role, value in (("subject", InitialModelSource(document=model)), ("task", task), ("objective", objective)):
        refs[role], encoded = encode_document_input(value)
        store.store_object(encoded)
    params = RolloutParameters(seed=0, trial_set={"kind": "sample", "count": 1})
    kept = partial(EVALUATE_STATES.kept, keep=keep, marked=keep_outputs or {})
    prepared = _prepare_initial_rollout(refs, params, kept=kept, registry=registry, store=store)
    return prepared, params, evaluate(prepared.scorer, prepared.graph, capture_state=prepared.layout.capture)


def test_observations_capture_only_declared_outputs_at_their_sample_times(tmp_path):
    (raw_layout, raw_evaluation, raw), (layout, _, observed) = _evaluate(tmp_path)
    assert not layout.values
    assert any(field.field.key.startswith("/v1/model/carry/") for field in raw_layout.values)
    assert not any(key.startswith(("/v1/model/state/", "/v1/model/carry/")) for key in observed.descriptor.variables)
    assert observed.descriptor.variables[_output("velocity")].label is None
    state = [[3, 4, 2, -1], [3, 4, 2, -1], [3, 4, 3, 1], [3, 4, 4, 3]]
    velocity = [[-4, 2], [-4, 2], [-6, -2], [-8, -6]]
    np.testing.assert_array_equal(observed.data(_output("state"))[0, 0], state)
    np.testing.assert_array_equal(observed.data(_output("state")), raw.data(_STATE))
    assert raw.descriptor.variables[_STATE].dtype is None
    np.testing.assert_array_equal(observed.data(_output("velocity"))[0, 0], velocity)
    np.testing.assert_array_equal(
        observed.data(_output("velocity"))[0, :, 1:], next(iter(raw_evaluation.retained.values())),
    )
    np.testing.assert_array_equal(observed.data(_output("mixed"))[0, 0], [[3, 1], [3, 1], [4, 3]])
    np.testing.assert_array_equal(observed.data(_output("step"))[0, 0], [[1, 2]] * 3)
    assert observed.data("objective/trial_loss").item() == raw.data("objective/trial_loss").item() == 100
    assert set(read_trial_layout(observed.descriptor).observations.values()) == {
        _output(name) for name in ("state", "velocity", "mixed", "step")
    }
    speed = trial_speed(observed, TrialSpeedParameters(velocity=_output("velocity")))
    np.testing.assert_allclose(speed.data("speed")[0, 0], np.sqrt([20, 20, 40, 100]))


def test_planned_observations_admit_a_figure_bound_to_a_state_not_kept():
    registry = new_application_registry_bundle()
    registry.seal()
    raw = rollout_project("feedbax.trial_speed").model_dump(mode="json", by_alias=True, exclude_unset=True)
    raw["documents"]["point-mass"]["payload"] = _model()
    raw["documents"]["simple-reaches-task"]["payload"] = _task()
    raw["steps"]["rollout"]["base"]["inline"]["params"].update(trial_set={"kind": "sample", "count": 1})
    raw["steps"]["rollout"]["keep_outputs"] = _OUTPUTS
    analysis = raw["steps"]["analysis-0"]["base"]["inline"]
    analysis["operations"]["speed"]["params"]["velocity"] = _output("velocity")
    analysis["views"] = {
        "hidden": {
            "label": "Missing state",
            "inputs": {"states": {"input": "states"}},
            "figure": {
                "data": ["states"],
                "layout": {"pane": {"row": 1, "col": 1}},
                "layers": {"hidden": {
                    "role": "states", "panel": "pane", "mark": "line",
                    "encode": {"x": "state_time", "y": _STATE},
                }},
            },
        },
    }
    incremental = Incremental()
    plan = incremental(Project.model_validate(raw), registry)
    rollout = next(run for run in plan.runs if run.kind == "evaluate")
    variables = rollout.dataset_port.variables
    assert custody(rollout.produces, _STATE) is not Custody.KEPT
    state = variables[_output("state")]
    assert (state.label, state.units, state.dims[2]) == ("State vector", "1", "state_time")
    velocity = variables[_output("velocity")]
    assert (velocity.label, velocity.units, velocity.space, velocity.dims) == (
        "Observed velocity", "m/s", "free", ("condition", "trial", "state_time", "xy"),
    )
    assert all(variables[_output(name)].dims[2] == "transition" for name in ("step", "mixed"))
    assert not plan.diagnostics
    assert {key.name for key in plan.elements} == {"speed", "hidden"}

    raw["documents"]["point-mass"]["payload"]["ports"]["outputs"]["velocity"]["label"] = "Hand velocity"
    renamed = incremental(Project.model_validate(raw), registry)
    current = next(run for run in renamed.runs if run.kind == "evaluate")
    assert current.request_id == rollout.request_id
    assert renamed.requests[current.request_id] == plan.requests[rollout.request_id]
    assert current.dataset_port.variables[_output("velocity")].label == "Hand velocity"

    del raw["steps"]["rollout"]["keep_outputs"]
    with_state = incremental(Project.model_validate(raw), registry)
    evaluate_run = next(run for run in with_state.runs if run.kind == "evaluate")
    speed = ElementKey(RunKey("default", "analysis-0", "default"), "speed")
    assert evaluate_run.request_id == current.request_id
    assert with_state.elements[speed].request_id == renamed.elements[speed].request_id
    assert {key.name for key in with_state.elements} == {"speed", "hidden"}
    raw_port = evaluate_run.dataset_port
    field = raw_port.variables[_STATE]
    assert field.dtype == "float"
    assert raw_port.coordinates[field.dims[-1]].dtype == "int"


def test_unrun_trial_scene_uses_the_rollout_reset_for_every_mechanism(tmp_path, inline_host, monkeypatch):
    from copy import deepcopy

    from fastapi.testclient import TestClient
    import pytest
    from pydantic import ValidationError

    from feedbax.contracts.model_address import ModelAddress
    from feedbax.contracts.studio_scene import StudioSceneGeometryResponse
    from feedbax.web.app import create_app
    from tests.support.host import job_row, token, wait_until

    raw = rollout_project().model_dump(mode="json", by_alias=True, exclude_unset=True)
    model, task = _model(), _task()
    components = model["interior"]["components"]
    companion = deepcopy(components["plant"])
    companion["label"] = "Companion"
    companion["fields"]["initial_state"] = [-5, 7, 2, -1]
    components["companion"] = companion
    model["interior"]["wires"]["companion-drive"] = _wire("inputs.drive", "companion.force")
    task["variables"]["start"] = {"label": "Start", "type": {"base": "real", "shape": [4]}, "value": "[11, 13, 2, -1]"}
    task["links"] = {ModelAddress.at_state((), "plant", "vector").to_authored_text(): "start"}
    raw["documents"]["point-mass"]["payload"] = model
    raw["documents"]["simple-reaches-task"]["payload"] = task
    raw["steps"]["rollout"]["base"]["inline"]["params"].update(trial_set={"kind": "sample", "count": 1})
    raw["steps"]["rollout"]["keep_outputs"] = _OUTPUTS
    save_project(tmp_path / "scenes", Project.model_validate(raw))

    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(inline_host.root))
    with TestClient(create_app(projects_dir=tmp_path, automatic_run="off")) as client:
        revision = client.get("/api/projects/scenes").json()["revision"]
        route = "/api/projects/scenes/scene/geometry"
        source = {"revision": revision, "document_id": "point-mass"}
        pick = {
            "kind": "planned", "run": {"variant": "default", "step": "rollout", "row": "default"},
            "selection": "evaluate", "trial": "trial:0", "seed": 17,
        }
        response = client.post(route, json=source | {"draw": pick})
        assert response.is_success, response.text
        reply = response.json()
        drawn = StudioSceneGeometryResponse.model_validate(reply).drawn
        assert drawn.kind == "planned"
        assert {row.name: drawn.frame.geometry[row.address.to_text()].position for row in drawn.elements} == {
            "Plant": (11, 13), "Companion": (-5, 7),
        }

        unknown = client.post(route, json=source | {"draw": pick | {"selection": "sampled", "trial": "missing"}})
        assert unknown.is_success, unknown.text
        unposed = unknown.json()["drawn"]
        assert unposed["kind"] == "unposed"
        assert unposed["cause"]["kind"] == "message" and "missing" in unposed["cause"]["message"]

        for request in ({"kind": "rest"}, pick):
            assert set(client.post(route, json=source | {"draw": request | {"pose": {}}}).json()) == {"defect"}
        element, *_ = reply["drawn"]["elements"]
        for kind in ("rest", "planned"):
            for invalid in (
                reply["drawn"] | {"kind": kind, "initial": reply["drawn"]["frame"]},
                {"kind": kind, "elements": [element], "frame": {"geometry": {}}},
                {"kind": kind, "elements": [element | {
                    "diagnostic": {"kind": "state_not_retained", "message": "Plant vector was not retained."},
                }], "frame": {"geometry": {}}},
            ):
                with pytest.raises(ValidationError):
                    StudioSceneGeometryResponse.model_validate(reply | {"drawn": invalid})
        for invalid in (
            reply["drawn"] | {"cause": unposed["cause"]},
            {"kind": "recorded", "elements": [element], "frames": [{"geometry": {}}]},
            {"kind": "recorded", "elements": [], "frames": [reply["drawn"]["frame"]]},
        ):
            with pytest.raises(ValidationError):
                StudioSceneGeometryResponse.model_validate(reply | {"drawn": invalid})

        launched = client.post("/api/projects/scenes/train-runs", json={
            "revision": revision, "token": token("observation-scene"), "run_keys": [pick["run"]],
        })
        assert launched.is_success, launched.text
        (item,) = launched.json()["items"]
        job_id = item["job_id"]
        finished = wait_until(lambda: job_row(inline_host, job_id, "succeeded") or job_row(inline_host, job_id, "failed"))
        assert finished["state"] == "succeeded", finished.get("outcome")
        recorded = {"kind": "recorded", "result": job_id, "poses": [{}]}
        forbidden = recorded | {
            "initial_pose": {ModelAddress.at_state((), "plant", "vector").to_text(): [11, 13, 2, -1]},
        }
        rejected = client.post(route, json=source | {"draw": forbidden})
        assert rejected.status_code == 422
        accepted = client.post(route, json=source | {"draw": recorded})
        assert accepted.is_success, accepted.text
        replay = StudioSceneGeometryResponse.model_validate(accepted.json()).drawn
        assert replay.kind == "recorded" and replay.frames[0].geometry == {}
        assert {item.name: item.diagnostic.kind for item in replay.elements} == {
            "Plant": "state_not_retained", "Companion": "state_not_retained",
        }


def test_an_evaluate_that_keeps_nothing_but_listed_fields_records_those_and_its_summary(tmp_path):
    """The test bank reads one state, one output and one Task signal; every other field is dropped, per trial or per
    step, and the plan's port and the worker's dataset agree."""
    registry = new_application_registry_bundle()
    registry.seal()
    raw = rollout_project("feedbax.trial_speed").model_dump(mode="json", by_alias=True, exclude_unset=True)
    raw["documents"]["point-mass"]["payload"] = _model()
    raw["documents"]["simple-reaches-task"]["payload"] = _task()
    raw["steps"]["rollout"]["base"]["inline"]["params"]["trial_set"] = {"kind": "sample", "count": 1}
    raw["steps"]["analysis-0"]["base"]["inline"]["operations"]["speed"]["params"]["velocity"] = _output("velocity")
    signal = semantic_key("task", "output", (), "drive")
    kept = [_STATE, _output("velocity"), signal]
    raw["steps"]["rollout"] |= _only(kept)
    narrowed = compile_project(Project.model_validate(raw), registry)
    assert not narrowed.diagnostics
    variables = _recorded(next(run for run in narrowed.runs if run.kind == "evaluate"))
    assert variables.keys() == _summary(variables) | set(kept) | {"/v1/task/presence/drive"}
    assert {key.name for key in narrowed.elements} == {"speed"}

    (_, _, raw_states), (_, _, observed), (_, _, selected) = _evaluate(tmp_path, kept)
    recorded = selected.descriptor.variables
    assert recorded.keys() - _summary(recorded) == variables.keys() - _summary(variables)
    np.testing.assert_array_equal(selected.data(_STATE), raw_states.data(_STATE))
    for key in selected.descriptor.variables.keys() - {_STATE}:
        np.testing.assert_array_equal(selected.data(key), observed.data(key), err_msg=key)
    speed = trial_speed(selected, TrialSpeedParameters(velocity=_output("velocity")))
    np.testing.assert_allclose(speed.data("speed")[0, 0], np.sqrt([20, 20, 40, 100]))


def test_an_evaluate_stores_each_kept_field_apart_and_its_readers_join_them_into_what_it_recorded(tmp_path):
    """Catches a field stored without its mask, coordinates or the trial record, so that a reader of the joined
    outputs sees a different dataset from the one the run recorded; and a field the run did not keep gaining an
    output."""
    from feedbax.dataset import Dataset
    from feedbax.host.evaluate_worker import rollout_fields

    signal = semantic_key("task", "output", (), "drive")
    kept = [_STATE, _output("velocity"), signal]
    prepared, params, evaluation = _rollout(tmp_path, **_only(kept))
    recorded = rollout_dataset(prepared, evaluation, params, update_axis=None)
    outputs = rollout_fields(prepared, params, None).outputs(recorded)
    assert next(iter(outputs)) == "summary" and set(outputs) == {"summary", *kept}
    assert set(outputs[signal].descriptor.variables) == {signal, "/v1/task/presence/drive"}
    assert outputs["summary"].descriptor.attrs == recorded.descriptor.attrs
    joined = Dataset.join(list(outputs.values())).descriptor
    expected = recorded.descriptor
    assert (joined.variables, joined.coords, joined.dimensions, joined.attrs, joined.schema_id) == (
        expected.variables, expected.coords, expected.dimensions, expected.attrs, expected.schema_id,
    )
    for output in outputs.values():
        for name in output.descriptor.tensor_names:
            np.testing.assert_array_equal(output.data(name), recorded.data(name), err_msg=name)


def test_an_evaluate_keeps_a_recurrent_network_s_hidden_state(tmp_path):
    """Catches a carry that cannot be marked kept, that is kept with values other than those an Evaluate keeping
    every state records, whose elements an operation cannot select, or an Analyze that Plan accepts although its
    chosen field cannot match the kept carry."""
    registry = new_application_registry_bundle()
    registry.seal()
    raw = rollout_project("feedbax.trial_speed").model_dump(mode="json", by_alias=True, exclude_unset=True)
    raw["documents"]["point-mass"]["payload"] = _recurrent_model()
    raw["documents"]["simple-reaches-task"]["payload"] = _task()
    raw["steps"]["rollout"]["base"]["inline"]["params"]["trial_set"] = {"kind": "sample", "count": 1}
    raw["steps"]["analysis-0"]["base"]["inline"]["operations"]["speed"]["params"]["velocity"] = _output("velocity")
    kept = [_HIDDEN, _output("velocity")]
    raw["steps"]["rollout"] |= _only(kept)

    def plan():
        return compile_project(Project.model_validate(raw), registry)

    narrowed = plan()
    assert not narrowed.diagnostics
    planned = _recorded(next(run for run in narrowed.runs if run.kind == "evaluate"))
    assert planned.keys() == _summary(planned) | set(kept)
    elements = chosen_field(_HIDDEN, FieldDescriptor(dims=("trial", "state_time", chosen_axis(0))))
    assert stacking_dimensions(_HIDDEN, planned[_HIDDEN], elements) is not None

    raw["steps"]["analysis-0"]["base"]["inline"]["operations"]["speed"]["params"]["velocity"] = _HIDDEN
    refused = plan()
    assert [(diagnostic.step, diagnostic.path.split(".")[-2:]) for diagnostic in refused.diagnostics] == [
        ("analysis-0", ["inputs", "states"]),
    ]

    (_, _, raw_states), _, (_, _, selected) = _evaluate(tmp_path / "store", kept, model=_recurrent_model())
    recorded = selected.descriptor.variables
    assert recorded.keys() - _summary(recorded) == planned.keys() - _summary(planned)
    np.testing.assert_allclose(selected.data(_HIDDEN), raw_states.data(_HIDDEN), rtol=1e-6)
    assert stacking_dimensions(_HIDDEN, selected.descriptor.variables[_HIDDEN], elements) is not None
    assert np.abs(selected.data(_HIDDEN)).max() > 0


def _stored_bytes(dataset) -> int:
    descriptor = dataset.descriptor
    return sum(np.asarray(dataset.data(key)).nbytes for key in (*descriptor.variables, *descriptor.coords))


def test_plan_states_the_bytes_an_evaluate_will_keep(tmp_path):
    """Catches a Plan size far from what the run stores, or one that does not follow the trials or what the step
    marks kept."""
    registry = new_application_registry_bundle()
    registry.seal()
    model, task = _recurrent_model(), _task() | {"fixed_steps": 40}
    model["interior"]["components"]["cell"]["fields"]["hidden_size"] = 32
    raw = rollout_project().model_dump(mode="json", by_alias=True, exclude_unset=True)
    raw["documents"]["point-mass"]["payload"] = model
    raw["documents"]["simple-reaches-task"]["payload"] = task
    params = raw["steps"]["rollout"]["base"]["inline"]["params"]

    def planned(count, kept):
        params["trial_set"] = {"kind": "sample", "count": count}
        raw["steps"]["rollout"] |= _only(kept)
        plan = compile_project(Project.model_validate(raw), registry)
        assert not plan.diagnostics
        return next(run for run in plan.runs if run.kind == "evaluate")

    both = planned(64, [_HIDDEN, _output("velocity")])
    hidden = planned(64, [_HIDDEN])
    halved = planned(32, [_HIDDEN])
    assert hidden.kept_bytes < both.kept_bytes
    assert both.kept_size == hidden.kept_size
    assert 0.45 < halved.kept_bytes / hidden.kept_bytes < 0.55
    assert 0.45 < halved.kept_size.fields[_HIDDEN] / hidden.kept_size.fields[_HIDDEN] < 0.55

    store = ImmutableArtifactBlobProvider(tmp_path / "store")
    lowered = StoredModelDocument.model_validate(model).lower(registry.components)
    refs = {}
    for role, value in (
        ("subject", InitialModelSource(document=lowered)), ("task", StoredTaskDocument.model_validate(task).lower()),
    ):
        refs[role], encoded = encode_document_input(value)
        store.store_object(encoded)
    rollout = RolloutParameters(seed=0, trial_set={"kind": "sample", "count": 64})
    prepared = _prepare_initial_rollout(
        refs, rollout, kept=frozenset(both.produces).__contains__, registry=registry, store=store,
    )
    evaluation = evaluate(prepared.scorer, prepared.graph, capture_state=prepared.layout.capture)
    stored = _stored_bytes(rollout_dataset(prepared, evaluation, rollout, update_axis=None))
    assert abs(both.kept_bytes - stored) < 0.05 * stored


def test_admission_refuses_an_evaluate_larger_than_the_store_s_free_space(tmp_path, inline_host, monkeypatch):
    """Catches an Evaluate admitted, and left to fill the disk, although Plan expects it to keep more than is free."""
    from fastapi.testclient import TestClient

    import feedbax.jobs
    from feedbax.web.app import create_app
    from tests.support.host import token

    raw = rollout_project().model_dump(mode="json", by_alias=True, exclude_unset=True)
    raw["documents"]["point-mass"]["payload"] = _recurrent_model()
    raw["documents"]["simple-reaches-task"]["payload"] = _task()
    raw["steps"]["rollout"]["base"]["inline"]["params"]["trial_set"] = {"kind": "sample", "count": 4}
    raw["steps"]["rollout"] |= _only([_HIDDEN])
    save_project(tmp_path / "full", Project.model_validate(raw))
    monkeypatch.setattr(feedbax.jobs, "free_space", lambda store: 100)
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(inline_host.root))
    with TestClient(create_app(projects_dir=tmp_path, automatic_run="off")) as client:
        revision = client.get("/api/projects/full").json()["revision"]
        launched = client.post("/api/projects/full/train-runs", json={
            "revision": revision, "token": token("full-store"),
            "run_keys": [{"variant": "default", "step": "rollout", "row": "default"}],
        })
        assert launched.is_success, launched.text
        (item,) = launched.json()["items"]
        assert item["disposition"] == "rejected" and item["job_id"] is None, item
        refusal = item["reason"]
        assert (refusal["code"], refusal["at"]["step"], refusal["store"]) == ("no_space", "rollout", 100), item
        assert refusal["kept"] > 100, item
    assert not any((tmp_path / "full" / "results").rglob("*.safetensors"))
