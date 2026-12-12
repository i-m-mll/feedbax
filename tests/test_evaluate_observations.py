"""Saved Evaluate samples its declared outputs at the right boundary."""

import json

import numpy as np

from tests.support.application_registry import new_application_registry_bundle
from feedbax.builtins.operations import TrialSpeedParameters, trial_speed
from feedbax.compiler.model_signals import boundary_signal_port
from feedbax.contracts.model_input import InitialModelSource, encode_document_input
from feedbax.contracts.objective_document import StoredObjectiveDocument
from feedbax.contracts.dataset import FieldDescriptor
from feedbax.contracts.operation import chosen_axis, chosen_field, stacking_dimensions
from feedbax.contracts.project import Project
from feedbax.contracts.rollout import RolloutParameters
from feedbax.contracts.semantic_values import semantic_key
from feedbax.contracts.stored_model import StoredModelDocument
from feedbax.contracts.task_document import StoredTaskDocument
from feedbax.host.evaluate_worker import _prepare_initial_rollout, rollout_dataset
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.evaluation_trial_records import read_trial_layout
from feedbax.planner.project_plan import compile_project
from tests.support.environment_project import rollout_project
from tests.support.model_input_defaults import _wire
from tests.support.evaluate_observations import _model, _task
from tests.support.saved_project import save_project
from tests.support.rollout_evaluation import evaluate
from tests.support.incremental_compile import Incremental


_STATE = semantic_key("model", "state", ("plant",), "vector")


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


def _output(name):
    return semantic_key("model", "output", (), boundary_signal_port((), "outputs", name).to_text())


def _evaluate(tmp_path, *selections, model=None):
    for retention in ("raw_states", "observations", *selections):
        prepared, params, evaluation = _rollout(tmp_path, retention, model=model)
        yield prepared.layout, evaluation, rollout_dataset(prepared, evaluation, params, update_axis=None)


def _rollout(tmp_path, retention, model=None):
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
    params = RolloutParameters(seed=0, trial_set={"kind": "sample", "count": 1}, retention=retention)
    prepared = _prepare_initial_rollout(refs, params, registry=registry, store=store)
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


def test_planned_observations_refuse_a_figure_bound_to_hidden_state():
    registry = new_application_registry_bundle()
    registry.seal()
    raw = rollout_project("feedbax.trial_speed").model_dump(mode="json", by_alias=True, exclude_unset=True)
    raw["documents"]["point-mass"]["payload"] = _model()
    raw["documents"]["simple-reaches-task"]["payload"] = _task()
    raw["steps"]["rollout"]["base"]["inline"]["params"].update(
        retention="observations", trial_set={"kind": "sample", "count": 1},
    )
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
    assert _STATE not in variables
    state = variables[_output("state")]
    assert (state.label, state.units, state.dims[2]) == ("State vector", "1", "state_time")
    velocity = variables[_output("velocity")]
    assert (velocity.label, velocity.units, velocity.space, velocity.dims) == (
        "Observed velocity", "m/s", "free", ("condition", "trial", "state_time", "xy"),
    )
    assert all(variables[_output(name)].dims[2] == "transition" for name in ("step", "mixed"))
    (diagnostic,) = plan.diagnostics
    assert (diagnostic.element, diagnostic.path) == ("hidden", "payload.views.hidden.figure.layers.hidden.encode.y")
    assert _STATE not in diagnostic.detail
    assert {key.name for key in plan.elements} == {"speed"}

    raw["documents"]["point-mass"]["payload"]["ports"]["outputs"]["velocity"]["label"] = "Hand velocity"
    renamed = incremental(Project.model_validate(raw), registry)
    current = next(run for run in renamed.runs if run.kind == "evaluate")
    assert current.request_id == rollout.request_id
    assert renamed.requests[current.request_id] == plan.requests[rollout.request_id]
    assert current.dataset_port.variables[_output("velocity")].label == "Hand velocity"

    del raw["steps"]["rollout"]["base"]["inline"]["params"]["retention"]
    with_state = incremental(Project.model_validate(raw), registry)
    raw_port = next(run.dataset_port for run in with_state.runs if run.kind == "evaluate")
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
    raw["steps"]["rollout"]["base"]["inline"]["params"].update(
        trial_set={"kind": "sample", "count": 1}, retention="observations",
    )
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


def test_a_listed_retention_keeps_those_fields_and_every_per_trial_field(tmp_path):
    """The test bank reads one state, one output and one Task signal; everything else per step is dropped."""
    registry = new_application_registry_bundle()
    registry.seal()
    raw = rollout_project("feedbax.trial_speed").model_dump(mode="json", by_alias=True, exclude_unset=True)
    raw["documents"]["point-mass"]["payload"] = _model()
    raw["documents"]["simple-reaches-task"]["payload"] = _task()
    params = raw["steps"]["rollout"]["base"]["inline"]["params"]
    params["trial_set"] = {"kind": "sample", "count": 1}
    raw["steps"]["analysis-0"]["base"]["inline"]["operations"]["speed"]["params"]["velocity"] = _output("velocity")
    signal = semantic_key("task", "output", (), "drive")

    def plan(retention):
        params["retention"] = retention
        return compile_project(Project.model_validate(raw), registry)

    full = next(run for run in plan("raw_states").runs if run.kind == "evaluate").dataset_port.variables
    kept = [_STATE, _output("velocity"), signal]
    narrowed = plan(kept)
    assert not narrowed.diagnostics
    variables = next(run for run in narrowed.runs if run.kind == "evaluate").dataset_port.variables
    per_trial = {key for key, field in full.items() if not {"transition", "state_time"} & set(field.dims)}
    assert variables.keys() == per_trial | set(kept) | {"/v1/task/presence/drive"}
    assert {key.name for key in narrowed.elements} == {"speed"}
    for refused in ("objective/trial_loss", _output("absent")):
        diagnostics = plan([_STATE, refused]).diagnostics
        assert [d.path for d in diagnostics if d.step == "rollout"] == ["/params/retention/1"]

    (_, _, raw_states), (_, _, observed), (_, _, selected) = _evaluate(tmp_path, kept)
    recorded = {
        key for key, field in observed.descriptor.variables.items() if not {"transition", "state_time"} & set(field.dims)
    }
    assert selected.descriptor.variables.keys() == recorded | set(kept) | {"/v1/task/presence/drive"}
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
    prepared, params, evaluation = _rollout(tmp_path, kept)
    recorded = rollout_dataset(prepared, evaluation, params, update_axis=None)
    outputs = rollout_fields(prepared, params, None).outputs(recorded)

    per_step = {name for name, output in outputs.items() if "transition" in output.descriptor.dimensions
                or "state_time" in output.descriptor.dimensions}
    assert next(iter(outputs)) == "summary" and per_step == set(kept)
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


def test_studio_edits_an_evaluate_s_kept_fields_by_label(tmp_path):
    """Catches a kept-field control that shows keys, offers nothing, or cannot return to keeping every state."""
    from fastapi.testclient import TestClient

    from feedbax.web.app import create_app

    raw = rollout_project().model_dump(mode="json", by_alias=True, exclude_unset=True)
    raw["documents"]["point-mass"]["payload"] = _model()
    raw["documents"]["simple-reaches-task"]["payload"] = _task()
    raw["steps"]["rollout"]["base"]["inline"]["params"].update(
        trial_set={"kind": "sample", "count": 1}, retention=[_output("velocity")],
    )
    save_project(tmp_path / "kept", Project.model_validate(raw))
    with TestClient(create_app(projects_dir=tmp_path, automatic_run="off")) as client:
        revision = client.get("/api/projects/kept").json()["revision"]
        url = "/api/projects/kept/authoring/train/rollout"
        shown = client.post(url, json={"revision": revision})
        assert shown.is_success, shown.text
        fields = {field["id"]: field for field in shown.json()["fields"]}
        listed = fields["/params/retention/fields"]
        assert listed["value"] == [_output("velocity")]
        options = {option["value"]: option["label"] for option in listed["control"]["options"]}
        assert {_STATE, _output("velocity"), semantic_key("task", "output", (), "drive")} <= options.keys()
        assert options[_output("velocity")] == "Observed velocity"
        assert not any(label.startswith("/") for label in options.values())
        assert fields["/params/retention"]["value"] not in ("raw_states", "observations")

        added = client.post(url, json={"revision": revision, "change": {
            "field": "/params/retention/fields", "value": [_output("velocity"), _STATE],
        }})
        assert added.is_success, added.text
        restored = client.post(url, json={"revision": revision, "change": {"field": "/params/retention", "value": "raw_states"}})
        assert restored.is_success, restored.text
        for reply, expected in ((added, [_output("velocity"), _STATE]), (restored, None)):
            saved = client.patch("/api/projects/kept", json={"revision": revision, "files": reply.json()["files"]})
            assert saved.is_success, saved.text
            step = json.loads((tmp_path / "kept" / "steps" / "rollout.json").read_text())
            assert step["base"]["inline"]["params"].get("retention") == expected
            revision = saved.json()["revision"]


def test_a_retention_list_keeps_a_recurrent_network_s_hidden_state(tmp_path):
    """Catches a carry that a retention list cannot name, that Studio cannot offer by label, that is kept with
    values other than those a raw-states Evaluate records, whose elements an operation cannot select, or an
    Analyze that Plan accepts although its chosen field cannot match the kept carry."""
    from fastapi.testclient import TestClient

    from feedbax.web.app import create_app

    registry = new_application_registry_bundle()
    registry.seal()
    raw = rollout_project("feedbax.trial_speed").model_dump(mode="json", by_alias=True, exclude_unset=True)
    raw["documents"]["point-mass"]["payload"] = _recurrent_model()
    raw["documents"]["simple-reaches-task"]["payload"] = _task()
    params = raw["steps"]["rollout"]["base"]["inline"]["params"]
    params["trial_set"] = {"kind": "sample", "count": 1}
    raw["steps"]["analysis-0"]["base"]["inline"]["operations"]["speed"]["params"]["velocity"] = _output("velocity")
    kept = [_HIDDEN, _output("velocity")]

    def plan(retention):
        params["retention"] = retention
        return compile_project(Project.model_validate(raw), registry)

    full = next(run for run in plan("raw_states").runs if run.kind == "evaluate").dataset_port.variables
    narrowed = plan(kept)
    assert not narrowed.diagnostics
    per_trial = {key for key, field in full.items() if not {"transition", "state_time"} & set(field.dims)}
    planned = next(run for run in narrowed.runs if run.kind == "evaluate").dataset_port.variables
    assert planned.keys() == per_trial | set(kept)
    elements = chosen_field(_HIDDEN, FieldDescriptor(dims=("trial", "state_time", chosen_axis(0))))
    assert stacking_dimensions(_HIDDEN, planned[_HIDDEN], elements) is not None

    raw["steps"]["analysis-0"]["base"]["inline"]["operations"]["speed"]["params"]["velocity"] = _HIDDEN
    refused = plan(kept)
    assert [(diagnostic.step, diagnostic.path.split(".")[-2:]) for diagnostic in refused.diagnostics] == [
        ("analysis-0", ["inputs", "states"]),
    ]
    raw["steps"]["analysis-0"]["base"]["inline"]["operations"]["speed"]["params"]["velocity"] = _output("velocity")

    save_project(tmp_path / "kept", Project.model_validate(raw))
    with TestClient(create_app(projects_dir=tmp_path, automatic_run="off")) as client:
        revision = client.get("/api/projects/kept").json()["revision"]
        shown = client.post("/api/projects/kept/authoring/train/rollout", json={"revision": revision})
        assert shown.is_success, shown.text
        listed = next(field for field in shown.json()["fields"] if field["id"] == "/params/retention/fields")
        options = {option["value"]: option["label"] for option in listed["control"]["options"]}
        assert options[_HIDDEN].startswith("Network · ")
        assert not any(label.startswith("/") or "hidden-register" in label for label in options.values())

    (_, _, raw_states), (_, _, observed), (_, _, selected) = _evaluate(tmp_path / "store", kept, model=_recurrent_model())
    recorded = {
        key for key, field in observed.descriptor.variables.items() if not {"transition", "state_time"} & set(field.dims)
    }
    assert selected.descriptor.variables.keys() == recorded | set(kept)
    np.testing.assert_allclose(selected.data(_HIDDEN), raw_states.data(_HIDDEN), rtol=1e-6)
    assert stacking_dimensions(_HIDDEN, selected.descriptor.variables[_HIDDEN], elements) is not None
    assert np.abs(selected.data(_HIDDEN)).max() > 0


def _stored_bytes(dataset) -> int:
    descriptor = dataset.descriptor
    return sum(np.asarray(dataset.data(key)).nbytes for key in (*descriptor.variables, *descriptor.coords))


def test_plan_states_the_bytes_an_evaluate_will_keep(tmp_path):
    """Catches a Plan size far from what the run stores, one that does not follow the trials or the kept list, and a
    Kept fields list that does not say what each field costs."""
    from fastapi.testclient import TestClient

    from feedbax.web.app import create_app

    registry = new_application_registry_bundle()
    registry.seal()
    model, task = _recurrent_model(), _task() | {"fixed_steps": 40}
    model["interior"]["components"]["cell"]["fields"]["hidden_size"] = 32
    raw = rollout_project().model_dump(mode="json", by_alias=True, exclude_unset=True)
    raw["documents"]["point-mass"]["payload"] = model
    raw["documents"]["simple-reaches-task"]["payload"] = task
    params = raw["steps"]["rollout"]["base"]["inline"]["params"]

    def planned(count, retention):
        params.update(trial_set={"kind": "sample", "count": count}, retention=retention)
        plan = compile_project(Project.model_validate(raw), registry)
        assert not plan.diagnostics
        return next(run for run in plan.runs if run.kind == "evaluate").kept_size

    both = planned(64, [_HIDDEN, _output("velocity")])
    hidden = planned(64, [_HIDDEN])
    halved = planned(32, [_HIDDEN])
    assert hidden.total < both.total
    assert both.fields == hidden.fields
    assert 0.45 < halved.total / hidden.total < 0.55
    assert 0.45 < halved.fields[_HIDDEN] / hidden.fields[_HIDDEN] < 0.55

    store = ImmutableArtifactBlobProvider(tmp_path / "store")
    lowered = StoredModelDocument.model_validate(model).lower(registry.components)
    refs = {}
    for role, value in (
        ("subject", InitialModelSource(document=lowered)), ("task", StoredTaskDocument.model_validate(task).lower()),
    ):
        refs[role], encoded = encode_document_input(value)
        store.store_object(encoded)
    rollout = RolloutParameters(seed=0, trial_set={"kind": "sample", "count": 64}, retention=[_HIDDEN, _output("velocity")])
    prepared = _prepare_initial_rollout(refs, rollout, registry=registry, store=store)
    evaluation = evaluate(prepared.scorer, prepared.graph, capture_state=prepared.layout.capture)
    stored = _stored_bytes(rollout_dataset(prepared, evaluation, rollout, update_axis=None))
    assert abs(both.total - stored) < 0.05 * stored

    params["trial_set"]["count"] = 64
    save_project(tmp_path / "kept", Project.model_validate(raw))
    with TestClient(create_app(projects_dir=tmp_path, automatic_run="off")) as client:
        revision = client.get("/api/projects/kept").json()["revision"]
        shown = client.post("/api/projects/kept/authoring/train/rollout", json={"revision": revision})
        assert shown.is_success, shown.text
        listed = next(field for field in shown.json()["fields"] if field["id"] == "/params/retention/fields")
        sizes = {option["value"]: option.get("size_bytes") for option in listed["control"]["options"]}
        assert sizes[_HIDDEN] == hidden.fields[_HIDDEN]
        assert all(isinstance(size, int) and size > 0 for size in sizes.values())


def test_admission_refuses_an_evaluate_larger_than_the_store_s_free_space(tmp_path, inline_host, monkeypatch):
    """Catches an Evaluate admitted, and left to fill the disk, although Plan expects it to keep more than is free."""
    from fastapi.testclient import TestClient

    import feedbax.jobs
    from feedbax.web.app import create_app
    from tests.support.host import token

    raw = rollout_project().model_dump(mode="json", by_alias=True, exclude_unset=True)
    raw["documents"]["point-mass"]["payload"] = _recurrent_model()
    raw["documents"]["simple-reaches-task"]["payload"] = _task()
    raw["steps"]["rollout"]["base"]["inline"]["params"].update(
        trial_set={"kind": "sample", "count": 4}, retention=[_HIDDEN],
    )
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
        assert item["reason"].startswith("cannot_run /params/retention:"), item
    assert not any((tmp_path / "full" / "results").rglob("*.safetensors"))
