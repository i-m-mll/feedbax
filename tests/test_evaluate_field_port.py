"""The planned Evaluate port describes the fields a saved result actually contains."""

from hashlib import sha256
from copy import deepcopy

from fastapi.testclient import TestClient
import numpy as np
import pytest

from feedbax.application.bundle import new_application_registry_bundle
from feedbax.compiler.model_signals import boundary_signal_port
from feedbax.contracts.objective_document import STORED_OBJECTIVE_DOCUMENT_SCHEMA_ID
from feedbax.contracts.project import Project
from feedbax.contracts.request_identity import decode_request
from feedbax.contracts.rollout import RolloutParameters
from feedbax.host.evaluate_worker import _prepare_initial_rollout, rollout_dataset
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.dataset import encode_dataset
from feedbax.planner.project_plan import ElementKey, RunKey, compile_project
from feedbax.web.app import create_app
from tests.support.environment_project import rollout_project, write_project
from tests.test_evaluate_observations import _model, _task


# Captured by executing the same authored project on b58a3db43 before the field declaration changed.
_PRIOR = {
    "raw_states": (
        "evaluate:8a4a23f156a7d335d4c0a3c444c5ff9ff60017569ed3abb011c2ff71e38169c5",
        "c29b3dba9ba98f9bca4f098418a0f5a716efc4cd7bde9cdee848d6e2edca8861",
    ),
    "observations": (
        "evaluate:f0c9857074834c52626d6a9f09b059f036e4f84e4849c2dde905ae7dc9c7a605",
        "c75257cbf54354a4e61d0cf10596d8bd27bb8a28ca9a7b85002d7a52e4c4428e",
    ),
}


def evaluation_project(retention):
    authored = rollout_project().model_dump(mode="json", by_alias=True, exclude_unset=True)
    authored["documents"]["point-mass"]["payload"] = _model()
    task = _task()
    task["signals"]["drive"]["intervention"] = boundary_signal_port((), "inputs", "drive").to_authored_text()
    task["variables"]["speed-target"] = {"label": "Speed target", "type": {"base": "real"}, "value": "1 + time / (1 s)"}
    authored["documents"]["simple-reaches-task"]["payload"] = task
    authored["documents"]["velocity-cost"] = {
        "schema": STORED_OBJECTIVE_DOCUMENT_SCHEMA_ID, "label": "Velocity cost",
        "payload": {"id": "last-speed", "terms": {"speed": {
            "label": "Squared speed", "measure": "sqnorm(outputs.velocity)",
            "measure_type": {"base": "real", "dimensions": {"length": 2, "time": -2}}, "reduction": "last",
        }}},
    }
    step = authored["steps"]["rollout"]
    step["inputs"]["objective"] = {"kind": "objective", "source": {"document": "velocity-cost"}}
    step["base"]["inline"]["params"].update(retention=retention, trial_set={"kind": "sample", "count": 1})
    return authored


@pytest.mark.parametrize("retention", list(_PRIOR))
def test_evaluate_declares_its_saved_result_without_changing_bytes(retention, tmp_path):
    registry = new_application_registry_bundle()
    registry.seal()
    plan = compile_project(
        Project.model_validate(evaluation_project(retention)),
        operations=registry.operations, components=registry.components,
    )
    assert not plan.diagnostics
    (row,) = plan.runs
    decoded = decode_request(plan.requests[row.request_id], plan.documents.__getitem__)
    refs = {role: members[0].reference for role, members in decoded.inputs.items()}
    store = ImmutableArtifactBlobProvider(tmp_path)
    for ref in refs.values():
        store.store_object(plan.documents[ref.sha256])
    params = RolloutParameters.model_validate(decoded.spec.params)
    prepared = _prepare_initial_rollout(refs, params, registry=registry, store=store)
    evaluated = prepared.scorer.evaluate(prepared.graph, capture_state=prepared.layout.capture)
    product = rollout_dataset(prepared, evaluated, params, update_axis=None)
    port = row.dataset_port
    assert port is not None
    for planned, saved in ((port.variables, product.descriptor.variables), (port.coordinates, product.descriptor.coords)):
        assert set(planned) == set(saved)
        for name, field in saved.items():
            assert planned[name].dims == field.dims
            assert planned[name].dtype == product.field_dtype(name)
    assert any("intervention_window" in key for key in product.descriptor.variables)
    assert product.data("/v1/task/variable/speed-target")[0, 0].tolist() == [1.0, 2.0, 3.0]
    assert (row.request_id, sha256(encode_dataset(product).data).hexdigest()) == _PRIOR[retention]

    if retention == "observations":
        # Represent the two ways an extension's TrialSource could violate its own interface.
        variables = dict(evaluated.trials.variables)
        extra = evaluated.trials._replace(variables=variables | {"invented": np.array([1.0])})
        with pytest.raises(ValueError, match="drive.*undeclared field.*invented"):
            rollout_dataset(prepared, evaluated._replace(trials=extra), params, update_axis=None)
        del variables["speed-target"]
        missing = evaluated.trials._replace(variables=variables)
        with pytest.raises(ValueError, match="drive.*does not write declared field.*speed-target"):
            rollout_dataset(prepared, evaluated._replace(trials=missing), params, update_axis=None)


def test_figure_and_table_read_named_evaluate_fields_before_run(tmp_path, host, monkeypatch):
    authored = evaluation_project("observations")
    authored["documents"]["recorded"] = {
        "label": "Recorded trial",
        "schema": "feedbax.analysis_document.v2",
        "payload": {"inputs": {"states": {"kind": "dataset"}}, "views": {
            "signal": {
                "label": "Speed",
                "inputs": {"states": {"input": "states"}},
                "figure": {
                    "data": ["states"], "layout": {"panel": {"row": 1, "col": 1}},
                    "layers": {"target": {"mark": "line", "role": "states", "panel": "panel",
                                          "encode": {"x": "transition_start", "y": "/v1/task/variable/speed-target"},
                                          "style": {"label": "Authored trace"}}},
                },
            },
            "epochs": {
                "label": "Epochs",
                "inputs": {"states": {"input": "states"}},
                "table": {"rows": ["condition", "trial", "epoch"], "columns": [{"value": "epoch_start"}]},
            },
        }},
    }
    authored["steps"]["recorded"] = {
        "kind": "analyze", "label": "Recorded trial",
        "base": {"document": "recorded"}, "inputs": {"states": {"step": "rollout"}},
    }
    project = Project.model_validate(authored)
    plan = compile_project(project)
    assert not plan.diagnostics, plan.diagnostics
    run = RunKey("default", "recorded", "default")
    assert {key for key in plan.elements if key.run == run} == {
        ElementKey(run, "signal"), ElementKey(run, "epochs"),
    }

    write_project(tmp_path / "trial", project)
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(host.root))
    with TestClient(create_app(projects_dir=tmp_path, automatic_run="off")) as client:
        route = "/api/projects/trial"
        revision = client.get(route).json()["revision"]
        response = client.post(f"{route}/authoring/analyze", json={
            "revision": revision, "key": {"variant": "default", "step": "recorded", "row": "default"},
        })
    assert response.status_code == 200, response.text
    body = response.json()
    assert not body["problems"]
    fields = body["figure_inputs"]["states"]["fields"]
    assert fields["/v1/task/variable/speed-target"]["label"] == "Speed target"
    assert fields["/v1/task/presence/drive"]["label"] == "drive · Present"
    assert fields["epoch_start"]["label"] == "Epoch start"
    assert fields["objective/values/speed"]["label"] == "Squared speed · Step value"
    assert body["figure_values"]["signal"]["layers"]["target"]["name"] == "Authored trace"


def test_stack_omissions_use_the_same_named_problem_in_plan_and_the_catalog(tmp_path, host, monkeypatch):
    authored = evaluation_project("observations")
    task = authored["documents"]["simple-reaches-task"]["payload"]
    task["variables"]["gain"] = {"label": "Test gain", "type": {"base": "integer"}, "value": 1}
    task["validation_trials"] = {"case": {"label": "Case", "variables": {"gain": 2}}}
    authored["steps"]["rollout"]["base"]["inline"]["params"]["trial_set"] = {"kind": "every_condition"}
    other = deepcopy(task)
    del other["variables"]["gain"], other["variables"]["speed-target"]
    other["validation_trials"]["case"].pop("variables")
    authored["documents"]["reference-task"] = authored["documents"]["simple-reaches-task"] | {
        "label": "Reference task", "payload": other,
    }
    authored["steps"]["reference"] = deepcopy(authored["steps"]["rollout"]) | {"label": "Reference rollout"}
    authored["steps"]["reference"]["inputs"]["task"]["source"]["document"] = "reference-task"
    authored["documents"]["stack-analysis"] = {
        "schema": "feedbax.analysis_document.v2", "label": "Stack analysis",
        "payload": {"inputs": {"states": {"kind": "dataset"}}, "operations": {
            "filter": {
                "operation": "feedbax.select", "label": "Filter",
                "inputs": {"dataset": {"input": "states"}},
                "params": {"dimension": "trial", "selection": {
                    "kind": "values", "coordinate": "/v1/task/variable/gain", "values": [2],
                }},
            },
        }, "views": {"signal": {
            "label": "Signal", "inputs": {"states": {"input": "states"}},
            "figure": {"data": ["states"], "layout": {"panel": {"row": 1, "col": 1}}, "layers": {
                "line": {"mark": "line", "role": "states", "panel": "panel",
                         "encode": {"x": "transition_start", "y": "/v1/task/variable/speed-target"}},
            }},
        }}},
    }
    authored["steps"]["compare"] = {
        "kind": "analyze", "label": "Compare", "base": {"document": "stack-analysis"},
        "inputs": {"states": [{"step": "rollout"}, {"step": "reference"}]},
    }
    project = Project.model_validate(authored)
    plan = compile_project(project)
    by_element = {problem.element: problem for problem in plan.diagnostics}
    assert len(plan.diagnostics) == len(by_element) == 2, plan.diagnostics
    assert by_element["filter"].path == "payload.operations.filter.params.selection.values.coordinate"
    assert by_element["signal"].path == "payload.views.signal.figure.layers.line.encode.y"
    assert "Test gain" in by_element["filter"].detail
    assert "Speed target" in by_element["signal"].detail
    for problem in plan.diagnostics:
        assert "Reference rollout" in problem.detail
        assert "/v1" not in problem.detail

    write_project(tmp_path / "trial", project)
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(host.root))
    with TestClient(create_app(projects_dir=tmp_path, automatic_run="off")) as client:
        route = "/api/projects/trial"
        revision = client.get(route).json()["revision"]
        response = client.post(f"{route}/authoring/analyze", json={
            "revision": revision, "key": {"variant": "default", "step": "compare", "row": "default"},
        })
    assert response.status_code == 200, response.text
    binding = response.json()["figure_bindings"]["signal"]["/layers/line/encode/y"]
    assert binding == {"kind": "problem", "detail": by_element["signal"].detail}
