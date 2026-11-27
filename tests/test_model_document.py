"""The stored model and address contracts through the shared project format."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from feedbax.contracts.model_address import ModelAddress
from feedbax.contracts.model_document import ModelDocument
from feedbax.contracts.project import RootDocument, Project
from feedbax.application.project_writer import dump_text_project
from feedbax.contracts.project_io import ProjectConfiguration, load_text_project
from feedbax.contracts.stored_model import STORED_MODEL_DOCUMENT_SCHEMA_ID, StoredModelDocument


def _leaf(name: str = "Gain") -> dict:
    return {"kind": "leaf", "name": name, "type": "feedbax.Scale", "fields": {"scale": 2.0}}


def _three_levels() -> dict:
    interior = {"components": {"same": _leaf()}}
    for label in ("inner", "outer"):
        interior = {"components": {
            "same": _leaf(),
            label: {
                "kind": "composite", "name": label,
                "ports": {"outputs": [{"id": "out", "name": "nested", "type": {}}]},
                "interior": interior,
            },
        }}
    return {
        "step_seconds": 0.02,
        "ports": {"inputs": [{"id": "root-in", "name": "task", "type": {}}]},
        "interior": interior,
    }


def test_text_project_preserves_one_recursive_model(tmp_path: Path) -> None:
    payload = StoredModelDocument.from_lowered(ModelDocument.model_validate(_three_levels())).model_dump(
        mode="json", exclude_defaults=True,
    )
    document = RootDocument(label="Document", schema=STORED_MODEL_DOCUMENT_SCHEMA_ID, payload=payload)
    project = Project(documents={"model": document})
    for name, data in dump_text_project(project, ProjectConfiguration(project="model", store="store")).items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    assert load_text_project(tmp_path).project.documents["model"].payload == payload
    del payload["interior"]["components"]["outer"]["interior"]
    with pytest.raises(ValidationError, match="interior"):
        RootDocument(label="Document", schema=STORED_MODEL_DOCUMENT_SCHEMA_ID, payload=payload)


def test_physical_ports_and_connections_are_confined_to_physical_interiors() -> None:
    payload = _three_levels()
    physical = {"id": "flange", "name": "Flange", "type": "translational"}
    outer = payload["interior"]["components"]["outer"]
    outer["ports"]["physical"] = [physical]
    with pytest.raises(ValidationError, match="require an Equations or Mechanics interior"):
        ModelDocument.model_validate(payload)

    outer["interior"] = {"physical_domain": "translational", "connections": {
        "link": {"a": {"owner": "boundary", "port": "flange"},
                 "b": {"owner": "component", "component": "mass", "port": "flange"}},
    }}
    model = ModelDocument.model_validate(payload)
    assert model.interior.components["outer"].interior.kind == "equations"
    payload["interior"]["connections"] = outer["interior"]["connections"]
    with pytest.raises(ValidationError, match="connections"):
        ModelDocument.model_validate(payload)


def test_scientific_projection_preserves_declared_meaning_on_rename() -> None:
    payload = _three_levels()
    outer = payload["interior"]["components"]["outer"]
    inner_leaf = outer["interior"]["components"]["inner"]["interior"]["components"]["same"]
    inner_leaf["fields"]["name"] = "scientific"
    original = ModelDocument.model_validate(payload).scientific_projection()
    outer["name"] = "Renamed"
    outer["ports"]["outputs"][0]["name"] = "renamed"
    inner_leaf["name"] = "Same"
    assert ModelDocument.model_validate(payload).scientific_projection() == original
    inner_leaf["fields"]["name"] = "new"
    assert ModelDocument.model_validate(payload).scientific_projection() != original

    payload = _three_levels()
    payload["ports"]["inputs"][0]["name"] = "other task signal"
    assert ModelDocument.model_validate(payload).scientific_projection() != original


def test_model_address_canonical_text_distinguishes_a_port_and_field_path() -> None:
    address = ModelAddress.model_validate({
        "composites": ["outer", "inner"],
        "element": {
            "kind": "field",
            "parent": {"kind": "port", "end": {
                "owner": "component", "component": "same", "port": "value", "direction": "input",
            }},
            "path": ["fields", "array/length", 0],
        },
    })
    assert address.to_text() == (
        '{"composites":["outer","inner"],"element":{"kind":"field",'
        '"parent":{"end":{"component":"same","direction":"input","owner":"component",'
        '"port":"value"},"kind":"port"},"path":["fields","array/length",0]}}'
    )
    assert ModelAddress.from_text(address.to_text()) == address
    with pytest.raises(ValueError, match="canonical JSON"):
        ModelAddress.from_text(address.to_text() + " ")
    with pytest.raises(ValidationError, match="path"):
        ModelAddress.from_text(address.to_text().replace(",0]", ",true]"))
    with pytest.raises(ValidationError, match="document"):
        ModelAddress.from_text(address.to_text().replace(',"element"', ',"document":"model","element"'))


@pytest.mark.parametrize("x64", [False, True])
def test_saved_numeric_constant_uses_model_precision(tmp_path: Path, x64: bool) -> None:
    import jax
    import numpy as np

    from feedbax.application.composition import load_application
    from feedbax.contracts.task_document import StoredTaskDocument
    from feedbax.execution.trial_resolution import PreparedTrialExecution, compile_trial_execution

    # An integral spelling is what the canonical writer emits for a real unit.
    # The explicitly typed integer and the boolean must still reach consumers as such.
    fields = {"unit": {"value": [1.0]}, "count": {"value": [2], "dtype": "int32"}, "flag": {"value": [True]}}
    model = StoredModelDocument.model_validate({
        "step_seconds": "0.01 s",
        "ports": {"outputs": {key: {"label": key, "type": {}} for key in fields}},
        "interior": {
            "components": {
                key: {"kind": "leaf", "label": key, "type": "feedbax.Constant", "fields": value}
                for key, value in fields.items()
            },
            "wires": {f"wire-{key}": {
                "source": {"owner": "component", "component": key, "port": "output"},
                "target": {"owner": "outputs", "port": key},
            } for key in fields},
        },
    })
    project = Project(documents={"sources": RootDocument(
        schema=STORED_MODEL_DOCUMENT_SCHEMA_ID, label="Sources", payload=model.model_dump(mode="json"),
    )}, steps={})
    configuration = ProjectConfiguration(project="sources", store="results")
    for name, content in dump_text_project(project, configuration).items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    bundle = load_application().bundle
    saved = load_text_project(tmp_path).project.documents["sources"]
    model = StoredModelDocument.model_validate(saved.payload).lower(bundle.components)
    task = StoredTaskDocument.model_validate({
        "id": "sample", "variables": {}, "signals": {},
        "epochs": {"sample": {"label": "Sample", "end": {"kind": "length", "length": "1 st"}}},
    }).lower()
    with jax.enable_x64(x64):
        prepared = compile_trial_execution(
            model, task, bundle.components, bundle.expression_functions, python_tasks=bundle.python_tasks,
        )
        assert isinstance(prepared, PreparedTrialExecution), prepared
        graph = prepared.executable.graph
        key = jax.random.key(0)
        result, _, _ = graph.rollout_with_trace({}, graph.init_state(key=key), key=key, n_steps=1, trace=())
    expected = {"unit": (1, np.float64 if x64 else np.float32), "count": (2, np.int32), "flag": (True, np.bool_)}
    for name, (value, dtype) in expected.items():
        assert result[name].dtype == np.dtype(dtype)
        np.testing.assert_array_equal(result[name], [[value]])
