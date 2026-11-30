"""Exercise the installed examples through ordinary project and training entry points."""

import json
from math import isfinite
from pathlib import Path

import equinox as eqx
import jax.random as jr
import numpy as np
import pytest

from feedbax.execution.trial_resolution import PreparedTrialExecution, compile_trial_execution
from feedbax.contracts.dataset_readers import OmittedDatasetField
from feedbax.contracts.project_sweep import SweepInputMember
from feedbax.contracts.table_document import TableDocument
from feedbax.dataset import Dataset, Variable
from feedbax.dataset_sweep import stack_dataset_members
from feedbax.contracts.stored_model import STORED_MODEL_DOCUMENT_SCHEMA_ID
from feedbax.contracts.objective_document import STORED_OBJECTIVE_DOCUMENT_SCHEMA_ID
from feedbax.contracts.project import Project, RootDocument
from feedbax.planner.project_plan import ElementKey, RunKey, compile_project
from feedbax.contracts.request_identity import decode_request
from feedbax.contracts.request_specs import DocumentTrainingRequestSpec
from feedbax.contracts.task_document import STORED_TASK_DOCUMENT_SCHEMA_ID
from feedbax.contracts.train_settings import normalize_train_method
from feedbax.examples import load_shipped_projects
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.model_tree import MODEL_CHECKPOINT_STORE
from feedbax.application.bundle import new_application_registry_bundle
from feedbax.runtime._graph_key_schedule import model_initialization_key
from feedbax.tasks.document import TaskParameters
from feedbax.training.method_runtime import TrainingLoop, initialize_method, replica_value
from feedbax.host.method_checkpoint import validate_method_extra
from feedbax.host.model_checkpoint import SemanticModelSlot, SemanticModelWriter


_VALIDATION_COUNTS = {"simple-reaches": 28, "delayed-reaches": 28, "stabilization": 4}
_REACH_TERMS = {"effector_position", "effector_final_velocity", "nn_hidden", "nn_output"}
_POINT_MASS_REFERENCE = Path(__file__).parent / "fixtures" / "point_mass_one_update.npz"


def test_studio_can_author_the_generated_blank_documents():
    source = Path(__file__).resolve().parents[1] / "web/src/generated/studioContracts.ts"
    generated = source.read_text()
    for name, schema in (
        ("blankStoredModel", STORED_MODEL_DOCUMENT_SCHEMA_ID),
        ("blankStoredTask", STORED_TASK_DOCUMENT_SCHEMA_ID),
        ("blankStoredObjective", STORED_OBJECTIVE_DOCUMENT_SCHEMA_ID),
    ):
        data = generated.split(f"export const {name} = ", 1)[1]
        payload, _ = json.JSONDecoder().raw_decode(data)
        RootDocument(schema=schema, label="Blank", payload=payload)


def test_shipped_trial_documents_have_unique_keys_and_catalog_labels():
    projects = load_shipped_projects()
    assert {"point-mass-reaching", "point-mass-set-campaign"} <= projects.keys()
    seen: dict[tuple[str, str], str] = {}
    labels: dict[tuple[str, str], tuple[str, str]] = {}
    for folder, project in projects.items():
        for name, document in project.documents.items():
            entry = document.schema_id, name
            assert entry not in seen, (entry, seen[entry], folder)
            seen[entry] = folder
            label = document.schema_id, document.label
            assert label not in labels, (label, labels[label], (folder, name))
            labels[label] = (folder, name)
            if folder == "point-mass-set-campaign":
                assert document.label != name

    assert seen[STORED_MODEL_DOCUMENT_SCHEMA_ID, "point-mass"] == "point-mass-reaching"
    for name in _VALIDATION_COUNTS:
        assert seen[STORED_TASK_DOCUMENT_SCHEMA_ID, f"{name}-task"] == "point-mass-reaching"
        assert seen[STORED_OBJECTIVE_DOCUMENT_SCHEMA_ID, f"{name}-objective"] == "point-mass-reaching"


def test_shipped_trial_examples_plan_train_and_score_validation(tmp_path):
    project = load_shipped_projects()["point-mass-reaching"]
    registries = new_application_registry_bundle()
    plan = compile_project(
        project, components=registries.components, functions=registries.expression_functions,
        python_tasks=registries.python_tasks, training_methods=registries.training_methods,
        synthesis_methods=registries.synthesis_methods,
    )
    assert not plan.diagnostics, plan.diagnostics
    train = [run for run in plan.runs if run.kind == "train"]
    assert {run.key.step for run in train} == _VALIDATION_COUNTS.keys()

    for run in train:
        name = run.key.step
        assert run.admission_problem is None, run.admission_problem
        request = decode_request(plan.requests[run.request_id], plan.documents.__getitem__).spec
        assert isinstance(request, DocumentTrainingRequestSpec)
        documents = request.trial_documents
        assert documents.task.id == documents.objective.id == name
        normalized, method, settings = normalize_train_method(request, registries.training_methods)
        seed = normalized.seed or 0
        paired = compile_trial_execution(
            documents.model, documents.task_source,
            registries.components, registries.expression_functions, python_tasks=registries.python_tasks,
            objective=documents.objective, input_bindings=documents.input_bindings,
            initialization_key=model_initialization_key(seed),
        )
        assert isinstance(paired, PreparedTrialExecution), paired
        assert paired.objective is not None
        initial_model = paired.executable.graph
        ids = ("0",)
        state = initialize_method(method, settings, models=(initial_model,), seed=seed, replica_ids=ids)
        validate_method_extra(state.extra, replicas=len(ids))
        loop = TrainingLoop(
            method, settings, execution=paired.execution, objective=paired.objective,
            batch_size=request.training_config.batch_size, seed=seed, replica_ids=ids,
        )
        completed = 0
        if name == "simple-reaches":
            first = loop.run_block(state, completed=0, count=1)
            first_validation = paired.execution.validation(
                replica_value(first.state.model, 0), paired.objective, TaskParameters(), key=jr.key(27),
            )
            paths = paired.signal_scope.paths
            values = {paths[address]: array for address, array in first_validation.retained.items()}
            # Same seed and task on the pre-reseed graph with separate position and velocity outputs.
            with np.load(_POINT_MASS_REFERENCE, allow_pickle=False) as reference:
                np.testing.assert_allclose(values["effector", "pos"], reference["hand"], rtol=2e-6, atol=2e-7)
                np.testing.assert_allclose(values["effector", "vel"], reference["velocity"], rtol=2e-6, atol=2e-7)
            state, completed = first.state, first.completed
        trained = loop.run_block(state, completed=completed, count=request.target_total - completed)
        assert trained.completed == request.target_total == 2
        assert np.isfinite(trained.metrics["train_loss"]).all()
        grad_norm = trained.metrics["grad_norm"]
        assert np.isfinite(grad_norm).all() and (grad_norm > 0).all()
        model = replica_value(trained.state.model, 0)
        assert not eqx.tree_equal(initial_model, model)

        writer = SemanticModelWriter.for_graph(paired.executable.resolved.graph, None, registries.components)
        assert writer is not None
        transaction = tmp_path / name
        retained = writer.publish(transaction, (model,), templates=(initial_model,), replica_ids=ids)
        provider = ImmutableArtifactBlobProvider(transaction / MODEL_CHECKPOINT_STORE)
        slot = SemanticModelSlot.open_store(provider, retained.tree, retained.encoding, components=registries.components)
        restored = slot.restore(initial_model)
        assert eqx.tree_equal(restored, model)

        result = paired.execution.validation(
            restored, paired.objective, TaskParameters(), key=jr.key(27),
        )
        expected_terms = _REACH_TERMS | (
            {"effector_fixation"} if name == "delayed-reaches" else set()
        )
        assert result.objective.terms.keys() == expected_terms
        assert all(
            int(term.covered) == _VALIDATION_COUNTS[name] for term in result.objective.terms.values()
        )
        assert isfinite(float(result.objective.loss))

        paths = paired.signal_scope.paths
        retained = {paths[address]: value for address, value in result.retained.items()}
        assert retained.keys() == {("effector", "pos"), ("effector", "vel"), ("command",), ("activity",)}
        np.testing.assert_array_equal(retained["effector", "pos"][:, 0], result.trials.variables["start"])
        if name == "delayed-reaches":
            np.testing.assert_allclose(
                result.trials.variables["target"][np.array([0, 2, 6, 7, 14, 21])],
                [[.4, -.05], [-.21126046, .43746396], [.2117449, -.44091574], [.7, -.05], [.4, .2], [.7, .2]],
                rtol=0, atol=1e-6,
            )


def test_each_reader_of_an_omitted_set_signal_gets_a_problem_at_every_use():
    data = load_shipped_projects()["point-mass-set-campaign"].model_dump(mode="json", by_alias=True, exclude_unset=True)
    del data["steps"]["kick-analysis"]["inputs"]["states"]["where"]
    drift = data["documents"]["command-kicks"]["payload"]["entries"]["drift"]
    drift["label"] = "Constant drift test"
    drift["task_variables"]["bias"]["label"] = "Drift signal test"
    registries = new_application_registry_bundle()

    def campaign():
        return compile_project(
            Project.model_validate(data), components=registries.components, functions=registries.expression_functions,
            python_tasks=registries.python_tasks, training_methods=registries.training_methods,
            operations=registries.operations,
        )

    original = campaign()
    assert not original.diagnostics
    producer = next(run for run in original.runs if run.key.step == "kick-check" and run.axis_keys["kick"] == "drift")
    (field,) = (
        name for name, descriptor in producer.dataset_port.variables.items()
        if descriptor.label == "Drift signal test" and name.startswith("/v1/task/output/")
    )
    analysis = data["documents"]["kick-analysis"]["payload"]
    analysis["operations"]["drift-only"] = analysis["operations"]["aligned"] | {
        "label": "Uses the drift signal", "params": analysis["operations"]["aligned"]["params"] | {"velocity": field, "target": field},
    }
    analysis["views"]["drift-trace"] = {
        "label": "Drift trace",
        "inputs": {"states": {"input": "states"}},
        "figure": {
            "data": ["states"], "layout": {"panel": {"row": 1, "col": 1}},
            "layers": {"drift": {"mark": "line", "role": "states", "panel": "panel", "group": [field],
                                "encode": {"x": "transition_start", "y": field}}},
        },
    }
    analysis["views"]["drift-table"] = {
        "label": "Drift table",
        "inputs": {"states": {"input": "states"}},
        "table": {"rows": ["trial"], "columns": [{"value": field}, {"value": field, "format": ".2g"}]},
    }
    analysis["views"]["variable-trace"] = analysis["views"]["drift-trace"] | {
        "label": "Reads the drift variable",
        "figure": {
            "data": ["states"], "layout": {"panel": {"row": 1, "col": 1}},
            "layers": {"bias": {"mark": "line", "role": "states", "panel": "panel",
                               "encode": {"x": "transition_start", "y": "/v1/task/variable/bias"}}},
        },
    }

    broken = campaign()

    assert sorted(problem.path for problem in broken.diagnostics) == [
        "payload.operations.drift-only.params.target",
        "payload.operations.drift-only.params.velocity",
        "payload.views.drift-table.table.columns.0.value",
        "payload.views.drift-table.table.columns.1.value",
        "payload.views.drift-trace.figure.layers.drift.encode.y",
        "payload.views.drift-trace.figure.layers.drift.group.0",
        "payload.views.variable-trace.figure.layers.bias.encode.y",
    ]
    for problem in broken.diagnostics:
        assert "Drift signal test" in problem.detail
        assert all(label in problem.detail for label in (
            "Command pulse x Minus", "Command pulse x Plus", "Command pulse y Minus", "Command pulse y Plus",
        ))
        assert "Constant drift test" not in problem.detail
        assert "kick=" not in problem.detail and field.rsplit("/", 1)[-1] not in problem.detail


def test_plan_and_the_worker_name_a_differently_labelled_signal_alike():
    """A label taken from one row would misname the signal that the other rows' Task documents label."""
    data = load_shipped_projects()["point-mass-set-campaign"].model_dump(mode="json", by_alias=True, exclude_unset=True)
    del data["steps"]["kick-analysis"]["inputs"]["states"]["where"]
    entries = data["documents"]["command-kicks"]["payload"]["entries"]
    entries["drift"]["task_variables"]["bias"]["label"] = "Drift test signal"
    pulse = entries["pulse"]
    ((_, attachment),) = pulse["differences"].items()
    pulse["differences"] = {"/interior/wires/drive/attachments/bias-pulse": attachment}
    attachment["value"]["operands"]["value"]["variable"] = "bias"
    pulse["task_variables"] = {"bias": pulse["task_variables"]["kick"] | {"label": "Pulse test signal"}}
    joined = "Drift test signal / Pulse test signal"
    registries = new_application_registry_bundle()
    analysis = RunKey("default", "kick-analysis", "default")

    def campaign():
        return compile_project(
            Project.model_validate(data), components=registries.components, functions=registries.expression_functions,
            python_tasks=registries.python_tasks, training_methods=registries.training_methods,
            operations=registries.operations,
        )

    plan = campaign()
    assert not plan.diagnostics, plan.diagnostics
    variables = plan.row(analysis).dataset_inputs["states"].variables
    (field,) = (
        name for name, descriptor in variables.items()
        if descriptor.label == joined and name.startswith("/v1/task/output/")
    )

    entries["still"] = {"label": "Still test row"}
    table = {"rows": ["trial"], "columns": [{"value": field}]}
    data["documents"]["kick-analysis"]["payload"]["views"]["signal"] = {
        "label": "Signal", "inputs": {"states": {"input": "states"}}, "table": table,
    }
    broken = campaign()
    (problem,) = broken.diagnostics
    assert f"“{joined}”" in problem.detail and "Still test row" in problem.detail

    element = broken.elements[ElementKey(analysis, "aligned")]
    members = [
        (SweepInputMember(binding.member.key), Dataset.from_arrays(
            {"shared": Variable(np.zeros(1), ("trial",))}
            | ({field: Variable(np.zeros(1), ("trial",))} if "still" not in binding.member.key else {}),
        ))
        for binding in element.inputs["states"]
    ]
    reader = TableDocument(dataset="states", **table)
    with pytest.raises(OmittedDatasetField) as refused:
        stack_dataset_members(members, read=(reader, "states", element.input_names["states"]))
    assert str(refused.value) == problem.detail


def test_shipped_kick_report_binds_one_table_to_the_four_command_pulses():
    project = load_shipped_projects()["point-mass-set-campaign"]
    registries = new_application_registry_bundle()

    def compile_campaign():
        return compile_project(
            project, components=registries.components, functions=registries.expression_functions,
            python_tasks=registries.python_tasks, training_methods=registries.training_methods,
            operations=registries.operations,
        )

    plan = compile_campaign()
    assert not plan.diagnostics, plan.diagnostics
    assert all(run.admission_problem is None for run in plan.runs)
    kicks = [run for run in plan.runs if run.key.step == "kick-check"]
    kick_ids = ["drift", "pulse-x-minus", "pulse-x-plus", "pulse-y-minus", "pulse-y-plus"]
    assert [run.axis_keys["kick"] for run in kicks] == kick_ids

    analysis = RunKey("default", "kick-analysis", "default")
    table = plan.elements[ElementKey(analysis, "peak-by-kick")]
    request = decode_request(plan.requests[table.request_id], plan.documents.__getitem__)
    assert request.spec.document.rows == ("kick", "condition")
    pulse_ids = kick_ids[1:]
    assert list(request.spec.names["kick"]) == pulse_ids
    operations = [plan.elements[ElementKey(analysis, name)] for name in ("aligned", "peaks", "summary")]
    assert [binding.member.reference.request_id for binding in operations[0].inputs["states"]] == [
        run.request_id for run in kicks if run.axis_keys["kick"] in pulse_ids
    ]
    assert operations[1].inputs["dataset"][0].member.reference.request_id == operations[0].request_id
    assert operations[2].inputs["dataset"][0].member.reference.request_id == operations[1].request_id
    assert table.inputs["summary"][0].member.reference.request_id == operations[2].request_id
    (report,) = (run for run in plan.runs if run.key.step == "kick-report")
    assert report.inputs["peaks"].member.reference.request_id == table.request_id
    assert report.inputs["peaks"].member.reference.role == "table"

    authored_table = project.documents["kick-analysis"].payload["views"]["peak-by-kick"]["table"]
    authored_table["rows"] = ["condition"]
    authored_table["columns"] = [column for column in authored_table["columns"] if column["value"] != "kick"]
    refused = compile_campaign()
    problem = next(problem for problem in refused.diagnostics if problem.element == table.key.name)
    assert problem.path == "payload.views.peak-by-kick.table.columns.0.value"
    assert table.key not in refused.elements
