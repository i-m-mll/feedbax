"""Builders shared by the tests of document train pair."""

import pytest

from feedbax.contracts.expression_registry import FunctionRegistry
from feedbax.contracts.model_document import ModelDocument
from feedbax.contracts.objective_document import (
    STORED_OBJECTIVE_DOCUMENT_SCHEMA_ID,
    ObjectiveDocument,
    ObjectiveTerm,
    StoredObjectiveDocument,
)
from feedbax.contracts.stored_model import STORED_MODEL_DOCUMENT_SCHEMA_ID, authored_model_payload
from feedbax.contracts.task_document import STORED_TASK_DOCUMENT_SCHEMA_ID, StoredTaskDocument
from feedbax.contracts.window import Window, WindowEpoch
from feedbax.expression_builtins import register_builtins
from tests.support.document_task_parity import example, expression, model_payload, pair_model
from tests.support.managed_train_fixture import managed_evaluation_step


def authored_documents():
    functions = FunctionRegistry()
    register_builtins(functions)
    functions.seal()
    model = ModelDocument.model_validate(model_payload())
    interface, _ = pair_model()
    task, _ = example("delayed", functions, interface=interface, reference_validation=True)
    task = task.model_copy(update={"id": "delayed-reaches"})
    (command,) = interface.outputs
    objective = ObjectiveDocument(
        id="movement-effort",
        terms=(
            ObjectiveTerm(
                id="effort", measure=expression("sqnorm(command)", (command,)), window=Window(spans=(WindowEpoch(kind="epoch", epoch="move"),))
            ),
        ),
    )
    return functions, model, task, objective


@pytest.fixture
def authored():
    return authored_documents()


def two_optimizer_rates(raw):
    path = "settings.optimizer.learning_rate.value"
    raw["steps"]["train"]["sweep"] = {"axes": {"rate": {"values": {
        name: {"patches": {path: {"value": value}}}
        for name, value in (("low", 0.001), ("high", 0.01))
    }}}}


def document_project(authored, *, evaluation=False):
    _, model, task, objective = authored
    raw = {
        "documents": {
            "reach-model": {
                "label": "Reach model", "schema": STORED_MODEL_DOCUMENT_SCHEMA_ID, "payload": authored_model_payload(model),
            },
            "task": {
                "label": "Task", "schema": STORED_TASK_DOCUMENT_SCHEMA_ID,
                "payload": StoredTaskDocument.from_lowered(task).model_dump(mode="json"),
            },
            "objective": {
                "label": "Objective",
                "schema": STORED_OBJECTIVE_DOCUMENT_SCHEMA_ID,
                "payload": StoredObjectiveDocument.from_lowered(objective).model_dump(mode="json"),
            },
        },
        "steps": {
            "train": {"label": "Train", "kind": "train", "base": {"inline": {
                "trial_documents": {
                    "model": {"document": "reach-model"},
                    "task": {"document": "task"},
                    "objective": {"document": "objective"},
                    "input_bindings": {"task-input": "target_pos"},
                },
                "training_config": {"n_batches": 2, "batch_size": 4},
                "method": "feedbax.supervised_gradient",
                "settings": {"optimizer": {"type": "adam", "learning_rate": {"type": "constant_schedule", "value": 0.001}}},
            }}},
        },
    }
    if evaluation:
        raw["steps"]["baseline"] = managed_evaluation_step("train")
    return raw
