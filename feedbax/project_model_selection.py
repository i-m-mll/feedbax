"""Read the Model and Task signals of one selected authored run."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

from pydantic import BaseModel, JsonValue, TypeAdapter, ValidationError

from feedbax.application.task_signals import model_task_signals
from feedbax.contracts.expression_units import canonical_unit
from feedbax.contracts.expression_values import ScopedValue
from feedbax.contracts.model_document import SignalType
from feedbax.contracts.identity import read_payload
from feedbax.contracts.stored_model import StoredModelDocument
from feedbax.contracts.model_edit import ModelProjectionRequest, ModelTaskSignal
from feedbax.contracts.objective_document import StoredObjectiveDocument
from feedbax.planner.project_plan import RunKey, SelectedRunDefinition
from feedbax.contracts.task_document import TaskSource, PythonTaskSelection, StoredTaskDocument

if TYPE_CHECKING:
    from feedbax.project_folder import ProjectFolder


def task_signal(item: ScopedValue) -> ModelTaskSignal:
    type_ = item.type
    unit = canonical_unit(type_.dimensions)
    return ModelTaskSignal(id=item.id, label=item.name, type=SignalType(
        base=type_.base, shape=type_.shape, unit=unit, space=type_.space,
    ))


def selected_model(definition: SelectedRunDefinition, document: str) -> JsonValue:
    managed, prefix = trial_document_slots(definition.payload)
    path = f"payload.{prefix}model"
    if (
        definition.document_ids.get(path) != document
        or definition.document_pointers.get(path)
    ):
        return None
    return managed.get("model")


def trial_document_slots(payload: Mapping) -> tuple[Mapping, str]:
    """Return the authored document slots and their path below a step payload."""
    nested = payload.get("trial_documents")
    return (nested, "trial_documents.") if isinstance(nested, dict) else (payload, "")


_TRIAL_TASK = TypeAdapter(StoredTaskDocument | PythonTaskSelection)


def stored_trial_task_slot(value: object, *, path: str = "task") -> StoredTaskDocument | PythonTaskSelection:
    from feedbax.project_location import ProjectFolderInvalid

    try:
        return _TRIAL_TASK.validate_python(value)
    except ValidationError as error:
        raise ProjectFolderInvalid(f"{path} does not contain a Task or Python task selection.") from error


def trial_task_slot(value: object, *, path: str = "task") -> TaskSource:
    task = stored_trial_task_slot(value, path=path)
    return task.lower() if isinstance(task, StoredTaskDocument) else task


def _trial_document[Document: BaseModel](path: str, value: JsonValue, schema: type[Document]) -> Document:
    from feedbax.project_location import ProjectFolderInvalid

    try:
        return read_payload(schema, value)
    except ValidationError as error:
        raise ProjectFolderInvalid(
            f"{path} does not contain a valid {schema.__name__}."
        ) from error


def selected_model_and_task(
    folders: ProjectFolder, project_id: str, body: ModelProjectionRequest, *, definition: SelectedRunDefinition | None = None,
):
    if body.run is None:
        return None
    if definition is None:
        key = RunKey(body.run.variant, body.run.step, body.run.row)
        plan = folders.read_plan(
            project_id, revision=body.revision, source_runs=(key,), steps={(key.variant, key.step)},
        ).plan
        definition = plan.selected_definitions.get(key)
    if definition is None or (model := selected_model(definition, body.document)) is None:
        return None
    managed, prefix = trial_document_slots(definition.payload)
    if managed.get("python_task") is not None:
        source = _trial_document(f"{prefix}python_task", managed["python_task"], PythonTaskSelection)
    elif managed.get("task") is not None:
        source = trial_task_slot(managed["task"], path=f"{prefix}task")
    else:
        source = None
    objective = managed.get("objective")
    return (
        _trial_document(f"{prefix}model", model, StoredModelDocument).lower(folders.registries.components),
        model_task_signals(source, folders.registries.python_tasks),
        _trial_document(f"{prefix}objective", objective, StoredObjectiveDocument).lower() if objective is not None else None,
        managed.get("input_bindings", {}), source,
    )


def selected_task_signal(folders: ProjectFolder, project_id: str, body: ModelProjectionRequest, signal: str) -> ModelTaskSignal:
    from feedbax.project_location import ProjectFolderInvalid

    selected = selected_model_and_task(folders, project_id, body)
    if selected is None:
        raise ProjectFolderInvalid("The selected run does not use this Model")
    _, task, _, _, _ = selected
    item = next((item for item in task if item.id == signal), None)
    if item is None:
        raise ProjectFolderInvalid("The selected task does not expose this signal")
    return task_signal(item)
