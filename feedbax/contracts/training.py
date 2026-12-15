"""Training documents and optimizer settings for registered methods."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from typing import Any

from pydantic import Field, ValidationError, model_validator

from feedbax.contracts.base import StrictModel, ValidationFailure, validation_failures
from feedbax.contracts.identity import read_payload
from feedbax.contracts.model_document import ModelDocument
from feedbax.contracts.objective_document import ObjectiveDocument, StoredObjectiveDocument
from feedbax.contracts.stored_model import ModelParameterModels, StoredModelDocument
from feedbax.contracts.studio_refinements import validate_cross_field_refinements
from feedbax.contracts.task_document import TaskSource, PythonTaskSelection, StoredTaskDocument, TaskDocument
from feedbax.contracts.trial_bindings import selected_signal_id


class UnplacedTrialDocuments(StrictModel):
    """The Model and Task before a producer applies its trial Sets."""

    model: ModelDocument
    task: TaskDocument


class TrialDocuments(StrictModel):
    model: ModelDocument
    task: TaskDocument | None
    objective: ObjectiveDocument
    input_bindings: dict[str, str | None] = Field(default_factory=dict)
    python_task: PythonTaskSelection | None = Field(default=None, exclude_if=lambda value: value is None)
    unplaced: UnplacedTrialDocuments | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="before")
    @classmethod
    def _python_task_without_document(cls, value: Any) -> Any:
        if isinstance(value, dict) and "task" not in value and value.get("python_task") is not None:
            return {"task": None} | value
        return value

    @property
    def task_source(self) -> TaskSource:
        if self.task is not None:
            return self.task
        assert self.python_task is not None
        return self.python_task

    def product_documents(self) -> TrialDocuments:
        """Return the documents of the producer's published model."""
        if self.unplaced is None:
            return self
        model = self.unplaced.model
        port_ids = {port.id for port in model.ports.inputs}
        return self.model_copy(update={
            "model": model, "task": self.unplaced.task, "unplaced": None,
            "input_bindings": {name: signal for name, signal in self.input_bindings.items() if name in port_ids},
        })

    def resolved_signal_bindings(
        self, signal_keys: Collection[str], overrides: Mapping[str, str | None] | None = None,
    ) -> dict[str, str | None]:
        """Record the chosen signal ID at each Model input."""
        bindings = self.input_bindings | overrides if overrides is not None else self.input_bindings
        return bindings | {
            port.id: selected_signal_id(port.id, signal_keys, bindings) for port in self.model.ports.inputs
        }

    def without_task_labels(self) -> TrialDocuments:
        """Use stable Task keys as names while retaining the resolved input choices."""
        if self.task is None:
            return self
        bindings = self.input_bindings
        if self.task.signals:
            signal_keys = {signal.id for signal in self.task.signals}
            bindings = self.resolved_signal_bindings(signal_keys)
            for port in self.model.ports.inputs:
                default = selected_signal_id(port.id, signal_keys, {})
                if bindings[port.id] == default:
                    del bindings[port.id]
        task = self.task.for_execution()
        unplaced = self.unplaced
        if unplaced is not None and (unplaced_task := unplaced.task.for_execution()) is not unplaced.task:
            unplaced = unplaced.model_copy(update={"task": unplaced_task})
        if bindings == self.input_bindings and task is self.task and unplaced is self.unplaced:
            return self
        return self.model_copy(update={"task": task, "input_bindings": bindings, "unplaced": unplaced})

    def bindings_for_same_task(self, task: TaskSource) -> Mapping[str, str | None]:
        """Keep a model producer's input choices when an operation uses its Task."""
        if isinstance(task, PythonTaskSelection):
            return self.input_bindings if task == self.python_task else {}
        original = self.task
        if original is None or original.for_execution() != task.for_execution():
            return {}
        return self.resolved_signal_bindings({signal.id for signal in original.signals})

    @model_validator(mode="after")
    def _one_task(self) -> "TrialDocuments":
        validate_cross_field_refinements("TrialDocuments", self)
        if self.unplaced is not None and self.task is None:
            raise ValueError("Trial Set placement requires a Task document.")
        return self


class TrialSlotsInvalid(ValueError):
    """Train slots that are missing, by role, or whose stored documents fail validation, each at its own location."""

    def __init__(self, missing: tuple[str, ...], failures: tuple[ValidationFailure, ...]):
        self.missing = missing
        self.failures = failures
        from feedbax.contracts.project_resolution import missing_slot_detail

        super().__init__(missing_slot_detail(missing[0]) if missing else failures[0].path() + ": " + failures[0].message)


def lower_stored_trial_documents(
    value: object, *, components: ModelParameterModels | None = None, first: bool = False,
    objective: ObjectiveDocument | None = None,
) -> TrialDocuments:
    """Lower resolved authored Train slots once, before pairing and request encoding."""
    if not isinstance(value, dict):
        raise ValueError("Choose Model, Task and Objective documents for Train.")
    if "unplaced" in value:
        raise ValueError("Unplaced documents are derived from trial Set placements.")
    required = ("model", *(() if value.get("python_task") is not None else ("task",)),
                *(() if objective is not None else ("objective",)))
    missing = tuple(role for role in required if value.get(role) is None)
    failures: list[ValidationFailure] = []

    def stored(role, schema):
        if value.get(role) is None:
            return None
        try:
            return read_payload(schema, value[role])
        except ValidationError as error:
            failures.extend(validation_failures(error, role))
            return None

    model = stored("model", StoredModelDocument)
    task = stored("task", StoredTaskDocument)
    stored_objective = None if objective is not None else stored("objective", StoredObjectiveDocument)
    if missing or failures:
        raise TrialSlotsInvalid(missing, tuple(failures))
    assert model is not None
    return TrialDocuments.model_validate(value | {
        "model": model.lower(components),
        "task": task.lower(first=first) if task is not None else None,
        "objective": objective if objective is not None else stored_objective.lower(first=first),
    })
