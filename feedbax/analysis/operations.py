"""Typed operation registration within the application registry."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from inspect import Parameter, signature
from typing import TYPE_CHECKING, Annotated, Literal, get_args, get_origin, get_type_hints

from pydantic import BaseModel

from feedbax.contracts.operation import (
    DatasetInputPort, DatasetOutputPort, DatasetPort, JaxOperation, ModelPort, ObjectiveWhen, OperationDefinition,
    OperationInputPort, TaskPort, WholeDimensions,
)
from feedbax.dataset import Dataset
from feedbax.contracts.task_document import TaskDocument
from feedbax.plugins.declarations import (
    CallableDeclaration, DeclarationRegistry, DistributionSource, ResolvedDeclaration, mark_callable,
    validate_declaration_key,
)
from feedbax.component_registry.declarations import settings_schema
from feedbax.tasks.registry import PythonTaskInstance


if TYPE_CHECKING:
    from feedbax.execution.trial_execution import TrialExecution
    from feedbax.execution.trial_resolution import PreparedTrialExecution


@dataclass(frozen=True)
class DatasetOutput:
    name: str
    port: DatasetPort
    label: str = field(kw_only=True)
    carries: str | None = None
    """The input role whose labelled entries the output carries, when roles taken whole carry different ones."""


@dataclass(frozen=True, kw_only=True)
class OperationDeclaration(CallableDeclaration):
    family: Literal["operations"] = "operations"
    numerical: JaxOperation | None = None


def operation(
    *,
    settings: type[BaseModel],
    key: str | None = None,
    label: str | None = None,
    renamed_from: tuple[str, ...] = (),
    numerical: JaxOperation | None = None,
):
    """Declare a dataset-producing function for discovery by the package scanner."""
    declaration = OperationDeclaration(
        key=key, label=label, settings_model=settings,
        renamed_from=renamed_from, numerical=numerical,
    )
    return lambda function: mark_callable(function, declaration)


@dataclass(frozen=True)
class RegisteredOperation:
    parameter_model: type[BaseModel]
    definition: OperationDefinition
    task_parameters: type[BaseModel] | None
    prepared_task: tuple[str, type[TrialExecution] | type[PreparedTrialExecution]] | None = None


def _port_annotation(annotation: object) -> tuple[object, object]:
    if get_origin(annotation) is Annotated and len(parts := get_args(annotation)) == 2:
        return parts[0], parts[1]
    raise TypeError("expected a type annotation with operation port metadata")


def _input_port(value_type: object, metadata: object) -> tuple[OperationInputPort, type[BaseModel] | None]:
    if value_type is Dataset:
        if not isinstance(metadata, DatasetInputPort):
            raise TypeError("a Dataset input must declare a labeled DatasetInputPort")
        return metadata, None
    if isinstance(metadata, ModelPort):
        from feedbax.runtime.graph import Graph

        if value_type is Graph:
            return metadata, None
        raise TypeError("a model input must take a Feedbax Graph")
    if isinstance(metadata, TaskPort):
        from feedbax.execution.trial_execution import TrialExecution

        from feedbax.execution.trial_resolution import PreparedTrialExecution

        if metadata.task_key is None and value_type in (TaskDocument, TrialExecution, PreparedTrialExecution):
            return metadata, None
        if metadata.task_key is not None and get_origin(value_type) is PythonTaskInstance:
            validate_declaration_key(metadata.task_key)
            (settings,) = get_args(value_type)
            if isinstance(settings, type) and issubclass(settings, BaseModel):
                return metadata, settings
        raise TypeError("a task input must take a TaskDocument, TrialExecution, PreparedTrialExecution, or declared PythonTaskInstance")
    raise TypeError("expected a Dataset, ModelPort, or TaskPort annotation")


class OperationRegistry:
    """Namespaced pure functions and their one authoring projection."""

    def __init__(self) -> None:
        self._entries = DeclarationRegistry[RegisteredOperation]("operation")

    def register_declaration(
        self, function: Callable[..., Dataset], declaration: OperationDeclaration, *,
        key: str, source: DistributionSource,
    ) -> None:
        self._entries.require_mutable()
        annotations = get_type_hints(function, include_extras=True)
        parameters = signature(function).parameters
        model = declaration.settings_model
        if "params" not in parameters or annotations.get("params") is not model:
            raise TypeError("operation params annotation must match its declared settings model")
        inputs = {}
        task_parameters = None
        prepared_task = None
        for name, parameter in parameters.items():
            if (
                parameter.kind not in (Parameter.POSITIONAL_OR_KEYWORD, Parameter.KEYWORD_ONLY)
                or parameter.default is not Parameter.empty
            ):
                raise TypeError("operation arguments must be required and callable by name")
            if name != "params":
                value_type, metadata = _port_annotation(annotations.get(name))
                port, settings = _input_port(value_type, metadata)
                inputs[name] = port
                if settings is not None:
                    task_parameters = settings
                if isinstance(port, TaskPort):
                    from feedbax.execution.trial_execution import TrialExecution
                    from feedbax.execution.trial_resolution import PreparedTrialExecution
                    if value_type is TrialExecution or value_type is PreparedTrialExecution:
                        prepared_task = name, value_type
                    if port.objective is not None and value_type is not PreparedTrialExecution:
                        raise TypeError("an Objective requires a prepared Task")
                    if isinstance(port.objective, ObjectiveWhen) and port.objective.parameter not in model.model_fields:
                        raise TypeError(f"Objective requirement names unknown parameter {port.objective.parameter!r}")
        if not inputs:
            raise TypeError("operation requires a named input")
        if sum(isinstance(port, ModelPort) for port in inputs.values()) > 1:
            raise TypeError("operation accepts at most one model input")
        if sum(isinstance(port, TaskPort) for port in inputs.values()) > 1:
            raise TypeError("operation accepts at most one task input")
        if "objective" in inputs and any(
            isinstance(port, TaskPort) and port.objective is not None for port in inputs.values()
        ):
            raise TypeError("the Objective reaches an operation through its prepared Task")
        if prepared_task is not None and not any(isinstance(port, ModelPort) for port in inputs.values()):
            raise TypeError("a prepared Task input requires a model input")
        if declaration.numerical is None and any(isinstance(port, ModelPort) for port in inputs.values()):
            raise TypeError("a model-consuming operation requires a numerical worker declaration")
        value_type, output = _port_annotation(annotations.get("return"))
        if value_type is not Dataset or not isinstance(output, DatasetOutput):
            raise TypeError("expected a Dataset return annotation with DatasetOutput metadata")
        for port in inputs.values():
            if isinstance(port, DatasetInputPort):
                if missing := port.selected_variables.keys() - model.model_fields.keys():
                    raise TypeError(f"dataset selectors are missing from params: {sorted(missing)}")
                if isinstance(port.takes, WholeDimensions) and port.takes.parameter not in model.model_fields:
                    raise TypeError(f"dimensions parameter {port.takes.parameter!r} is missing from params")
        if output.carries is not None and not isinstance(inputs.get(output.carries), DatasetInputPort):
            raise TypeError(f"output carries {output.carries!r}, which is not a dataset input")
        schema = settings_schema(model)
        definition = OperationDefinition(
            key=key,
            owner=source.distribution,
            owner_version=source.version,
            renamed_from=declaration.renamed_from,
            label=declaration.label or function.__name__,
            description=function.__doc__ or "",
            param_schema=list(schema.param_schema),
            parameter_json_schema=schema.parameter_json_schema,
            static_parameters=schema.static_parameters,
            inputs=inputs,
            outputs={output.name: DatasetOutputPort(
                **output.port.model_dump(include=set(DatasetPort.model_fields)),
                label=output.label, carries=output.carries,
            )},
            numerical=declaration.numerical,
        )
        self._entries.add(
            key, source, function, RegisteredOperation(model, definition, task_parameters, prepared_task),
            renamed_from=declaration.renamed_from,
        )

    def keys(self) -> tuple[str, ...]:
        return self._entries.keys()

    def resolve(self, key: str) -> ResolvedDeclaration[RegisteredOperation]:
        entry = self._entries.resolve(key)
        return replace(entry, value=replace(entry.value, definition=entry.value.definition.model_copy(deep=True)))

    def definitions(self) -> tuple[OperationDefinition, ...]:
        return tuple(self.resolve(key).value.definition for key in self.keys())

    def seal(self) -> None:
        self._entries.seal()
