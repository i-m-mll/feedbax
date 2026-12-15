"""Registry for objective-free Python tasks available to managed requests."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

from pydantic import BaseModel, ValidationError

from feedbax._frozen_json import thaw_json
from feedbax.contracts.base import validation_failures
from feedbax.contracts.expression_values import Problem, ProblemCode, Site, ValueType
from feedbax.contracts.task_document import PythonTaskSelection
from feedbax.plugins.declarations import (
    CallableDeclaration, DeclarationRegistry, DistributionSource, missing_declaration,
)

if TYPE_CHECKING:
    from feedbax.compiler.model_document import ResolvedModelInterface
    from feedbax.contracts.expression_registry import FunctionRegistry
    from feedbax.tasks.document import TrialSource


@dataclass(frozen=True)
class PythonTaskTemplate:
    signals: Mapping[str, ValueType]
    prepare: Callable[[ResolvedModelInterface, FunctionRegistry], TrialSource | tuple[Problem, ...]]
    condition_ids: tuple[str, ...] = ()


class PythonTask[Settings: BaseModel](ABC):
    """Defines the trial interface and preparation for a task authored in Python."""

    key: ClassVar[str | None] = None
    label: ClassVar[str | None] = None
    settings_model: type[Settings]
    renamed_from: ClassVar[tuple[str, ...]] = ()
    parameter_sites: ClassVar[Mapping[str, Site]] = {}

    @staticmethod
    @abstractmethod
    def template(settings: Settings) -> PythonTaskTemplate: ...


@dataclass(frozen=True)
class PythonTaskDefinition[Settings: BaseModel]:
    key: str
    label: str
    parameters: type[Settings]
    template: Callable[[Settings], PythonTaskTemplate]
    parameter_sites: Mapping[str, Site]
    source: DistributionSource
    renamed_from: tuple[str, ...]


@dataclass(frozen=True)
class PythonTaskInstance[Parameters: BaseModel]:
    definition: PythonTaskDefinition[Parameters]
    parameters: Parameters

    def selection(self) -> PythonTaskSelection:
        return PythonTaskSelection(type=self.definition.key, params=self.parameters.model_dump(mode="json"))

    def template(self) -> PythonTaskTemplate:
        return self.definition.template(self.parameters)


PythonTaskRegistry = DeclarationRegistry[PythonTaskDefinition[Any]]


def register_python_task[Settings: BaseModel](
    registry: PythonTaskRegistry, task: type[PythonTask[Settings]], *, key: str, source: DistributionSource,
) -> None:
    registry.require_mutable()
    metadata = vars(task)
    declaration = CallableDeclaration(
        key=key, label=metadata.get("label"), settings_model=task.settings_model,
        renamed_from=metadata.get("renamed_from", ()),
    )
    entry = PythonTaskDefinition(
        key=key,
        label=declaration.label or task.__name__,
        parameters=task.settings_model,
        template=task.template,
        parameter_sites=dict(task.parameter_sites),
        source=source,
        renamed_from=declaration.renamed_from,
    )
    registry.add(key, source, task, entry, renamed_from=entry.renamed_from)


def resolve_python_task_instance(
    selection: PythonTaskSelection, registry: PythonTaskRegistry,
) -> PythonTaskInstance[BaseModel] | tuple[Problem, ...]:
    definition = registry.get(selection.type)
    if definition is None:
        return (Problem(code=ProblemCode.UNKNOWN_NAME, path=("python_task", "type"),
                        reason=missing_declaration("Python task", selection.type)),)
    try:
        parameters = definition.parameters.model_validate(thaw_json(selection.params))
    except ValidationError as error:
        return tuple(Problem(code=ProblemCode.TYPE_MISMATCH,
                             path=failure.loc, reason=failure.message)
                     for failure in validation_failures(error, "python_task", "params"))
    return PythonTaskInstance(definition, parameters)


def python_task_parameter_site(path: str, trial_documents, registry: PythonTaskRegistry) -> Site | None:
    prefix = "trial_documents.python_task.params."
    if not path.startswith(prefix) or not isinstance(trial_documents, dict):
        return None
    selection = trial_documents.get("python_task")
    if not isinstance(selection, dict) or not isinstance(selection.get("type"), str):
        return None
    definition = registry.get(selection["type"])
    return definition.parameter_sites.get(path.removeprefix(prefix)) if definition else None


