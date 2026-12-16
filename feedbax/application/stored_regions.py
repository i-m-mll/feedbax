"""Adapt installed application registries to authored parameter regions."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from pydantic import BaseModel, JsonValue

from feedbax.contracts.analysis_document import OperationElement
from feedbax.contracts import project_storage
from feedbax.contracts.stored_model import StoredLeafComponent, model_leaf_expression_values
from feedbax.contracts.stored_regions import StoredRegion, StoredTrainInline, declared_stored_region
from feedbax.contracts.synthesis import SynthesisStepPayload
from feedbax.contracts.task_document import PythonTaskSelection
from feedbax.contracts.train_settings import authored_train_settings_model
from feedbax.contracts.training_document import TrainingDocument


if TYPE_CHECKING:
    from feedbax.contracts.project import RootDocument
    from feedbax.application.bundle import ApplicationRegistryBundle


@dataclass(frozen=True)
class StoredRegionRegistries:
    """The installed schemas supplied by the same registries that make the plan."""

    registries: ApplicationRegistryBundle

    def region(self, owner: BaseModel, field: str) -> StoredRegion | None:
        """Find the declaration owning an open value field, if there is one."""
        try:
            if isinstance(owner, (StoredTrainInline, TrainingDocument)) and field == "settings":
                method = getattr(owner, "method", None)
                return StoredRegion(authored_train_settings_model(self.registries.training_methods.resolve(method).settings_model)
                                    if isinstance(method, str) else None)
            if isinstance(owner, SynthesisStepPayload) and field == "settings":
                method = getattr(owner, "method", None)
                return StoredRegion(self.registries.synthesis_methods.resolve(method).declaration.settings_model
                                    if isinstance(method, str) else None)
            if isinstance(owner, OperationElement) and field == "params":
                operation = getattr(owner, "operation", None)
                return StoredRegion(self.registries.operations.resolve(operation).value.parameter_model
                                    if isinstance(operation, str) else None)
            if isinstance(owner, PythonTaskSelection) and field == "params":
                task = self.registries.python_tasks.get(owner.type)
                return StoredRegion(task.parameters if task is not None else None)
            if isinstance(owner, StoredLeafComponent) and field == "fields":
                components = self.registries.components
                declaration = components.get(owner.type)
                if declaration is not None and owner.revision in (None, declaration.revision):
                    from feedbax.compiler.model_document import model_tau_seconds, split_model_field_context

                    lowered, authored = model_leaf_expression_values(owner, components)
                    _, context = split_model_field_context(declaration, owner.fields | lowered)
                    if declaration.name == "feedbax.VanillaRNN" and "tau" in context:
                        model_tau_seconds(context["tau"], 1.0)
                    return StoredRegion(
                        declaration.params.model, component=True, contextual=frozenset(context),
                        lowered_expressions=lowered, authored_expressions=authored,
                    )
                return StoredRegion(None)
        except KeyError:
            return StoredRegion(None)
        return declared_stored_region(owner, field)

    def packaged_document(self, name: str) -> RootDocument | None:
        registered = self.registries.documents.get(name)
        return registered.document if registered is not None else None

    def feedbax_models(self) -> Iterable[type[BaseModel]]:
        """Enumerate the declared defaults that belong in Feedbax's manifest."""
        for family in ("training_methods", "synthesis_methods", "operations", "python_tasks", "components"):
            registry = getattr(self.registries, family)
            for key in registry.names() if family == "components" else registry.keys():
                record = (
                    registry.declaration_record(key) if family == "components"
                    else registry.resolve(key) if family == "operations" else registry.record(key)
                )
                if record.source.distribution != "feedbax":
                    continue
                value = record.value
                match family:
                    case "training_methods":
                        yield value.settings_model
                    case "synthesis_methods":
                        yield value.declaration.settings_model
                    case "operations":
                        yield value.parameter_model
                    case "python_tasks":
                        yield value.parameters
                    case "components":
                        yield value.params.model




def stored_defaults_manifest(registries: ApplicationRegistryBundle) -> dict[str, JsonValue]:
    from feedbax.training.optimizers import OptimizerSpec, ScheduleSpec

    return project_storage.stored_defaults_manifest((
        OptimizerSpec, ScheduleSpec, *StoredRegionRegistries(registries).feedbax_models(),
    ))
