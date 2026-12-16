"""Typed operation registration within the application registry."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from inspect import Parameter, signature
from typing import TYPE_CHECKING, Annotated, Any, Literal, get_args, get_origin, get_type_hints

from pydantic import BaseModel, JsonValue, TypeAdapter, ValidationError

from feedbax.analysis.operation_inputs import VariableRefusal, selected_variable_failures
from feedbax.analysis.selector_settings import (
    ChoicePredicate, SettingPath, dependent_choice_failures, register_choices, stated_step_failures,
)
from feedbax.contracts.base import ValidationFailure
from feedbax.contracts.dataset import FieldDescriptor, without_stack_kind
from feedbax.contracts.operation import (
    CoordinateValues, DatasetInputPort, DatasetOutputPort, DatasetPort, JaxOperation, ModelPort, ObjectiveWhen, OperationDefinition,
    OperationInputPort, TaskPort, WholeDimensions, require_restricted_output, with_coordinate_value_labels,
)
from feedbax.contracts.retained_state import STATE_FIELD
from feedbax.contracts.trial_bindings import DrivenInputs, InputDriver, input_driver
from feedbax.dataset import Dataset
from feedbax.contracts.task_document import TaskDocument
from feedbax.mapped_call import MappedCall, Ran, prepare
from feedbax.plugins.declarations import (
    CallableDeclaration, DeclarationRegistry, DistributionSource, ResolvedDeclaration, mark_callable,
    validate_declaration_key,
)
from feedbax.component_registry.declarations import settings_schema
from feedbax.tasks.registry import PythonTaskInstance


if TYPE_CHECKING:
    from feedbax.compiler.model_ports import ModelRegistryPorts
    from feedbax.compiler.model_signals import ModelSignalTable, ResolvedSignalLeaf
    from feedbax.contracts.model_document import ModelDocument
    from feedbax.execution.trial_execution import TrialExecution
    from feedbax.execution.trial_resolution import PreparedTrialExecution


type OutputResolver = Callable[[Mapping[str, DatasetPort], BaseModel], DatasetPort | tuple[ValidationFailure, ...]]
type ModelSignalPredicate = Callable[[ResolvedSignalLeaf], bool]


@dataclass(frozen=True)
class DatasetOutput:
    name: str
    port: DatasetPort | None
    """None declares a restriction of the entire carried input dataset."""
    label: str = field(kw_only=True)
    resolve: OutputResolver | None = field(default=None, kw_only=True)
    resolved_dtypes: frozenset[str] = field(default=frozenset(), kw_only=True)
    """Declared output fields whose dtype the resolver reads from a selected input field."""
    carries: str | None = None
    """The input role whose surviving coordinates and labelled entries this output carries."""
    member_dimension: str | None = None
    model_state_dimension: str | None = None


@dataclass(frozen=True)
class DatasetCall:
    """What an operation returns in place of its Dataset when its work is one mapped call.

    The runtime runs `call` in the blocks its memory allows, with the call's progress, and `finish` makes the Dataset
    from the product's kept outputs and the reductions' results. On a Model with replicates the runtime runs one call
    over every replicate, so `call.fn` reads its replicate's Model only from `call.inputs`.
    """

    call: MappedCall
    finish: Callable[[Mapping[str, Any], Mapping[str, Any]], Dataset]

    def dataset(self) -> Dataset:
        """Run the call whole, outside any job, and finish it."""
        prepared = prepare(self.call)
        ran = prepared.run(prepared.need)
        assert isinstance(ran, Ran)
        return self.finish(ran.outputs, ran.reductions)


def computed(result: Dataset | DatasetCall) -> Dataset:
    """An operation's Dataset, running its call when it returned one."""
    return result.dataset() if isinstance(result, DatasetCall) else result


@dataclass(frozen=True, kw_only=True)
class OperationDeclaration(CallableDeclaration):
    family: Literal["operations"] = "operations"
    numerical: JaxOperation | None = None
    signal_predicates: Mapping[str, ModelSignalPredicate] = field(default_factory=dict)
    variable_refusals: Mapping[str, VariableRefusal] = field(default_factory=dict)
    choice_predicates: Mapping[str, ChoicePredicate] = field(default_factory=dict)
    driven_inputs: DrivenInputs[Any] = ()


def operation(
    *,
    settings: type[BaseModel],
    key: str | None = None,
    label: str | None = None,
    renamed_from: tuple[str, ...] = (),
    numerical: JaxOperation | None = None,
    signal_predicates: Mapping[str, ModelSignalPredicate] | None = None,
    variable_refusals: Mapping[str, VariableRefusal] | None = None,
    choice_predicates: Mapping[str, ChoicePredicate] | None = None,
    driven_inputs: DrivenInputs[Any] = (),
):
    """Declare a dataset-producing function for discovery by the package scanner.

    An operation with a Model and a prepared Task may drive Model inputs in place of the Task, as a training method
    does: declare their keys directly, or derive them from the validated settings. Each driven input keeps its default
    unless the operation overrides it in a rollout.

    A field that holds the numbers of a step label states it (``FieldDescriptor.step``); copied into any other field, or
    into ``attrs``, they are plain integers, which no reader renumbers or names.
    """
    declaration = OperationDeclaration(
        key=key, label=label, settings_model=settings,
        renamed_from=renamed_from, numerical=numerical, signal_predicates=dict(signal_predicates or {}),
        variable_refusals=dict(variable_refusals or {}),
        choice_predicates=dict(choice_predicates or {}), driven_inputs=driven_inputs,
    )
    return lambda function: mark_callable(function, declaration)


@dataclass(frozen=True)
class RegisteredOperation:
    parameter_model: type[BaseModel]
    definition: OperationDefinition
    task_parameters: type[BaseModel] | None
    prepared_task: tuple[str, type[TrialExecution] | type[PreparedTrialExecution]] | None = None
    output_resolver: OutputResolver | None = None
    signal_predicates: Mapping[str, ModelSignalPredicate] = field(default_factory=dict)
    variable_refusals: Mapping[str, VariableRefusal] = field(default_factory=dict)
    choice_predicates: Mapping[str, ChoicePredicate] = field(default_factory=dict)
    named_settings: Mapping[str, tuple[str, str]] = field(default_factory=dict)
    setting_paths: Mapping[str, SettingPath] = field(default_factory=dict)
    driven_inputs: DrivenInputs[Any] = ()
    returns_call: bool = False
    """Whether the operation returns a `DatasetCall` in place of its Dataset."""

    def input_driver(self, params: BaseModel) -> InputDriver | None:
        """The Model inputs this operation drives under ``params``."""
        return input_driver(self.definition.label, self.driven_inputs, params)

    def variable_problem(self, setting: str, name: str, field: FieldDescriptor | None) -> str | None:
        predicate = self.variable_refusals.get(setting)
        return predicate(name, field) if predicate is not None else None

    def signal_choices(
        self, setting: str, model: ModelDocument, table: ModelSignalTable, authority: ModelRegistryPorts,
    ) -> tuple[tuple[JsonValue, str], ...]:
        from feedbax.compiler.model_signals import model_signal_paths

        predicate = self.signal_predicates.get(setting)
        return tuple(
            (leaf.address.model_dump(mode="json"), " · ".join(path))
            for leaf, path in model_signal_paths(model, table.leaves, authority=authority)
            if predicate is None or predicate(leaf)
        )

    def resolve_output(
        self, inputs: Mapping[str, DatasetPort], params: BaseModel,
    ) -> DatasetOutputPort | tuple[ValidationFailure, ...]:
        (output,) = self.definition.outputs.values()
        failures = tuple(
            failure
            for role, actual in inputs.items()
            if isinstance(port := self.definition.inputs[role], DatasetInputPort)
            for failure in selected_variable_failures(port, actual, params, self.variable_refusals)
        )
        ports = {role: port for role, port in self.definition.inputs.items() if isinstance(port, DatasetInputPort)}
        if any(port.selectors for port in ports.values()):
            data = params.model_dump(mode="json", by_alias=True)
            failures += tuple(
                failure for role, actual in inputs.items() if role in ports
                for failure in stated_step_failures(ports[role], actual, data, self.setting_paths)
            )
            failures += dependent_choice_failures(
                ports, inputs, data, self.named_settings, self.setting_paths, self.choice_predicates,
            )
        if failures:
            return failures
        if self.output_resolver is None:
            return output.for_dimensions({dim for port in inputs.values() for dim in port.dimensions}) if inputs else output
        resolved = self.output_resolver(inputs, params)
        if isinstance(resolved, tuple):
            return resolved
        if output.schema_ids == "input":
            assert output.carries is not None
            require_restricted_output(inputs[output.carries], resolved)
        else:
            if resolved.schema_ids != output.schema_ids or resolved.variables.keys() != output.variables.keys():
                raise TypeError("resolved output must keep the operation's declared schema and variable names")
            fields = resolved.variables | resolved.coordinates
            for name, declared in (output.variables | output.coordinates).items():
                present = fields.get(name)
                if declared.dtype is None and (present is None or present.dtype is None):
                    raise TypeError(f"resolved output field {name!r} must declare its dtype")
                if declared.dtype is not None and present is not None and present.dtype != declared.dtype:
                    raise TypeError(f"resolved output field {name!r} must preserve its declared dtype")
        fitted = output.model_copy(update={
            "schema_ids": resolved.schema_ids, "variables": without_stack_kind(resolved.variables), "coordinates": resolved.coordinates,
            "optional_dimensions": resolved.optional_dimensions, "singleton_dimensions": resolved.singleton_dimensions,
        })
        source = inputs.get(output.carries)
        return with_coordinate_value_labels(fitted, source.value_labels) if source is not None else fitted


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
        from feedbax.analysis.operation_inputs import SampledTask
        from feedbax.execution.trial_execution import TrialExecution
        from feedbax.execution.trial_resolution import PreparedTrialExecution

        if metadata.task_key is None and (
            value_type is TaskDocument or get_origin(value_type) is SampledTask
            and get_args(value_type) in ((TrialExecution,), (PreparedTrialExecution,))
        ):
            return metadata, None
        if metadata.task_key is not None and get_origin(value_type) is PythonTaskInstance:
            validate_declaration_key(metadata.task_key)
            (settings,) = get_args(value_type)
            if isinstance(settings, type) and issubclass(settings, BaseModel):
                return metadata, settings
        raise TypeError("a task input must take a TaskDocument, SampledTask, or declared PythonTaskInstance")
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
                    from feedbax.analysis.operation_inputs import SampledTask
                    from feedbax.execution.trial_resolution import PreparedTrialExecution

                    if get_origin(value_type) is SampledTask:
                        prepared_task = name, get_args(value_type)[0]
                    if port.objective is not None and (prepared_task is None or prepared_task[1] is not PreparedTrialExecution):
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
        if declaration.driven_inputs and prepared_task is None:
            raise TypeError("driven Model inputs require a prepared Task")
        if declaration.numerical is None and any(isinstance(port, ModelPort) for port in inputs.values()):
            raise TypeError("a model-consuming operation requires a numerical worker declaration")
        signal_settings = {
            name for port in inputs.values() if isinstance(port, ModelPort)
            for name, selector in port.selectors.items() if selector == "model_signals"
        }
        if undeclared := declaration.signal_predicates.keys() - signal_settings:
            raise TypeError(f"signal predicates require declared Model-signal selectors: {sorted(undeclared)}")
        variable_settings = {
            name for port in inputs.values() if isinstance(port, DatasetInputPort)
            for name in port.selected_variables
        }
        if undeclared := declaration.variable_refusals.keys() - variable_settings:
            raise TypeError(f"variable predicates require declared variable selectors: {sorted(undeclared)}")
        value_type, output = _port_annotation(annotations.get("return"))
        if value_type not in (Dataset, DatasetCall) or not isinstance(output, DatasetOutput):
            raise TypeError("expected a Dataset or DatasetCall return annotation with DatasetOutput metadata")
        if output.port is None and (
            output.resolve is None or not isinstance(inputs.get(output.carries), DatasetInputPort)
            or output.member_dimension is not None or output.model_state_dimension is not None
        ):
            raise TypeError("a restricted output needs a carried dataset input and a resolver")
        if output.resolved_dtypes and (output.port is None or output.resolve is None):
            raise TypeError("resolved output dtypes need a declared output port and a resolver")
        if output.port is not None:
            fields = output.port.variables | output.port.coordinates
            if unlabelled := sorted(name for name, field in fields.items() if not field.label):
                raise TypeError(f"output fields need labels: {unlabelled}")
            untyped = {name for name, field in fields.items() if field.dtype is None}
            if invalid := sorted(output.resolved_dtypes - untyped):
                raise TypeError(f"resolved dtypes need untyped declared output fields: {invalid}")
            if missing := sorted(untyped - output.resolved_dtypes):
                raise TypeError(f"output fields need dtypes: {missing}")
        for name, port in inputs.items():
            if isinstance(port, DatasetInputPort):
                if port.schema_ids == "any" and not port.selected_variables and not (
                    output.port is None and output.carries == name
                ):
                    raise TypeError("an any-schema dataset input must declare a selected variable")
                if missing := port.selected_variables.keys() - model.model_fields.keys():
                    raise TypeError(f"dataset selectors are missing from params: {sorted(missing)}")
                if isinstance(port.takes, WholeDimensions) and port.takes.parameter not in model.model_fields:
                    raise TypeError(f"dimensions parameter {port.takes.parameter!r} is missing from params")
                for selector in port.selectors.values():
                    if isinstance(selector, CoordinateValues) and selector.coordinate not in port.coordinates:
                        raise TypeError(f"coordinate selector names undeclared coordinate {selector.coordinate!r}")
            if isinstance(port, ModelPort):
                if missing := port.selectors.keys() - model.model_fields.keys():
                    raise TypeError(f"Model selectors are missing from params: {sorted(missing)}")
                for setting, choices in port.literal_choices.items():
                    if port.selectors.get(setting) != "model_signals":
                        raise TypeError(f"literal choices require a Model-signal selector: {setting!r}")
                    annotation = model.model_fields[setting].annotation
                    item = get_args(annotation)[0] if get_origin(annotation) in (tuple, list) else annotation
                    adapter = TypeAdapter(item)
                    for choice in choices:
                        try:
                            adapter.validate_python(choice.value, strict=True)
                        except ValidationError as error:
                            raise TypeError(f"Model selector {setting!r} does not admit {choice.value!r}") from error
            if isinstance(port, TaskPort) and (port.seed_parameter is not None or port.seed_input is not None):
                if prepared_task is None or prepared_task[0] != name:
                    raise TypeError("a sampling seed requires a sampled Task input")
                if port.seed_parameter is not None:
                    if port.seed_input is not None:
                        raise TypeError("a Task seed must have one source")
                    seed = model.model_fields.get(port.seed_parameter)
                    if seed is None or seed.annotation is not int:
                        raise TypeError(f"Task seed parameter {port.seed_parameter!r} requires an Integer setting")
                elif not isinstance(inputs.get(port.seed_input), DatasetInputPort):
                    raise TypeError(f"Task seed input {port.seed_input!r} is not a dataset")
        if output.carries is not None:
            carried = inputs.get(output.carries)
            if isinstance(carried, TaskPort):
                if output.port is None or output.member_dimension not in output.port.dimensions:
                    raise TypeError("a carried Task requires a member dimension in the output port")
                if prepared_task is None or prepared_task[0] != output.carries:
                    raise TypeError("a carried Task requires a sampled Task argument")
            elif not isinstance(carried, DatasetInputPort):
                raise TypeError(f"output carries {output.carries!r}, which is not a Task or dataset input")
            elif output.member_dimension is not None:
                raise TypeError("a carried dataset already has its dimensions")
        elif output.member_dimension is not None:
            raise TypeError("a member dimension requires a carried Task")
        if output.model_state_dimension is not None:
            assert output.port is not None
            coordinate = output.port.coordinates.get(STATE_FIELD)
            if coordinate is None or coordinate.dims != (output.model_state_dimension,):
                raise TypeError("a model state coordinate must index the declared output dimension")
            if prepared_task is None or not any(isinstance(port, ModelPort) for port in inputs.values()):
                raise TypeError("a Model state coordinate requires a Model and a sampled Task")
        schema = settings_schema(model)
        named_settings, setting_paths = register_choices(
            {role: port for role, port in inputs.items() if isinstance(port, DatasetInputPort)},
            schema.parameter_json_schema, declaration.choice_predicates,
        )
        definition = OperationDefinition(
            key=key,
            owner=source.distribution,
            owner_version=source.version,
            renamed_from=declaration.renamed_from,
            label=declaration.label or function.__name__,
            param_schema=list(schema.param_schema),
            parameter_json_schema=schema.parameter_json_schema,
            static_parameters=schema.static_parameters,
            inputs=inputs,
            outputs={output.name: DatasetOutputPort(
                **(output.port.model_dump(include=set(DatasetPort.model_fields))
                   if output.port is not None else {"schema_ids": "input"}),
                label=output.label, carries=output.carries, member_dimension=output.member_dimension,
                model_state_dimension=output.model_state_dimension,
            )},
            numerical=declaration.numerical,
        )
        self._entries.add(
            key, source, function, RegisteredOperation(
                model, definition, task_parameters, prepared_task, output.resolve,
                declaration.signal_predicates, declaration.variable_refusals,
                declaration.choice_predicates, named_settings, setting_paths, declaration.driven_inputs,
                returns_call=value_type is DatasetCall,
            ),
            renamed_from=declaration.renamed_from,
        )

    def keys(self) -> tuple[str, ...]:
        return self._entries.keys()

    def resolve(self, key: str) -> ResolvedDeclaration[RegisteredOperation]:
        return self._entries.record(key)

    def definitions(self) -> tuple[OperationDefinition, ...]:
        return tuple(self.resolve(key).value.definition for key in self.keys())

    def seal(self) -> None:
        self._entries.seal()
