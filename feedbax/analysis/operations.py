"""Typed operation registration within the application registry."""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, field
from inspect import Parameter, signature
from typing import TYPE_CHECKING, Annotated, Any, Literal, get_args, get_origin, get_type_hints

from pydantic import BaseModel, JsonValue, TypeAdapter, ValidationError

from feedbax.analysis.operation_inputs import VariableRefusal, selected_variable_failures
from feedbax.analysis.selector_settings import (
    ChoicePredicate, SettingPath, dependent_choice_failures, register_choices, selected_coordinates,
    stated_step_failures,
)
from feedbax.contracts.base import ValidationFailure
from feedbax.contracts.dataset_readers import OperationReads
from feedbax.contracts.dataset_selectors import selector_field_reads
from feedbax.contracts.dataset import REPLICATE_DIM, Counts, FieldDescriptor, counted, without_coordinate_roles
from feedbax.contracts.operation import (
    CoordinateValues, DatasetInputPort, DependentDatasetSelector, DatasetOutputPort, DatasetPort, JaxOperation, ModelPort, ObjectiveWhen, OperationDefinition,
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
type InputRoles = Callable[[BaseModel], tuple[str, ...]]
"""The roles a family input stands for under the operation's validated settings, in order."""
type SettingReads = Callable[[BaseModel], Mapping[str, Collection[str] | None]]
"""Fields an operation reads by input role under its validated settings, beyond those its ports and selectors name;
None reads every field of that input."""
type ModelSignalPredicate = Callable[[ResolvedSignalLeaf], bool]


@dataclass(frozen=True)
class Restriction:
    """An output that holds the carried input's fields, with fewer members, under the input's schema."""


@dataclass(frozen=True)
class Resolved:
    """An output whose fields come wholly from its resolver, from the ports of the inputs it is given."""

    schema: str
    """The output's schema id, or ``"input"`` when the output still conforms to its carried input's schema."""


type OutputFields = DatasetPort | Restriction | Resolved
"""Where an output's fields come from: declared names, which a resolver may fit; the carried input's; or a resolver."""


@dataclass(frozen=True)
class DatasetOutput:
    name: str
    port: OutputFields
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


type Wanted = Mapping[str, frozenset[str] | None] | None
"""The variables wanted of each output of an operation, by output name; None for an output, or for all of them,
wants every variable. An operation takes it as an argument named ``wanted`` that defaults to None, and makes only the
variables wanted, for its readers in a job; an output kept, held or shown wants every variable."""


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
    input_roles: Mapping[str, InputRoles] = field(default_factory=dict)
    reads: SettingReads | None = None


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
    input_roles: Mapping[str, InputRoles] | None = None,
    reads: SettingReads | None = None,
):
    """Declare a dataset-producing function for discovery by the package scanner.

    A dataset input states what the operation reads across (``DatasetInputPort.reads_across``). An input declared as
    a family (``family=True``, a ``Mapping[str, Dataset]`` argument) stands for one role per name ``input_roles``
    gives for it under the settings. ``reads`` names fields the settings read that no selector declares, such as the
    variables a formula names. Several outputs are several ``DatasetOutput``s on a ``Mapping[str, Dataset]`` return,
    keyed by output name.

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
        input_roles=dict(input_roles or {}), reads=reads,
    )
    return lambda function: mark_callable(function, declaration)


@dataclass(frozen=True)
class RegisteredOperation:
    parameter_model: type[BaseModel]
    definition: OperationDefinition
    task_parameters: type[BaseModel] | None
    prepared_task: tuple[str, type[TrialExecution] | type[PreparedTrialExecution]] | None = None
    resolvers: Mapping[str, OutputResolver] = field(default_factory=dict)
    """Each output's resolver, by output name, for the outputs whose fields follow from their inputs and settings."""
    signal_predicates: Mapping[str, ModelSignalPredicate] = field(default_factory=dict)
    variable_refusals: Mapping[str, VariableRefusal] = field(default_factory=dict)
    choice_predicates: Mapping[str, ChoicePredicate] = field(default_factory=dict)
    named_settings: Mapping[str, tuple[str, str]] = field(default_factory=dict)
    setting_paths: Mapping[str, SettingPath] = field(default_factory=dict)
    driven_inputs: DrivenInputs[Any] = ()
    returns_call: bool = False
    """Whether the operation returns a `DatasetCall` in place of its Dataset."""
    takes_wanted: bool = False
    """Whether the operation takes the variables wanted of its outputs (`Wanted`)."""
    input_roles: Mapping[str, InputRoles] = field(default_factory=dict)
    reads: SettingReads | None = None

    def input_ports(self, params: BaseModel) -> dict[str, OperationInputPort] | tuple[ValidationFailure, ...]:
        """The operation's inputs by role under ``params``: each family input is one role per name its settings give,
        and the function receives those roles' datasets as one mapping under the family's argument."""
        ports: dict[str, OperationInputPort] = {}
        for name, port in self.definition.inputs.items():
            if not (isinstance(port, DatasetInputPort) and port.family):
                ports[name] = port
                continue
            for role in self.input_roles[name](params):
                if role in self.definition.inputs or role in ports:
                    return (ValidationFailure(
                        (), f"Input {role!r} of {port.label} is named twice.", "value_error",
                    ),)
                ports[role] = _member(port, role)
        return ports

    def arguments(self, inputs: Mapping[str, Any], params: BaseModel) -> dict[str, Any]:
        """The function's arguments for its inputs by role: each family's roles as one mapping, in their order."""
        arguments = {role: value for role, value in inputs.items() if role in self.definition.inputs}
        for family, roles in self.input_roles.items():
            arguments[family] = {role: inputs[role] for role in roles(params)}
        return arguments

    def family_of(self, role: str, params: BaseModel) -> str | None:
        """The family argument whose roles under ``params`` include ``role``."""
        return next((name for name, roles in self.input_roles.items() if role in roles(params)), None)

    def reads_across(self, role: str, params: BaseModel, port: DatasetPort) -> frozenset[str]:
        """The dimensions of ``port``, bound to ``role``, that the operation reads across under ``params``. Along every
        other dimension of ``port`` it is a map. A function written for fixed data reads across everything it is
        given, which is every dimension but the replicates it is fed one at a time."""
        expected = self.port(role, params)
        present = port.dimensions
        if (across := expected.reads_across) is None:
            return present if expected.uses_replicate_axis else present - {REPLICATE_DIM}
        read = set(across.dimensions)
        fields = port.variables | port.coordinates
        data = params.model_dump(mode="json", by_alias=True)
        for setting, chosen in selector_field_reads(expected, data, self.setting_paths):
            if setting not in across.settings:
                continue
            if _names_dimensions(expected, setting):
                read.add(chosen)
            elif (field := fields.get(chosen)) is not None:
                read.update(field.dims)
        return frozenset(read) & present

    def maps_along(self, role: str, params: BaseModel, dimension: str) -> bool:
        """Whether the operation is a map along ``dimension`` of the input bound to ``role`` under ``params``, whatever
        fields that input holds: its declaration does not read across it, and no setting it reads across chooses it
        or chooses a field, whose dimensions only the input would tell."""
        expected = self.port(role, params)
        if (across := expected.reads_across) is None:
            return dimension == REPLICATE_DIM and not expected.uses_replicate_axis
        if dimension in across.dimensions:
            return False
        data = params.model_dump(mode="json", by_alias=True)
        return not any(
            setting in across.settings and (chosen == dimension or not _names_dimensions(expected, setting))
            for setting, chosen in selector_field_reads(expected, data, self.setting_paths)
        )

    def fields_read(
        self, params: BaseModel, inputs: Mapping[str, DatasetPort], wanted: Mapping[str, Collection[str] | None],
    ) -> dict[str, frozenset[str] | None]:
        """The fields the operation reads of each bound input in ``inputs`` to make the fields ``wanted`` of its
        outputs, by output name; an output absent from ``wanted`` is not made, and None wants or reads every field.
        An output that restricts an input passes the fields wanted of it through from that input, and one that carries
        an input passes its wanted coordinates through. A function written for fixed data that names none of what it
        reads reads every field."""
        extra = self.reads(params) if self.reads is not None else {}
        data = params.model_dump(mode="json", by_alias=True)
        read: dict[str, frozenset[str] | None] = {}
        for role, actual in inputs.items():
            expected = self.port(role, params).for_dimensions(actual.dimensions)
            named = {
                *expected.variables, *expected.coordinates, *(extra.get(role) or ()),
                *(name for setting, name in selector_field_reads(expected, data, self.setting_paths)
                  if not _names_dimensions(expected, setting)),
                *(name for setting in expected.every_variable
                  for name in expected.chosen_names(setting, getattr(params, setting), actual.variables)),
            }
            passed: set[str] | None = set()
            for output, port in self.definition.outputs.items():
                if port.carries != role or output not in wanted or passed is None:
                    continue
                restriction = port.fields == "input"
                passable = actual.coordinates.keys() | (actual.variables.keys() if restriction else set())
                if (fields := wanted[output]) is None:
                    passed = None if restriction else passed | passable
                else:
                    passed |= passable & set(fields)
            opaque = expected.reads_across is None and not named
            whole = role in extra and extra[role] is None
            read[role] = None if passed is None or opaque or whole else frozenset(named | passed)
        return read

    def port(self, role: str, params: BaseModel) -> DatasetInputPort:
        """The dataset input bound to ``role``, which may be a member of a family."""
        port = self.definition.inputs.get(role)
        if port is None and (family := self.family_of(role, params)) is not None:
            port = self.definition.inputs[family]
            assert isinstance(port, DatasetInputPort)
            return _member(port, role)
        assert isinstance(port, DatasetInputPort)
        return port

    def reader(self, role: str, params: BaseModel) -> OperationReads | None:
        """What the operation reads of the dataset input ``role`` under ``params``, or None when it reads every field."""
        extra = self.reads(params) if self.reads is not None else {}
        if role in extra and extra[role] is None:
            return None
        return OperationReads(self.port(role, params), params, self.setting_paths, frozenset(extra.get(role) or ()))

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

    def input_failures(
        self, inputs: Mapping[str, DatasetPort], params: BaseModel,
    ) -> tuple[ValidationFailure, ...]:
        """The settings that do not fit the bound inputs ``inputs``."""
        ports = {role: self.port(role, params) for role, actual in inputs.items()
                 if isinstance(self.definition.inputs.get(role), DatasetInputPort) or self.family_of(role, params)}
        failures = tuple(
            failure for role, actual in inputs.items() if role in ports
            for failure in selected_variable_failures(ports[role], actual, params, self.variable_refusals)
        )
        if any(port.selectors for port in ports.values()):
            data = params.model_dump(mode="json", by_alias=True)
            failures += tuple(
                failure for role, actual in inputs.items() if role in ports
                for failure in stated_step_failures(ports[role], actual, data, self.setting_paths)
            )
            failures += dependent_choice_failures(
                ports, inputs, data, self.named_settings, self.setting_paths, self.choice_predicates,
            )
        return failures

    def resolve_outputs(
        self, inputs: Mapping[str, DatasetPort], params: BaseModel,
    ) -> dict[str, DatasetOutputPort] | tuple[ValidationFailure, ...]:
        """Each output's port, by output name, for the bound inputs ``inputs``."""
        if failures := self.input_failures(inputs, params):
            return failures
        outputs = {}
        for name in self.definition.outputs:
            resolved = self._resolved(name, inputs, params)
            if isinstance(resolved, tuple):
                return resolved
            outputs[name] = resolved
        return outputs

    def resolve_output(
        self, inputs: Mapping[str, DatasetPort], params: BaseModel, name: str | None = None,
    ) -> DatasetOutputPort | tuple[ValidationFailure, ...]:
        """The port of output ``name``, or of the operation's only output, for the bound inputs ``inputs``."""
        if name is None:
            (name,) = self.definition.outputs
        if failures := self.input_failures(inputs, params):
            return failures
        return self._resolved(name, inputs, params)

    def gathered(
        self, role: str, params: BaseModel, coordinates: Mapping[str, FieldDescriptor],
    ) -> dict[str, Counts]:
        """The counts coordinates among ``coordinates``, of the dataset input bound to ``role``, that the operation
        reads across under ``params`` and does not weight by: it is run once per draw of each, on the members gathered,
        and its outputs gain their draws in front."""
        across = self.port(role, params).reads_across
        if across is not None and across.accepts_counts:
            return {}
        return {
            name: counts for name, counts in counted(coordinates).items()
            if not self.maps_along(role, params, counts.counted)
        }

    def _resolved(
        self, name: str, inputs: Mapping[str, DatasetPort], params: BaseModel,
    ) -> DatasetOutputPort | tuple[ValidationFailure, ...]:
        """Output ``name``'s port. Where every input states the size of each of its dimensions and lists the values
        of each coordinate a setting names, as the port an operation reads at run does, an output with
        a resolver states the size of each of its own and of its working arrays: from an input, from a setting, or from
        those values. One that
        does not is a defect of its resolver."""
        resolved = self._drawn(name, inputs, params)
        if (
            not isinstance(resolved, tuple) and name in self.resolvers and self._sized(inputs, params)
            and (unsized := sorted(
                {*resolved.dimensions, *(dim for dims in resolved.working for dim in dims)} - resolved.element_sizes.keys()
            ))
        ):
            raise TypeError(f"The resolver of {self.definition.key}'s {name} states no size for {unsized}.")
        return resolved

    def _sized(self, inputs: Mapping[str, DatasetPort], params: BaseModel) -> bool:
        """Whether ``inputs`` give a resolver every size it could need."""
        data = params.model_dump(mode="json", by_alias=True)
        return all(
            port.dimensions <= port.element_sizes.keys() and all(
                field.inline_values is not None
                for coordinate in selected_coordinates(self.port(role, params), data, self.setting_paths)
                if (field := port.coordinates.get(coordinate)) is not None
            )
            for role, port in inputs.items()
            if isinstance(self.definition.inputs.get(role), DatasetInputPort) or self.family_of(role, params)
        )

    def _drawn(
        self, name: str, inputs: Mapping[str, DatasetPort], params: BaseModel,
    ) -> DatasetOutputPort | tuple[ValidationFailure, ...]:
        resolved = self._fitted(name, inputs, params)
        gathered = {
            role: tuple(self.gathered(role, params, port.coordinates).values()) for role, port in inputs.items()
            if isinstance(self.definition.inputs.get(role), DatasetInputPort) or self.family_of(role, params)
        }
        if isinstance(resolved, tuple) or not any(gathered.values()):
            return resolved
        for role, each in gathered.items():
            if kept := ", ".join(sorted({counts.counted for counts in each} & resolved.dimensions)):
                return (ValidationFailure(("inputs", role), (
                    f"{self.definition.label} reads across {kept}, which a resample counts, and keeps it. "
                    f"Place it before the Resample, or reduce over {kept}."
                ), "value_error"),)
        draws = tuple(dict.fromkeys(counts.draws for each in gathered.values() for counts in each))
        sizes = {
            counts.draws: size for role, each in gathered.items() for counts in each
            if (size := inputs[role].element_sizes.get(counts.draws)) is not None
        }
        return resolved.model_copy(update={
            "variables": {
                variable: field.model_copy(update={
                    "dims": (*draws, *(dim for dim in field.dims if dim not in draws)), "inline_values": None,
                }) for variable, field in resolved.variables.items()
            },
            "element_sizes": resolved.element_sizes | sizes,
        })

    def _fitted(
        self, name: str, inputs: Mapping[str, DatasetPort], params: BaseModel,
    ) -> DatasetOutputPort | tuple[ValidationFailure, ...]:
        output = self.definition.outputs[name]
        if (resolver := self.resolvers.get(name)) is None:
            if not inputs:
                return output
            fitted = output.for_dimensions({dim for port in inputs.values() for dim in port.dimensions})
            return fitted.model_copy(update={"element_sizes": self._kept_sizes(fitted, inputs, params)})
        resolved = resolver(inputs, params)
        if isinstance(resolved, tuple):
            return resolved
        if output.fields == "input":
            assert output.carries is not None
            require_restricted_output(inputs[output.carries], resolved)
        elif output.fields == "resolved":
            schema = inputs[output.carries].schema_ids if output.schema_ids == "input" else output.schema_ids
            if resolved.schema_ids != schema:
                raise TypeError("a resolved output must have its declared schema")
            if untyped := sorted(
                name for name, field in (resolved.variables | resolved.coordinates).items() if field.dtype is None
            ):
                raise TypeError(f"resolved output fields must declare their dtypes: {untyped}")
        else:
            if resolved.schema_ids != output.schema_ids or resolved.variables.keys() != output.variables.keys():
                raise TypeError("resolved output must keep the operation's declared schema and variable names")
            fields = resolved.variables | resolved.coordinates
            for field_name, declared in (output.variables | output.coordinates).items():
                present = fields.get(field_name)
                if declared.dtype is None and (present is None or present.dtype is None):
                    raise TypeError(f"resolved output field {field_name!r} must declare its dtype")
                if declared.dtype is not None and present is not None and present.dtype != declared.dtype:
                    raise TypeError(f"resolved output field {field_name!r} must preserve its declared dtype")
        fitted = output.model_copy(update={
            "schema_ids": resolved.schema_ids, "variables": without_coordinate_roles(resolved.variables), "coordinates": resolved.coordinates,
            "optional_dimensions": resolved.optional_dimensions, "singleton_dimensions": resolved.singleton_dimensions,
            "working": resolved.working,
            "element_sizes": resolved.element_sizes if output.fields == "resolved" else self._kept_sizes(
                resolved, inputs, params,
            ) | resolved.element_sizes,
        })
        source = inputs.get(output.carries) if output.carries is not None else None
        return with_coordinate_value_labels(fitted, source.value_labels) if source is not None else fitted


    def _kept_sizes(
        self, output: DatasetPort, inputs: Mapping[str, DatasetPort], params: BaseModel,
    ) -> dict[str, int]:
        """The sizes of the dimensions of ``output`` that are its inputs' and that the operation does not read across,
        which it keeps as they are."""
        sizes: dict[str, int] = {}
        for role, port in inputs.items():
            if not port.element_sizes:
                continue
            across = self.reads_across(role, params, port)
            sizes |= {
                dim: size for dim, size in port.element_sizes.items()
                if dim in output.dimensions and dim not in across and dim not in sizes
            }
        return sizes


def _declared_fields(port: OutputFields) -> dict[str, Any]:
    """The contract's statement of an output's fields."""
    match port:
        case Restriction():
            return {"schema_ids": "input", "fields": "input"}
        case Resolved(schema=schema):
            return {"schema_ids": "input" if schema == "input" else (schema,), "fields": "resolved"}
        case DatasetPort():
            return port.model_dump(include=set(DatasetPort.model_fields))


def _port_annotation(annotation: object) -> tuple[object, object]:
    if get_origin(annotation) is Annotated and len(parts := get_args(annotation)) == 2:
        return parts[0], parts[1]
    raise TypeError("expected a type annotation with operation port metadata")


def _member(family: DatasetInputPort, role: str) -> DatasetInputPort:
    """The input ``role`` of a family, named as its settings name it."""
    return family.model_copy(update={"family": False, "label": role})


def _names_dimensions(port: DatasetInputPort, setting: str) -> bool:
    """Whether ``setting`` of ``port`` chooses dimensions, rather than fields."""
    selector = port.selectors.get(setting)
    if isinstance(selector, DependentDatasetSelector):
        selector = selector.selector
    return selector in ("dimension", "dimensions")


def _returned(annotation: object) -> tuple[object, tuple[object, ...]]:
    if get_origin(annotation) is Annotated and len(parts := get_args(annotation)) >= 2:
        return parts[0], parts[1:]
    raise TypeError("expected a return annotation with DatasetOutput metadata")


def _datasets_by_name(value_type: object) -> bool:
    return get_origin(value_type) in (Mapping, dict) and get_args(value_type) == (str, Dataset)


def _input_port(value_type: object, metadata: object) -> tuple[OperationInputPort, type[BaseModel] | None]:
    if value_type is Dataset or _datasets_by_name(value_type):
        if not isinstance(metadata, DatasetInputPort):
            raise TypeError("a Dataset input must declare a labeled DatasetInputPort")
        if metadata.family != (value_type is not Dataset):
            raise TypeError("a family input takes a Mapping[str, Dataset], and only a family input does")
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
        takes_wanted = "wanted" in parameters
        if takes_wanted and (annotations.get("wanted") != Wanted or parameters["wanted"].default is not None):
            raise TypeError("an operation's wanted argument is a Wanted that defaults to None")
        for name, parameter in parameters.items():
            if name == "wanted":
                continue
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
        value_type, declared = _returned(annotations.get("return"))
        outputs = tuple(output for output in declared if isinstance(output, DatasetOutput))
        if not outputs or len(outputs) != len(declared):
            raise TypeError("expected DatasetOutput metadata on the return annotation")
        if len({output.name for output in outputs}) != len(outputs):
            raise TypeError("an operation's outputs need distinct names")
        if len(outputs) > 1 and not _datasets_by_name(value_type):
            raise TypeError("an operation with several outputs returns a Mapping[str, Dataset] keyed by output name")
        if len(outputs) == 1 and value_type not in (Dataset, DatasetCall):
            raise TypeError("an operation with one output returns a Dataset or DatasetCall")
        families = {name for name, port in inputs.items() if isinstance(port, DatasetInputPort) and port.family}
        if families != declaration.input_roles.keys():
            raise TypeError("each family input needs its roles from the settings, and only a family input has them")
        if len(families) > 1:
            raise TypeError("an operation has at most one family input")
        for output in outputs:
            self._check_output(output, inputs, prepared_task, families)
        for name, port in inputs.items():
            if isinstance(port, DatasetInputPort):
                if port.schema_ids == "any" and not port.selected_variables and port.reads_across is None and not any(
                    not isinstance(output.port, DatasetPort) and output.carries == name for output in outputs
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
                **_declared_fields(output.port),
                label=output.label, carries=output.carries, member_dimension=output.member_dimension,
                model_state_dimension=output.model_state_dimension,
            ) for output in outputs},
            numerical=declaration.numerical,
        )
        self._entries.add(
            key, source, function, RegisteredOperation(
                model, definition, task_parameters, prepared_task,
                {output.name: output.resolve for output in outputs if output.resolve is not None},
                declaration.signal_predicates, declaration.variable_refusals,
                declaration.choice_predicates, named_settings, setting_paths, declaration.driven_inputs,
                returns_call=value_type is DatasetCall, takes_wanted=takes_wanted, input_roles=declaration.input_roles, reads=declaration.reads,
            ),
            renamed_from=declaration.renamed_from,
        )

    @staticmethod
    def _check_output(
        output: DatasetOutput, inputs: Mapping[str, OperationInputPort],
        prepared_task: tuple[str, object] | None, families: Collection[str],
    ) -> None:
        if output.carries in families:
            raise TypeError("an output carries one input, not a family")
        if isinstance(output.port, Restriction) and (
            output.resolve is None or not isinstance(inputs.get(output.carries), DatasetInputPort)
            or output.member_dimension is not None or output.model_state_dimension is not None
        ):
            raise TypeError("a restricted output needs a carried dataset input and a resolver")
        if isinstance(output.port, Resolved) and (
            output.resolve is None or output.member_dimension is not None or output.model_state_dimension is not None
            or (output.port.schema == "input" and not isinstance(inputs.get(output.carries), DatasetInputPort))
        ):
            raise TypeError("a resolved output needs a resolver, and one in its input's schema a carried dataset input")
        if isinstance(output.port, Resolved) and output.port.schema != "input":
            validate_declaration_key(output.port.schema)
        if output.resolved_dtypes and (not isinstance(output.port, DatasetPort) or output.resolve is None):
            raise TypeError("resolved output dtypes need a declared output port and a resolver")
        if isinstance(output.port, DatasetPort):
            fields = output.port.variables | output.port.coordinates
            if unlabelled := sorted(name for name, field in fields.items() if not field.label):
                raise TypeError(f"output fields need labels: {unlabelled}")
            untyped = {name for name, field in fields.items() if field.dtype is None}
            if invalid := sorted(output.resolved_dtypes - untyped):
                raise TypeError(f"resolved dtypes need untyped declared output fields: {invalid}")
            if missing := sorted(untyped - output.resolved_dtypes):
                raise TypeError(f"output fields need dtypes: {missing}")
        if output.carries is not None:
            carried = inputs.get(output.carries)
            if isinstance(carried, TaskPort):
                if not isinstance(output.port, DatasetPort) or output.member_dimension not in output.port.dimensions:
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
            assert isinstance(output.port, DatasetPort)
            coordinate = output.port.coordinates.get(STATE_FIELD)
            if coordinate is None or coordinate.dims != (output.model_state_dimension,):
                raise TypeError("a model state coordinate must index the declared output dimension")
            if prepared_task is None or not any(isinstance(port, ModelPort) for port in inputs.values()):
                raise TypeError("a Model state coordinate requires a Model and a sampled Task")

    def keys(self) -> tuple[str, ...]:
        return self._entries.keys()

    def resolve(self, key: str) -> ResolvedDeclaration[RegisteredOperation]:
        return self._entries.record(key)

    def definitions(self) -> tuple[OperationDefinition, ...]:
        return tuple(self.resolve(key).value.definition for key in self.keys())

    def seal(self) -> None:
        self._entries.seal()
