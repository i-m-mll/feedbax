"""Lower a resolved Analyze row through declared dataset and request contracts."""

from __future__ import annotations

from collections.abc import Callable, Collection, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial
from graphlib import CycleError, TopologicalSorter
from types import MappingProxyType
from typing import TYPE_CHECKING, Protocol

from pydantic import BaseModel, JsonValue, ValidationError
from pydantic_core import to_json

from feedbax.analysis.operation_inputs import OperationParametersInvalid
from feedbax.contracts.identity import content_key, read_payload
from feedbax.contracts._request_codec import same_typed_value
from feedbax.contracts.analysis_document import (
    AnalysisDocument,
    AnalyzeDatasetInput,
    AnalyzeInput,
    DatasetSource,
    FigureElement,
    OperationDataset,
    OperationElement,
    StepInput,
    TableElement,
    COMPOSITE_SEPARATOR,
    element_path,
    flatten_analysis,
    untagged_location,
)
from feedbax.contracts.base import diagnostic_detail, validation_failures
from feedbax.contracts.dataset_readers import (
    DatasetInputNames, DatasetReader, OmittedDatasetField, omitted_field_errors, reader_fields,
)
from feedbax.contracts.figure_document import (
    STORED_FIGURE_DOCUMENT_SCHEMA_ID,
    PLOTLY_FIGURE_ROLE,
    StoredFigureDocument,
    FigureDocument,
    FigureTemplateRef,
    PlotlyFigurePort,
    is_figure_document_pin,
    layer_encodings,
    FigureBindingError,
    figure_binding_errors,
    VariableBinding,
)
from feedbax.contracts.dataset import REPLICATE_DIM, FieldDescriptor, replica_coordinate
from feedbax.contracts.member_stack import (
    MEMBER, MemberFields, OmittedField, shared_dataset_port, stack_layout, stated_labels,
)
from feedbax.contracts.model_address import ModelAddress
from feedbax.contracts.operation import (
    CoordinateValues, DatasetInputPort, DatasetOutputPort, DatasetPort, ModelPort, ModelSelector, WholeDimensions, carried_coordinates,
    chosen_field, operation_input_port, require_dataset_fields, require_dataset_port, stacking_dimensions,
    with_coordinate_value_labels,
)
from feedbax.contracts.project import Document, Payload, json_pointer_parts
from feedbax.contracts.trial_bindings import InputDriver
from feedbax.planner.project_plan import (
    ElementKey,
    LabelName,
    LabelNames,
    PlannedLabel,
    label_id,
    label_value_names,
    printed_names,
    stated_inputs,
    PlannedElement,
    PlannedInput,
    RunKey,
)
from feedbax.contracts.project_resolution import ProjectDiagnostic, ResolutionCode, compose_document
from feedbax.contracts.refusal import NoSuchOutput
from feedbax.contracts.stored_regions import StoredRegionResolver
from feedbax.contracts.project_sources import pointer
from feedbax.contracts.request_identity import EncodedRequest, encode_request
from feedbax.contracts.step_numbers import STEP_LABELS, StepIdentity, request_numbers
from feedbax.contracts.project_sweep import (
    SweepCoordinate, SweepInputMember, differing_labels, entry_coordinates, sweep_value_name,
)
from feedbax.contracts.request_refs import ALONE_KEY, InputMember, MemberLabel, ProductRef, UpdateSeriesMember
from feedbax.contracts.dataset_selectors import TASK_VARIABLE_SELECTORS, setting_members
from feedbax.contracts.rollout_dataset import UPDATE, UPDATE_COORDINATE, trial_variable_key
from feedbax.contracts.request_specs import (
    AnalysisRequestSpec,
    DocumentTrainingRequestSpec,
    EvaluationRequestSpec,
    RenderRequestSpec,
    RequestSpec,
    SynthesisRequestSpec,
)
from feedbax.contracts.rollout import ROLLOUT_TYPE, STATES_SCHEMA
from feedbax.contracts.retained_state import STATE_FIELD, state_component_indices
from feedbax.planner.trial_names import TrialValueNames
from feedbax.contracts.table_document import TABLE_ROLE, TableBindingError, TableDocument, TablePort, validate_table_bindings
from feedbax.plugins.declarations import ResolvedDeclaration, UnknownDeclaration, missing_declaration

if TYPE_CHECKING:
    from feedbax.analysis.operations import OperationRegistry, RegisteredOperation
    from feedbax.execution.evaluation_fields import FieldItems
    from feedbax.plot.templates import FigureTemplateRegistry


def _names(inputs: Mapping[str, tuple[PlannedInput, ...]]) -> dict[str, dict[str, LabelName]]:
    """What each step-valued label value ID of ``inputs`` names."""
    names: dict[str, dict[str, LabelName]] = {}
    for bindings in inputs.values():
        for binding in bindings:
            for label, name in binding.named.items():
                if (value := binding.labels.get(label)) is not None:
                    names.setdefault(label, {})[label_id(value)] = name
    return names


def _merged(*tables: LabelNames) -> dict[str, dict[str, LabelName]]:
    merged: dict[str, dict[str, LabelName]] = {}
    for table in tables:
        for label, names in table.items():
            merged.setdefault(label, {}).update(names)
    return merged


def _printed_labels(document: FigureDocument | TableDocument, ports: Mapping[str, DatasetPort]) -> set[str]:
    """The labels whose values the rendered view of ``ports`` prints by their display names: each field it shows, or
    the step label whose numbers the field holds."""
    def label(role: str, name: str) -> str:
        port = ports[role]
        field = port.coordinates.get(name) or port.variables.get(name)
        return field.step if field is not None and field.step is not None else name

    if isinstance(document, TableDocument):
        labels = set()
        for column in document.columns:
            if isinstance(value := column.value, VariableBinding):
                labels.add(label(document.dataset, value.variable))
            else:
                labels.add(label(document.dataset, value))
        return labels
    used = set()
    for layer in document.layers:
        used.update(label(layer.role, name) for name in layer.group)
        for channel, encoding in layer_encodings(layer):
            if channel in {"x", "y", "z", "color.field", "line_dash"} and not isinstance(encoding, float):
                used.add(label(layer.role, encoding if isinstance(encoding, str) else encoding.variable))
    return used


class _ElementIssue(ValueError):
    def __init__(self, path: str, detail: str, *, stated: NoSuchOutput | None = None):
        super().__init__(detail)
        self.path = path
        self.stated = stated

    @property
    def code(self) -> ResolutionCode:
        return ResolutionCode.BAD_REFERENCE if self.stated is None else ResolutionCode.NO_SUCH_OUTPUT


type _Entries = tuple[SweepInputMember, ...]
type _TaskTrialFields = Callable[
    [str, PlannedInput, PlannedInput, str, InputDriver | None], tuple[dict[str, FieldDescriptor], TrialValueNames]
]
type _ModelStateField = Callable[
    [str, PlannedInput, PlannedInput, str, InputDriver | None], tuple[FieldDescriptor, dict[str, str]]
]
type _ModelAddressChoices = Callable[
    [str, PlannedInput | None, PlannedInput, RegisteredOperation, str, ModelSelector, InputDriver | None],
    tuple[tuple[JsonValue, str], ...],
]


class SharedWork(Protocol):
    """`_Compiler.share` for work that reads no document and depends on nothing that ``key`` does not name."""

    def __call__[T](self, key: Hashable, compute: Callable[[], T]) -> T: ...


type ModelSelectorChoices = dict[str, dict[str, tuple[tuple[JsonValue, str], ...]]]


@dataclass(frozen=True)
class _DatasetInput:
    bindings: tuple[PlannedInput, ...]
    port: DatasetPort
    entries: _Entries
    omitted: Mapping[str, OmittedField]
    labels: Mapping[str, str]
    """Each field's one label, for Plan's Problems and the run's."""
    unopened: Mapping[str, str] = MappingProxyType({})
    """Each field of the data upstream of this input, with its label, that the input does not hold because a reader
    on the way, or this input's own reader, does not open it."""


def _check_task_variables(setting: str, value: object, port: DatasetPort) -> None:
    """Refuse a Task variable a setting names that ``port`` holds as neither a coordinate nor a variable."""
    if value is None:
        return
    for id in setting_members(value):
        if not isinstance(id, str) or (key := trial_variable_key(id)) not in port.coordinates and key not in port.variables:
            raise _ElementIssue(f"params.{setting}", f"The input has no Task variable {id!r}.")


def _fields(entries: _Entries, path: str) -> dict[str, FieldDescriptor]:
    try:
        return stack_layout(entries).fields() if entries else {}
    except ValueError as error:
        raise _ElementIssue(path, diagnostic_detail(error)) from error


def _alone(inputs: tuple[PlannedInput, ...]) -> bool:
    """Whether the bindings are one unlabelled member, which its reader reads as it is."""
    return len(inputs) == 1 and not inputs[0].labels


def _without_stated_labels(
    ports: Sequence[DatasetPort], labels: Collection[str],
) -> Sequence[DatasetPort]:
    """The ports without the coordinates a stack that adds the coordinates ``labels`` takes from its labels."""
    distinct = {id(port): port for port in ports}
    stated = stated_labels(labels, [MemberFields(port.variables, port.coordinates) for port in distinct.values()])
    if not stated:
        return ports
    without = {
        key: with_coordinate_value_labels(port.model_copy(update={"coordinates": {
            name: field for name, field in port.coordinates.items() if name not in stated
        }}), {})
        for key, port in distinct.items()
    }
    return [without[id(port)] for port in ports]


def _stack_port(
    port: DatasetPort, fields: Mapping[str, FieldDescriptor], names: Mapping[str, Mapping[str, str]],
) -> DatasetPort:
    """``port`` with the coordinates a stack adds and the names it prints for their members."""
    stacked = port.model_copy(update={
        "coordinates": dict(fields) | port.coordinates,
        "singleton_dimensions": tuple(
            dimension for dimension in port.singleton_dimensions
            if all(dimension not in field.dims for field in fields.values())
        ),
    })
    return with_coordinate_value_labels(stacked, {
        coordinate: {**port.value_labels.get(coordinate, {}), **printed} for coordinate, printed in names.items()
    })


def _unstacked_port(port: DatasetPort, dimensions: Collection[str], labels: Collection[str]) -> DatasetPort:
    """``port`` of one entry of the stack that has ``dimensions`` and adds the coordinates ``labels``."""
    port = port._without_dimensions(set(dimensions))
    return with_coordinate_value_labels(port.model_copy(update={"coordinates": {
        name: field for name, field in port.coordinates.items() if name not in labels
    }}), {})


def _function_of(label: str, whole: set[str], bindings: tuple[PlannedInput, ...]) -> bool:
    """Whether a label's value is fixed by the values of ``whole``, so that it is a coordinate along them."""
    seen: dict[tuple[str | None, ...], str | None] = {}
    for binding in bindings:
        labels = binding.labels
        key = tuple(_value_id(labels.get(name)) for name in sorted(whole))
        value = _value_id(labels.get(label))
        if seen.setdefault(key, value) != value:
            return False
    return True


@dataclass(frozen=True)
class _Group:
    """The members of a role one mapped request reads, and the labels it is one combination of."""

    labels: Mapping[str, PlannedLabel | None]
    bindings: tuple[PlannedInput, ...]


def _value_id(label: PlannedLabel | None) -> str | None:
    return label_id(label) if label is not None else None


def _stripped(binding: PlannedInput, mapped: Collection[str]) -> PlannedInput:
    return replace(binding, labels={name: label for name, label in binding.labels.items() if name not in mapped})


def _restricted(
    outputs: Mapping[str, DatasetOutputPort], datasets: Mapping[str, _DatasetInput],
) -> Mapping[str, Mapping[str, str]]:
    """For each output that restricts an input, the fields upstream of that input its job does not open."""
    return MappingProxyType({
        role: source.unopened for role, port in outputs.items()
        if port.fields == "input" and (source := datasets.get(port.carries or "")) is not None and source.unopened
    })


def _carried(entries: Mapping[str, _Entries], outputs: Mapping[str, DatasetPort | PlotlyFigurePort]) -> _Entries:
    """The labelled entries an operation's output carries from the roles it takes whole: theirs when they are equal,
    otherwise those of the role its output port names."""
    distinct: list[_Entries] = []
    for found in entries.values():
        if found and found not in distinct:
            distinct.append(found)
    if len(distinct) <= 1:
        return distinct[0] if distinct else ()
    named = {port.carries for port in outputs.values() if isinstance(port, DatasetOutputPort) and port.carries in entries}
    if len(named) != 1 or (role := named.pop()) not in entries:
        roles = sorted(role for role, found in entries.items() if found)
        raise _ElementIssue("", f"Inputs {roles!r} carry different labels; its output names none of them to carry.")
    return entries[role]


def _member_ids(requests: list[Mapping[str, PlannedLabel]], names: LabelNames) -> list[str]:
    """Each mapped request's member id: its values, by name, of the labels that vary across the element's requests.

    A label varies when two requests hold different values of it; one that only some requests hold, with one value,
    tells apart nothing another label does not."""
    named = [label_value_names(mapped, names) for mapped in requests]
    order = tuple(dict.fromkeys(label for values in named for label in values))
    varying = [label for label in order if len({values[label] for values in named if label in values}) > 1]
    return [",".join(f"{label}={values[label]}" for label in varying if label in values) for values in named]


@dataclass(frozen=True)
class DatasetStepSource:
    spec: RequestSpec
    name: LabelName
    ports: Mapping[str, DatasetPort]
    step_label: str
    """The producing step named outside a figure."""
    step: LabelName
    """The producing step as a figure names it."""
    items: FieldItems | None = None
    """Which of an Evaluate producer's outputs hold each field of its ``states``."""
    condition: str | None = None
    """What a rollout Evaluate producer's ``condition`` label holds."""
    names: LabelNames = MappingProxyType({})
    """What the step labels a Synthesize producer's datasets can hold name."""


def _operation_spec(
    registered: ResolvedDeclaration[RegisteredOperation], element: OperationElement,
) -> tuple[BaseModel, AnalysisRequestSpec]:
    """An operation's settings, read by its declared model, and the request spec that states them."""
    params = registered.value.parameter_model.model_validate(element.params)
    return params, AnalysisRequestSpec(analysis_type=registered.key, params=params.model_dump(mode="json"))


def _fitted_outputs(
    registered: RegisteredOperation, params: BaseModel, schemas: Mapping[str, DatasetPort],
    stacks: Mapping[str, tuple[str, ...]], replica: FieldDescriptor | None,
) -> tuple[dict[str, DatasetOutputPort], FieldDescriptor | None]:
    """An operation's outputs for input ports ``schemas``, with what each carries of its input, and the coordinate of
    the replicates it is mapped over. ``stacks`` holds the dimensions a resolver sees the entries of a role along, and
    ``replica`` the Model's own replicates."""
    definition = registered.definition
    fitted_inputs = {}
    for role, actual in schemas.items():
        expected = registered.port(role, params)
        fitted = operation_input_port(actual, expected)
        if axes := stacks.get(role):
            fitted = fitted.model_copy(update={"variables": {
                name: field.model_copy(update={"dims": (*tuple(dim for dim in axes if dim not in field.dims), *field.dims)})
                for name, field in fitted.variables.items()
            }})
        fitted_inputs[role] = fitted
        if expected.uses_replicate_axis or REPLICATE_DIM not in actual.dimensions:
            continue
        coordinate = actual.coordinates.get(REPLICATE_DIM)
        if coordinate is None or coordinate.dims != (REPLICATE_DIM,):
            raise _ElementIssue(f"inputs.{role}", "Replicated data requires a one-dimensional replicate coordinate.")
        if replica is None:
            replica = coordinate
        elif replica.inline_values is not None and coordinate.inline_values is not None and (
            set(replica.inline_values) != set(coordinate.inline_values)
        ):
            raise _ElementIssue(f"inputs.{role}", "Replicate IDs differ from the other operation inputs.")

    outputs = {}
    resolved = registered.resolve_outputs(fitted_inputs, params)
    if isinstance(resolved, tuple):
        raise OperationParametersInvalid(resolved)
    for role, port in definition.outputs.items():
        fitted = resolved[role]
        if (source := schemas.get(port.carries)) is not None:
            if role not in registered.resolvers:
                inherited = carried_coordinates(source.coordinates, fitted.dimensions)
                fitted = fitted.model_copy(update={
                    "coordinates": inherited | fitted.coordinates,
                    "singleton_dimensions": tuple(dict.fromkeys((
                        *fitted.singleton_dimensions,
                        *(dim for dim in source.singleton_dimensions if dim in fitted.dimensions),
                    ))),
                })
            fitted = with_coordinate_value_labels(fitted, source.value_labels)
        outputs[role] = fitted
    return outputs, replica


def _indexed_output(
    output: DatasetPort, member_dimension: str | None,
    trials: tuple[Mapping[str, FieldDescriptor], Mapping[str, Mapping[str, str]]] | None,
    state: tuple[FieldDescriptor, Mapping[str, str]] | None, replica: FieldDescriptor | None, by_update: bool,
) -> DatasetPort:
    """``output`` with the coordinates and names of the Task's ``trials`` along ``member_dimension``, of the Model's
    ``state``, of its replicates and, ``by_update``, of the updates it is read at."""
    if trials is not None:
        fields, names = trials
        coordinates = carried_coordinates(fields, output.dimensions) | output.coordinates
        if member_dimension is not None and (members := fields.get(member_dimension)) is not None:
            coordinates[member_dimension] = coordinates[member_dimension].model_copy(
                update={"inline_values": members.inline_values},
            )
        output = with_coordinate_value_labels(output.model_copy(update={"coordinates": coordinates}), names)
    if state is not None:
        coordinate, labels = state
        output = with_coordinate_value_labels(
            output.model_copy(update={"coordinates": output.coordinates | {STATE_FIELD: coordinate}}),
            {STATE_FIELD: labels},
        )
    output = output.with_replicate_axis(replica) if replica is not None else output
    if by_update:
        output = output.model_copy(update={
            "variables": {
                name: field.model_copy(update={"dims": (UPDATE, *field.dims), "inline_values": None})
                for name, field in output.variables.items()
            },
            "coordinates": {UPDATE: UPDATE_COORDINATE, **output.coordinates},
        })
    return output


class _Lowerer:
    def __init__(
        self,
        key: RunKey,
        document_ids: Mapping[str, str],
        document_pointers: Mapping[str, str],
        read_document: Callable[[str], Document | None],
        step_inputs: Mapping[str, tuple[PlannedInput, ...]],
        datasets: Mapping[RunKey, DatasetStepSource],
        upstream: Mapping[ElementKey, PlannedElement],
        operations: OperationRegistry,
        regions: StoredRegionResolver,
        figure_templates: FigureTemplateRegistry,
        task_trial_fields: _TaskTrialFields,
        model_state_field: _ModelStateField,
        model_address_choices: _ModelAddressChoices,
        objective_bound: bool,
        keep: bool,
        share: SharedWork,
        analysis: Hashable,
    ):
        self.key = key
        self.keep = keep
        self.share = share
        self.analysis = analysis
        """A key of the resolved Analysis."""
        self.document_ids = document_ids
        self.document_pointers = document_pointers
        self.read_document = read_document
        self.step_inputs = step_inputs
        self.datasets = datasets
        self.upstream = upstream
        self.operations = operations
        self.regions = regions
        self.declarations: Mapping[str, AnalyzeInput] = {}
        self.element_names: dict[str, str] = {}
        self.composites: Mapping[str, Mapping[str, OperationDataset]] = {}
        """Each top-level composite's outputs, as the flat outputs they are."""
        self.figure_templates = figure_templates
        self.objective_bound = objective_bound
        self.objective_required = False
        self.task_trial_fields = task_trial_fields
        self.model_state_field = model_state_field
        self.model_address_choices = model_address_choices
        self.model_selector_choices: ModelSelectorChoices = {}
        self.elements: dict[str, list[PlannedElement]] = {}
        self.dataset_inputs: dict[bytes, _DatasetInput] = {}
        """Each dataset an element reads, by the source it names."""
        self.figures: dict[str, FigureDocument] = {}
        self.encoded: list[EncodedRequest] = []
        self.problems: list[ProjectDiagnostic] = []

    def of_analysis[T](self, part: tuple[str, ...], compute: Callable[[], T]) -> T:
        """Work that depends on the resolved Analysis alone; ``part`` names it within that."""
        return self.share(("analysis", self.analysis, *part), compute)

    @property
    def planned(self) -> dict[ElementKey, PlannedElement]:
        return {element.key: element for requests in self.elements.values() for element in requests}

    def dataset_ports(self) -> tuple[dict[str, DatasetPort], dict[str, dict[str, DatasetPort]]]:
        """Resolve the sources an author can bind to, with the same stack fields as a figure wire."""
        inputs = {}
        for name, declaration in self.declarations.items():
            if isinstance(declaration, AnalyzeDatasetInput):
                try:
                    inputs[name] = self._input(StepInput(input=name), f"inputs.{name}").port
                except _ElementIssue:
                    # The step input's own diagnostics explain a binding which does not resolve.
                    continue
        outputs: dict[str, dict[str, DatasetPort]] = {}
        sources = [
            (name, product, OperationDataset(element=name, product=product))
            for name, requests in self.elements.items() if COMPOSITE_SEPARATOR not in name
            for product in requests[0].datasets
        ] + [
            (name, product, source) for name, given in self.composites.items() for product, source in given.items()
            if source.element in self.elements
        ]
        for name, product, source in sources:
            try:
                port = self._input(source, f"{name}.{product}").port
            except _ElementIssue:
                # An operation may run even when its datasets cannot be read as one stack.
                continue
            outputs.setdefault(name, {})[product] = port
        return inputs, outputs

    def problem(
        self,
        path: str,
        detail: str,
        element: str | None = None,
        *,
        code: ResolutionCode = ResolutionCode.INVALID_PAYLOAD,
        document_path: str | None = None,
        missing_key: str | None = None,
        binding_parts: tuple[str, ...] | None = None,
        stated: NoSuchOutput | None = None,
    ) -> None:
        doc_path = max(
            (base for base in self.document_ids if path == base or path.startswith(base + ".")),
            key=len,
            default=None,
        )
        name = self.document_ids[doc_path] if doc_path is not None else None
        if name is not None and doc_path is not None and document_path is None and path.split(".", 4)[3:4] == ["figure"]:
            authored = compose_document(self.read_document, name, regions=self.regions)
            document_path = (
                "payload.path" if not isinstance(authored, ProjectDiagnostic)
                and authored.schema_id == STORED_FIGURE_DOCUMENT_SCHEMA_ID and is_figure_document_pin(authored.payload)
                else ".".join(("payload", *json_pointer_parts(self.document_pointers.get(doc_path)))) + path[len(doc_path):]
            )
        self.problems.append(
            ProjectDiagnostic(
                code,
                pointer(binding_parts) if binding_parts is not None and any("." in part for part in binding_parts) else path,
                detail,
                self.key.step,
                document=name,
                row=self.key.row,
                variant=self.key.variant,
                element=element,
                element_name=self.element_names.get(element) if element is not None else None,
                document_path=document_path,
                missing_key=missing_key,
                stated=stated,
            )
        )

    def _producer(self, binding: PlannedInput) -> PlannedElement | None:
        """The operation request a binding reads, in this card or in the card across an Analyze-to-Analyze edge."""
        key = binding.element
        if key is None:
            return None
        if key.run != self.key:
            return self.upstream.get(key)
        return next((element for element in self.elements.get(key.name, ()) if element.key == key), None)

    def _input(
        self,
        source: DatasetSource,
        path: str,
    ) -> _DatasetInput:
        """The bindings of a dataset input, its port, and the labelled entries the stacked dataset holds, derived once
        for the elements that read it."""
        key = to_json(source)
        if (known := self.dataset_inputs.get(key)) is None:
            known = self.dataset_inputs[key] = self._derived_input(source, path)
        return known

    def _derived_input(self, source: DatasetSource, path: str) -> _DatasetInput:
        if isinstance(source, OperationDataset):
            requests = None if source.unresolved else self.elements.get(source.element)
            if not requests:
                raise _ElementIssue(path, f"Unknown or unplannable operation {source.element!r}.")
            bindings = tuple(
                PlannedInput(
                    self.key,
                    InputMember(
                        key=producer.stack_key,
                        reference=ProductRef(request_id=producer.request_id, role=source.product),
                    ),
                    labels=producer.mapped, held=producer.numbers,
                    producer_element=source.element,
                    producer_member=producer.key.member,
                )
                for producer in requests
            )
            return self._bound_dataset(bindings, path)
        return self._bound_dataset(self._step_input(source, "dataset", path), path)

    def _bound_dataset(self, inputs: tuple[PlannedInput, ...], path: str) -> _DatasetInput:
        if any(binding.producer_element is not None for binding in inputs):
            return self._operation_outputs(inputs, path)
        ports = []
        for binding in inputs:
            reference = binding.member.reference
            assert isinstance(reference, ProductRef) and binding.producer is not None
            producer = self.datasets[binding.producer]
            evaluation = producer.spec
            if isinstance(evaluation, (SynthesisRequestSpec, DocumentTrainingRequestSpec)):
                if (port := producer.ports.get(reference.role)) is None:
                    raise _ElementIssue(path, f"{producer.step_label} declares no Dataset product {reference.role!r}.")
                ports.append(port)
                continue
            if (
                not isinstance(evaluation, EvaluationRequestSpec)
                or evaluation.evaluation_type != ROLLOUT_TYPE
            ):
                raise _ElementIssue(
                    path, f"States member {binding.member.key!r} requires a saved rollout Evaluate request."
                )
            ports.append(producer.ports.get(reference.role) or DatasetPort(schema_ids=(STATES_SCHEMA,)))
        return self._stacked_input(inputs, ports, path)

    def _read(self, reader: DatasetReader | None, role: str, source: _DatasetInput) -> _DatasetInput:
        """``source`` as ``reader``'s job opens it: each member of an Evaluate's ``states`` reading the items of the
        fields ``reader`` names, or of every field of the input when no reader declares them, and its port without
        the fields those items do not hold. A reader that names a field an operation output it reads does not hold,
        because that operation's job did not open it, is refused at its input."""
        names = [name for _, name in reader_fields(reader, role, source.port.dimensions)] if (
            reader is not None
        ) else [*source.port.variables, *source.port.coordinates]
        bindings = []
        opened: dict[int, tuple[FieldItems, tuple[str, ...], frozenset[str]]] = {}
        """What the reader opens of each distinct value of its producers' items, and the fields it leaves unopened."""
        carried: dict[str, str] = {}
        hidden: dict[str, str] = {}
        for binding in source.bindings:
            if binding.producer_element is not None:
                carried |= self._unopened(reader, role, binding, names)
                bindings.append(binding)
                continue
            producer = self.datasets.get(binding.producer) if binding.producer is not None else None
            if producer is None or producer.items is None:
                bindings.append(binding)
                continue
            held = producer.items
            if (read := opened.get(id(held))) is None:
                read = opened[id(held)] = self.share(
                    ("opened items", id(held), tuple(names)),
                    lambda held=held: (held, items := held.read(names), held.unopened(items)),
                )
                hidden |= {name: source.labels.get(name, name) for name in read[2]}
            bindings.append(replace(binding, items=read[1]))
        port = source.port
        if hidden:
            port = port.model_copy(update={
                "variables": {name: field for name, field in port.variables.items() if name not in hidden},
                "coordinates": {name: field for name, field in port.coordinates.items() if name not in hidden},
                "value_labels": {name: labels for name, labels in port.value_labels.items() if name not in hidden},
            })
        return replace(source, bindings=tuple(bindings), port=port, unopened=MappingProxyType(carried | hidden))

    def _unopened(
        self, reader: DatasetReader | None, role: str, binding: PlannedInput, names: Sequence[str],
    ) -> Mapping[str, str]:
        """The fields the operation output ``binding`` reads does not hold because its job did not open them; ``reader``
        is refused if it names one."""
        producer = self._producer(binding)
        reference = binding.member.reference
        if producer is None or not isinstance(reference, ProductRef):
            return {}
        unopened = producer.unopened.get(reference.role, {})
        if reader is not None and (name := next((name for name in names if name in unopened), None)) is not None:
            raise _ElementIssue(
                f"inputs.{role}", f"{producer.label or binding.producer_element} does not open {unopened[name]}.",
                stated=NoSuchOutput(producer=producer.request_id, output=unopened[name]),
            )
        return unopened

    def _stacked_input(
        self, inputs: tuple[PlannedInput, ...], ports: Sequence[DatasetPort], path: str,
    ) -> _DatasetInput:
        if len({schema for port in ports for schema in port.schema_ids}) != 1:
            raise _ElementIssue(path, "Selected datasets must use the same dataset schema.")
        entries = self._entries(inputs, path)
        fields = _fields(entries, path)
        labels = () if _alone(inputs) else tuple(fields)
        common, omitted = self.share(
            ("stacked ports", tuple(map(content_key, ports)), labels),
            lambda: shared_dataset_port(_without_stated_labels(ports, labels)),
        )
        names = self._names({"input": inputs})
        printed = {
            coordinate: printed_names(names.get(coordinate, {}))
            for coordinate, field in fields.items() if field.stack_kind in ("member", "axis")
        }
        port = self.share(
            ("stack port", content_key(common), content_key(fields), content_key(printed)),
            lambda: _stack_port(common, fields, printed),
        )
        return _DatasetInput(inputs, port, entries, omitted, {
            name: field.label
            for name, field in (*omitted.items(), *port.variables.items(), *port.coordinates.items()) if field.label
        })

    def _entries(self, inputs: tuple[PlannedInput, ...], path: str) -> _Entries:
        """The labelled entries of a stack of bindings, as ``stack_dataset_members`` lays them out at run time.

        A binding that reads an operation output holding labelled entries of its own contributes each of them, with
        its inner labels and its own, keyed by the inner key qualified by the binding's key. One output read alone
        with no labels is the dataset the operation made.
        """
        if _alone(inputs):
            producer = self._producer(inputs[0])
            return producer.entries if producer is not None else ()
        entries = []
        for binding in inputs:
            outer = SweepInputMember(binding.member.key, {
                name: authored if (authored := binding.coordinates.get(name)) is not None
                    and authored.value_id == label_id(label)
                else SweepCoordinate(label_id(label), value=label.value if isinstance(label, MemberLabel) else None)
                for name, label in binding.labels.items()
            })
            producer = self._producer(binding)
            if producer is None or not producer.entries:
                entries.append(outer)
                continue
            if len({inner.coordinates["element"].value_id for inner in producer.entries if "element" in inner.coordinates}) > 1:
                raise _ElementIssue(
                    path, f"Member {outer.key!r} already holds the outputs of several operations; "
                    "a list stacks one level of operation outputs.",
                )
            for inner in producer.entries:
                if differing := differing_labels(outer.coordinates, inner.coordinates):
                    raise _ElementIssue(
                        path, f"Member {outer.key!r} carries the labels {differing!r} with values its entries differ from.",
                    )
                # A member's element is an operation of its producer, an entry's one of an earlier step: never the same.
                for label in sorted((STEP_LABELS - {"element"}) & outer.coordinates.keys() & inner.coordinates.keys()):
                    own = binding.named[label]
                    held = producer.names[label][inner.coordinates[label].value_id]
                    if (own.key, own.kind, own.card) != (held.key, held.kind, held.card):
                        raise _ElementIssue(
                            path, f"Member {outer.key!r} has {label} {own.outside!r}, "
                            f"but holds an entry whose {label} is {held.outside!r}.",
                        )
                entries.append(SweepInputMember(
                    f"{outer.key}/{inner.key}", entry_coordinates(outer.coordinates, inner.coordinates),
                ))
        return tuple(entries) if any(entry.coordinates for entry in entries) else ()

    def _operation_outputs(
        self, inputs: tuple[PlannedInput, ...], path: str,
    ) -> _DatasetInput:
        """Operation outputs read by a wire or by a role, stacked flat by their labels."""
        ports = []
        flatten = not _alone(inputs)
        for binding in inputs:
            producer = self._producer(binding)
            reference = binding.member.reference
            if producer is None or not isinstance(reference, ProductRef):
                raise _ElementIssue(path, f"Unknown or unplannable operation {binding.producer_element!r}.")
            output = producer.datasets.get(reference.role)
            if output is None:
                raise _ElementIssue(
                    path, f"Operation {binding.producer_element!r} has no dataset product {reference.role!r}."
                )
            if flatten and producer.entries:
                layout = stack_layout(producer.entries)
                stacked, dimensions, labels = output, tuple(layout.dimensions), tuple(layout.fields())
                output = self.share(
                    ("unstacked port", content_key(stacked), dimensions, labels),
                    partial(_unstacked_port, stacked, dimensions, labels),
                )
            ports.append(output)
        return self._stacked_input(inputs, ports, path)

    def _step_input(
        self, source: DatasetSource, kind: str, path: str,
    ) -> tuple[PlannedInput, ...]:
        if not isinstance(source, StepInput):
            raise _ElementIssue(path, f"Connect an Analyze {kind} input role.")
        declaration = self.declarations.get(source.input)
        if declaration is None or declaration.kind != kind:
            raise _ElementIssue(path, f"Analyze input {source.input!r} does not declare {kind}.")
        if not (members := self.step_inputs.get(source.input)):
            raise _ElementIssue(path, f"Analyze input {source.input!r} has no binding.")
        return members

    def _inputs(
        self,
        sources: Mapping[str, DatasetSource],
        roles: set[str],
    ) -> dict[str, _DatasetInput]:
        self._check_roles(sources, roles)
        return {role: self._input(sources[role], f"inputs.{role}") for role in sorted(roles)}

    @staticmethod
    def _check_roles(sources: Mapping[str, DatasetSource], roles: set[str]) -> None:
        if unknown := sources.keys() - roles:
            role = min(unknown)
            raise _ElementIssue(f"inputs.{role}", f"Unknown input {role!r}.")
        if missing := roles - sources.keys():
            role = min(missing)
            raise _ElementIssue(f"inputs.{role}", f"Required input {role!r} is missing.")

    def _names(self, inputs: Mapping[str, tuple[PlannedInput, ...]]) -> dict[str, dict[str, LabelName]]:
        names = _merged(*(
            producer.names
            for bindings in inputs.values() for binding in bindings
            if (producer := self._producer(binding)) is not None
        ), _names(inputs))
        for bindings in inputs.values():
            for binding in bindings:
                for axis, coord in binding.coordinates.items():
                    if axis not in binding.named and coord.value_id not in (named := names.setdefault(axis, {})):
                        named[coord.value_id] = LabelName(coord.value_id, sweep_value_name(coord), kind="row")
                if binding.producer is None or (evaluation := self.datasets.get(binding.producer)) is None:
                    continue
                for label, held in evaluation.names.items():
                    names[label] = {**held, **names.get(label, {})}
                name = evaluation.name
                if evaluation.condition is not None:
                    if name.label is None:
                        name = replace(evaluation.step, key=name.key, kind=name.kind)
                    names.setdefault("condition", {}).setdefault(evaluation.condition, name)
                names.setdefault(MEMBER, {}).setdefault(binding.member.key, name)
        return names

    def _omitted_reads(
        self, reader: DatasetReader, role: str, source: _DatasetInput,
    ) -> tuple[OmittedDatasetField, ...]:
        if not source.omitted:
            return ()
        return tuple(omitted_field_errors(
            reader, role, source.port.dimensions, source.omitted,
            [binding.member.key for binding in source.bindings],
            self._dataset_input_names(role, source.bindings, source.labels),
        ))

    def _dataset_input_names(
        self, role: str, bindings: tuple[PlannedInput, ...], fields: Mapping[str, str],
        names: LabelNames | None = None,
    ) -> DatasetInputNames:
        """Use the names already projected by Plan when a stack needs to identify members."""
        names = self._names({role: bindings}) if names is None else names
        members = printed_names(names.get(MEMBER, {}))
        printed = {label: printed_names(values) for label, values in names.items()}
        sources = printed_names({
            binding.member.key: binding.named.get("source", LabelName(binding.member.key, kind="row"))
            for binding in bindings
        })
        shown = {}
        for binding in bindings:
            key = binding.member.key
            element = self._producer(binding)
            if key in members:
                shown[key] = members[key]
            elif element is not None:
                mapped = [
                    printed[label][label_id(value)] for label, value in element.mapped.items()
                    if label_id(value) in printed.get(label, {})
                ]
                shown[key] = " · ".join(mapped) or LabelName(key, element.label, kind="element").printed
            else:
                shown[key] = sources[key]
        return DatasetInputNames(members=shown, fields=dict(fields))

    def _record(
        self,
        name: str,
        spec: AnalysisRequestSpec | RenderRequestSpec,
        inputs: Mapping[str, tuple[PlannedInput, ...]],
        outputs: Mapping[str, DatasetPort | PlotlyFigurePort | TablePort],
        label: str | None,
        names: Mapping[str, Mapping[str, LabelName]],
        datasets: Mapping[str, _DatasetInput],
        *,
        member: str | None = None,
        mapped: Mapping[str, PlannedLabel] = MappingProxyType({}),
        stack_key: str = ALONE_KEY,
        entries: _Entries = (),
        table_dataset: DatasetPort | None = None,
        keep: bool = True,
        unopened: Mapping[str, Mapping[str, str]] = MappingProxyType({}),
    ) -> None:
        kind = "analyze" if isinstance(spec, AnalysisRequestSpec) else "render"
        stated, numbers = stated_inputs(kind, inputs)
        if isinstance(spec, RenderRequestSpec):
            printed = _printed_labels(spec.document, {role: source.port for role, source in datasets.items()})
            spec = spec.model_copy(update={"names": {
                label: {
                    str(numbers[identity]): name for value, name in printed_names(values).items()
                    if (identity := StepIdentity(value)) in numbers
                } if label in STEP_LABELS else printed_names(values)
                for label, values in sorted(names.items()) if label in printed
            }})
        encoded = encode_request(spec, stated)
        self.elements.setdefault(name, []).append(PlannedElement(
            ElementKey(self.key, name, member),
            kind,
            encoded.id,
            MappingProxyType(dict(inputs)),
            MappingProxyType(dict(outputs)),
            MappingProxyType({name: MappingProxyType(dict(values)) for name, values in names.items()}),
            MappingProxyType(dict(mapped)),
            entries,
            label,
            input_names=MappingProxyType({
                role: self._dataset_input_names(
                    role, bindings, datasets[role].labels if role in datasets else {},
                    names if len(inputs) == 1 else None,
                )
                for role, bindings in inputs.items()
            }),
            view_document=spec.document if isinstance(spec, RenderRequestSpec) else None,
            table_dataset=table_dataset,
            keep=keep,
            unopened=unopened,
            numbers=numbers,
            stack_key=stack_key,
        ))
        self.encoded.append(encoded)

    def _groups(
        self, role: str, takes: str | WholeDimensions, bindings: tuple[PlannedInput, ...], params, path: str,
    ) -> tuple[_Group, ...] | None:
        """The members of a role each mapped request reads, or None when the port takes the whole stack."""
        if takes == "all":
            return None
        expands = [
            binding.member.key for binding in bindings
            if (producer := self._producer(binding)) is not None and len(producer.entries) > 1
        ]
        names = tuple(dict.fromkeys(label for binding in bindings for label in binding.labels))
        if not names and not expands:
            return None
        if takes == "one":
            if expands:
                raise _ElementIssue(
                    path, f"Input {role!r} takes one member, but {expands[0]!r} holds several; "
                    "map the operation that made it.",
                )
            return tuple(_Group({label: binding.labels.get(label) for label in names}, (binding,))
                         for binding in bindings)
        assert isinstance(takes, WholeDimensions)
        listed = getattr(params, takes.parameter)
        if not isinstance(listed, (list, tuple)) or not all(isinstance(item, str) for item in listed):
            raise _ElementIssue(f"params.{takes.parameter}", "Dimensions are a list of label names.")
        inner = {label for binding in bindings if (producer := self._producer(binding)) is not None
                 for entry in producer.entries for label in entry.coordinates}
        if unknown := sorted(set(listed) - set(names) - inner):
            raise _ElementIssue(
                f"params.{takes.parameter}", f"Input {role!r} has no label dimensions {unknown!r}.",
            )
        whole = set(listed)
        whole |= {label for label in names if label not in whole and _function_of(label, whole, bindings)} if whole else set()
        if mapped_inner := sorted(inner - whole):
            raise _ElementIssue(
                path, f"Input {role!r} holds {mapped_inner!r} inside one operation output; "
                "map the operation that made it.",
            )
        mapped = tuple(label for label in names if label not in whole)
        if not mapped:
            return None
        groups: dict[tuple[str | None, ...], list[PlannedInput]] = {}
        for binding in bindings:
            groups.setdefault(tuple(_value_id(binding.labels.get(label)) for label in mapped), []).append(binding)
        return tuple(
            _Group({label: grouped[0].labels.get(label) for label in mapped}, tuple(grouped))
            for grouped in groups.values()
        )

    @staticmethod
    def _paired(groups: Mapping[str, tuple[_Group, ...]], path: str) -> list[dict[str, _Group]]:
        """Combinations of one group per mapped role that agree on the labels they share."""
        combinations: list[dict[str, _Group]] = [{}]
        for role, role_groups in groups.items():
            paired = []
            for combination in combinations:
                for group in role_groups:
                    if all(
                        _value_id(other.labels[label]) == _value_id(group.labels[label])
                        for other in combination.values() for label in other.labels.keys() & group.labels.keys()
                    ):
                        paired.append(combination | {role: group})
            combinations = paired
        used = {(role, id(group)) for combination in combinations for role, group in combination.items()}
        if any((role, id(group)) not in used for role, role_groups in groups.items() for group in role_groups):
            raise _ElementIssue(path, "Mapped inputs do not pair one to one by their shared labels.")
        return combinations

    def _operation_ports(
        self, registered: RegisteredOperation, inputs: Mapping[str, tuple[PlannedInput, ...]],
        schemas: Mapping[str, DatasetPort], sources: Mapping[str, DatasetSource], params: BaseModel,
        entries: Mapping[str, _Entries],
    ) -> dict[str, DatasetPort]:
        definition = registered.definition
        model_role = next((role for role, port in definition.inputs.items() if isinstance(port, ModelPort)), None)
        model = inputs[model_role][0] if model_role is not None else None
        replicas = replica_coordinate(model.model_replicas) if model is not None else None
        stacks = {
            role: tuple(stack_layout(held).dimensions) for role, held in entries.items() if held
        } if registered.resolvers else {}
        fitted, replica = self.share(
            ("operation ports", definition.key, content_key(params), content_key(schemas), content_key(stacks),
             content_key(replicas)),
            lambda: _fitted_outputs(registered, params, schemas, stacks, replicas),
        )
        by_update = model is not None and isinstance(model.member.reference, ProductRef) and isinstance(
            model.member.reference.select, UpdateSeriesMember,
        )
        outputs = {}
        for role, port in definition.outputs.items():
            trials = state = None
            if port.member_dimension is not None:
                assert port.carries is not None and model is not None
                task_source = sources[port.carries]
                assert isinstance(task_source, StepInput)
                try:
                    trials = self.task_trial_fields(
                        task_source.input, inputs[port.carries][0], model, port.member_dimension,
                        registered.input_driver(params),
                    )
                except (KeyError, ValueError) as error:
                    raise _ElementIssue(f"inputs.{port.carries}", str(error)) from error
            if port.model_state_dimension is not None:
                assert model_role is not None and model is not None and registered.prepared_task is not None
                model_source = sources[model_role]
                assert isinstance(model_source, StepInput)
                task_role, _ = registered.prepared_task
                try:
                    state = self.model_state_field(
                        model_source.input, inputs[task_role][0], model, port.model_state_dimension,
                        registered.input_driver(params),
                    )
                except (KeyError, ValueError) as error:
                    raise _ElementIssue(f"inputs.{model_role}", str(error)) from error
            outputs[role] = self.share(
                ("indexed output", content_key(fitted[role]), port.member_dimension, content_key(trials),
                 content_key(state), content_key(replica), by_update),
                partial(_indexed_output, fitted[role], port.member_dimension, trials, state, replica, by_update),
            )
        return outputs

    def _operation_datasets(
        self, inputs: Mapping[str, tuple[PlannedInput, ...]], datasets: Mapping[str, _DatasetInput],
        readers: Mapping[str, DatasetReader | None],
    ) -> dict[str, _DatasetInput]:
        """The datasets one invocation reads, as its job opens them."""
        return {
            role: source if inputs[role] == source.bindings
            else self._read(readers[role], role, self._bound_dataset(inputs[role], f"inputs.{role}"))
            for role, source in datasets.items()
        }

    def _refuse_omitted_reads(
        self, name: str, path: str, reads: Iterable[tuple[DatasetReader, str, _DatasetInput]],
    ) -> bool:
        """Report each omission once, over every input and invocation of an element."""
        problems = dict.fromkeys(
            (error.path, str(error)) for read in reads for error in self._omitted_reads(*read)
        )
        for field, detail in problems:
            self.problem(f"{path}.{field}", detail, name)
        return bool(problems)

    def _operation_shape(
        self, registered: RegisteredOperation, params: BaseModel,
        inputs: Mapping[str, tuple[PlannedInput, ...]], datasets: Mapping[str, _DatasetInput],
        sources: Mapping[str, DatasetSource],
    ) -> tuple[dict[str, DatasetPort], _Entries]:
        """Check one invocation's actual inputs and derive its output port and carried entries."""
        definition = registered.definition
        schemas = {}
        entries = {}
        for role, source in datasets.items():
            path = f"inputs.{role}"
            expected = registered.port(role, params)
            schemas[role] = source.port
            entries[role] = source.entries
            operation_output = any(binding.producer_element is not None for binding in source.bindings)
            try:
                fitted = self.share(
                    ("required port", content_key(source.port), definition.key, role, operation_output),
                    partial(require_dataset_port, source.port, expected, fields=operation_output),
                )
                if expected.schema_ids != "any":
                    for parameter, requirement in expected.for_dimensions(fitted.dimensions).selected_variables.items():
                        if parameter not in registered.variable_refusals:
                            name = getattr(params, parameter)
                            if operation_output:
                                require_dataset_fields(fitted.variables, {name: chosen_field(name, requirement)})
                            elif (field := fitted.variables.get(name)) is not None:
                                stacking_dimensions(name, field, chosen_field(name, requirement))
            except ValueError as error:
                raise _ElementIssue(path, diagnostic_detail(error)) from error
            for setting, selector in expected.selectors.items():
                if isinstance(selector, str) and selector in TASK_VARIABLE_SELECTORS:
                    _check_task_variables(setting, getattr(params, setting), fitted)
                    continue
                if not isinstance(selector, CoordinateValues) or not (selected := getattr(params, setting)):
                    continue
                field = fitted.coordinates.get(selector.coordinate)
                if field is None or field.inline_values is None:
                    raise _ElementIssue(f"params.{setting}", "The input does not declare these coordinate members.")
                try:
                    state_component_indices(field.inline_values, selected)
                except ValueError as error:
                    raise _ElementIssue(f"params.{setting}", str(error)) from error
        outputs = self._operation_ports(registered, inputs, schemas, sources, params, entries)
        carries_stack = registered.resolvers.keys() < outputs.keys() or any(MEMBER in port.coordinates for port in outputs.values())
        return outputs, _carried(entries, outputs) if carries_stack else ()

    def _collect_model_choices(
        self, name: str, element: OperationElement, registered: RegisteredOperation,
        inputs: Mapping[str, tuple[PlannedInput, ...]], driver: InputDriver | None,
    ) -> None:
        definition = registered.definition
        task = None
        if registered.prepared_task is not None:
            if not (tasks := inputs.get(registered.prepared_task[0])):
                return
            task = tasks[0]
        for role, port in definition.inputs.items():
            if not isinstance(port, ModelPort) or not (models := inputs.get(role)):
                continue
            source = element.inputs[role]
            assert isinstance(source, StepInput)
            for setting, kind in port.selectors.items():
                try:
                    if kind == "model_states":
                        (output,) = definition.outputs.values()
                        assert task is not None and output.model_state_dimension is not None
                        _, labels = self.model_state_field(
                            source.input, task, models[0], output.model_state_dimension, driver,
                        )
                        choices = tuple(labels.items())
                    else:
                        choices = self.model_address_choices(
                            source.input, task, models[0], registered, setting, kind, driver,
                        )
                except (KeyError, ValueError) as error:
                    raise _ElementIssue(f"inputs.{role}", str(error)) from error
                literals = tuple((choice.value, choice.label) for choice in port.literal_choices.get(setting, ()))
                self.model_selector_choices.setdefault(name, {})[setting] = (*choices, *literals)

    def _check_model_choices(self, name: str, params: BaseModel) -> None:
        for setting, choices in self.model_selector_choices.get(name, {}).items():
            selected = getattr(params, setting)
            many = isinstance(selected, (tuple, list))
            for index, item in enumerate(selected if many else (selected,)):
                value = item.model_dump(mode="json") if isinstance(item, ModelAddress) else item
                if any(same_typed_value(value, choice) for choice, _ in choices):
                    continue
                suffix = f".{index}" if many else ""
                raise _ElementIssue(
                    f"params.{setting}{suffix}", "Choose a member of the bound Model accepted by this setting.",
                )

    def operation(self, name: str, element: OperationElement) -> None:
        path = element_path("operations", name)
        try:
            registered = self.operations.resolve(element.operation)
        except UnknownDeclaration as error:
            self.problem(path + ".operation", str(error.args[0]), name, missing_key=error.key)
            return
        try:
            definition = registered.value.definition
            inputs = {
                role: self._step_input(element.inputs[role], port.kind, f"inputs.{role}")
                for role, port in definition.inputs.items()
                if not isinstance(port, DatasetPort) and role in element.inputs
            }
            try:
                params, spec = self.of_analysis(
                    ("operation", element.operation, to_json(element.params)),
                    lambda: _operation_spec(registered, element),
                )
            except ValidationError:
                self._collect_model_choices(name, element, registered.value, inputs, None)
                raise
            self._collect_model_choices(name, element, registered.value, inputs, registered.value.input_driver(params))
            self._check_model_choices(name, params)
            requires_objective = definition.requires_objective(params)
            self.objective_required |= requires_objective
            roles = registered.value.input_ports(params)
            if isinstance(roles, tuple):
                raise OperationParametersInvalid(roles)
            self._check_roles(element.inputs, set(roles))
            readers = {
                role: registered.value.reader(role, params) if isinstance(expected, DatasetInputPort) else None
                for role, expected in roles.items() if isinstance(expected, DatasetPort)
            }
            datasets = {}
            for role, reader in readers.items():
                datasets[role] = self._read(reader, role, self._input(element.inputs[role], f"inputs.{role}"))
                inputs[role] = datasets[role].bindings
            if requires_objective:
                if objective := self.step_inputs.get("objective"):
                    inputs["objective"] = objective
                elif self.objective_bound:
                    return
                elif not any(
                    isinstance(inputs[role][0].member.reference, ProductRef)
                    for role, port in definition.inputs.items() if isinstance(port, ModelPort)
                ):
                    if not any(problem.path == "inputs.objective" for problem in self.problems):
                        self.problem("inputs.objective", "Choose an Objective document.", code=ResolutionCode.BAD_REFERENCE)
                    return
            ports = {role: port for role, port in roles.items() if isinstance(port, DatasetInputPort)}
            groups = {
                role: grouped for role, port in ports.items()
                if (grouped := self._groups(role, port.takes, inputs[role], params, f"inputs.{role}")) is not None
            }
            names = self._names(inputs)
            keep = self.keep if element.keep is None else element.keep

            def omits(invocations: Iterable[Mapping[str, _DatasetInput]]) -> bool:
                return self._refuse_omitted_reads(name, path, (
                    (reader, role, source)
                    for invocation in invocations for role, source in invocation.items()
                    if (reader := readers[role]) is not None
                ))

            if not groups:
                if omits([datasets]):
                    return
                outputs, entries = self._operation_shape(registered.value, params, inputs, datasets, element.inputs)
                self._record(
                    name, spec, inputs, outputs, element.label, names, datasets,
                    entries=entries, keep=keep, unopened=_restricted(definition.outputs, datasets),
                )
                return
            invocations = []
            for combination in self._paired(groups, "inputs"):
                mapped = {
                    label: value for group in combination.values() for label, value in group.labels.items()
                    if value is not None
                }
                labels = {label for group in combination.values() for label in group.labels}
                request = {
                    role: tuple(_stripped(binding, labels) for binding in combination[role].bindings)
                    if role in combination else bindings
                    for role, bindings in inputs.items()
                }
                invocations.append((mapped, request, self._operation_datasets(request, datasets, readers)))
            if omits(read for _, _, read in invocations):
                return
            requests = [
                (mapped, request, read, *self._operation_shape(registered.value, params, request, read, element.inputs))
                for mapped, request, read in invocations
            ]
            members = _member_ids([mapped for mapped, *_ in requests], names)
            if len(set(members)) != len(requests):
                raise _ElementIssue("inputs", "Mapped requests repeat one combination of labels.")
            # The members before they are split, so that a key depends on no request id.
            numbers = request_numbers(
                (binding.steps, binding.held) for role in sorted(groups) for binding in inputs[role]
            )
            for member, (mapped, request, read, outputs, inner) in zip(members, requests, strict=True):
                key = ",".join(
                    f"{label}={label_id(value) if isinstance(value, MemberLabel) else numbers[value]}"
                    for label, value in mapped.items()
                )
                self._record(
                    name, spec, request, outputs, element.label, names, read,
                    member=member, mapped=mapped, stack_key=key or ALONE_KEY, entries=inner, keep=keep,
                    unopened=_restricted(definition.outputs, read),
                )
        except ValidationError as error:
            for failure in validation_failures(error):
                below = failure.path() if failure.loc[:1] == ("inputs",) else failure.path("params")
                self.problem(f"{path}.{below}", failure.message, name)
        except OperationParametersInvalid as error:
            for failure in error.failures:
                below = failure.path() if failure.loc[:1] == ("inputs",) else failure.path("params")
                self.problem(f"{path}.{below}", failure.message, name)
        except _ElementIssue as error:
            self.problem(
                f"{path}.{error.path}" if error.path else path, str(error), name, code=error.code, stated=error.stated,
            )
        except ValueError as error:
            self.problem(path, diagnostic_detail(error), name)

    def table_view(self, name: str, element: TableElement) -> None:
        path = f"payload.views.{name}"
        ((role, source),) = element.inputs.items()
        table = TableDocument(dataset=role, **element.table.model_dump())
        try:
            dataset = self._read(table, role, self._input(source, f"inputs.{role}"))
        except _ElementIssue as error:
            self.problem(f"{path}.{error.path}", str(error), name, code=error.code, stated=error.stated)
            return
        inputs = {role: dataset.bindings}
        if self._refuse_omitted_reads(name, f"{path}.table", [(table, role, dataset)]):
            return
        try:
            stacked = tuple(stack_layout(dataset.entries).dimensions) if dataset.entries else ()
            validate_table_bindings(table, dataset.port, stacked=stacked)
        except TableBindingError as error:
            self.problem(f"{path}.table.{error.path}", str(error), name)
            return
        self._record(
            name, RenderRequestSpec(document=table), inputs, {TABLE_ROLE: TablePort()}, element.label,
            self._names(inputs), {role: dataset}, table_dataset=dataset.port,
        )

    def figure_view(self, name: str, element: FigureElement[JsonValue]) -> None:
        path = f"payload.views.{name}"
        figure_path = path + ".figure"
        document = self.document_ids.get(figure_path)
        if document is not None:
            authored = self.read_document(document)
            assert authored is not None
            schema = authored.schema_id
            if schema != STORED_FIGURE_DOCUMENT_SCHEMA_ID:
                self.problem(
                    figure_path, f"Expected {STORED_FIGURE_DOCUMENT_SCHEMA_ID!r}, found {schema!r}.", name,
                    code=ResolutionCode.INVALID_DOCUMENT, document_path="schema",
                )
                return
        validation_path = figure_path
        try:
            if isinstance(element.figure, dict) and "template" in element.figure:
                reference = FigureTemplateRef.model_validate(element.figure)
                registry = self.figure_templates
                try:
                    registration = registry.resolve(reference.template)
                except UnknownDeclaration as error:
                    self.problem(figure_path + ".template", str(error.args[0]), name, missing_key=error.key)
                    return
                if registration is None:
                    self.problem(
                        figure_path + ".template", missing_declaration("figure template", reference.template), name,
                    )
                    return
                validation_path = figure_path + ".settings"
                settings = registration.settings_model.model_validate(reference.settings)
                validation_path = figure_path
                figure = self.of_analysis(("figure", name), lambda: registration.function(settings))
            else:
                figure = self.of_analysis(("figure", name), lambda: read_payload(StoredFigureDocument, element.figure).lower())
        except ValidationError as error:
            for failure in validation_failures(error):
                location = failure.loc
                if location[:1] == ("layers",) and location[2:3] in {
                    ("line",), ("band",), ("trajectory",), ("points",), ("rule",), ("span",),
                }:
                    location = (*location[:2], *location[3:])
                self.problem(
                    ".".join(map(str, (validation_path, *location))), failure.message, name,
                    code=ResolutionCode.INVALID_DOCUMENT if document else ResolutionCode.INVALID_PAYLOAD,
                )
            return
        self.figures[name] = figure
        try:
            datasets = {
                role: self._read(figure, role, dataset)
                for role, dataset in self._inputs(element.inputs, set(figure.data)).items()
            }
        except _ElementIssue as error:
            self.problem(f"{path}.{error.path}", str(error), name, code=error.code, stated=error.stated)
            return
        try:
            schemas = {role: dataset.port for role, dataset in datasets.items()}
            problems: dict[str, OmittedDatasetField | FigureBindingError] = {
                error.path: error for role, dataset in datasets.items()
                for error in self._omitted_reads(figure, role, dataset)
            }
            for error in figure_binding_errors(figure, schemas):
                problems.setdefault(error.path, error)
            if problems:
                for error in problems.values():
                    binding = error.parts if isinstance(error, FigureBindingError) else None
                    parts = (*figure_path.split("."), *binding) if binding is not None else None
                    self.problem(f"{figure_path}.{error.path}", str(error), name, binding_parts=parts)
                return
            inputs = {role: dataset.bindings for role, dataset in datasets.items()}
            self._record(
                name,
                RenderRequestSpec(document=figure),
                inputs,
                {PLOTLY_FIGURE_ROLE: PlotlyFigurePort()},
                element.label,
                self._names(inputs),
                datasets,
            )
        except ValueError as error:
            self.problem(figure_path, diagnostic_detail(error), name)


def lower_analyze(
    key: RunKey,
    payload: Payload,
    document_ids: Mapping[str, str],
    document_pointers: Mapping[str, str],
    read_document: Callable[[str], Document | None],
    document_problems: tuple[ProjectDiagnostic, ...],
    step_inputs: Mapping[str, tuple[PlannedInput, ...]],
    datasets: Mapping[RunKey, DatasetStepSource],
    upstream: Mapping[ElementKey, PlannedElement],
    operations: OperationRegistry,
    regions: StoredRegionResolver,
    *,
    figure_templates: FigureTemplateRegistry,
    objective_bound: bool = False,
    keep: bool,
    task_trial_fields: _TaskTrialFields,
    model_state_field: _ModelStateField,
    model_address_choices: _ModelAddressChoices,
    share: SharedWork,
) -> tuple[
    dict[ElementKey, PlannedElement], list[EncodedRequest], list[ProjectDiagnostic], dict[str, FigureDocument],
    dict[str, DatasetPort], dict[str, dict[str, DatasetPort]], bool, ModelSelectorChoices,
    Mapping[str, Mapping[str, OperationDataset]],
]:
    lower = _Lowerer(
        key, document_ids, document_pointers, read_document, step_inputs, datasets, upstream, operations, regions,
        figure_templates, task_trial_fields, model_state_field, model_address_choices, objective_bound, keep, share,
        content_key(payload),
    )
    lower.problems.extend(document_problems)
    try:
        # Each figure validates below so a bad figure leaves its siblings plannable.
        document = lower.of_analysis(("document",), lambda: AnalysisDocument[JsonValue].model_validate(payload))
    except ValidationError as error:
        for failure in validation_failures(error):
            failure = failure._replace(loc=untagged_location(failure.loc))
            location = failure.loc
            element = (
                str(location[1])
                if len(location) >= 2 and location[0] in ("operations", "views")
                else None
            )
            lower.problem(failure.path("payload"), failure.message, element)
        return lower.planned, lower.encoded, lower.problems, lower.figures, {}, {}, False, {}, {}

    flat = lower.of_analysis(("flat",), lambda: flatten_analysis(document))
    lower.declarations = document.inputs
    lower.composites = flat.composites
    lower.element_names = {
        name: item.label
        for items in (flat.operations, flat.views) for name, item in items.items()
    }
    for issue in flat.issues:
        lower.problem(issue.path, str(issue), issue.element, code=ResolutionCode.BAD_REFERENCE)
    graph = TopologicalSorter()
    for name, element in sorted(flat.operations.items()):
        graph.add(
            name,
            *sorted(
                {
                    source.element
                    for source in element.inputs.values()
                    if isinstance(source, OperationDataset) and not source.unresolved
                    and source.element in flat.operations
                }
            ),
        )
    cycle = set()
    try:
        graph.prepare()
    except CycleError as error:
        members = error.args[1]
        cycle = set(members)
        detail = "Operation dependency cycle: " + " -> ".join(members)
        for name in sorted(cycle):
            lower.problem(
                element_path("operations", name) + ".inputs", detail, name, code=ResolutionCode.BAD_REFERENCE
            )
    visited = set(cycle)
    while graph.is_active():
        for name in graph.get_ready():
            lower.operation(name, flat.operations[name])
            graph.done(name)
            visited.add(name)
    for name in sorted(flat.operations.keys() - visited):
        lower.problem(
            element_path("operations", name) + ".inputs",
            "An input depends on an operation dependency cycle.",
            name,
            code=ResolutionCode.BAD_REFERENCE,
        )
    refused = {problem.element for problem in document_problems}
    for name, element in sorted(flat.views.items()):
        if name in refused:
            continue
        if isinstance(element, TableElement):
            lower.table_view(name, element)
        else:
            lower.figure_view(name, element)
    inputs, outputs = lower.dataset_ports()
    return (
        lower.planned, lower.encoded, lower.problems, lower.figures, inputs, outputs,
        lower.objective_required, lower.model_selector_choices, lower.composites,
    )
