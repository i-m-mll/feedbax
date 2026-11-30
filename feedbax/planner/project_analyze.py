"""Lower a resolved Analyze row through declared dataset and request contracts."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from graphlib import CycleError, TopologicalSorter
from types import MappingProxyType
from typing import TYPE_CHECKING

from pydantic import BaseModel, JsonValue, ValidationError

from feedbax.application.stored_regions import compose_document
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
)
from feedbax.contracts.base import validation_failures
from feedbax.contracts.canonical_json import canonical_json_v2_bytes
from feedbax.contracts.dataset_readers import (
    DatasetInputNames, DatasetReader, OmittedDatasetField, OperationReads, check_omitted_fields, reader_fields,
)
from feedbax.contracts.figure_document import (
    STORED_FIGURE_DOCUMENT_SCHEMA_ID,
    PLOTLY_FIGURE_ROLE,
    FigureBindingError,
    StoredFigureDocument,
    FigureDocument,
    FigureTemplateRef,
    PlotlyFigurePort,
    is_figure_document_pin,
    layer_encodings,
    validate_figure_bindings,
    VariableBinding,
)
from feedbax.contracts.dataset import REPLICATE_DIM, FieldDescriptor, replica_coordinate
from feedbax.contracts.member_stack import MEMBER, OmittedField, labelled_members, shared_dataset_port, stack_layout
from feedbax.contracts.operation import (
    DatasetInputPort, DatasetOutputPort, DatasetPort, ModelPort, OperationDefinition, WholeDimensions,
    operation_input_port, require_dataset_fields, require_dataset_port,
)
from feedbax.contracts.project import Document, Payload, json_pointer_parts
from feedbax.planner.project_plan import (
    ElementKey,
    LabelName,
    LabelNames,
    label_value_names,
    PlannedElement,
    PlannedInput,
    RunKey,
)
from feedbax.contracts.project_resolution import ProjectDiagnostic, ResolutionCode
from feedbax.contracts.request_identity import EncodedRequest, encode_request
from feedbax.contracts.project_sweep import SweepInputMember, sweep_value_name
from feedbax.contracts.request_refs import InputMember, MemberLabel, ProductRef
from feedbax.contracts.request_specs import (
    AnalysisRequestSpec,
    EvaluationRequestSpec,
    RenderRequestSpec,
    RequestSpec,
    SynthesisRequestSpec,
)
from feedbax.contracts.rollout import ROLLOUT_TYPE, RolloutParameters, authored_variation
from feedbax.contracts.table_document import TABLE_ROLE, TableBindingError, TableDocument, TablePort, validate_table_bindings
from feedbax.plugins.declarations import UnknownDeclaration, missing_declaration

if TYPE_CHECKING:
    from feedbax.analysis.operations import OperationRegistry
    from feedbax.plot.templates import FigureTemplateRegistry


def _names(inputs: Mapping[str, tuple[PlannedInput, ...]]) -> dict[str, dict[str, LabelName]]:
    """What each step-valued label value ID of ``inputs`` names."""
    names: dict[str, dict[str, LabelName]] = {}
    for bindings in inputs.values():
        for binding in bindings:
            for label, name in binding.named.items():
                if (value := binding.member.labels.get(label)) is not None:
                    names.setdefault(label, {})[value.value_id] = name
    return names


def _merged(*tables: LabelNames) -> dict[str, dict[str, LabelName]]:
    merged: dict[str, dict[str, LabelName]] = {}
    for table in tables:
        for label, names in table.items():
            merged.setdefault(label, {}).update(names)
    return merged


def _condition_label(params: RolloutParameters) -> str | None:
    """Display authored variation values for a rollout whose row has no label."""
    values = {}
    for _, edit in authored_variation(params.variation):
        value = edit.value
        if edit.path == "task" and isinstance(value, dict):
            for key in tuple(values):
                if key.startswith("task."):
                    del values[key]
            values["task"] = value.get("id") or value.get("type")
            values.update((f"task.{key}", item) for key, item in value.get("params", {}).items())
            for variable in value.get("variables", ()):
                if isinstance(expression := variable["value"], dict) and expression.get("kind") == "literal":
                    values[f"task.{variable['name']}"] = expression["value"]
        else:
            name = edit.path.removeprefix("graph.nodes.").replace(".params.", ".")
            if isinstance(value, dict) and value.get("kind") == "literal":
                value = value["value"]
            values[name] = "removed" if edit.op == "remove" else value
    return ", ".join(
        f"{name}={value if isinstance(value, str) else canonical_json_v2_bytes(value).decode()}"
        for name, value in values.items()
    ) or None


def _printed_labels(document: FigureDocument | TableDocument) -> set[str]:
    """The coordinates the rendered view prints or matches by their display names."""
    if isinstance(document, TableDocument):
        labels = set(document.select)
        for column in document.columns:
            if isinstance(value := column.value, VariableBinding):
                labels.update(value.select)
                labels.add(value.variable)
            else:
                labels.add(value)
        return labels
    used = set()
    for layer in document.layers:
        used.update(layer.group, layer.select)
        for channel, encoding in layer_encodings(layer):
            used.update(getattr(encoding, "select", {}))
            if channel == "color":
                used.add(encoding if isinstance(encoding, str) else encoding.variable)
    return used


class _ElementIssue(ValueError):
    def __init__(self, path: str, detail: str):
        super().__init__(detail)
        self.path = path


type _Entries = tuple[SweepInputMember, ...]


@dataclass(frozen=True)
class _DatasetInput:
    bindings: tuple[PlannedInput, ...]
    port: DatasetPort
    entries: _Entries
    sources: Mapping[str, DatasetPort]
    omitted: Mapping[str, OmittedField]


def _fields(entries: _Entries, path: str) -> dict[str, FieldDescriptor]:
    try:
        return stack_layout(entries).fields() if entries else {}
    except ValueError as error:
        raise _ElementIssue(path, str(error)) from error


def _function_of(label: str, whole: set[str], bindings: tuple[PlannedInput, ...]) -> bool:
    """Whether a label's value is fixed by the values of ``whole``, so that it is a coordinate along them."""
    seen: dict[tuple[str | None, ...], str | None] = {}
    for binding in bindings:
        labels = binding.member.labels
        key = tuple(labels[name].value_id if name in labels else None for name in sorted(whole))
        value = labels[label].value_id if label in labels else None
        if seen.setdefault(key, value) != value:
            return False
    return True


@dataclass(frozen=True)
class _Group:
    """The members of a role one mapped request reads, and the labels it is one combination of."""

    labels: Mapping[str, MemberLabel | None]
    bindings: tuple[PlannedInput, ...]


def _value_id(label: MemberLabel | None) -> str | None:
    return label.value_id if label is not None else None


def _stripped(binding: PlannedInput, mapped: Collection[str]) -> PlannedInput:
    labels = {name: label for name, label in binding.member.labels.items() if name not in mapped}
    return replace(binding, member=binding.member.model_copy(update={"labels": labels}))



def _carried(entries: Mapping[str, _Entries], outputs: Mapping[str, DatasetPort | PlotlyFigurePort]) -> _Entries:
    """The labelled entries an operation's output carries from the roles it takes whole: theirs when they are equal,
    otherwise those of the role its output port names."""
    distinct: list[_Entries] = []
    for found in entries.values():
        if found and found not in distinct:
            distinct.append(found)
    if len(distinct) <= 1:
        return distinct[0] if distinct else ()
    named = {port.carries for port in outputs.values() if isinstance(port, DatasetOutputPort) and port.carries}
    if len(named) != 1 or (role := named.pop()) not in entries:
        roles = sorted(role for role, found in entries.items() if found)
        raise _ElementIssue("", f"Inputs {roles!r} carry different labels; its output names none of them to carry.")
    return entries[role]


def _member_ids(requests: list[Mapping[str, MemberLabel]], names: LabelNames) -> list[str]:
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
    field_labels: Mapping[str, str]


class _Lowerer:
    def __init__(
        self,
        key: RunKey,
        document_ids: Mapping[str, str],
        document_pointers: Mapping[str, str],
        documents: Mapping[str, Document],
        step_inputs: Mapping[str, tuple[PlannedInput, ...]],
        datasets: Mapping[RunKey, DatasetStepSource],
        upstream: Mapping[ElementKey, PlannedElement],
        operations: OperationRegistry,
        figure_templates: FigureTemplateRegistry | None,
    ):
        self.key = key
        self.document_ids = document_ids
        self.document_pointers = document_pointers
        self.documents = documents
        self.step_inputs = step_inputs
        self.datasets = datasets
        self.upstream = upstream
        self.operations = operations
        self.declarations: Mapping[str, AnalyzeInput] = {}
        self.element_names: dict[str, str] = {}
        self.figure_templates = figure_templates
        self.elements: dict[str, list[PlannedElement]] = {}
        self.figures: dict[str, FigureDocument] = {}
        self.encoded: list[EncodedRequest] = []
        self.problems: list[ProjectDiagnostic] = []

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
        for name, requests in self.elements.items():
            for product in requests[0].datasets:
                try:
                    port = self._input(OperationDataset(element=name, product=product), f"{name}.{product}").port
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
    ) -> None:
        doc_path = max(
            (base for base in self.document_ids if path == base or path.startswith(base + ".")),
            key=len,
            default=None,
        )
        name = self.document_ids[doc_path] if doc_path is not None else None
        if name is not None and doc_path is not None and document_path is None and path.split(".", 4)[3:4] == ["figure"]:
            authored = compose_document(self.documents.get, name)
            document_path = (
                "payload.path" if not isinstance(authored, ProjectDiagnostic)
                and authored.schema_id == STORED_FIGURE_DOCUMENT_SCHEMA_ID and is_figure_document_pin(authored.payload)
                else ".".join(("payload", *json_pointer_parts(self.document_pointers.get(doc_path)))) + path[len(doc_path):]
            )
        self.problems.append(
            ProjectDiagnostic(
                code,
                path,
                detail,
                self.key.step,
                document=name,
                row=self.key.row,
                variant=self.key.variant,
                element=element,
                element_name=self.element_names.get(element) if element is not None else None,
                document_path=document_path,
                missing_key=missing_key,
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
        """The bindings of a dataset input, its port, and the labelled entries the stacked dataset holds."""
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
                        labels=dict(producer.mapped),
                    ),
                    producer_element=source.element,
                    producer_member=producer.key.member,
                )
                for producer in requests
            )
            return self._operation_outputs(bindings, path)
        inputs = self._step_input(source, "dataset", path)
        if any(binding.producer_element is not None for binding in inputs):
            return self._operation_outputs(inputs, path)
        ports = []
        for binding in inputs:
            reference = binding.member.reference
            assert isinstance(reference, ProductRef) and binding.producer is not None
            producer = self.datasets[binding.producer]
            evaluation = producer.spec
            if isinstance(evaluation, SynthesisRequestSpec):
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
            try:
                schema = RolloutParameters.model_validate(evaluation.params).states_schema
            except ValidationError as error:
                raise _ElementIssue(path, f"Invalid saved Evaluate parameters: {error}") from error
            ports.append(producer.ports.get(reference.role) or DatasetPort(schema_ids=(schema,)))
        return self._stacked_input(inputs, ports, path)

    def _stacked_input(
        self, inputs: tuple[PlannedInput, ...], ports: Sequence[DatasetPort], path: str,
    ) -> _DatasetInput:
        port, omitted = shared_dataset_port(ports)
        if len(port.schema_ids) != 1:
            raise _ElementIssue(path, "Selected datasets must use the same dataset schema.")
        entries = self._entries(inputs, path)
        return _DatasetInput(
            inputs, port.model_copy(update={"coordinates": _fields(entries, path) | port.coordinates}), entries,
            {binding.member.key: source for binding, source in zip(inputs, ports, strict=True)}, omitted,
        )

    def _entries(self, inputs: tuple[PlannedInput, ...], path: str) -> _Entries:
        """The labelled entries of a stack of bindings, as ``stack_dataset_members`` lays them out at run time.

        A binding that reads an operation output holding labelled entries of its own contributes each of them, with
        its inner labels and its own, keyed by the inner key qualified by the binding's key. One output read alone
        with no labels is the dataset the operation made.
        """
        if len(inputs) == 1 and not inputs[0].member.labels:
            producer = self._producer(inputs[0])
            return producer.entries if producer is not None else ()
        entries = []
        for binding, outer in zip(inputs, labelled_members(tuple(binding.request_member for binding in inputs)), strict=True):
            producer = self._producer(binding)
            if producer is None or not producer.entries:
                entries.append(outer)
                continue
            for inner in producer.entries:
                if "element" in inner.coordinates:
                    raise _ElementIssue(
                        path, f"Member {outer.key!r} already holds the outputs of several operations; "
                        "a list stacks one level of operation outputs.",
                    )
                if shared := sorted(outer.coordinates.keys() & inner.coordinates.keys()):
                    raise _ElementIssue(path, f"Member {outer.key!r} already carries the labels {shared!r}.")
                entries.append(SweepInputMember(
                    f"{outer.key}/{inner.key}", {**outer.coordinates, **inner.coordinates},
                ))
        return tuple(entries) if any(entry.coordinates for entry in entries) else ()

    def _operation_outputs(
        self, inputs: tuple[PlannedInput, ...], path: str,
    ) -> _DatasetInput:
        """Operation outputs read by a wire or by a role, stacked flat by their labels."""
        ports = []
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
                    if axis not in binding.named:
                        names.setdefault(axis, {}).setdefault(
                            coord.value_id, LabelName(coord.value_id, sweep_value_name(coord), kind="row"),
                        )
                if binding.producer is None or (evaluation := self.datasets.get(binding.producer)) is None:
                    continue
                spec, name = evaluation.spec, evaluation.name
                if isinstance(spec, EvaluationRequestSpec) and spec.evaluation_type == ROLLOUT_TYPE:
                    params = RolloutParameters.model_validate(spec.params)
                    if name.label is None:
                        name = replace(name, label=_condition_label(params) or evaluation.step_label)
                    names.setdefault("condition", {}).setdefault(params.condition_id(), name)
                names.setdefault(MEMBER, {}).setdefault(binding.member.key, name)
        return names

    def _check_reads(
        self, reader: DatasetReader, role: str, source: _DatasetInput,
    ) -> None:
        if source.omitted:
            check_omitted_fields(
                reader, role, source.port.dimensions, source.omitted,
                [binding.member.key for binding in source.bindings],
                self._dataset_input_names(role, source.bindings),
            )

    def _has_unpublished_reads(
        self, reader: DatasetReader, role: str, source: _DatasetInput,
    ) -> bool:
        """Rollout descriptors publish additional fields when the worker has the result."""
        if not any(
            binding.producer in self.datasets
            and isinstance(self.datasets[binding.producer].spec, EvaluationRequestSpec)
            for binding in source.bindings if binding.producer is not None
        ):
            return False
        fields = source.port.variables.keys() | source.port.coordinates.keys()
        return any(name not in fields for _, name in reader_fields(reader, role, source.port.dimensions))

    def _dataset_input_names(
        self, role: str, bindings: tuple[PlannedInput, ...], names: LabelNames | None = None,
    ) -> DatasetInputNames:
        """Use the names already projected by Plan when a stack needs to identify members."""
        names = self._names({role: bindings}) if names is None else names
        members = names.get(MEMBER, {})
        shown = {}
        fields = {}
        for binding in bindings:
            key = binding.member.key
            if binding.producer is not None and (source := self.datasets.get(binding.producer)) is not None:
                for field, label in source.field_labels.items():
                    fields.setdefault(field, label)
                reference = binding.member.reference
                if isinstance(reference, ProductRef) and (port := source.ports.get(reference.role)) is not None:
                    for name, descriptor in (*port.variables.items(), *port.coordinates.items()):
                        if descriptor.label is not None:
                            fields.setdefault(name, descriptor.label)
            if key in members:
                shown[key] = members[key].printed
            elif (element := self._producer(binding)) is not None:
                mapped = [
                    named.printed for label, value in element.mapped.items()
                    if (named := names.get(label, {}).get(value.value_id)) is not None
                ]
                shown[key] = " · ".join(mapped) or LabelName(key, element.label, kind="element").printed
            else:
                shown[key] = binding.named.get("source", LabelName(key, kind="row")).printed
        return DatasetInputNames(members=shown, fields=fields)

    def _record(
        self,
        name: str,
        spec: AnalysisRequestSpec | RenderRequestSpec,
        inputs: Mapping[str, tuple[PlannedInput, ...]],
        outputs: Mapping[str, DatasetPort | PlotlyFigurePort | TablePort],
        label: str | None,
        names: Mapping[str, Mapping[str, LabelName]],
        *,
        member: str | None = None,
        mapped: Mapping[str, MemberLabel] = MappingProxyType({}),
        entries: _Entries = (),
    ) -> None:
        if isinstance(spec, RenderRequestSpec):
            printed = _printed_labels(spec.document)
            spec = spec.model_copy(update={"names": {
                label: {value_id: name.printed for value_id, name in values.items()}
                for label, values in sorted(names.items()) if label in printed
            }})
        encoded = encode_request(
            spec, {role: tuple(binding.request_member for binding in bindings) for role, bindings in inputs.items()}
        )
        kind = "analyze" if isinstance(spec, AnalysisRequestSpec) else "render"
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
                role: self._dataset_input_names(role, bindings, names if len(inputs) == 1 else None)
                for role, bindings in inputs.items()
            }),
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
        names = tuple(dict.fromkeys(label for binding in bindings for label in binding.member.labels))
        if not names:
            return None
        if takes == "one":
            if expands:
                raise _ElementIssue(
                    path, f"Input {role!r} takes one member, but {expands[0]!r} holds several; "
                    "map the operation that made it.",
                )
            return tuple(_Group({label: binding.member.labels.get(label) for label in names}, (binding,))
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
            labels = binding.member.labels
            groups.setdefault(tuple(labels[label].value_id if label in labels else None for label in mapped), []).append(binding)
        return tuple(
            _Group({label: grouped[0].member.labels.get(label) for label in mapped}, tuple(grouped))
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
        self, definition: OperationDefinition, inputs: Mapping[str, tuple[PlannedInput, ...]],
        schemas: Mapping[str, DatasetPort],
    ) -> dict[str, DatasetPort]:
        replica = next((
            replica_coordinate(inputs[role][0].model_replicas)
            for role, expected in definition.inputs.items() if isinstance(expected, ModelPort)
        ), None)
        dimensions = set()
        for role, actual in schemas.items():
            expected = definition.inputs[role]
            assert isinstance(expected, DatasetPort)
            dimensions.update(operation_input_port(actual, expected).dimensions)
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
        for role, port in definition.outputs.items():
            fitted = port.for_dimensions(dimensions) if schemas or replica is not None else port
            outputs[role] = fitted.with_replicate_axis(replica) if replica is not None else fitted
        return outputs

    def _operation_shape(
        self, definition: OperationDefinition, params: BaseModel,
        inputs: Mapping[str, tuple[PlannedInput, ...]], datasets: Mapping[str, _DatasetInput],
    ) -> tuple[dict[str, DatasetPort], _Entries]:
        """Check one invocation's actual inputs and derive its output port and carried entries."""
        schemas = {}
        entries = {}
        for role, source in datasets.items():
            path = f"inputs.{role}"
            expected = definition.inputs[role]
            assert isinstance(expected, DatasetInputPort)
            bindings = inputs[role]
            if bindings != source.bindings:
                source = self._stacked_input(bindings, [source.sources[item.member.key] for item in bindings], path)
            self._check_reads(OperationReads(expected, params), role, source)
            schemas[role] = source.port
            entries[role] = source.entries
            operation_output = any(binding.producer_element is not None for binding in bindings)
            try:
                fitted = require_dataset_port(source.port, expected, fields=operation_output)
                if operation_output:
                    for parameter, requirement in expected.for_dimensions(fitted.dimensions).selected_variables.items():
                        require_dataset_fields(fitted.variables, {getattr(params, parameter): requirement})
            except ValueError as error:
                raise _ElementIssue(path, str(error)) from error
        outputs = self._operation_ports(definition, inputs, schemas)
        return outputs, _carried(entries, outputs)

    def operation(self, name: str, element: OperationElement) -> None:
        path = f"payload.operations.{name}"
        try:
            registered = self.operations.resolve(element.operation)
        except UnknownDeclaration as error:
            self.problem(path + ".operation", str(error.args[0]), name, missing_key=error.key)
            return
        try:
            params = registered.value.parameter_model.model_validate(element.params)
        except ValidationError as error:
            for item in error.errors(include_url=False, include_input=False):
                location = ".".join(map(str, ("params", *item["loc"])))
                self.problem(f"{path}.{location}", item["msg"], name)
            return
        try:
            definition = registered.value.definition
            self._check_roles(element.inputs, set(definition.inputs))
            inputs = {}
            datasets = {}
            for role, expected in definition.inputs.items():
                source = element.inputs[role]
                wire_path = f"inputs.{role}"
                if not isinstance(expected, DatasetPort):
                    inputs[role] = self._step_input(source, expected.kind, wire_path)
                    continue
                datasets[role] = self._input(source, wire_path)
                inputs[role] = datasets[role].bindings
            ports = {role: port for role, port in definition.inputs.items() if isinstance(port, DatasetInputPort)}
            groups = {
                role: grouped for role, port in ports.items()
                if (grouped := self._groups(role, port.takes, inputs[role], params, f"inputs.{role}")) is not None
            }
            names = self._names(inputs)
            spec = AnalysisRequestSpec(analysis_type=registered.key, params=params.model_dump(mode="json"))
            if not groups:
                outputs, entries = self._operation_shape(definition, params, inputs, datasets)
                self._record(name, spec, inputs, outputs, element.label, names, entries=entries)
                return
            requests = []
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
                outputs, inner = self._operation_shape(definition, params, request, datasets)
                requests.append((mapped, request, outputs, inner))
            members = _member_ids([mapped for mapped, *_ in requests], names)
            if len(set(members)) != len(requests):
                raise _ElementIssue("inputs", "Mapped requests repeat one combination of labels.")
            for member, (mapped, request, outputs, inner) in zip(members, requests, strict=True):
                self._record(
                    name, spec, request, outputs, element.label, names,
                    member=member, mapped=mapped, entries=inner,
                )
        except _ElementIssue as error:
            self.problem(
                f"{path}.{error.path}" if error.path else path, str(error), name, code=ResolutionCode.BAD_REFERENCE
            )
        except OmittedDatasetField as error:
            self.problem(f"{path}.{error.path}", str(error), name)
        except ValueError as error:
            self.problem(path, str(error), name)

    def table_view(self, name: str, element: TableElement) -> None:
        path = f"payload.views.{name}"
        ((role, source),) = element.inputs.items()
        try:
            dataset = self._input(source, f"inputs.{role}")
        except _ElementIssue as error:
            self.problem(f"{path}.{error.path}", str(error), name, code=ResolutionCode.BAD_REFERENCE)
            return
        table = TableDocument(dataset=role, **element.table.model_dump())
        inputs = {role: dataset.bindings}
        try:
            self._check_reads(table, role, dataset)
            if not self._has_unpublished_reads(table, role, dataset):
                stacked = tuple(stack_layout(dataset.entries).dimensions) if dataset.entries else ()
                validate_table_bindings(table, dataset.port, stacked=stacked)
        except (TableBindingError, OmittedDatasetField) as error:
            self.problem(f"{path}.table.{error.path}", str(error), name)
            return
        self._record(
            name, RenderRequestSpec(document=table), inputs, {TABLE_ROLE: TablePort()}, element.label,
            self._names(inputs),
        )

    def figure_view(self, name: str, element: FigureElement[JsonValue]) -> None:
        path = f"payload.views.{name}"
        figure_path = path + ".figure"
        document = self.document_ids.get(figure_path)
        if document is not None:
            schema = self.documents[document].schema_id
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
                    registration = registry.resolve(reference.template) if registry is not None else None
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
                figure = registration.function(settings)
            else:
                figure = StoredFigureDocument.model_validate(element.figure).lower()
        except ValidationError as error:
            for item in error.errors(include_url=False, include_input=False):
                location = item["loc"]
                if location[:1] == ("layers",) and location[2:3] in {
                    ("line",), ("band",), ("trajectory",), ("points",), ("rule",), ("span",),
                }:
                    location = (*location[:2], *location[3:])
                self.problem(
                    ".".join(map(str, (validation_path, *location))), item["msg"], name,
                    code=ResolutionCode.INVALID_DOCUMENT if document else ResolutionCode.INVALID_PAYLOAD,
                )
            return
        self.figures[name] = figure
        try:
            datasets = self._inputs(element.inputs, set(figure.data))
        except _ElementIssue as error:
            self.problem(
                f"{path}.{error.path}", str(error), name, code=ResolutionCode.BAD_REFERENCE
            )
            return
        try:
            for role, dataset in datasets.items():
                self._check_reads(figure, role, dataset)
            if not any(self._has_unpublished_reads(figure, role, dataset) for role, dataset in datasets.items()):
                validate_figure_bindings(figure, {role: dataset.port for role, dataset in datasets.items()})
            inputs = {role: dataset.bindings for role, dataset in datasets.items()}
            self._record(
                name,
                RenderRequestSpec(document=figure),
                inputs,
                {PLOTLY_FIGURE_ROLE: PlotlyFigurePort()},
                element.label,
                self._names(inputs),
            )
        except (FigureBindingError, OmittedDatasetField) as error:
            self.problem(f"{figure_path}.{error.path}", str(error), name)
        except ValueError as error:
            self.problem(figure_path, str(error), name)


def lower_analyze(
    key: RunKey,
    payload: Payload,
    document_ids: Mapping[str, str],
    document_pointers: Mapping[str, str],
    documents: Mapping[str, Document],
    document_problems: tuple[ProjectDiagnostic, ...],
    step_inputs: Mapping[str, tuple[PlannedInput, ...]],
    datasets: Mapping[RunKey, DatasetStepSource],
    upstream: Mapping[ElementKey, PlannedElement],
    operations: OperationRegistry,
    *,
    figure_templates: FigureTemplateRegistry | None = None,
) -> tuple[
    dict[ElementKey, PlannedElement], list[EncodedRequest], list[ProjectDiagnostic], dict[str, FigureDocument],
    dict[str, DatasetPort], dict[str, dict[str, DatasetPort]],
]:
    lower = _Lowerer(
        key, document_ids, document_pointers, documents, step_inputs, datasets, upstream, operations,
        figure_templates,
    )
    lower.problems.extend(document_problems)
    try:
        # Each figure validates below so a bad figure leaves its siblings plannable.
        document = AnalysisDocument[JsonValue].model_validate(payload)
    except ValidationError as error:
        for failure in validation_failures(error):
            location = failure.loc
            element = (
                str(location[1])
                if len(location) >= 2 and location[0] in ("operations", "views")
                else None
            )
            lower.problem(failure.path("payload"), failure.message, element)
        return lower.planned, lower.encoded, lower.problems, lower.figures, {}, {}

    lower.declarations = document.inputs
    lower.element_names = {
        name: item.label
        for items in (document.operations, document.views) for name, item in items.items()
    }
    graph = TopologicalSorter()
    for name, element in sorted(document.operations.items()):
        graph.add(
            name,
            *sorted(
                {
                    source.element
                    for source in element.inputs.values()
                    if isinstance(source, OperationDataset) and not source.unresolved
                    and source.element in document.operations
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
                f"payload.operations.{name}.inputs", detail, name, code=ResolutionCode.BAD_REFERENCE
            )
    visited = set(cycle)
    while graph.is_active():
        for name in graph.get_ready():
            lower.operation(name, document.operations[name])
            graph.done(name)
            visited.add(name)
    for name in sorted(document.operations.keys() - visited):
        lower.problem(
            f"payload.operations.{name}.inputs",
            "An input depends on an operation dependency cycle.",
            name,
            code=ResolutionCode.BAD_REFERENCE,
        )
    refused = {problem.element for problem in document_problems}
    for name, element in sorted(document.views.items()):
        if name in refused:
            continue
        if isinstance(element, TableElement):
            lower.table_view(name, element)
        else:
            lower.figure_view(name, element)
    inputs, outputs = lower.dataset_ports()
    return lower.planned, lower.encoded, lower.problems, lower.figures, inputs, outputs
