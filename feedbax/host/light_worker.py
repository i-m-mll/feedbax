"""Compute a managed light delivery, publish the result of each request it answers, and report each to the Host."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import asdict, dataclass, field
from functools import cache
import math
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from feedbax._frozen_json import thaw_json
from feedbax._secure_fs import directory_operation
from feedbax.host import memory, progress
from feedbax.host.delivery import current_delivery
from feedbax.host.operation_runtime import OperationRefused, OperationStopped, input_port, run_operation
from feedbax.mapped_call import Admission
from feedbax.analysis.operation_inputs import OperationParametersInvalid, dataset_port
from feedbax.analysis.table_document import evaluate_table
from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.contracts.canonical_json import canonical_json_v2_bytes
from feedbax.contracts.dataset import (
    DATASET_MEDIA_TYPE, REPLICATE_DIM, Counts, DatasetDescriptor, DatasetProductRef, FieldDescriptor, OutputNotKept, counted,
)
from feedbax.contracts.jobs import OmittedDatasetField as OmittedFieldRefusal
from feedbax.contracts.jobs import OperationParametersInvalid as ParametersRefusal
from feedbax.contracts.jobs import MemoryExceedsBudget, OutputExceedsBudget, PublicationFailed, RequestOutcome, Unanswered
from feedbax.contracts.refusal import CannotRunRequest, Place, Refused
from feedbax.contracts.dataset_readers import DatasetInputNames, DatasetReader, OmittedDatasetField
from feedbax.contracts.effective_success import (
    Bindings, BoundMember, NotKeptProduct, Product, Products, ReceiptProduct, Selection,
)
from feedbax.contracts.execution_target import attempt_target
from feedbax.contracts.figure_document import (
    PLOTLY_FIGURE_ROLE, PLOTLY_MEDIA_TYPE, FigureBindingError, FigureDocument, reads_trial_clock,
)
from feedbax.contracts.method_checkpoint import TRAIN_METRIC_HISTORY_MEDIA_TYPE
from feedbax.contracts.model_checkpoint import MODEL_TREE_MEDIA_TYPE
from feedbax.contracts.operation import DatasetInputPort, DatasetPort
from feedbax.contracts.outputs import SUMMARY, Custody, Produces, custody, joins_items
from feedbax.contracts.project_sources import pointer
from feedbax.contracts.request_identity import DecodedRequest
from feedbax.contracts.model_input import read_document_input
from feedbax.contracts.request_refs import ContentRef, ProductRef, RequestId, by_member, reads_alone
from feedbax.contracts.rollout import CannotRun
from feedbax.contracts.request_specs import (
    AnalysisRequestSpec,
    RenderRequestSpec,
    ReportRequestSpec,
    SynthesisRequestSpec,
)
from feedbax.contracts.strict_json import strict_json_loads
from feedbax.contracts.studio_figure import FigureTaskNames
from feedbax.contracts.studio_place import path_parts
from feedbax.contracts.trial_clock import TrialMeanOptions, TrialMeanSelection
from feedbax.contracts.table_document import TABLE_MEDIA_TYPE, TABLE_ROLE, TableDocument
from feedbax.dataset import Dataset, Variable
from feedbax.contracts.member_stack import labelled_members
from feedbax.dataset_sweep import dataset_entries, numbered_output, renumbered, stack_dataset_members, stack_updates
from feedbax.persistence.checkpoint_publication import checkpoint_series_members
from feedbax.persistence.completion import read_bound_inputs, refused_error
from feedbax.persistence.store_damage import Unreadable, opening
from feedbax.execution.trial_clock import TrialClockRecord
from feedbax.host.io import append
from feedbax.host.model_checkpoint_input import bind_managed_inputs
from feedbax.host.light_jobs import (
    LightDeclaration, LightDelivery, checkpoint_input, publish_light_success, report_artifacts, validate_light_request,
)
from feedbax.host.publication import Evidence, answered, publish_result, result
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.dataset import dataset_member, encode_dataset, hold_dataset, open_stored_dataset, publish_encoded
from feedbax.persistence.train_metric_dataset import open_metric_dataset
from feedbax.persistence.effective_success import SuccessView
from feedbax.persistence.outputs import ItemState, read_result
from feedbax.persistence.evaluation_trial_records import clock_fields, read_trial_clock, read_trial_layout
from feedbax.plot.dataset_figure import render as render_figure
from feedbax.plot.figure_trial_clock import FigureRecordedDataset
from feedbax.plot.figure_labels import project_figure_task_labels

if TYPE_CHECKING:
    from pydantic import BaseModel

    from feedbax.contracts.job_inputs import JobInputs
    from feedbax.persistence.array_container import EncodedArrayContainer

    from feedbax.analysis.operations import RegisteredOperation, Wanted
    from feedbax.application.bundle import ApplicationRegistryBundle
    from feedbax.plugins.declarations import DistributionSource, ResolvedDeclaration


def _open_input(
    store: ImmutableArtifactBlobProvider, member: BoundMember, stack: ExitStack,
    held: ImmutableArtifactBlobProvider | None = None,
) -> Dataset:
    """The dataset ``member`` reads, from where the Store's reading of its result puts it now: refused as
    `output_unreadable` when the Store keeps it and its bytes are gone or damaged, and as `output_not_kept` when it
    is not kept (released since the member was bound, or never kept) and the Host's held bytes are gone."""
    selection = member.selection
    producer, output, state = _selected(store, selection) if selection is not None else ("", "", "kept")
    with ExitStack() as reading:
        if state == "kept" and selection is not None:
            reading.enter_context(opening(producer, output))
        if member.content.media_type == TRAIN_METRIC_HISTORY_MEDIA_TYPE:
            return stack.enter_context(open_metric_dataset(store, member.content))
        if state != "kept":
            if held is None:
                raise ValueError(f"Input {member.key!r} is not kept, and this delivery has no held outputs to read it from.")
            return _open_held(held, producer, output, dataset_member(member), stack)
        return stack.enter_context(open_stored_dataset(store, dataset_member(member)))


def _selected(store: ImmutableArtifactBlobProvider, selection: Selection) -> tuple[str, str, ItemState]:
    """The producer request, ``role/member`` and current state of the output ``selection`` reads, as the Store's
    reading of the result states them: not as the reader's receipt recorded them when it bound the output."""
    reading = read_result(SuccessView(store), selection.receipt)
    (item,) = (item for item in reading.items() if item.product.name == selection.member)
    return reading.receipt.request.id, f"{item.role}/{item.product.name}", item.state


def _open_held(
    held: ImmutableArtifactBlobProvider, producer: str, output: str, ref: DatasetProductRef, stack: ExitStack,
) -> Dataset:
    """Output ``output`` of ``producer``, which the Store does not keep, from the Host's held objects; refused as
    `output_not_kept` when they no longer hold it."""
    try:
        return stack.enter_context(open_stored_dataset(held, ref))
    except FileNotFoundError as error:
        raise Refused(OutputNotKept(producer=producer, outputs=(output,))) from error


def _open_member(
    store: ImmutableArtifactBlobProvider, items: tuple[BoundMember, ...], stack: ExitStack,
    held: ImmutableArtifactBlobProvider | None = None,
) -> Dataset:
    """The dataset one input member reads: its one item, or the items it reads joined."""
    if len(items) == 1:
        return _open_input(store, items[0], stack, held)
    return Dataset.join([_open_input(store, item, stack, held) for item in items])


def hand_over(
    request: DecodedRequest, role: str, members: Mapping[str, Dataset], reader: DatasetReader | None = None,
    names: DatasetInputNames | None = None,
) -> Dataset:
    """What input ``role`` of ``request`` reads, from the dataset each of its members gives, whether opened from the
    Store or held, or made earlier in the same job: each renumbered for the request; then one unlabelled member as it
    is, or the labelled members, and the labelled entries of those that are stacks, stacked by their labels."""
    stated = request.inputs[role]
    labelled = {member.key: (label, member.numbers) for member, label in zip(stated, labelled_members(stated), strict=True)}
    inputs = []
    for key, dataset in members.items():
        label, numbers = labelled[key]
        inputs.append((label, renumbered(dataset, numbers)))
    if reads_alone(request.kind, stated):
        ((_, dataset),) = inputs
        return dataset
    names = names or DatasetInputNames()
    entries, printed = [], dict(names.members)
    for member, dataset in inputs:
        expanded = dataset_entries(member, dataset)
        entries.extend(expanded)
        if (name := names.members.get(member.key)) is not None:
            for entry, _ in expanded:
                printed.setdefault(entry.key, name)
    return stack_dataset_members(entries, read=(
        reader, role, names.model_copy(update={"members": printed}),
    ) if reader is not None else None)


def _dataset_inputs(
    store: ImmutableArtifactBlobProvider,
    request: DecodedRequest,
    bindings: Bindings,
    stack: ExitStack,
    readers: Mapping[str, DatasetReader | None] = MappingProxyType({}),
    input_names: Mapping[str, DatasetInputNames] = MappingProxyType({}),
    *,
    held: ImmutableArtifactBlobProvider | None = None,
) -> dict[str, Dataset]:
    """Each bound role's dataset, opened from the Store, or from `held` where an input is not kept."""
    return {
        role: hand_over(request, role, {
            key: _open_member(store, items, stack, held) for key, items in by_member(members).items()
        }, readers.get(role), input_names.get(role))
        for role, members in bindings.items()
    }


def _figure_recorded_dataset(dataset: Dataset, member_keys: frozenset[str]) -> FigureRecordedDataset:
    descriptor = dataset.descriptor
    layout = read_trial_layout(descriptor)
    options = layout.mean_options()

    def read_trial(trial: str, indices: tuple[int, ...]) -> tuple[TrialClockRecord, TrialMeanOptions]:
        return read_trial_clock(dataset, trial, indices, layout), options

    return FigureRecordedDataset(dataset, member_keys, descriptor.variables["epoch_start"].dims[:-1], read_trial)


def _recorded_figure_trials(
    success: SuccessView, roles: set[str], bindings: Bindings, stack: ExitStack,
    held: ImmutableArtifactBlobProvider | None,
) -> dict[str, list[FigureRecordedDataset]]:
    """Find the exact source clocks, retaining the member keys of stacked Analyze inputs, each alone and as its path
    from the outermost member, as `dataset_entries` names a member that carries members: the ``summary`` of each
    Evaluate run a member reads, which holds its trial clock (with `clock_fields` of a ``summary`` written before it
    did), each from the attempt of the run's result that made it, from the Store or, not kept, from `held`."""
    opened: dict[tuple[str, ...], Dataset] = {}

    def open_made(producer: str, holders: Iterable[ContentObjectRef], name: str) -> Dataset:
        """Output ``name`` of ``producer``'s result whose attempts the figure bound items of, as the reading of the
        newest that made it states it; refused as `output_not_kept` when none made it."""
        for holder in holders:
            reading = read_result(success, holder)
            if (item := reading.item("states", name)) is not None:
                if item.state == "kept":
                    return stack.enter_context(open_stored_dataset(success.store, dataset_member(item.product)))
                if held is None:
                    raise ValueError(f"Output {name!r} is not kept, and this read has no held outputs to read it from.")
                return _open_held(held, producer, f"states/{name}", dataset_member(item.product), stack)
        raise Refused(OutputNotKept(producer=producer, outputs=(f"states/{name}",)))

    def recorded(
        items: tuple[BoundMember, ...], keys: frozenset[str], outer: str | None,
    ) -> Iterator[tuple[tuple[str, ...], frozenset[str]]]:
        member = items[0]
        if member.selection is None:
            return
        path = member.key if outer is None else f"{outer}/{member.key}"
        keys = keys | {member.key, path}
        producer = success.read_receipt(member.selection.receipt)
        if not joins_items(producer.request.id, "states"):
            for members in producer.inputs.values():
                for parent in by_member(members).values():
                    if parent[0].content.media_type == DATASET_MEDIA_TYPE:
                        yield from recorded(parent, keys, path)
            return
        digests = tuple(item.content.sha256 for item in items)
        if digests not in opened:
            bound = {item.selection.member: item for item in items if item.selection is not None}
            holders = {item.selection.receipt.sha256: item.selection.receipt for item in items if item.selection is not None}
            summary = _open_input(success.store, bound[SUMMARY], stack, held) if SUMMARY in bound else open_made(
                producer.request.id, holders.values(), SUMMARY,
            )
            opened[digests] = Dataset.join([
                summary, *(
                    open_made(producer.request.id, holders.values(), name) for name in clock_fields(summary.descriptor)
                ),
            ])
        yield digests, keys

    sources = {}
    for role in roles:
        by_digest: dict[tuple[str, ...], frozenset[str]] = {}
        for items in by_member(bindings[role]).values():
            for digests, keys in recorded(items, frozenset(), None):
                by_digest[digests] = by_digest.get(digests, frozenset()) | keys
        sources[role] = [_figure_recorded_dataset(opened[digests], keys) for digests, keys in by_digest.items()]
    return sources


def render_saved_figure(
    store: ImmutableArtifactBlobProvider,
    request: DecodedRequest,
    bindings: Bindings,
    *,
    mean: TrialMeanSelection | None = None,
    task_names: Mapping[str, FigureTaskNames] = MappingProxyType({}),
    input_names: Mapping[str, DatasetInputNames] = MappingProxyType({}),
    held: ImmutableArtifactBlobProvider | None = None,
) -> bytes:
    """Draw directly from exact bound datasets, with no publication or job submission; an input not kept is read
    from `held`."""
    spec = request.spec
    if not isinstance(spec, RenderRequestSpec) or not isinstance(spec.document, FigureDocument):
        raise ValueError("Expected a saved figure request.")
    with ExitStack() as stack:
        datasets = _dataset_inputs(
            store, request, bindings, stack, dict.fromkeys(bindings, spec.document), input_names, held=held,
        )
        recorded = None
        if mean is not None:
            roles = {layer.role for layer in spec.document.layers if reads_trial_clock(layer)}
            recorded = _recorded_figure_trials(SuccessView(store), roles, bindings, stack, held)
        return _draw(spec, datasets, input_names, mean=mean, recorded=recorded, task_names=task_names)


def _draw(
    spec: RenderRequestSpec, datasets: Mapping[str, Dataset], input_names: Mapping[str, DatasetInputNames], *,
    mean: TrialMeanSelection | None = None, recorded: Mapping[str, list[FigureRecordedDataset]] | None = None,
    task_names: Mapping[str, FigureTaskNames] = MappingProxyType({}),
) -> bytes:
    """A Figure request's figure, drawn from the datasets its roles read."""
    assert isinstance(spec.document, FigureDocument)
    figure = render_figure(
        spec.document, datasets, names=spec.names, mean=mean, recorded_trials=recorded, task_names=task_names,
        binding_labels={role: names.fields for role, names in input_names.items()},
    )
    document = figure.to_json()
    assert document is not None
    return project_figure_task_labels(document.encode(), spec.document, task_names, base_names=spec.names)


def dataset_producers(view: SuccessView, bindings: Bindings) -> frozenset[str]:
    """The requests whose datasets ``bindings`` read, and those whose datasets they read in turn: every request whose
    outputs a figure drawn under Mean may read."""
    found: set[str] = set()
    seen: set[str] = set()

    def walk(members: Iterable[BoundMember]) -> None:
        for member in members:
            if member.selection is None or member.content.media_type != DATASET_MEDIA_TYPE:
                continue
            ref = member.selection.receipt
            if ref.sha256 in seen:
                continue
            seen.add(ref.sha256)
            receipt = view.read_receipt(ref)
            found.add(receipt.request.id)
            for inputs in receipt.inputs.values():
                walk(inputs)

    for members in bindings.values():
        walk(members)
    return frozenset(found)


@cache
def operation_application() -> ApplicationRegistryBundle:
    """The registry of the environment this worker runs in."""
    from feedbax.application.composition import load_application

    return load_application().bundle


@dataclass(frozen=True)
class JobStep:
    """One operation a job runs: its request; its admitted operation or synthesis method, none for a Figure, Table
    or Report; the inputs bound at the job's edge, by role, of which a member that another operation of the job makes
    is not read; and what the job hands out of each of its outputs (`Produces`)."""

    request: DecodedRequest
    operation: LightDeclaration | None
    bindings: Bindings
    produces: Produces
    input_names: Mapping[str, DatasetInputNames] = field(default_factory=dict)


@dataclass(frozen=True)
class Made:
    """A request the job answered: what writes its products to the Store and states them, which the caller runs under
    the Store's lock; and the provider of the code that made them."""

    write: Callable[[], Products]
    provider: DistributionSource | None


@dataclass(frozen=True)
class Failed:
    """A request the job did not answer: the failure of its operation, or of an operation of the job it reads."""

    error: dict[str, Any]


type Outcome = Made | Failed
type _Value = tuple[RequestId, str]
"""An output made in the job: its request and name."""
type _Edge = tuple[RequestId, str, str]
"""A member read at the job's edge: its reader's request, role and member key."""
type _Output = Dataset | bytes
"""An operation's output, or a Figure's or Table's document."""

_FAILURES = (
    OperationRefused, Refused, Unreadable, OmittedDatasetField, FigureBindingError, CannotRun, OperationParametersInvalid,
)
_FLOAT_BYTES = 8
"""The bytes of one value as the executor computes it, in double precision."""


def failure(error: Exception) -> dict[str, Any]:
    """The error a job states for one of `_FAILURES`."""
    match error:
        case OperationRefused():
            return error.refusal.model_dump(mode="json")
        case Refused() | Unreadable():
            return refused_error(error)
        case OmittedDatasetField():
            return OmittedFieldRefusal(detail=str(error), at=Place(path=error.path)).model_dump(mode="json")
        case FigureBindingError():
            return CannotRunRequest(detail=str(error), at=Place(path=pointer(path_parts(error.path)))).model_dump(mode="json")
        case CannotRun():
            return CannotRunRequest(detail=error.reason, at=Place(path=error.path)).model_dump(mode="json")
        case OperationParametersInvalid():
            return ParametersRefusal(detail=str(error)).model_dump(mode="json")
    raise TypeError(f"{type(error).__name__} is not a failure a job states.")


def run_job(
    store: ImmutableArtifactBlobProvider, steps: Sequence[JobStep], *,
    scratch: Callable[[], ImmutableArtifactBlobProvider], held: ImmutableArtifactBlobProvider | None = None,
    admission: Admission | None = None,
) -> dict[RequestId, Outcome]:
    """Run a job's operations in one process, and return the outcome of each request it answers.

    The operations that the answered requests need run depth-first from each of them, and each value made in the job
    is handed to its readers in memory and dropped after the last. Each output is encoded as it is made; one not kept
    is written to `scratch` then, and the rest is written to the Store by each outcome's `write`, under one hold of its
    lock. A job of several operations claims its predicted peak first;
    when the grant is less, it runs in blocks along a dimension every operation is a map along. A failure is the
    outcome of its operation's request and of every request that reads it; the rest of the job runs."""
    admission = admission or Admission()
    if any(isinstance(step.request.spec, (ReportRequestSpec, SynthesisRequestSpec)) for step in steps):
        (step,) = steps
        try:
            return {step.request.id: Made(_alone(store, step, held), _provider(step))}
        except _FAILURES as error:
            return {step.request.id: Failed(failure(error))}
    ids = frozenset(step.request.id for step in steps)
    made = {step.request.id: _made_in_job(step, ids) for step in steps}
    order = _depth_first({step.request.id: step for step in steps}, made)
    failed: dict[RequestId, dict[str, Any]] = {}
    read: dict[RequestId, tuple[BaseModel | None, dict[str, DatasetReader | None]]] = {}
    with ExitStack() as stack:
        edge: dict[_Edge, Dataset] = {}
        for step in order:
            try:
                read[step.request.id] = parameters, readers = _readers(step)
                edge |= _open_edge(store, step, readers, made[step.request.id], stack, held)
            except _FAILURES as error:
                failed[step.request.id] = failure(error)
        ports = _ports(order, made, read, edge, failed)
        wanted = _wanted(order, made, read, ports[0])
        cut = _blocks(order, made, read, edge, failed, admission, ports)
        if isinstance(cut, memory.Stopped):
            raise OperationStopped()
        if isinstance(cut, dict):
            return {request: Failed(error) for request, error in cut.items()}
        products: dict[RequestId, Callable[[], Products]] = {}
        collected: dict[RequestId, dict[str, list[_Output]]] = {}

        def made_now(step: JobStep, outputs: Mapping[str, _Output]) -> None:
            if cut is None:
                products[step.request.id] = _hand_out(store, step, outputs, scratch)
                return
            for name, output in outputs.items():
                if custody(step.produces, name) is not Custody.NOT_MADE:
                    collected.setdefault(step.request.id, {}).setdefault(name, []).append(output)

        if cut is None:
            _run(store, order, made, read, edge, failed, made_now, admission, wanted)
        else:
            dimension = cut.dimension
            for block in cut.blocks:
                sliced = {
                    key: _take(dataset, dimension, block) if dimension in dataset.descriptor.dimensions else dataset
                    for key, dataset in edge.items()
                }
                _run(store, order, made, read, sliced, failed, made_now, admission, wanted)
            for request, outputs in collected.items():
                if request not in failed:
                    step = next(step for step in order if step.request.id == request)
                    products[request] = _hand_out(store, step, {
                        name: _concatenated(parts, dimension) for name, parts in outputs.items()
                    }, scratch)
    return {
        step.request.id: Failed(failed[step.request.id]) if step.request.id in failed
        else Made(products[step.request.id], _provider(step))
        for step in order if _answers(step)
    }


def _provider(step: JobStep) -> DistributionSource | None:
    return step.operation.source if step.operation is not None else None


def _answers(step: JobStep) -> bool:
    """Whether the job hands out an output of the step's request: kept, held, or drawn."""
    return any(custody(step.produces, name) is not Custody.NOT_MADE for name in step.produces)


def _made_in_job(step: JobStep, ids: frozenset[RequestId]) -> dict[tuple[str, str], _Value]:
    """Each member of the step's request that an operation of the job makes, by role and key: the output it reads."""
    return {
        (role, member.key): (member.reference.request_id, member.reference.role)
        for role, members in step.request.inputs.items() for member in members
        if isinstance(member.reference, ProductRef) and member.reference.request_id in ids
    }


def _depth_first(steps: Mapping[RequestId, JobStep], made: Mapping[RequestId, Mapping[tuple[str, str], _Value]]) -> list[JobStep]:
    """The steps the answered requests need, each after the steps it reads, depth-first from each answered request in
    the job's order: the least-memory order of a general graph is NP-hard, and a document's graph is near a tree."""
    order: list[JobStep] = []
    seen: set[RequestId] = set()

    def visit(step: JobStep) -> None:
        if step.request.id in seen:
            return
        seen.add(step.request.id)
        for producer, _ in made[step.request.id].values():
            visit(steps[producer])
        order.append(step)

    for step in steps.values():
        if _answers(step):
            visit(step)
    return order


def _operation(step: JobStep) -> ResolvedDeclaration[RegisteredOperation]:
    """The operation of a step whose request is an Analyze."""
    assert isinstance(step.request.spec, AnalysisRequestSpec) and step.operation is not None
    return cast("ResolvedDeclaration[RegisteredOperation]", step.operation)


def _readers(step: JobStep) -> tuple[BaseModel | None, dict[str, DatasetReader | None]]:
    """The settings of a step's operation, and each role it reads as a dataset with its reader."""
    spec = step.request.spec
    if isinstance(spec, AnalysisRequestSpec):
        operation = _operation(step)
        parameters = operation.value.parameter_model.model_validate(thaw_json(spec.params))
        if parameters.model_dump(mode="json") != spec.params:
            raise ValueError(f"Operation {operation.key!r} settings differ from their validated values")
        ports = operation.value.input_ports(parameters)
        if isinstance(ports, tuple):
            raise OperationParametersInvalid(ports)
        return parameters, {
            name: operation.value.reader(name, parameters) for name, port in ports.items()
            if isinstance(port, DatasetInputPort)
        }
    if isinstance(spec, RenderRequestSpec):
        document = spec.document
        if isinstance(document, TableDocument):
            return None, {document.dataset: document}
        return None, dict.fromkeys(document.data, document)
    raise ValueError("Expected a managed light request")


def _open_edge(
    store: ImmutableArtifactBlobProvider, step: JobStep, readers: Mapping[str, DatasetReader | None],
    made: Mapping[tuple[str, str], _Value], stack: ExitStack, held: ImmutableArtifactBlobProvider | None,
) -> dict[_Edge, Dataset]:
    """Each member a step reads at the job's edge, opened lazily from the Store, or from `held` where it is not
    kept."""
    return {
        (step.request.id, role, key): _open_member(store, items, stack, held)
        for role in readers for key, items in by_member(step.bindings.get(role, ())).items() if (role, key) not in made
    }


def _run(
    store: ImmutableArtifactBlobProvider, order: Sequence[JobStep], made: Mapping[RequestId, Mapping[tuple[str, str], _Value]],
    read: Mapping[RequestId, tuple[BaseModel | None, dict[str, DatasetReader | None]]], edge: Mapping[_Edge, Dataset],
    failed: dict[RequestId, dict[str, Any]], made_now: Callable[[JobStep, Mapping[str, _Output]], None],
    admission: Admission, wanted: Mapping[RequestId, Wanted],
) -> None:
    """Run `order` once over the `edge` inputs, handing each step's outputs to `made_now`."""
    last = {value: index for index, step in enumerate(order) for value in made[step.request.id].values()}
    values: dict[_Value, Dataset] = {}
    for index, step in enumerate(order):
        request = step.request.id
        inner = made[request]
        if request not in failed and (upstream := next(
            (failed[producer] for producer, _ in inner.values() if producer in failed), None,
        )) is not None:
            failed[request] = upstream
        if request not in failed:
            parameters, readers = read[request]
            try:
                datasets = {
                    role: hand_over(step.request, role, {
                        member.key: values[inner[role, member.key]] if (role, member.key) in inner
                        else edge[request, role, member.key]
                        for member in step.request.inputs[role]
                        if (role, member.key) in inner or (request, role, member.key) in edge
                    }, reader, step.input_names.get(role))
                    for role, reader in readers.items()
                }
                outputs = _compute(store, step, parameters, datasets, admission, wanted.get(request))
                made_now(step, outputs)
                values |= {
                    (request, name): output for name, output in outputs.items()
                    if (request, name) in last and isinstance(output, Dataset)
                }
            except _FAILURES as error:
                failed[request] = failure(error)
        for value in [value for value, at in last.items() if at == index]:
            values.pop(value, None)


def _compute(
    store: ImmutableArtifactBlobProvider, step: JobStep, parameters: BaseModel | None, datasets: Mapping[str, Dataset],
    admission: Admission, wanted: Wanted = None,
) -> dict[str, _Output]:
    """A step's outputs from the datasets its roles read: an operation's datasets, or a Figure's or Table's
    document."""
    spec = step.request.spec
    if isinstance(spec, RenderRequestSpec):
        if isinstance(spec.document, TableDocument):
            table = evaluate_table(spec.document, datasets[spec.document.dataset], names=spec.names)
            return {TABLE_ROLE: canonical_json_v2_bytes(table.model_dump(mode="json"))}
        return {PLOTLY_FIGURE_ROLE: _draw(spec, datasets, step.input_names)}
    operation = _operation(step)
    assert parameters is not None
    _drawn_alike(datasets)
    gathered = {
        role: fields for role, dataset in datasets.items()
        if (fields := operation.value.gathered(role, parameters, dataset_port(dataset)))
    }
    outputs = _per_draw(gathered, datasets, lambda drawn: _operate(store, step, parameters, drawn, admission, wanted)) if gathered else (
        _operate(store, step, parameters, datasets, admission, wanted)
    )
    return {role: numbered_output(output, datasets.values()) for role, output in outputs.items()}


def _operate(
    store: ImmutableArtifactBlobProvider, step: JobStep, parameters: BaseModel, datasets: Mapping[str, Dataset],
    admission: Admission, wanted: Wanted = None,
) -> Mapping[str, Dataset]:
    """An operation's outputs from the datasets its roles read, once per saved update of a checkpoint series."""
    operation = _operation(step)
    registry = operation_application()
    bindings = step.bindings
    series = next(((name, bound) for name, (bound, *_) in bindings.items() if bound.checkpoint_series is not None), None)
    if series is None:
        outputs = run_operation(
            operation, parameters, bindings, datasets, registry=registry, artifacts=store, admission=admission,
            wanted=wanted,
        )
    else:
        name, bound = series
        members = checkpoint_series_members(store, bound)
        if not members:
            raise CannotRun(f"/inputs/{name}/checkpoint", "None of the selected updates is saved.")
        runs = [
            (update, run_operation(
                operation, parameters, bindings | {name: (member,)}, datasets,
                registry=registry, artifacts=store, admission=admission, wanted=wanted,
            ))
            for update, member in progress.track(members)
        ]
        outputs = {role: stack_updates([(update, each[role]) for update, each in runs]) for role in operation.value.definition.outputs}
    return outputs


def _drawn_alike(datasets: Mapping[str, Dataset]) -> None:
    """Refuse inputs whose counts of one dimension differ: Plan knows that counts exist, not which draw made them."""
    seen: dict[str, tuple[str, np.ndarray]] = {}
    for role, dataset in datasets.items():
        for name, each in counted(dataset.descriptor.coords).items():
            counts = _along(np.asarray(dataset.data(name)), each.dims, (each.draws, each.counted))
            first, earlier = seen.setdefault(each.counted, (role, counts))
            if first != role and not np.array_equal(earlier, counts):
                raise CannotRun("", (
                    f"Inputs {first} and {role} are drawn differently over {each.counted}. "
                    "Draw them together: wire the draw of one Resample or Split to the other."
                ))


def _per_draw(
    gathered: Mapping[str, Mapping[str, Counts]], datasets: Mapping[str, Dataset],
    run: Callable[[Mapping[str, Dataset]], Mapping[str, Dataset]],
) -> dict[str, Dataset]:
    """The outputs of an operation that reads across dimensions that ``gathered`` counts, by role, without weighting
    by them: ``run`` once per draw, each input's members gathered as many times as that draw counts them, and the
    results stacked with the draws in front. Inputs whose counts share their draws are drawn together."""
    sizes: dict[str, int] = {}
    for role, fields in gathered.items():
        for counting in fields.values():
            size = datasets[role].descriptor.dimensions[counting.draws]
            if sizes.setdefault(counting.draws, size) != size:
                raise CannotRun(f"/inputs/{role}", "Inputs drawn together have different numbers of draws.")
    counts = {
        name: _along(np.asarray(datasets[role].data(name)), each.dims, (each.draws, each.counted))
        for role, fields in gathered.items() for name, each in fields.items()
    }
    parts = [
        run({role: _drawn(role, dataset, gathered.get(role, {}), counts, dict(zip(sizes, index, strict=True)))
             for role, dataset in datasets.items()})
        for index in progress.track(tuple(np.ndindex(*sizes.values())))
    ]
    return {name: _stacked([part[name] for part in parts], sizes) for name in parts[0]}


def _along(array: np.ndarray, source: tuple[str, ...], target: tuple[str, ...]) -> np.ndarray:
    return array.transpose(tuple(source.index(dim) for dim in target))


def _drawn(
    role: str, dataset: Dataset, gathered: Mapping[str, Counts], counts: Mapping[str, np.ndarray],
    at: Mapping[str, int],
) -> Dataset:
    """One draw of ``dataset``: the members of each dimension ``gathered`` counts, each as many times as the draw ``at``
    counts it, and the member ``at`` of each draw dimension, which the draw leaves out."""
    source = dataset.descriptor
    positions = {
        each.counted: np.repeat(np.arange(source.dimensions[each.counted]), counts[name][at[each.draws]])
        for name, each in gathered.items()
    }
    if drawn := sorted(name for name, each in counted(source.coords).items() if name not in gathered and each.draws in at):
        raise CannotRun(f"/inputs/{role}", f"Counts {', '.join(drawn)} are drawn with counts this operation reads across.")

    def picked(name: str, field: FieldDescriptor) -> np.ndarray:
        values = np.asarray(dataset.data(name))
        for dim in reversed(field.dims):
            axis = field.dims.index(dim)
            if dim in at:
                values = np.take(values, at[dim], axis=axis)
            elif dim in positions:
                values = np.take(values, positions[dim], axis=axis)
        return values

    arrays: dict[str, np.ndarray] = {}

    def project(name: str, field: FieldDescriptor) -> FieldDescriptor:
        if not set(field.dims) & (at.keys() | positions.keys()):
            return field
        arrays[name] = picked(name, field)
        return field.model_copy(update={
            "dims": tuple(dim for dim in field.dims if dim not in at),
            "inline_values": None if field.inline_values is None else tuple(arrays[name].ravel().tolist()),
        })

    descriptor = source.model_copy(update={
        "dimensions": {
            dim: len(positions[dim]) if dim in positions else size for dim, size in source.dimensions.items() if dim not in at
        },
        "variables": {name: project(name, field) for name, field in source.variables.items()},
        "coords": {name: project(name, field) for name, field in source.coords.items() if name not in gathered},
    })
    return Dataset.bind(
        descriptor, tensor_shapes={name: descriptor.shape(name) for name in descriptor.tensor_names},
        load_tensor=lambda name, index: arrays[name][index] if name in arrays else dataset.data(name, index),
    )


def _stacked(parts: Sequence[Dataset], draws: Mapping[str, int]) -> Dataset:
    """The results of each draw as one dataset, with the draws in front of each variable, and of each coordinate that
    differs between draws."""
    first = parts[0].descriptor

    def bare(descriptor: DatasetDescriptor) -> tuple:
        return tuple(
            {name: field.model_copy(update={"inline_values": None}) for name, field in fields.items()}
            for fields in (descriptor.variables, descriptor.coords)
        ) + (descriptor.dimensions, descriptor.attrs, descriptor.schema_id)

    if any(bare(part.descriptor) != bare(first) for part in parts[1:]):
        raise ValueError("The draws of an operation's output differ in their fields.")

    def stacked(name: str, field: FieldDescriptor, *, coordinate: bool) -> Variable:
        values = [np.asarray(part.data(name)) for part in parts]
        if coordinate and all(np.array_equal(values[0], other) for other in values[1:]):
            return Variable.from_field(values[0], field, field.dims)
        array = np.stack(values).reshape((*draws.values(), *values[0].shape))
        return Variable.from_field(array, field, (*draws, *field.dims))

    return Dataset.from_arrays(
        {name: stacked(name, field, coordinate=False) for name, field in first.variables.items()},
        coords={name: stacked(name, field, coordinate=True) for name, field in first.coords.items()},
        attrs=first.attrs, schema_id=first.schema_id,
    )


def _hand_out(
    store: ImmutableArtifactBlobProvider, step: JobStep, outputs: Mapping[str, _Output],
    scratch: Callable[[], ImmutableArtifactBlobProvider],
) -> Callable[[], Products]:
    """The products of a step's outputs that the job hands out: each one not kept written to `scratch` now; and what
    writes each kept one, and the descriptor of each one not kept, to the Store and states them all."""
    writes: dict[str, Callable[[], ReceiptProduct]] = {}
    for name, output in outputs.items():
        kept = custody(step.produces, name)
        if kept is Custody.NOT_MADE:
            continue
        if isinstance(output, bytes):
            writes[name] = _write_document(store, name, output)
        elif kept is Custody.NOT_KEPT:
            writes[name] = _hold_not_kept(store, scratch(), output, name)
        else:
            writes[name] = _write_dataset(store, name, encode_dataset(output))
    return lambda: {name: (write(),) for name, write in writes.items()}


def _write_document(store: ImmutableArtifactBlobProvider, name: str, raw: bytes) -> Callable[[], ReceiptProduct]:
    media_type = TABLE_MEDIA_TYPE if name == TABLE_ROLE else PLOTLY_MEDIA_TYPE

    def write() -> ReceiptProduct:
        ref = store.store_object(raw)
        return Product(name=name, content=ContentRef(sha256=ref.sha256, size=ref.size_bytes, media_type=media_type))

    return write


def _write_dataset(store: ImmutableArtifactBlobProvider, name: str, encoded: EncodedArrayContainer) -> Callable[[], ReceiptProduct]:
    def write() -> ReceiptProduct:
        stored = publish_encoded(store, encoded)
        return Product(
            name=name, content=stored.content.model_copy(update={"media_type": DATASET_MEDIA_TYPE}),
            descriptor={"descriptor_sha256": stored.descriptor_sha256},
        )

    return write


def _arrays_size(
    arrays: Iterable[tuple[str, ...]], sizes: Mapping[str, int], dimension: str | None,
) -> tuple[int, int] | None:
    """The bytes in double precision of arrays with the dimensions ``arrays``, from ``sizes``: those without
    ``dimension``, and those of one of its members. None when a size is not stated."""
    fixed = per = 0
    for dims in arrays:
        if any(dim not in sizes for dim in dims):
            return None
        size = math.prod(sizes[dim] for dim in dims) * _FLOAT_BYTES
        if dimension is not None and dimension in dims and sizes[dimension]:
            per += size // sizes[dimension]
        else:
            fixed += size
    return fixed, per


def _port_size(port: DatasetPort, dimension: str | None) -> tuple[int, int] | None:
    """The bytes of a port's arrays in double precision, from the sizes it states: those without ``dimension``, and
    those of one of its members. None when the port does not state a size its arrays have."""
    return _arrays_size((
        described.dims for described in (*port.variables.values(), *port.coordinates.values())
        if described.inline_values is None
    ), port.element_sizes, dimension)


def _working_size(port: DatasetPort, dimension: str | None) -> tuple[int, int]:
    """The bytes of the arrays an operation holds while it makes the output of ``port``, as `_port_size` counts them.
    An array whose sizes the port does not state is not counted, as for a port with some sizes unstated."""
    sizes = (_arrays_size((dims,), port.element_sizes, dimension) for dims in port.working)
    stated = [size for size in sizes if size is not None]
    return sum(fixed for fixed, _ in stated), sum(per for _, per in stated)


@dataclass(frozen=True)
class _Cut:
    """The blocks of members of ``dimension`` a job runs in, one after another."""

    dimension: str
    blocks: tuple[range, ...]


def _ports(
    order: Sequence[JobStep], made: Mapping[RequestId, Mapping[tuple[str, str], _Value]],
    read: Mapping[RequestId, tuple[BaseModel | None, dict[str, DatasetReader | None]]], edge: Mapping[_Edge, Dataset],
    failed: dict[RequestId, dict[str, Any]],
) -> tuple[dict[RequestId, dict[str, DatasetPort]], dict[_Value, DatasetPort]]:
    """The port of each input of the job's operations, by request and role, and of each output, as the operation
    resolves it from those: an input at the job's edge as it is handed over, and one made in the job as its
    operation's port states it. An operation whose inputs or outputs are refused is added to ``failed``, and so is
    every operation that reads it. An input that stacks outputs made in the job has no port here and is a defect:
    Plan makes no such job until it hands every job the ports of its interior inputs."""
    inputs: dict[RequestId, dict[str, DatasetPort]] = {}
    outputs: dict[_Value, DatasetPort] = {}
    for step in order:
        request = step.request.id
        if request not in failed and (upstream := next(
            (failed[producer] for producer, _ in made[request].values() if producer in failed), None,
        )) is not None:
            failed[request] = upstream
        if request in failed or not isinstance(step.request.spec, AnalysisRequestSpec):
            continue
        parameters, readers = read[request]
        assert parameters is not None
        operation = _operation(step)
        ports: dict[str, DatasetPort] = {}
        try:
            for role, reader in readers.items():
                members = step.request.inputs[role]
                inner = [made[request].get((role, member.key)) for member in members]
                if not any(inner):
                    ports[role] = input_port(operation.value, role, parameters, hand_over(step.request, role, {
                        member.key: edge[request, role, member.key] for member in members
                        if (request, role, member.key) in edge
                    }, reader, step.input_names.get(role)))
                elif reads_alone(step.request.kind, members):
                    ports[role] = outputs[inner[0]]
                else:
                    raise ValueError(
                        f"Input {role!r} of {operation.key!r} stacks outputs made in its job, whose port the job is not given."
                    )
            resolved = operation.value.resolve_outputs(ports, parameters)
            if isinstance(resolved, tuple):
                raise OperationParametersInvalid(resolved)
        except _FAILURES as error:
            failed[request] = failure(error)
            continue
        inputs[request] = ports
        outputs |= {(request, name): port for name, port in resolved.items()}
    return inputs, outputs


def _wanted(
    order: Sequence[JobStep], made: Mapping[RequestId, Mapping[tuple[str, str], _Value]],
    read: Mapping[RequestId, tuple[BaseModel | None, dict[str, DatasetReader | None]]],
    inputs: Mapping[RequestId, Mapping[str, DatasetPort]],
) -> dict[RequestId, Wanted]:
    """The variables wanted of each output of the job's operations: every variable of one the job hands out, and
    otherwise those its readers in the job read (`RegisteredOperation.fields_read`) to make what is wanted of them. A
    reader that is not an operation, or whose input's port is not known, reads every variable."""
    readers: dict[_Value, list[tuple[JobStep, str]]] = {}
    for step in order:
        for (role, _), value in made[step.request.id].items():
            readers.setdefault(value, []).append((step, role))
    wanted: dict[RequestId, dict[str, frozenset[str] | None]] = {}
    for step in reversed(order):
        request = step.request.id
        if not isinstance(step.request.spec, AnalysisRequestSpec) or request not in read:
            continue
        operation = _operation(step).value
        outputs: dict[str, frozenset[str] | None] = {}
        for name in operation.definition.outputs:
            if custody(step.produces, name) is not Custody.NOT_MADE:
                outputs[name] = None
                continue
            names: set[str] | None = set()
            for reader, role in readers.get((request, name), ()):
                port = inputs.get(reader.request.id, {}).get(role)
                parameters = read.get(reader.request.id, (None,))[0]
                if port is None or parameters is None or reader.request.id not in wanted:
                    names = None
                    break
                fields = _operation(reader).value.fields_read(parameters, {role: port}, wanted[reader.request.id])[role]
                if fields is None:
                    names = None
                    break
                names |= fields
            if names is None or (request, name) in readers:
                outputs[name] = None if names is None else frozenset(names)
        wanted[request] = outputs
    return dict(wanted)


def _blocks(
    order: Sequence[JobStep], made: Mapping[RequestId, Mapping[tuple[str, str], _Value]],
    read: Mapping[RequestId, tuple[BaseModel | None, dict[str, DatasetReader | None]]], edge: Mapping[_Edge, Dataset],
    failed: Mapping[RequestId, object], admission: Admission,
    ports: tuple[Mapping[RequestId, Mapping[str, DatasetPort]], Mapping[_Value, DatasetPort]],
) -> _Cut | None | memory.Stopped | dict[RequestId, dict[str, Any]]:
    """Claim the job's predicted peak, and the blocks it runs in: whole (None), unless the grant is less than the peak
    and its inputs have a dimension every operation is a map along. That dimension is the replicates where they are
    one, and otherwise the largest; never the draws of counts, which an interval reads across. A job whose operation
    returns a `DatasetCall` claims through its call. A refused job's failure, by request, states the size of each
    output that alone exceeds what runs may use: cutting bounds the memory a job works in, not its outputs.

    Every output has a port (`_ports`), resolved forward from the job's edge, and its size is the port's. A resolver
    states every size its inputs let it (`RegisteredOperation._resolved`), so only an operation with a declared output
    and no resolver, whose output has a dimension its inputs lack, leaves one out. Its output is then estimated, not
    bounded: as large as the inputs it is made from, times the draws per member of each counted dimension its
    operation reads across. Counts and their sizes are read from the ports of the job's operations, at its edge or inside it. The
    peak is the largest sum, over the order, of the values alive at a step: those made earlier and read later, the
    step's edge inputs, its outputs and the working arrays their ports state. Run in blocks, every output the job
    hands out is also held whole until the last block."""
    running = [step for step in order if step.request.id not in failed]
    if any(
        isinstance(step.request.spec, AnalysisRequestSpec) and _operation(step).value.returns_call for step in running
    ):
        return None
    inputs, outputs = ports
    members_of = {key: dataset_port(dataset) for key, dataset in edge.items()}
    sizes: dict[str, set[int]] = {}
    for dataset in edge.values():
        for dim, size in dataset.descriptor.dimensions.items():
            sizes.setdefault(dim, set()).add(size)
    draws = {
        each.draws for port in (*members_of.values(), *outputs.values(), *(
            port for ports in inputs.values() for port in ports.values()
        )) for each in counted(port.coordinates).values()
    }
    candidates = sorted(
        (dim for dim, each in sizes.items() if len(each) == 1 and next(iter(each)) > 1 and dim not in draws),
        key=lambda dim: (dim != REPLICATE_DIM, -next(iter(sizes[dim]))),
    )
    dimension = next((
        dim for dim in candidates
        if all(_maps_along(step, read[step.request.id][0], inputs.get(step.request.id, {}), dim) for step in running)
    ), None)
    members = next(iter(sizes[dimension])) if dimension is not None else 1
    edges: dict[RequestId, list[tuple[int, int]]] = {}
    for (request, role, key), port in members_of.items():
        size = _port_size(port, dimension)
        assert size is not None
        edges.setdefault(request, []).append(size)
    last = {value: index for index, step in enumerate(running) for value in made[step.request.id].values()}
    predicted: dict[_Value, tuple[int, int]] = {}
    working: dict[RequestId, list[tuple[int, int]]] = defaultdict(list)
    for step in running:
        request = step.request.id
        if not isinstance(step.request.spec, AnalysisRequestSpec):
            continue
        sources = [*edges.get(request, ()), *(predicted.get(value, (0, 0)) for value in made[request].values())]
        growth = math.prod(
            port.element_sizes[each.draws] / port.element_sizes[each.counted]
            for role, port in inputs.get(request, {}).items() for each in counted(port.coordinates).values()
            if each.counted in _operation(step).value.reads_across(role, read[request][0], port)
        )
        estimate = (
            math.ceil(growth * sum(fixed for fixed, _ in sources)), math.ceil(growth * sum(per for _, per in sources)),
        )
        for name in step.produces:
            stated = _port_size(outputs[request, name], dimension)
            predicted[request, name] = stated if stated is not None else estimate
            if outputs[request, name].working:
                working[request].append(_working_size(outputs[request, name], dimension))

    produces = {step.request.id: step.produces for step in running}
    whole = {
        value: fixed + members * per for value, (fixed, per) in predicted.items()
        if custody(produces[value[0]], value[1]) is not Custody.NOT_MADE
    }
    handed_out = sum(whole.values())

    def peak(block: int) -> int:
        def at(size: tuple[int, int]) -> int:
            return size[0] + block * size[1]

        alive: dict[_Value, tuple[int, int]] = {}
        top = 0
        for index, step in enumerate(running):
            made_here = {value: size for value, size in predicted.items() if value[0] == step.request.id}
            top = max(top, sum(map(at, alive.values())) + sum(map(at, edges.get(step.request.id, ()))) + sum(
                map(at, made_here.values())) + sum(map(at, working.get(step.request.id, ()))))
            alive |= {value: size for value, size in made_here.items() if value in last}
            for value in [value for value in alive if last[value] == index]:
                del alive[value]
        return top if block == members else top + handed_out

    need = peak(members)
    granted = admission.hold(need, peak(1) if dimension is not None else need)
    if isinstance(granted, memory.Refused):
        alone = {
            step.request.id: sum(each for (request, _), each in whole.items() if request == step.request.id)
            for step in running if _answers(step)
        }
        return {
            request: OutputExceedsBudget(needed=size, budget=granted.budget).model_dump(mode="json") if size > granted.budget
            else MemoryExceedsBudget(needed=granted.needed, budget=granted.budget).model_dump(mode="json")
            for request, size in alone.items()
        }
    if isinstance(granted, memory.Stopped):
        return granted
    if dimension is None or granted >= need:
        return None
    size = max(block for block in range(1, members + 1) if peak(block) <= granted)
    return _Cut(dimension, tuple(range(start, min(start + size, members)) for start in range(0, members, size)))


def _maps_along(
    step: JobStep, parameters: BaseModel | None, ports: Mapping[str, DatasetPort], dimension: str,
) -> bool:
    """Whether a step is a map along ``dimension`` of every input: an operation whose every input is a dataset with
    a port (`_ports`), and which reads across that dimension of none."""
    if not isinstance(step.request.spec, AnalysisRequestSpec) or parameters is None:
        return False
    operation = _operation(step)
    return step.request.inputs.keys() == ports.keys() and all(
        dimension not in operation.value.reads_across(role, parameters, port) for role, port in ports.items()
    )


def _take(dataset: Dataset, dimension: str, span: range) -> Dataset:
    """The members ``span`` of ``dataset`` along ``dimension``, which it keeps, read lazily."""
    source = dataset.descriptor

    def part(name: str, described: FieldDescriptor) -> FieldDescriptor:
        if dimension not in described.dims or described.inline_values is None:
            return described
        values = np.take(dataset.data(name), list(span), axis=described.dims.index(dimension))
        return described.model_copy(update={"inline_values": tuple(values.ravel().tolist())})

    descriptor = source.model_copy(update={
        "dimensions": source.dimensions | {dimension: len(span)},
        "variables": {name: part(name, described) for name, described in source.variables.items()},
        "coords": {name: part(name, described) for name, described in source.coords.items()},
    })

    def load(name: str, index: tuple) -> Any:
        dims = source.field(name).dims
        if dimension not in dims:
            return dataset.data(name, index)
        axis = dims.index(dimension)
        padded = (*index, *(slice(None),) * max(0, axis + 1 - len(index)))
        chosen = span[padded[axis]]
        within = chosen if isinstance(chosen, int) else slice(chosen.start, chosen.stop, chosen.step)
        return dataset.data(name, (*padded[:axis], within, *padded[axis + 1:]))

    return Dataset.bind(
        descriptor, tensor_shapes={name: descriptor.shape(name) for name in descriptor.tensor_names}, load_tensor=load,
    )


def _concatenated(parts: Sequence[_Output], dimension: str) -> _Output:
    """One output of the blocks' parts, joined along ``dimension``; a part without it is the same in every block."""
    first = parts[0]
    if not isinstance(first, Dataset) or len(parts) == 1 or dimension not in first.descriptor.dimensions:
        return first
    datasets = [part for part in parts if isinstance(part, Dataset)]
    source = first.descriptor

    def joined(name: str) -> np.ndarray:
        return np.concatenate([np.asarray(part.data(name)) for part in datasets], axis=source.field(name).dims.index(dimension))

    def whole(name: str, described: FieldDescriptor) -> FieldDescriptor:
        if dimension not in described.dims or described.inline_values is None:
            return described
        return described.model_copy(update={"inline_values": tuple(joined(name).ravel().tolist())})

    arrays = {name: joined(name) for name in source.tensor_names if dimension in source.field(name).dims}
    descriptor = source.model_copy(update={
        "dimensions": source.dimensions | {dimension: sum(part.descriptor.dimensions[dimension] for part in datasets)},
        "variables": {name: whole(name, described) for name, described in source.variables.items()},
        "coords": {name: whole(name, described) for name, described in source.coords.items()},
    })
    return Dataset.bind(
        descriptor, tensor_shapes={name: descriptor.shape(name) for name in descriptor.tensor_names},
        load_tensor=lambda name, index: arrays[name][index] if name in arrays else first.data(name, index),
    )


def _alone(
    store: ImmutableArtifactBlobProvider, step: JobStep, held: ImmutableArtifactBlobProvider | None,
) -> Callable[[], Products]:
    """What writes the products of a Report or a Synthesize, which a job runs alone, and states them."""
    request, bindings = step.request, step.bindings
    spec = request.spec
    if isinstance(spec, ReportRequestSpec):
        documents, members = report_artifacts(store, spec, bindings)

        def write_report() -> Products:
            tree = store.store_tree_members(members | {path: store.store_object(raw) for path, raw in documents.items()})
            return {"report": (Product(
                name="report",
                content=ContentRef(sha256=tree.descriptor.sha256, size=tree.descriptor.size_bytes, tree=True),
            ),)}

        return write_report
    assert isinstance(spec, SynthesisRequestSpec)
    if any(custody(step.produces, name) is not Custody.KEPT for name in step.produces):
        raise ValueError("Only an Analyze output can be not kept.")

    from feedbax.host.synthesis import synthesize_model

    with ExitStack() as stack:
        datasets = _dataset_inputs(store, request, bindings, stack, input_names=step.input_names, held=held)
        prepared = synthesize_model(spec, registry=operation_application(), artifacts=store, datasets=datasets)
        if isinstance(prepared, tuple):
            problem = prepared[0]
            address = problem.model_address
            raise CannotRun(pointer(("model", *address.stored_path()) if address is not None else problem.path), problem.reason)
        encoded = {
            name: encode_dataset(numbered_output(dataset, datasets.values()))
            for name, dataset in sorted(prepared.datasets.items())
        }

    def write_synthesis() -> Products:
        products: Products = {name: (_write_dataset(store, name, dataset)(),) for name, dataset in encoded.items()}
        model = prepared.writer.publish_to(
            store, (prepared.model,), templates=(prepared.template,), replica_ids=("0",),
        )
        products["model"] = (Product(
            name="model", content=ContentRef(
                sha256=model.tree.descriptor.sha256, size=model.tree.descriptor.size_bytes,
                tree=True, media_type=MODEL_TREE_MEDIA_TYPE,
            ), descriptor=model.encoding.model_dump(mode="json"),
        ),)
        return products

    return write_synthesis


def _hold_not_kept(
    store: ImmutableArtifactBlobProvider, output: ImmutableArtifactBlobProvider, dataset: Dataset, role: str,
) -> Callable[[], NotKeptProduct]:
    """Write the dataset to `output`; what writes only its descriptor object to the Store."""
    ref, raw = hold_dataset(output, dataset)

    def write_descriptor() -> NotKeptProduct:
        return NotKeptProduct(
            name=role, content=ref.content.model_copy(update={"media_type": DATASET_MEDIA_TYPE}),
            descriptor={"descriptor_sha256": ref.descriptor_sha256}, descriptor_object=store.store_object(raw),
            kept=False,
        )

    return write_descriptor


def publish_job(
    store: ImmutableArtifactBlobProvider, delivery: LightDelivery, outcomes: Mapping[RequestId, Outcome],
    inputs: JobInputs,
) -> dict[str, Any]:
    """Publish the receipt of each request the job answered, under the attempt the Host gave that request, in one hold
    of the Store's lock, and return the job's result event: the outcome of each request it answers
    (`feedbax.host.publication.result`); the job failed, with its first failure, when any request failed."""
    current = current_delivery()
    held = ImmutableArtifactBlobProvider(current.held) if current.held is not None else None

    def publish(evidence: Evidence) -> dict[RequestId, RequestOutcome]:
        stated: dict[RequestId, RequestOutcome] = {}
        for request, outcome in outcomes.items():
            if isinstance(outcome, Failed):
                stated[request] = Unanswered.model_validate({"error": outcome.error})
                continue
            products = outcome.write()
            attempt = current.requests[request]["attempt"]
            success = publish_light_success(
                delivery, request, attempt, inputs, products,
                provider=asdict(outcome.provider) if outcome.provider is not None else None, target=attempt_target(current.attempt.get("target")),
                execution_evidence=evidence(attempt), scratch=current.scratch, held=held,
            )
            stated[request] = answered(success, products)
        return stated

    stated = publish_result(store, publish)
    first = next((outcome.error for outcome in outcomes.values() if isinstance(outcome, Failed)), None)
    event: dict[str, Any] = {"outcome": "succeeded"} if first is None else {"outcome": "failed", "error": first}
    return event | result(stated)


@directory_operation()
def main(_argv: list[str]) -> int:
    current = current_delivery()
    progress.phase("binding")
    log = current.event_log
    delivery = LightDelivery.model_validate(strict_json_loads(current.input.read_bytes()))
    inputs = read_bound_inputs()
    store = ImmutableArtifactBlobProvider(delivery.manifest_root)
    view = SuccessView(store)
    try:
        checkpoints, closure = checkpoint_input(inputs)
        steps = []
        for admitted in delivery.operations:
            request = view.read_request(admitted.request)
            _, operation = validate_light_request(
                request, registry=operation_application(),
                read_document=lambda content: read_document_input(content, store),
            )
            if (operation is None) != (admitted.declaration is None):
                raise ValueError("The delivery's admitted declaration does not match its request.")
            if operation is not None:
                assert admitted.declaration is not None
                admitted.declaration.require_resolved(operation)
            _, bindings, _ = bind_managed_inputs(
                view, admitted.request, origins=inputs.origins, checkpoints=checkpoints, closure=closure,
                items=admitted.items,
            )
            steps.append(JobStep(request, operation, bindings, admitted.produces, admitted.input_names))
        progress.phase("running")
        outcomes = run_job(
            store, steps, scratch=lambda: ImmutableArtifactBlobProvider(current.scratch),
            held=ImmutableArtifactBlobProvider(current.held) if current.held is not None else None,
        )
    except OperationStopped:
        append(log, "result", {"outcome": "stopped"}, sync=True)
        return 0
    except _FAILURES as error:
        append(log, "result", {"outcome": "failed", "error": failure(error)}, sync=True)
        return 1
    try:
        stated = publish_job(store, delivery, outcomes, inputs)
    except OSError:
        append(log, "result", {"outcome": "failed", "error": PublicationFailed().model_dump(mode="json")}, sync=True)
        return 1
    append(log, "result", stated, sync=True)
    return 0 if stated["outcome"] == "succeeded" else 1
