"""Compute a managed light delivery and submit its staged products to the Host."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import ExitStack
from dataclasses import asdict
from functools import cache
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING


from feedbax._frozen_json import thaw_json
from feedbax._secure_fs import directory_operation
from feedbax.host import progress
from feedbax.host.delivery import current_delivery
from feedbax.host.operation_runtime import OperationRefused, OperationStopped, run_operation
from feedbax.mapped_call import Admission
from feedbax.analysis.operation_inputs import OperationParametersInvalid
from feedbax.analysis.table_document import evaluate_table
from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.contracts.canonical_json import canonical_json_v2_bytes
from feedbax.contracts.dataset import DATASET_MEDIA_TYPE, DatasetProductRef, OutputNotKept
from feedbax.contracts.jobs import OmittedDatasetField as OmittedFieldRefusal
from feedbax.contracts.jobs import PublicationFailed
from feedbax.contracts.jobs import OperationParametersInvalid as ParametersRefusal
from feedbax.contracts.refusal import CannotRunRequest, Place, Refusal, Refused
from feedbax.contracts.dataset_readers import DatasetInputNames, DatasetReader, OmittedDatasetField, OperationReads
from feedbax.contracts.effective_success import (
    Bindings, BoundMember, NotKeptProduct, Product, Products, ReceiptProduct, Selection,
)
from feedbax.contracts.figure_document import PLOTLY_MEDIA_TYPE, FigureBindingError, FigureDocument, reads_trial_clock
from feedbax.contracts.method_checkpoint import TRAIN_METRIC_HISTORY_MEDIA_TYPE
from feedbax.contracts.model_checkpoint import MODEL_TREE_MEDIA_TYPE
from feedbax.contracts.operation import DatasetInputPort
from feedbax.contracts.outputs import SUMMARY, Custody, custody, joins_items
from feedbax.contracts.project_sources import pointer
from feedbax.contracts.request_identity import DecodedRequest
from feedbax.contracts.model_input import read_document_input
from feedbax.contracts.request_refs import ContentRef, by_member, reads_alone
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
from feedbax.contracts.table_document import TABLE_MEDIA_TYPE, TableDocument
from feedbax.dataset import Dataset
from feedbax.contracts.member_stack import labelled_members
from feedbax.dataset_sweep import dataset_entries, numbered_output, renumbered, stack_dataset_members, stack_updates
from feedbax.persistence.checkpoint_publication import checkpoint_series_members
from feedbax.persistence.completion import read_bound_inputs, refused_error
from feedbax.persistence.store_damage import Unreadable, opening
from feedbax.execution.trial_clock import TrialClockRecord
from feedbax.host.io import append
from feedbax.host.model_checkpoint_input import bind_managed_inputs
from feedbax.host.light_jobs import (
    LightDeclaration,
    checkpoint_input,
    LightDelivery,
    publish_light_success,
    report_artifacts,
    validate_light_request,
)
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.host.publication import publish_result, published
from feedbax.persistence.dataset import dataset_member, encode_dataset, hold_dataset, open_stored_dataset, publish_encoded
from feedbax.persistence.train_metric_dataset import open_metric_dataset
from feedbax.persistence.effective_success import PublishedSuccess, SuccessView
from feedbax.persistence.outputs import ItemState, read_result
from feedbax.persistence.evaluation_trial_records import clock_fields, read_trial_clock, read_trial_layout
from feedbax.plot.dataset_figure import render as render_figure
from feedbax.plot.figure_trial_clock import FigureRecordedDataset
from feedbax.plot.figure_labels import project_figure_task_labels

if TYPE_CHECKING:
    from feedbax.analysis.operations import RegisteredOperation
    from feedbax.application.bundle import ApplicationRegistryBundle
    from feedbax.plugins.declarations import ResolvedDeclaration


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


def _dataset_inputs(
    store: ImmutableArtifactBlobProvider,
    request: DecodedRequest,
    bindings: Bindings,
    stack: ExitStack,
    readers: Mapping[str, DatasetReader] = MappingProxyType({}),
    input_names: Mapping[str, DatasetInputNames] = MappingProxyType({}),
    *,
    held: ImmutableArtifactBlobProvider | None = None,
) -> dict[str, Dataset]:
    """Each role's dataset: its labelled members, and the labelled entries of those that are stacks, stacked by their
    labels; or its one unlabelled member. An input not kept is read from `held`."""
    datasets = {}
    for role, members in bindings.items():
        stated = request.inputs[role]
        labelled = {
            member.key: (label, member.numbers) for member, label in zip(stated, labelled_members(stated), strict=True)
        }
        inputs = []
        for key, items in by_member(members).items():
            label, numbers = labelled[key]
            inputs.append((label, renumbered(_open_member(store, items, stack, held), numbers)))
        if reads_alone(request.kind, request.inputs[role]):
            ((_, datasets[role]),) = inputs
        else:
            names = input_names.get(role) or DatasetInputNames()
            entries, printed = [], dict(names.members)
            for member, dataset in inputs:
                expanded = dataset_entries(member, dataset)
                entries.extend(expanded)
                if (name := names.members.get(member.key)) is not None:
                    for entry, _ in expanded:
                        printed.setdefault(entry.key, name)
            reader = readers.get(role)
            datasets[role] = stack_dataset_members(entries, read=(
                reader, role, names.model_copy(update={"members": printed}),
            ) if reader is not None else None)
    return datasets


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
        figure = render_figure(
            spec.document, datasets, names=spec.names, mean=mean, recorded_trials=recorded,
            task_names=task_names,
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


def _compute(
    store: ImmutableArtifactBlobProvider,
    request: DecodedRequest,
    bindings: Bindings,
    role: str,
    operation: ResolvedDeclaration[RegisteredOperation] | None,
    input_names: Mapping[str, DatasetInputNames] = MappingProxyType({}),
    *,
    held: ImmutableArtifactBlobProvider | None = None,
    output: ImmutableArtifactBlobProvider | None = None,
) -> Callable[[], ReceiptProduct]:
    """Compute the request's product, and return what writes it to the Store and states it, which the caller runs
    under the Store's lock. An input not kept is read from `held`; with `output`, the product is not kept and its
    bytes are written there now, with only its descriptor object written to the Store."""
    spec = request.spec
    if operation is not None:
        assert isinstance(spec, AnalysisRequestSpec)
        registry = operation_application()
        parameters = operation.value.parameter_model.model_validate(thaw_json(spec.params))
        if parameters.model_dump(mode="json") != spec.params:
            raise ValueError(f"Operation {operation.key!r} settings differ from their validated values")
        readers = {
            name: OperationReads(port, parameters, operation.value.setting_paths)
            for name, port in operation.value.definition.inputs.items()
            if isinstance(port, DatasetInputPort)
        }
        dataset_bindings = {name: bindings[name] for name in readers}
        with ExitStack() as stack:
            datasets = _dataset_inputs(store, request, dataset_bindings, stack, readers, input_names, held=held)
            series = next((
                (name, bound) for name, (bound, *_) in bindings.items() if bound.checkpoint_series is not None
            ), None)
            admission = Admission()
            if series is None:
                dataset = run_operation(
                    operation, parameters, bindings, datasets, registry=registry, artifacts=store, admission=admission,
                )
            else:
                name, bound = series
                members = checkpoint_series_members(store, bound)
                if not members:
                    raise CannotRun(f"/inputs/{name}/checkpoint", "None of the selected updates is saved.")
                dataset = stack_updates([
                    (update, run_operation(
                        operation, parameters, bindings | {name: (member,)}, datasets,
                        registry=registry, artifacts=store, admission=admission,
                    ))
                    for update, member in progress.track(members)
                ])
            dataset = numbered_output(dataset, datasets.values())
            if output is not None:
                return _hold_not_kept(store, output, dataset, role)
            encoded = encode_dataset(dataset)

        def write_dataset() -> ReceiptProduct:
            ref = publish_encoded(store, encoded)
            return Product(
                name=role, content=ref.content.model_copy(update={"media_type": DATASET_MEDIA_TYPE}),
                descriptor={"descriptor_sha256": ref.descriptor_sha256},
            )

        return write_dataset
    if isinstance(spec, RenderRequestSpec):
        if isinstance(spec.document, TableDocument):
            with ExitStack() as stack:
                datasets = _dataset_inputs(
                    store, request, bindings, stack, {spec.document.dataset: spec.document}, input_names, held=held,
                )
                table = evaluate_table(spec.document, datasets[spec.document.dataset], names=spec.names)
            raw = canonical_json_v2_bytes(table.model_dump(mode="json"))
            media_type = TABLE_MEDIA_TYPE
        else:
            raw = render_saved_figure(store, request, bindings, input_names=input_names, held=held)
            media_type = PLOTLY_MEDIA_TYPE

        def write_document() -> ReceiptProduct:
            ref = store.store_object(raw)
            return Product(name=role, content=ContentRef(sha256=ref.sha256, size=ref.size_bytes, media_type=media_type))

        return write_document
    if isinstance(spec, ReportRequestSpec):
        documents, members = report_artifacts(store, spec, bindings)

        def write_report() -> ReceiptProduct:
            tree = store.store_tree_members(members | {path: store.store_object(raw) for path, raw in documents.items()})
            return Product(
                name=role,
                content=ContentRef(sha256=tree.descriptor.sha256, size=tree.descriptor.size_bytes, tree=True),
            )

        return write_report
    raise ValueError("Expected a managed light request")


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


def _compute_products(
    store: ImmutableArtifactBlobProvider, request: DecodedRequest, bindings: Bindings,
    role: str, operation: LightDeclaration | None,
    input_names: Mapping[str, DatasetInputNames] = MappingProxyType({}),
    *,
    held: ImmutableArtifactBlobProvider | None = None,
    output: ImmutableArtifactBlobProvider | None = None,
) -> Callable[[], Products]:
    """Compute the request's products, and return what writes them to the Store and states them, which the caller
    runs under the Store's lock."""
    if not isinstance(spec := request.spec, SynthesisRequestSpec):
        write = _compute(store, request, bindings, role, operation, input_names, held=held, output=output)
        return lambda: {role: (write(),)}
    if output is not None:
        raise ValueError("Only an Analyze output can be not kept.")

    from feedbax.host.synthesis import synthesize_model

    with ExitStack() as stack:
        datasets = _dataset_inputs(store, request, bindings, stack, input_names=input_names, held=held)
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
        products = {}
        for name, dataset in encoded.items():
            ref = publish_encoded(store, dataset)
            products[name] = (Product(
                name=name, content=ref.content.model_copy(update={"media_type": DATASET_MEDIA_TYPE}),
                descriptor={"descriptor_sha256": ref.descriptor_sha256},
            ),)
        model = prepared.writer.publish_to(
            store, (prepared.model,), templates=(prepared.template,), replica_ids=("0",),
        )
        products[role] = (Product(
            name=role, content=ContentRef(
                sha256=model.tree.descriptor.sha256, size=model.tree.descriptor.size_bytes,
                tree=True, media_type=MODEL_TREE_MEDIA_TYPE,
            ), descriptor=model.encoding.model_dump(mode="json"),
        ),)
        return products

    return write_synthesis


@directory_operation()
def _failed(log: Path, refusal: Refusal) -> int:
    append(log, "result", {"outcome": "failed", "error": refusal.model_dump(mode="json")}, sync=True)
    return 1


def main(_argv: list[str]) -> int:
    current = current_delivery()
    progress.phase("binding")
    attempt = current.job_id
    log = current.event_log
    payload = current.input.read_bytes()
    delivery = LightDelivery.model_validate(strict_json_loads(payload))
    inputs = read_bound_inputs()
    store = ImmutableArtifactBlobProvider(delivery.manifest_root)
    view = SuccessView(store)
    request = view.read_request(delivery.request)
    role, operation = validate_light_request(
        request, registry=operation_application(), read_document=lambda content: read_document_input(content, store),
    )
    if (operation is None) != (delivery.declaration is None):
        raise ValueError("The delivery's admitted declaration does not match its request.")
    if operation is not None:
        assert delivery.declaration is not None
        delivery.declaration.require_resolved(operation)
    try:
        checkpoints, closure = checkpoint_input(inputs)
        _, bindings, _ = bind_managed_inputs(
            view, delivery.request, origins=inputs.origins, checkpoints=checkpoints, closure=closure,
            items=delivery.items,
        )
        progress.phase("running")
        write = _compute_products(
            store, request, bindings, role, operation, delivery.input_names,
            held=ImmutableArtifactBlobProvider(current.held) if current.held is not None else None,
            output=None if custody(delivery.produces, role) is Custody.KEPT else ImmutableArtifactBlobProvider(current.scratch),
        )
    except OperationStopped:
        append(log, "result", {"outcome": "stopped"}, sync=True)
        return 0
    except OperationRefused as error:
        append(log, "result", {"outcome": "failed", "error": error.refused.error()}, sync=True)
        return 1
    except (Refused, Unreadable) as error:
        append(log, "result", {"outcome": "failed", "error": refused_error(error)}, sync=True)
        return 1
    except OmittedDatasetField as error:
        return _failed(log, OmittedFieldRefusal(detail=str(error), at=Place(path=error.path)))
    except FigureBindingError as error:
        return _failed(log, CannotRunRequest(detail=str(error), at=Place(path=pointer(path_parts(error.path)))))
    except CannotRun as error:
        return _failed(log, CannotRunRequest(detail=error.reason, at=Place(path=error.path)))
    except OperationParametersInvalid as error:
        return _failed(log, ParametersRefusal(detail=str(error)))
    provider = asdict(operation.source) if operation is not None else None

    def publish(evidence: ContentObjectRef | None) -> tuple[Products, PublishedSuccess]:
        products = write()
        return products, publish_light_success(
            delivery, attempt, inputs, products, provider=provider, target=current.target,
            execution_evidence=evidence, scratch=current.scratch,
            held=ImmutableArtifactBlobProvider(current.held) if current.held is not None else None,
        )

    try:
        products, success = publish_result(store, publish)
    except OSError:
        return _failed(log, PublicationFailed())
    append(log, "result", {
        "outcome": "succeeded", "receipt": {"manifest_id": attempt, "manifest_sha256": success.ref.sha256},
    } | published(success, products), sync=True)
    return 0

