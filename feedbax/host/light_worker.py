"""Compute a managed light delivery and submit its staged products to the Host."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from contextlib import ExitStack
from dataclasses import asdict
from functools import cache
from types import MappingProxyType
from typing import TYPE_CHECKING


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
from feedbax.contracts.refusal import Refused
from feedbax.contracts.dataset_readers import DatasetInputNames, DatasetReader, OmittedDatasetField, OperationReads
from feedbax.contracts.effective_success import (
    Bindings, BoundMember, NotKeptProduct, Product, Products, ReceiptProduct, Selection, success_content_ref,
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
from feedbax.contracts.studio_figure import FigureRun, FigureTaskNames
from feedbax.contracts.studio_place import path_parts
from feedbax.contracts.trial_clock import TrialMeanOptions, TrialMeanSelection
from feedbax.contracts.table_document import TABLE_MEDIA_TYPE, TableDocument
from feedbax.dataset import Dataset
from feedbax.contracts.member_stack import labelled_members
from feedbax.dataset_sweep import dataset_entries, stack_dataset_members, stack_updates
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
    report_artifacts,
    validate_light_request,
)
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.evidence import release_staged, stage_outputs
from feedbax.persistence.dataset import dataset_member, encode_dataset, hold_dataset, open_stored_dataset, publish_dataset, publish_encoded
from feedbax.persistence.train_metric_dataset import open_metric_dataset
from feedbax.persistence.effective_success import SuccessView
from feedbax.persistence.outputs import ItemState, read_result
from feedbax.persistence.evaluation_trial_records import clock_fields, read_trial_clock, read_trial_layout
from feedbax.plot.dataset_figure import render as render_figure
from feedbax.plot.figure_trial_clock import FigureRecordedDataset
from feedbax.plot.figure_labels import project_figure_task_labels

if TYPE_CHECKING:
    from feedbax.analysis.operations import RegisteredOperation
    from feedbax.contracts.receipt_validity import ResultReplay, ValidityCheckEvidence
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
        labelled = {member.key: member for member in labelled_members(request.inputs[role])}
        inputs = [
            (labelled[key], _open_member(store, items, stack, held)) for key, items in by_member(members).items()
        ]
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
        success = SuccessView(store)
        recorded = None
        if mean is not None:
            roles = {layer.role for layer in spec.document.layers if reads_trial_clock(layer)}
            recorded = _recorded_figure_trials(success, roles, bindings, stack, held)
        figure = render_figure(
            spec.document, datasets, names=spec.names, mean=mean, recorded_trials=recorded,
            runs=figure_source_runs(success, bindings), task_names=task_names,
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


def figure_source_runs(
    view: SuccessView, bindings: Bindings,
) -> dict[str, tuple[FigureRun, ...]]:
    """Follow the figure's bound datasets to the runs that produced their source data."""
    producers: dict[str, tuple[FigureRun, ...]] = {}

    def lineage(member: BoundMember) -> tuple[FigureRun, ...]:
        if member.selection is None or member.content.media_type not in {
            DATASET_MEDIA_TYPE, TRAIN_METRIC_HISTORY_MEDIA_TYPE,
        }:
            return ()
        ref = member.selection.receipt
        if ref.sha256 not in producers:
            receipt = view.read_receipt(ref)
            sources = tuple(
                run for group in receipt.inputs.values() for parent in group for run in lineage(parent)
            )
            producers[ref.sha256] = sources or (
                FigureRun(job_id=receipt.attempt, request_id=receipt.request.id),
            )
        return producers[ref.sha256]

    return {
        role: tuple(sources.values()) for role, members in bindings.items()
        if (sources := {run.job_id: run for member in members for run in lineage(member)})
    }


@cache
def operation_application() -> ApplicationRegistryBundle:
    """The registry of the environment this worker runs in."""
    from feedbax.application.composition import load_application

    return load_application().bundle


def _compute(
    store: ImmutableArtifactBlobProvider,
    request: DecodedRequest,
    bindings: Bindings,
    attempt: str,
    role: str,
    operation: ResolvedDeclaration[RegisteredOperation] | None,
    input_names: Mapping[str, DatasetInputNames] = MappingProxyType({}),
    *,
    held: ImmutableArtifactBlobProvider | None = None,
    output: ImmutableArtifactBlobProvider | None = None,
) -> ReceiptProduct:
    """Compute the request's product. An input not kept is read from `held`; with `output`, the product is not kept
    and its bytes are written there, with only its descriptor object in the Store."""
    spec = request.spec
    if operation is not None:
        assert isinstance(spec, AnalysisRequestSpec)
        registry = operation_application()
        parameters = operation.value.parameter_model.model_validate(spec.params)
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
            if output is not None:
                return _publish_not_kept(store, output, dataset, attempt, role)
            with store._exclusive_lock():
                ref = publish_dataset(store, dataset)
                content = ref.content.model_copy(update={"media_type": DATASET_MEDIA_TYPE})
                stage_outputs(store, attempt, ref.object_ref)
        return Product(
            name=role, content=content, descriptor={"descriptor_sha256": ref.descriptor_sha256}
        )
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
        with store._exclusive_lock():
            ref = store.store_object(raw)
            content = ContentRef(
                sha256=ref.sha256, size=ref.size_bytes, media_type=media_type
            )
            stage_outputs(store, attempt, ref)
        return Product(name=role, content=content)
    if isinstance(spec, ReportRequestSpec):
        documents, members = report_artifacts(store, spec, bindings)
        with store._exclusive_lock():
            members.update({path: store.store_object(raw) for path, raw in documents.items()})
            tree = store.store_tree_members(members)
            stage_outputs(store, attempt, tree)
        return Product(
            name=role,
            content=ContentRef(
                sha256=tree.descriptor.sha256, size=tree.descriptor.size_bytes, tree=True
            ),
        )
    raise ValueError("Expected a managed light request")


def _publish_not_kept(
    store: ImmutableArtifactBlobProvider, output: ImmutableArtifactBlobProvider, dataset: Dataset, attempt: str,
    role: str,
) -> NotKeptProduct:
    """Write the dataset to `output` and only its descriptor object to the Store."""
    ref, descriptor = hold_dataset(store, output, dataset, attempt)
    return NotKeptProduct(
        name=role, content=ref.content.model_copy(update={"media_type": DATASET_MEDIA_TYPE}),
        descriptor={"descriptor_sha256": ref.descriptor_sha256}, descriptor_object=descriptor, kept=False,
    )


def check_light_environment(
    store: ImmutableArtifactBlobProvider,
    request: DecodedRequest,
    bindings: Bindings,
    products: Products,
    attempt: str,
) -> bool:
    """Replay the ordinary operation without publishing a successful receipt."""
    from feedbax.validity.light_products import light_product_matches

    role, operation = validate_light_request(request, registry=operation_application())
    candidate = _compute_products(store, request, bindings, attempt, role, operation)
    try:
        return candidate.keys() == products.keys() and all(
            len(products[name]) == 1 and light_product_matches(store, products[name][0], items[0])
            for name, items in candidate.items()
        )
    finally:
        release_staged(store, attempt)


def _compute_products(
    store: ImmutableArtifactBlobProvider, request: DecodedRequest, bindings: Bindings,
    attempt: str, role: str, operation: LightDeclaration | None,
    input_names: Mapping[str, DatasetInputNames] = MappingProxyType({}),
    *,
    held: ImmutableArtifactBlobProvider | None = None,
    output: ImmutableArtifactBlobProvider | None = None,
) -> Products:
    if not isinstance(spec := request.spec, SynthesisRequestSpec):
        return {role: (_compute(
            store, request, bindings, attempt, role, operation, input_names, held=held, output=output,
        ),)}
    if output is not None:
        raise ValueError("Only an Analyze output can be not kept.")

    from feedbax.host.synthesis import synthesize_model

    with ExitStack() as stack:
        prepared = synthesize_model(
            spec, registry=operation_application(), artifacts=store,
            datasets=_dataset_inputs(store, request, bindings, stack, input_names=input_names, held=held),
        )
        if isinstance(prepared, tuple):
            problem = prepared[0]
            address = problem.model_address
            raise CannotRun(pointer(("model", *address.stored_path()) if address is not None else problem.path), problem.reason)
        encoded = {name: encode_dataset(dataset) for name, dataset in sorted(prepared.datasets.items())}
    products = {}
    with store._exclusive_lock():
        for name, dataset in encoded.items():
            ref = publish_encoded(store, dataset)
            products[name] = (Product(
                name=name, content=ref.content.model_copy(update={"media_type": DATASET_MEDIA_TYPE}),
                descriptor={"descriptor_sha256": ref.descriptor_sha256},
            ),)
        model = prepared.writer.publish_to(
            store, (prepared.model,), templates=(prepared.template,), replica_ids=("0",),
        )
        stage_outputs(
            store, attempt, model.tree, *(success_content_ref(items[0].content) for items in products.values()),
        )
        products[role] = (Product(
            name=role, content=ContentRef(
                sha256=model.tree.descriptor.sha256, size=model.tree.descriptor.size_bytes,
                tree=True, media_type=MODEL_TREE_MEDIA_TYPE,
            ), descriptor=model.encoding.model_dump(mode="json"),
        ),)
    return products


@directory_operation()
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
        products = _compute_products(
            store, request, bindings, attempt, role, operation, delivery.input_names,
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
        append(log, "result", {"outcome": "failed", "error": {
            "code": "omitted_dataset_field", "path": error.path, "message": str(error),
        }}, sync=True)
        return 1
    except FigureBindingError as error:
        append(log, "result", {"outcome": "failed", "error": {
            "code": "cannot_run", "path": pointer(path_parts(error.path)), "message": str(error),
        }}, sync=True)
        return 1
    except CannotRun as error:
        append(log, "result", {"outcome": "failed", "error": {
            "code": "cannot_run", "path": error.path, "message": error.reason,
        }}, sync=True)
        return 1
    except OperationParametersInvalid as error:
        append(log, "result", {"outcome": "failed", "error": {
            "code": "operation_parameters_invalid", "message": str(error),
        }}, sync=True)
        return 1
    result = {"outcome": "succeeded", "products": {
        name: [product.model_dump(mode="json") for product in items] for name, items in products.items()
    }}
    if operation is not None:
        result["provider"] = asdict(operation.source)
    append(log, "result", result, sync=True)
    return 0


def replay_light(replay: ResultReplay, attempt: str) -> ValidityCheckEvidence:
    """Repeat a quick result's computation and compare its products with the retained ones."""
    from feedbax.contracts.receipt_validity import CheckOutcome, ValidityCheckEvidence

    store = ImmutableArtifactBlobProvider(replay.store_root)
    view = SuccessView(store)
    previous = view.read_success(replay.receipt).receipt
    if previous.request.id != replay.request_id or replay.checks != ("environment",):
        raise ValueError("Quick replay needs the exact successful request and environment check")
    view.verify_bindings(previous.request, previous.inputs, excluded=previous.excluded)
    matches = check_light_environment(
        store, view.read_request(previous.request), previous.inputs, previous.products,
        attempt,
    )
    return ValidityCheckEvidence(environment=CheckOutcome(
        outcome="equal" if matches else "different",
        detail="Quick replay reproduced the retained products within tolerance." if matches
        else "The quick replay's products differ from the retained products.",
    ))
