"""Compute a managed light delivery and submit its staged products to the Host."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import ExitStack
from dataclasses import asdict
from functools import cache, lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING

import numpy as np

from feedbax._secure_fs import directory_operation
from feedbax.host import progress
from feedbax.host.delivery import current_delivery
from feedbax.host.operation_runtime import OperationRefused, OperationStopped, run_operation
from feedbax.mapped_call import Admission
from feedbax.analysis.operation_inputs import OperationParametersInvalid
from feedbax.analysis.table_document import evaluate_table
from feedbax.contracts.artifact_custody import ContentRootRecord
from feedbax.contracts.canonical_json import canonical_json_v2_bytes
from feedbax.contracts.dataset import DATASET_MEDIA_TYPE, DatasetProductRef
from feedbax.contracts.dataset_readers import DatasetInputNames, DatasetReader, OmittedDatasetField, OperationReads
from feedbax.contracts.effective_success import (
    Bindings, BoundMember, NotKeptProduct, Product, Products, ReceiptProduct, success_content_ref,
)
from feedbax.contracts.figure_document import PLOTLY_MEDIA_TYPE, FigureBindingError, FigureDocument
from feedbax.contracts.method_checkpoint import TRAIN_METRIC_HISTORY_MEDIA_TYPE
from feedbax.contracts.model_checkpoint import MODEL_TREE_MEDIA_TYPE
from feedbax.contracts.operation import DatasetInputPort
from feedbax.contracts.project_sources import pointer
from feedbax.contracts.request_identity import DecodedRequest
from feedbax.contracts.model_input import read_document_input
from feedbax.contracts.request_refs import ContentRef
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
from feedbax.persistence.completion import read_completion_bindings
from feedbax.execution.trial_clock import TrialClockRecord
from feedbax.host.io import append
from feedbax.host.model_checkpoint_input import bind_managed_inputs
from feedbax.host.light_jobs import (
    LightDeclaration,
    LightCompletionBindings,
    bound_checkpoints,
    LightDelivery,
    dataset_member,
    light_staging_target,
    report_artifacts,
    validate_light_request,
)
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.content_retention import light_staging_id
from feedbax.persistence.dataset import encode_dataset, open_stored_dataset, publish_dataset, publish_encoded
from feedbax.persistence.train_metric_dataset import open_metric_dataset
from feedbax.persistence.effective_success import SuccessView
from feedbax.persistence.evaluation_trial_records import read_trial_clock, read_trial_layout
from feedbax.plot.dataset_figure import render as render_figure
from feedbax.plot.figure_trial_clock import FigureRecordedDataset
from feedbax.plot.figure_labels import project_figure_task_labels

if TYPE_CHECKING:
    from feedbax.analysis.operations import RegisteredOperation
    from feedbax.contracts.receipt_validity import ResultReplay, ValidityCheckEvidence
    from feedbax.application.bundle import ApplicationRegistryBundle
    from feedbax.plugins.declarations import ResolvedDeclaration


_MAX_CACHED_DATASET_BYTES = 4 * 1024 * 1024


@lru_cache(maxsize=2)
def _decoded_dataset(root: Path, digest: str, size: int, descriptor_sha256: str) -> Dataset:
    ref = DatasetProductRef(
        content=ContentRef(sha256=digest, size=size, media_type=DATASET_MEDIA_TYPE),
        descriptor_sha256=descriptor_sha256,
    )
    with open_stored_dataset(ImmutableArtifactBlobProvider(root), ref) as source:
        descriptor = source.descriptor
        arrays = {name: np.array(source.data(name), copy=True) for name in descriptor.tensor_names}
    for array in arrays.values():
        array.flags.writeable = False
    return Dataset.bind(
        descriptor,
        tensor_shapes={name: array.shape for name, array in arrays.items()},
        load_tensor=lambda name, index: arrays[name][index],
    )


def _open_input(
    store: ImmutableArtifactBlobProvider, member: BoundMember, stack: ExitStack,
    held: ImmutableArtifactBlobProvider | None = None,
) -> Dataset:
    if member.content.media_type == TRAIN_METRIC_HISTORY_MEDIA_TYPE:
        return stack.enter_context(open_metric_dataset(store, member.content))
    if not member.kept:
        if held is None:
            raise ValueError(f"Input {member.key!r} is not kept, and this delivery has no held outputs to read it from.")
        store = held
    ref = dataset_member(member)
    # The Store binds and verifies the exact object before every cache lookup.
    if ref.content.size <= _MAX_CACHED_DATASET_BYTES:
        return _decoded_dataset(store.root, ref.content.sha256, ref.content.size, ref.descriptor_sha256)
    return stack.enter_context(open_stored_dataset(store, ref))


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
        inputs = []
        for member in members:
            inputs.append((labelled[member.key], _open_input(store, member, stack, held)))
        if len(inputs) == 1 and not inputs[0][0].coordinates:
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
) -> dict[str, list[FigureRecordedDataset]]:
    """Find the exact source clocks, retaining the member keys of stacked Analyze inputs."""
    opened: dict[str, Dataset] = {}

    def recorded(member: BoundMember, keys: frozenset[str]) -> Iterator[tuple[str, frozenset[str]]]:
        ref = dataset_member(member)
        digest = ref.content.sha256
        dataset = opened.get(digest)
        if dataset is None:
            dataset = stack.enter_context(open_stored_dataset(success.store, ref))
            opened[digest] = dataset
        keys = keys | {member.key}
        descriptor = dataset.descriptor
        if "trial_record" in descriptor.attrs and "epoch_start" in descriptor.variables:
            yield digest, keys
        elif member.selection is not None:
            producer = success.read_receipt(member.selection.receipt)
            for members in producer.inputs.values():
                for parent in members:
                    if parent.content.media_type == DATASET_MEDIA_TYPE:
                        yield from recorded(parent, keys)

    sources = {}
    for role in roles:
        by_digest: dict[str, frozenset[str]] = {}
        for member in bindings[role]:
            for digest, keys in recorded(member, frozenset()):
                by_digest[digest] = by_digest.get(digest, frozenset()) | keys
        sources[role] = [_figure_recorded_dataset(opened[digest], keys) for digest, keys in by_digest.items()]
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
            roles = {layer.role for layer in spec.document.layers if "trial" in layer.group}
            recorded = _recorded_figure_trials(success, roles, bindings, stack)
        figure = render_figure(
            spec.document, datasets, names=spec.names, mean=mean, recorded_trials=recorded,
            runs=figure_source_runs(success, bindings), task_names=task_names,
            binding_labels={role: names.fields for role, names in input_names.items()},
        )
        document = figure.to_json()
        assert document is not None
        return project_figure_task_labels(document.encode(), spec.document, task_names, base_names=spec.names)


def _retain_staged_object(
    store: ImmutableArtifactBlobProvider, content: ContentRef, attempt: str
) -> None:
    store.register_root(
        ContentRootRecord(
            root_id=light_staging_id(attempt),
            root_kind="run",
            targets=(light_staging_target(success_content_ref(content)),),
        )
    )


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
                _retain_staged_object(store, content, attempt)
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
            _retain_staged_object(store, content, attempt)
        return Product(name=role, content=content)
    if isinstance(spec, ReportRequestSpec):
        documents, members = report_artifacts(store, spec, bindings)
        with store._exclusive_lock():
            members.update({path: store.store_object(raw) for path, raw in documents.items()})
            tree, _ = store.publish_rooted_tree(
                members, root_id=light_staging_id(attempt), root_kind="run"
            )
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
    """Write the dataset to `output` without the Store's lock, and only its descriptor object to the Store."""
    encoded = encode_dataset(dataset)
    ref = publish_encoded(output, encoded)
    with store._exclusive_lock():
        descriptor = store.store_object(encoded.descriptor)
        store.register_root(ContentRootRecord(
            root_id=light_staging_id(attempt), root_kind="run", targets=(light_staging_target(descriptor),),
        ))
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
        store.release_root(light_staging_id(attempt))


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
    products = {}
    with store._exclusive_lock():
        for name, dataset in sorted(prepared.datasets.items()):
            ref = publish_dataset(store, dataset)
            products[name] = (Product(
                name=name, content=ref.content.model_copy(update={"media_type": DATASET_MEDIA_TYPE}),
                descriptor={"descriptor_sha256": ref.descriptor_sha256},
            ),)
        model = prepared.writer.publish_to(
            store, (prepared.model,), templates=(prepared.template,), replica_ids=("0",),
            root_id=light_staging_id(attempt), root_kind="run", additional_targets=tuple(
                light_staging_target(success_content_ref(items[0].content)) for items in products.values()
            ),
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
    exact = LightCompletionBindings.model_validate(read_completion_bindings())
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
        checkpoints, closure = bound_checkpoints(delivery, exact.bindings)
        with bind_managed_inputs(
            view, delivery.request, origins=exact.origins, checkpoints=checkpoints, closure=closure,
        ) as (_, bindings, _):
            progress.phase("running")
            products = _compute_products(
                store, request, bindings, attempt, role, operation, delivery.input_names,
                held=ImmutableArtifactBlobProvider(current.held) if current.held is not None else None,
                output=None if delivery.keep else ImmutableArtifactBlobProvider(current.scratch),
            )
    except OperationStopped:
        append(log, "result", {"outcome": "stopped"}, sync=True)
        return 0
    except OperationRefused as error:
        append(log, "result", {"outcome": "failed", "error": error.refused.error()}, sync=True)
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
