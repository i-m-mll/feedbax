"""Bind exact Host publications as immutable model inputs."""

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from uuid import uuid4

from feedbax.contracts.artifact_custody import ContentLeaseRecord, ContentObjectRef, ContentRetentionTarget
from feedbax.contracts.canonical_json import canonical_json_v2_bytes
from feedbax.contracts.effective_success import (
    CHECKPOINT_SERIES_MEDIA_TYPE, Bindings, BoundMember, CheckpointModelSourceEvidence, CheckpointPublicationSource,
    HeldTrainSubject,
    CheckpointSeriesSourceEvidence, CheckpointSeriesValue, EvaluationClosure, Product, RequestObject,
    ExcludedInputs, ExcludedProduct, exact_model_checkpoint_input, excluded_inputs,
)
from feedbax.contracts.jobs import JobReceipt
from feedbax.contracts.manifest import canonical_manifest_path
from feedbax.contracts.request_refs import BatchMember, ContentRef, EffectiveBindingId, ProductRef, RequestId, UpdateSeriesMember
from feedbax.contracts.studio_training import PublishedTrainingCheckpoint
from feedbax.host.job_completion import load_bound_checkpoint_selection
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.canonical_train import StoredTrainBinding
from feedbax.persistence.checkpoint_publication import (
    checkpoint_model_objects, checkpoint_series_objects, model_product, read_retained_checkpoint,
)
from feedbax.persistence.completion import completion_checkpoint
from feedbax.persistence.effective_success import SuccessView
from feedbax.persistence.method_checkpoint import method_checkpoint_files


def _publication_files(publication: dict) -> dict[str, tuple[str, int]]:
    return {file["path"]: (file["sha256"], file["size_bytes"]) for file in publication["files"]}


def retain_checkpoint(
    store: ImmutableArtifactBlobProvider, checkpoint: PublishedTrainingCheckpoint, publication: dict,
) -> CheckpointPublicationSource:
    files = _publication_files(publication)
    pointer = checkpoint.pointer
    transaction = checkpoint.checkpoint_root / pointer.manifest_relative_path
    launch = checkpoint.checkpoint_root / "binding.json"
    transaction_path, launch_path = (path.relative_to(store.root).as_posix() for path in (transaction, launch))
    digest, size = files[transaction_path]
    launch_digest, launch_size = files[launch_path]
    if digest != pointer.manifest_sha256 or launch_digest != publication["binding_sha256"]:
        raise ValueError("Checkpoint transaction or Train binding is absent from the exact Host evidence")
    return CheckpointPublicationSource(
        pointer=pointer,
        transaction=store._store_file(transaction, sha256=digest, size_bytes=size),
        train_binding=store._store_file(launch, sha256=launch_digest, size_bytes=launch_size),
    )


def retain_train_receipt(store: ImmutableArtifactBlobProvider, publication: dict) -> ContentObjectRef:
    receipt = JobReceipt.model_validate(publication["receipt"])
    path = canonical_manifest_path("TrainingRunManifest", receipt.manifest_id, root=store.root)
    digest, size = _publication_files(publication)[path.relative_to(store.root).as_posix()]
    if digest != receipt.manifest_sha256:
        raise ValueError("Train receipt is absent from the exact Host binding")
    return store._store_file(path, sha256=digest, size_bytes=size)


def checkpoint_producer(
    store: ImmutableArtifactBlobProvider, publication: dict, ref: ContentObjectRef,
) -> RequestObject:
    binding = StoredTrainBinding.model_validate_json(store.get_object(ref))
    if binding.request_id != publication["request_id"]:
        raise ValueError("Checkpoint lacks its canonical Train request")
    return binding.request


def retain_checkpoint_closure(store: ImmutableArtifactBlobProvider, settled: dict) -> EvaluationClosure:
    """The retained evidence that a Train lineage ended without the updates a series lacks."""
    data = settled["product"]
    checkpoint = completion_checkpoint(store.root, data["checkpoint"])
    return EvaluationClosure(
        kind=settled["kind"], checkpoint=retain_checkpoint(store, checkpoint, data),
        receipt=retain_train_receipt(store, data) if settled["kind"] == "completion" else None,
    )


def retain_checkpoint_model(
    store: ImmutableArtifactBlobProvider, checkpoint: PublishedTrainingCheckpoint, publication: dict,
    evidence: CheckpointPublicationSource, producer: RequestObject,
) -> Product:
    manifest, _ = read_retained_checkpoint(store, evidence, producer)
    files = _publication_files(publication)
    members = method_checkpoint_files(checkpoint.checkpoint_root, checkpoint.pointer, include_extra=False, model_store=store)
    for path, ref in members.items():
        if path == checkpoint.checkpoint_root / checkpoint.pointer.manifest_relative_path:
            continue
        if files.get(path.relative_to(store.root).as_posix()) != (ref.sha256, ref.size_bytes):
            raise ValueError("Checkpoint model object is absent from the exact Host evidence")
        store.verify_object(ref)
    return model_product(manifest)


@contextmanager
def bind_managed_inputs(
    view: SuccessView, request: RequestObject, *,
    origins: Mapping[RequestId, ContentObjectRef | ExcludedProduct], checkpoint_bindings: Sequence[dict],
    held: HeldTrainSubject | None = None,
) -> Iterator[tuple[EffectiveBindingId, Bindings, ExcludedInputs]]:
    decoded = view.read_request(request)
    exact = exact_model_checkpoint_input(decoded)
    excluded = excluded_inputs(decoded, origins)
    chosen = {key: origin for key, origin in origins.items() if isinstance(origin, ContentObjectRef)}
    if exact is None:
        if checkpoint_bindings or held is not None:
            raise ValueError("Unexpected Host checkpoint binding")
        effective, bindings = view.bind(request, origins=chosen, excluded=excluded)
        yield effective, bindings, excluded
        return
    if len(checkpoint_bindings) + (held is not None) != 1:
        raise ValueError("Analyze requires one exact Host checkpoint binding")
    _, member, reference = exact
    store = view.store
    with store._exclusive_lock():
        if held is not None:
            bound = _held_member(store, held, member.key, reference)
            refs = (
                checkpoint_series_objects(store, member, bound) if bound.checkpoint_series is not None
                else checkpoint_model_objects(store, member, bound)
            )
        elif isinstance(reference.select, UpdateSeriesMember):
            (binding,) = checkpoint_bindings
            bound = _retain_series(store, binding, member.key, reference.request_id, reference.select.updates)
            refs = checkpoint_series_objects(store, member, bound)
        else:
            assert isinstance(reference.select, BatchMember)
            (binding,) = checkpoint_bindings
            ((checkpoint, launch),) = load_bound_checkpoint_selection(
                binding, root=store.root, producer_request=reference.request_id,
                coordinates=(reference.select.batch,),
            )
            (publication,) = binding["checkpoint_selection"]["members"]
            producer = launch.request
            evidence = retain_checkpoint(store, checkpoint, publication)
            product = retain_checkpoint_model(store, checkpoint, publication, evidence, producer)
            bound = BoundMember(
                key=member.key, content=product.content, descriptor=product.descriptor,
                checkpoint_model=CheckpointModelSourceEvidence(producer=producer, publication=evidence),
            )
            refs = checkpoint_model_objects(store, member, bound)
        lease = store.acquire_lease(ContentLeaseRecord(
            lease_id=f"checkpoint-model:{uuid4().hex}",
            owner=request.id,
            targets=tuple(
                ContentRetentionTarget(ref_kind="object", object=ref)
                for ref in {ref.sha256: ref for ref in refs}.values()
            ),
            expires_at=datetime.now(timezone.utc) + timedelta(hours=1),
        ))
    try:
        effective, bindings = view.bind(request, origins=chosen, checkpoint_bound=bound, excluded=excluded)
        yield effective, bindings, excluded
    finally:
        store.release_lease(lease.lease_id)


def _held_member(
    store: ImmutableArtifactBlobProvider, held: HeldTrainSubject, key: str, reference: ProductRef,
) -> BoundMember:
    """Bind the pinned held checkpoints of a Train as the model input an operation reads."""
    updates = reference.select.updates if isinstance(reference.select, UpdateSeriesMember) else (
        (reference.select.batch,) if isinstance(reference.select, BatchMember) else None
    )
    if (
        held.producer.id != reference.request_id or updates is None
        or tuple(source.pointer.completed_updates for source in held.checkpoints) != updates
    ):
        raise ValueError("Held Train checkpoints differ from the authored model input")
    models = []
    for source in held.checkpoints:
        manifest, _ = read_retained_checkpoint(store, source, held.producer)
        models.append(model_product(manifest))
    if isinstance(reference.select, BatchMember):
        (product,) = models
        return BoundMember(
            key=key, content=product.content, descriptor=product.descriptor,
            checkpoint_model=CheckpointModelSourceEvidence(producer=held.producer, publication=held.checkpoints[0]),
        )
    value = CheckpointSeriesValue(requested=updates, gaps=(), models=tuple(models))
    ref = store.store_object(canonical_json_v2_bytes(value.model_dump(mode="json")))
    return BoundMember(
        key=key, content=ContentRef(sha256=ref.sha256, size=ref.size_bytes, media_type=CHECKPOINT_SERIES_MEDIA_TYPE),
        checkpoint_series=CheckpointSeriesSourceEvidence(producer=held.producer, checkpoints=held.checkpoints),
    )


def _retain_series(
    store: ImmutableArtifactBlobProvider, binding: dict, key: str, producer_request: RequestId,
    updates: tuple[int, ...],
) -> BoundMember:
    """Retain the publications the Host bound for a series, with the closure that accounts for its gaps."""
    points = load_bound_checkpoint_selection(
        binding, root=store.root, producer_request=producer_request, coordinates=updates, allow_gaps=True,
    )
    selected = binding["checkpoint_selection"]
    producer = None
    checkpoints, models = [], []
    for (checkpoint, launch), publication in zip(points, selected["members"], strict=True):
        if producer not in (None, launch.request):
            raise ValueError("A checkpoint series changes the exact Train definition")
        producer = launch.request
        evidence = retain_checkpoint(store, checkpoint, publication)
        models.append(retain_checkpoint_model(store, checkpoint, publication, evidence, producer))
        checkpoints.append(evidence)
    closure = None
    if settled := selected.get("closure"):
        closure = retain_checkpoint_closure(store, settled)
        closing = checkpoint_producer(store, settled["product"], closure.checkpoint.train_binding)
        if producer not in (None, closing):
            raise ValueError("A checkpoint series closure changes the exact Train definition")
        producer = closing
    if producer is None:
        raise ValueError("A checkpoint series has no authenticated Train")
    value = CheckpointSeriesValue(requested=updates, gaps=tuple(selected.get("gaps", ())), models=tuple(models))
    ref = store.store_object(canonical_json_v2_bytes(value.model_dump(mode="json")))
    return BoundMember(
        key=key, content=ContentRef(sha256=ref.sha256, size=ref.size_bytes, media_type=CHECKPOINT_SERIES_MEDIA_TYPE),
        checkpoint_series=CheckpointSeriesSourceEvidence(
            producer=producer, checkpoints=tuple(checkpoints), closure=closure,
        ),
    )
