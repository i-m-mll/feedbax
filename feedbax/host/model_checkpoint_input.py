"""Bind exact Host publications as immutable model inputs."""

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from uuid import uuid4

from feedbax.contracts.artifact_custody import ContentLeaseRecord, ContentObjectRef, ContentRetentionTarget
from feedbax.contracts.effective_success import (
    Bindings, BoundMember, CheckpointPublicationSource, EvaluationClosure, Product, RequestObject,
    ExcludedInputs, ExcludedProduct, exact_model_checkpoint_input, excluded_inputs,
)
from feedbax.contracts.jobs import JobReceipt
from feedbax.contracts.manifest import canonical_manifest_path
from feedbax.contracts.request_refs import BatchMember, EffectiveBindingId, ProductRef, RequestId, UpdateSeriesMember
from feedbax.contracts.studio_training import PublishedTrainingCheckpoint
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.canonical_train import StoredTrainBinding
from feedbax.persistence.checkpoint_publication import (
    checkpoint_model_objects, checkpoint_series_objects, model_product, read_retained_checkpoint,
)
from feedbax.persistence.completion import completion_checkpoint
from feedbax.persistence.effective_success import SuccessView
from feedbax.persistence.outputs import series_member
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
    origins: Mapping[RequestId, ContentObjectRef | ExcludedProduct],
    checkpoints: Sequence[BoundMember] = (), closure: EvaluationClosure | None = None,
) -> Iterator[tuple[EffectiveBindingId, Bindings, ExcludedInputs]]:
    """Bind ``request``'s inputs. Its exact checkpoint input is bound by the resolver (``checkpoints``, one item per
    saved update in requested order, and the ``closure`` of a series' gaps), at admission or on its waiting edge."""
    decoded = view.read_request(request)
    exact = exact_model_checkpoint_input(decoded)
    excluded = excluded_inputs(decoded, origins)
    chosen = {key: origin for key, origin in origins.items() if isinstance(origin, ContentObjectRef)}
    if exact is None:
        if checkpoints:
            raise ValueError("Unexpected checkpoint binding")
        effective, bindings = view.bind(request, origins=chosen, excluded=excluded)
        yield effective, bindings, excluded
        return
    if not checkpoints:
        raise ValueError("Analyze requires its exact checkpoint input bound")
    _, member, reference = exact
    store = view.store
    with store._exclusive_lock():
        bound = _admitted_member(store, checkpoints, closure, member.key, reference)
        refs = (
            checkpoint_series_objects(store, member, bound) if bound.checkpoint_series is not None
            else checkpoint_model_objects(store, member, bound)
        )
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


def _admitted_member(
    store: ImmutableArtifactBlobProvider, checkpoints: Sequence[BoundMember], closure: EvaluationClosure | None,
    key: str, reference: ProductRef,
) -> BoundMember:
    """The model input an operation reads, from the checkpoints admission bound for it."""
    if any(item.checkpoint_model is None or item.checkpoint_model.producer.id != reference.request_id for item in checkpoints):
        raise ValueError("The admitted Train checkpoints differ from the authored model input")
    if isinstance(reference.select, UpdateSeriesMember):
        return series_member(store, key, reference.select.updates, checkpoints, closure)
    (item,) = checkpoints
    assert item.checkpoint_model is not None
    if not isinstance(reference.select, BatchMember) or closure is not None or (
        item.checkpoint_model.publication.pointer.completed_updates != reference.select.batch
    ):
        raise ValueError("The admitted Train checkpoint differs from the authored model input")
    return item.model_copy(update={"key": key})
