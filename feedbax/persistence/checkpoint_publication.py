"""Read verified native checkpoint evidence from the portable success Store."""

from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.contracts.effective_success import (
    CHECKPOINT_SERIES_MEDIA_TYPE, BoundMember, CheckpointModelSourceEvidence, CheckpointPublicationSource,
    CheckpointSeriesValue, Product, RequestObject, success_content_ref,
)
from feedbax.contracts.method_checkpoint import MethodCheckpointManifest
from feedbax.contracts.model_checkpoint import MODEL_TREE_MEDIA_TYPE
from feedbax.contracts.request_refs import BatchMember, ContentRef, InputMember, ProductRef, UpdateSeriesMember
from feedbax.contracts.request_specs import DocumentTrainingRequestSpec
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.method_checkpoint import parse_method_checkpoint_manifest
from feedbax.persistence.receipt_content import ClosureVisitors, success_content_objects
from feedbax.persistence.canonical_train import StoredTrainBinding
from feedbax.persistence.completion import CompletionFileError
from feedbax.persistence.stored_request import read_stored_request


def read_retained_checkpoint(
    store: ImmutableArtifactBlobProvider, source: CheckpointPublicationSource,
    producer: RequestObject,
) -> tuple[MethodCheckpointManifest, DocumentTrainingRequestSpec]:
    binding = StoredTrainBinding.model_validate_json(store.get_object(source.train_binding))
    request = read_stored_request(store, producer)
    spec = request.spec
    manifest = parse_method_checkpoint_manifest(store.get_object(source.transaction), source.pointer)
    identity = manifest.identity
    if (
        not isinstance(spec, DocumentTrainingRequestSpec) or binding.request != producer
        or (identity.request_id, identity.method_key) != (request.id, spec.method)
    ):
        raise ValueError("Checkpoint publication differs from its authenticated Train definition")
    return manifest, spec


def model_product(manifest: MethodCheckpointManifest) -> Product:
    model = manifest.model
    descriptor = model.tree.descriptor
    return Product(
        name="model", content=ContentRef(
            sha256=descriptor.sha256, size=descriptor.size_bytes, media_type=MODEL_TREE_MEDIA_TYPE, tree=True,
        ), descriptor=model.encoding.model_dump(mode="json"),
    )


def checkpoint_model_objects(
    store: ImmutableArtifactBlobProvider, member: InputMember, bound: BoundMember,
    *, visitors: ClosureVisitors | None = None,
) -> tuple[ContentObjectRef, ...]:
    source = bound.checkpoint_model
    reference = member.reference
    if (
        source is None or bound.key != member.key or not isinstance(reference, ProductRef)
        or reference.role != "checkpoint" or not isinstance(reference.select, BatchMember)
        or reference.request_id != source.producer.id
        or reference.select.batch != source.publication.pointer.completed_updates
    ):
        raise ValueError("Model input differs from its authored checkpoint selection")
    refs = (
        source.publication.transaction, source.publication.train_binding,
        source.producer.object, *source.producer.documents,
    )
    if visitors is not None:
        for ref in refs:
            visitors.object(ref)
    manifest, _ = read_retained_checkpoint(store, source.publication, source.producer)
    product = model_product(manifest)
    if (product.content, product.descriptor) != (bound.content, bound.descriptor):
        raise ValueError("Model input differs from the retained checkpoint product")
    return (*refs, *success_content_objects(store, product, visitors=visitors))


def checkpoint_series_members(
    store: ImmutableArtifactBlobProvider, bound: BoundMember,
) -> tuple[tuple[int, BoundMember], ...]:
    """Each saved update of a bound series, as the one-checkpoint member an operation reads."""
    source = bound.checkpoint_series
    ref = success_content_ref(bound.content)
    if source is None or bound.content.media_type != CHECKPOINT_SERIES_MEDIA_TYPE or bound.content.tree:
        raise ValueError("Model input is not a bound checkpoint series")
    assert isinstance(ref, ContentObjectRef)
    value = CheckpointSeriesValue.model_validate_json(store.get_object(ref))
    if len(source.checkpoints) != len(value.models) or (value.gaps and source.closure is None):
        raise ValueError("A checkpoint series differs from its retained publications")
    members = []
    for update, model, publication in zip(value.updates, value.models, source.checkpoints, strict=True):
        if publication.pointer.completed_updates != update:
            raise ValueError("A checkpoint series names a publication of a different update")
        members.append((update, BoundMember(
            key=bound.key, content=model.content, descriptor=model.descriptor,
            checkpoint_model=CheckpointModelSourceEvidence(producer=source.producer, publication=publication),
        )))
    return tuple(members)


def checkpoint_series_objects(
    store: ImmutableArtifactBlobProvider, member: InputMember, bound: BoundMember,
    *, visitors: ClosureVisitors | None = None,
) -> tuple[ContentObjectRef, ...]:
    """Verify a bound series against its authored rule and retained publications, and list what it holds."""
    source, reference = bound.checkpoint_series, member.reference
    if (
        source is None or bound.key != member.key or not isinstance(reference, ProductRef)
        or reference.role != "checkpoint" or not isinstance(reference.select, UpdateSeriesMember)
        or reference.request_id != source.producer.id
    ):
        raise ValueError("Model input differs from its authored checkpoint series")
    ref = success_content_ref(bound.content)
    assert isinstance(ref, ContentObjectRef)
    if visitors is not None:
        visitors.object(ref)
    refs: list[ContentObjectRef] = [ref]
    for _, single in checkpoint_series_members(store, bound):
        series_member = member.model_copy(update={"reference": reference.model_copy(update={
            "select": BatchMember(batch=single.checkpoint_model.publication.pointer.completed_updates),
        })})
        refs.extend(checkpoint_model_objects(store, series_member, single, visitors=visitors))
    value = CheckpointSeriesValue.model_validate_json(store.get_object(ref))
    if value.requested != reference.select.updates:
        raise ValueError("Model input differs from its authored checkpoint series")
    if (closure := source.closure) is not None:
        closing = (closure.checkpoint.transaction, closure.checkpoint.train_binding)
        if closure.receipt is not None:
            closing += (closure.receipt,)
        if visitors is not None:
            for item in closing:
                visitors.object(item)
        transaction, _ = read_retained_checkpoint(store, closure.checkpoint, source.producer)
        if closure.kind == "recovery" and any(gap.update > transaction.clock.completed_updates for gap in value.gaps):
            raise CompletionFileError("A recovered Train lineage closes a series before its gaps")
        refs.extend(closing)
    return tuple(refs)
