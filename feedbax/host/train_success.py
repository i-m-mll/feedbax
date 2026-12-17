"""Commit typed checkpoint evidence for an accepted managed Train attempt."""

from collections.abc import Mapping
from typing import Any
from hashlib import sha256
from pathlib import Path, PurePosixPath
import re

from pydantic import TypeAdapter

from feedbax.contracts.artifact_custody import ContentObjectRef, ContentTreeRef
from feedbax.contracts.checkpoint_projection import CarriedMethodState, CheckpointOccurrenceRef, ContinuationOccurrence
from feedbax.contracts.method_checkpoint import CheckpointLatestPointer, MethodCheckpointManifest, method_checkpoint_extra_path
from feedbax.contracts.effective_success import (
    Bindings, Product, RequestObject, last_checkpoint, read_success_object, states_made,
    success_content_ref,
)
from feedbax.contracts.job_inputs import JobInputs, Pinned, Start, Synthesized
from feedbax.contracts.model_checkpoint import MODEL_TREE_MEDIA_TYPE
from feedbax.contracts.request_refs import ContentRef, ProductRef
from feedbax.contracts.strict_json import strict_model_validate_json
from feedbax.persistence.completion import completion_checkpoint, completion_file
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.effective_success import PublishedSuccess, SuccessView
from feedbax.persistence.receipt_content import success_content_objects
from feedbax.persistence.train_job import TrainJob
from feedbax.plugins.declarations import DistributionSource
from feedbax.contracts.execution_target import AttemptTarget, LOCAL_TARGET
from feedbax.persistence.train_metrics import read_metric_prefix, train_metric_product


def train_start(inputs: JobInputs) -> ContentObjectRef | None:
    """The receipt of the producer a Train attempt started from, as its delivered ``inputs`` name it: the predecessor
    Train whose last checkpoint it read, or the Synthesize whose Model it read; None for one that started from
    neither."""
    match inputs.model:
        case Pinned(_, Start(start)):
            return start.receipt
        case Pinned(_, Synthesized(receipt)):
            return receipt
    return None


def train_origins(inputs: JobInputs) -> dict[str, ContentObjectRef] | None:
    """The receipt each dataset input of a Train reads, by producer request, as its delivered ``inputs`` name it."""
    origins = inputs.origins
    assert all(isinstance(origin, ContentObjectRef) for origin in origins.values())
    return dict(origins) or None  # type: ignore[arg-type]


def publish_train_success(
    store_root: Path, attempt: str, request_id: str, launch: dict, outcome: dict,
    start: ContentObjectRef | None, *, collected: TrainJob | None = None,
    target: AttemptTarget = LOCAL_TARGET,
    execution_evidence: ContentObjectRef | None = None,
    origins: Mapping[str, ContentObjectRef] | None = None, predecessor: ContentObjectRef | None = None,
) -> PublishedSuccess:
    """Use only the accepted completion, the receipt ``start`` of the predecessor the attempt started from, and the
    dataset producers ``origins``. ``predecessor`` is as `SuccessView.publish_bound` takes it."""
    completion = outcome["completion"]
    checkpoint = completion["checkpoint"]
    decoded = completion_checkpoint(store_root, checkpoint)
    pointer = checkpoint
    owner = pointer["run_id"]
    relative = PurePosixPath(CheckpointLatestPointer.model_validate(pointer).manifest_relative_path)
    checkpoint_root = decoded.checkpoint_root
    if (
        not re.fullmatch(r"[A-Za-z0-9_-]+", owner)
        or (owner != attempt and decoded.model_dump(mode="json") != launch.get("resume"))
        or relative.is_absolute() or ".." in relative.parts or len(relative.parts) < 2
    ):
        raise ValueError("Model product completion differs from the accepted Train attempt")
    product = Product.model_validate(outcome["model_product"])
    tree = success_content_ref(product.content)
    if product.name != "model" or product.content.media_type != MODEL_TREE_MEDIA_TYPE or not isinstance(tree, ContentTreeRef):
        raise ValueError("Train result requires a semantic checkpoint/model tree")

    binding = launch["canonical_request"]
    request = RequestObject.model_validate({
        "id": request_id, "object": binding["request"], "documents": binding["documents"],
    })
    resume = launch.get("resume")
    recovery = _occurrence(resume["pointer"]) if resume is not None else None
    if collected is not None:
        if collected.request != request or collected.attempt != launch.get("collected_resume"):
            raise ValueError("Collected Resume differs from its original Train request")
        recovery = _occurrence(collected.recovery.pointer.model_dump(mode="json"))
    store = ImmutableArtifactBlobProvider(store_root)
    metrics = ContentObjectRef.model_validate(completion["metrics"]) if completion["metrics"] is not None else None
    provider = TypeAdapter(DistributionSource).validate_python(completion["provider"])
    products = {"checkpoint": (product,)}
    if metrics is not None:
        products["metrics"] = (train_metric_product(store, metrics),)
    with store._exclusive_lock():
        view = SuccessView(store)
        bindings = collected.inputs if collected is not None else bind_train_inputs(
            view, request, start, binding, origins=origins,
        )
        if existing := view.attempt_ref(attempt):
            published = view.read_owned_success(existing)
            committed = published.receipt
            if (
                committed.attempt != attempt or committed.request != request or committed.target != target
                or not states_made(committed, products, view.held_receipt) or committed.provider != provider
                or (last := last_checkpoint(committed)) is None
                or last.occurrence.provenance != _occurrence(pointer)
                or committed.recovery != recovery
                or committed.inputs != bindings
            ):
                raise ValueError("Published Train attempt differs from the accepted result")
            view.ensure_published_run_ref(existing, committed)
            return published
        files = {file["path"]: (file["sha256"], file["size_bytes"]) for file in completion["files"]}
        manifest_path = checkpoint_root / relative
        manifest = _check_model_slot(store_root, manifest_path, pointer, product)

        def retain(path: Path, digest: str, size: int) -> ContentObjectRef:
            if files.get(path.relative_to(store_root).as_posix()) != (digest, size):
                raise ValueError("Checkpoint object is absent from the accepted completion evidence")
            return store._store_file(path, sha256=digest, size_bytes=size)

        for ref in success_content_objects(store, product):
            if files.get(store.object_path(ref).relative_to(store_root).as_posix()) != (ref.sha256, ref.size_bytes):
                raise ValueError("Checkpoint model object is absent from the accepted completion evidence")
            store.verify_object(ref)
        extra = manifest.extra
        retain(manifest_path.parent / method_checkpoint_extra_path(extra), extra.object.sha256, extra.object.size_bytes)
        if metrics != manifest.metrics_prefix:
            raise ValueError("Train receipt metrics differ from the authenticated checkpoint prefix")
        read_metric_prefix(store, metrics, completed=manifest.clock.completed_updates, origin=manifest.clock.segment_start)
        continuation = ContinuationOccurrence(
            provenance=_occurrence(pointer),
            clock=manifest.clock,
            state=CarriedMethodState(
                method_key=manifest.identity.method_key,
                extra=manifest.extra,
            ),
        )
        published = view.publish_bound(
            request, attempt=attempt, products=products, bindings=bindings,
            continuation=continuation, recovery=recovery, provider=provider, target=target,
            execution_evidence=execution_evidence, predecessor=predecessor,
        )
    return published


def _occurrence(pointer: dict) -> CheckpointOccurrenceRef:
    return CheckpointOccurrenceRef(
        run_id=pointer["run_id"], transaction_id=pointer["transaction_id"],
        manifest_sha256=pointer["manifest_sha256"],
    )


def _check_model_slot(
    root: Path, manifest_path: Path, pointer: dict, product: Product,
) -> MethodCheckpointManifest:
    with completion_file(root, manifest_path.relative_to(root).as_posix()) as (stream, _):
        raw = stream.read()
    if sha256(raw).hexdigest() != pointer["manifest_sha256"]:
        raise ValueError("Train checkpoint manifest changed before Store publication")
    manifest = strict_model_validate_json(MethodCheckpointManifest, raw)
    identity = CheckpointLatestPointer.model_validate(pointer)
    model = manifest.model
    if (
        manifest.transaction_id != identity.transaction_id or manifest.run_id != identity.run_id
        or manifest.state_sha256 != identity.transaction_root_sha256
        or model.tree != success_content_ref(product.content)
        or model.encoding.model_dump(mode="json") != product.descriptor
    ):
        raise ValueError("Train model product differs from the authenticated checkpoint")
    return manifest


def bind_train_inputs(
    view: SuccessView, request: RequestObject, start: ContentObjectRef | None, binding: Mapping[str, Any],
    *, origins: Mapping[str, ContentObjectRef] | None = None,
) -> Bindings:
    """The receipt inputs of a Train: its starting model, and each dataset its method read, from ``origins``.

    ``binding`` is the Train's canonical binding; ``start`` is the receipt of the producer the attempt started from:
    the predecessor whose last checkpoint it read, or the Synthesize whose Model it read.
    """
    from feedbax.persistence.canonical_train import train_dataset_inputs

    decoded = view.read_request(request)
    datasets = train_dataset_inputs(decoded)
    if datasets.keys() and (origins or {}).keys() != {reference.request_id for reference in datasets.values()}:
        raise ValueError("Train result lacks the exact producers of its dataset inputs")
    items = binding.get("dataset_items", {})
    read = {
        role: view.resolve(
            decoded, decoded.inputs[role][0], origins[reference.request_id],
            tuple(items[role]) if role in items else None,
        )
        for role, reference in datasets.items()
    } if origins else {}
    return read | _bind_train_start(view, decoded, start)


def _bind_train_start(view: SuccessView, decoded, start: ContentObjectRef | None) -> Bindings:
    if "checkpoint" not in decoded.inputs:
        if start is not None:
            raise ValueError("Train result names a predecessor its request does not read")
        return {}
    (member,) = decoded.inputs["checkpoint"]
    reference = member.reference
    if start is not None:
        if not isinstance(reference, ProductRef) or read_success_object(start, view.store.get_object).request.id != reference.request_id:
            raise ValueError("Train result names a different predecessor request")
        return {"checkpoint": view.resolve(decoded, member, start)}
    if isinstance(reference, ContentRef):
        from feedbax.contracts.loaded_model import IMPORTED_MODEL_MEDIA_TYPE

        if reference.media_type == IMPORTED_MODEL_MEDIA_TYPE:
            return {"checkpoint": view.resolve(decoded, member, None)}
    raise ValueError("Train result lacks its exact predecessor binding")
