"""Bind exact Host publications as immutable model inputs."""

from contextlib import contextmanager
from collections.abc import Iterator, Mapping, Sequence
from datetime import datetime, timedelta, timezone
from uuid import uuid4

from feedbax.contracts.artifact_custody import ContentLeaseRecord, ContentObjectRef, ContentRetentionTarget
from feedbax.contracts.effective_success import Bindings, BoundMember, EvaluationClosure, RequestObject, ExcludedInputs, ExcludedProduct, exact_model_checkpoint_input, excluded_inputs
from feedbax.contracts.request_refs import BatchMember, EffectiveBindingId, ProductRef, RequestId, UpdateSeriesMember
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.checkpoint_publication import checkpoint_model_objects, checkpoint_series_objects
from feedbax.persistence.effective_success import SuccessView
from feedbax.persistence.outputs import series_member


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
