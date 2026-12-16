"""A job's result, written by the worker that made it in one hold of the Store's lock, and what it tells the Host."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from feedbax.host.delivery import current_delivery

if TYPE_CHECKING:
    from feedbax.contracts.artifact_custody import ContentObjectRef
    from feedbax.contracts.effective_success import Products
    from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
    from feedbax.persistence.effective_success import PublishedSuccess


def publish_result[T](store: ImmutableArtifactBlobProvider, write: Callable[[ContentObjectRef | None], T]) -> T:
    """Compute the delivery's execution evidence, then, in one hold of the Store's lock, archive the sources it names,
    store it, and run ``write`` with its reference: None outside a recorded delivery."""
    from feedbax.persistence.evidence import store_execution_evidence
    from feedbax.validity.recording import prepare_execution

    prepared = prepare_execution(store)
    with store._exclusive_lock():
        if prepared is None:
            return write(None)
        prepared.archive()
        return write(store_execution_evidence(store, prepared.evidence))


def published(success: PublishedSuccess, made: Products) -> dict:
    """What a worker's result states of the receipt it wrote: the receipt, the outputs it made again differently, the
    digest of the inputs the Host bound for it, and each output in ``made``, the outputs it made, that the Store does
    not keep, which the Host holds from its scratch."""
    from feedbax.contracts.effective_success import NotKeptProduct

    bound = current_delivery().bound_inputs
    result = {
        "store_success": success.ref.model_dump(mode="json"),
        "bound_inputs_sha256": bound.sha256 if bound is not None else None,
    }
    if success.differs:
        result["differs"] = list(success.differs)
    if held := [
        {"role": role, "name": product.name, "sha256": product.recorded.sha256, "size": product.recorded.size}
        for role, items in made.items() for product in items if isinstance(product, NotKeptProduct)
    ]:
        result["held"] = held
    return result
