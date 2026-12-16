"""A job's result, written by the worker that made it in one hold of the Store's lock, and what it tells the Host."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING

from feedbax.host.delivery import current_delivery

if TYPE_CHECKING:
    from feedbax.contracts.artifact_custody import ContentObjectRef
    from feedbax.contracts.effective_success import Products
    from feedbax.contracts.jobs import Answered, RequestOutcome
    from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
    from feedbax.persistence.effective_success import PublishedSuccess


type Evidence = Callable[[str], "ContentObjectRef | None"]
"""The execution evidence of the delivery as one attempt states it, stored when first asked for; None outside a
recorded delivery."""


def publish_result[T](store: ImmutableArtifactBlobProvider, write: Callable[[Evidence], T]) -> T:
    """Compute the delivery's execution evidence, then, in one hold of the Store's lock, archive the sources it names
    and run ``write`` with its `Evidence`. Each attempt's evidence differs from another's only in its attempt, so each
    further attempt adds one object; the sources and the roster are shared by content."""
    from feedbax.persistence.evidence import store_execution_evidence
    from feedbax.validity.recording import prepare_execution

    prepared = prepare_execution(store)
    stored: dict[str, ContentObjectRef] = {}

    def evidence(attempt: str) -> ContentObjectRef | None:
        if prepared is None:
            return None
        if attempt not in stored:
            stored[attempt] = store_execution_evidence(store, prepared.evidence.model_copy(update={"attempt": attempt}))
        return stored[attempt]

    with store._exclusive_lock():
        if prepared is not None:
            prepared.archive()
        return write(evidence)


def answered(success: PublishedSuccess, made: Products) -> Answered:
    """The outcome of a request the worker answered with the receipt it wrote: the receipt, the outputs it made again
    differently, and each output in ``made``, the outputs it made, that the Store does not keep, which the Host holds
    from its scratch."""
    from feedbax.contracts.effective_success import NotKeptProduct
    from feedbax.contracts.jobs import Answered, HeldOutput

    return Answered(
        receipt=success.ref,
        held=tuple(
            HeldOutput(role=role, name=product.name, sha256=product.recorded.sha256, size=product.recorded.size)
            for role, items in made.items() for product in items if isinstance(product, NotKeptProduct)
        ),
        differs=success.differs,
    )


def result(outcomes: Mapping[str, RequestOutcome]) -> dict:
    """What a worker's result states of the requests of its delivery: the outcome of each by its id, and the digest of
    the inputs the Host bound for the delivery, which every receipt it wrote names."""
    bound = current_delivery().bound_inputs
    return {
        "bound_inputs_sha256": bound.sha256 if bound is not None else None,
        "requests": {request: outcome.model_dump(mode="json", exclude_defaults=True) for request, outcome in outcomes.items()},
    }


def published(success: PublishedSuccess, made: Products) -> dict:
    """What a worker's result states when it answered its one request with the receipt it wrote (`answered`)."""
    return result({success.receipt.request.id: answered(success, made)})
