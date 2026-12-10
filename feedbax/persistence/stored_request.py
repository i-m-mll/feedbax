"""Read a stored request object, decoding each distinct one once per process."""

from feedbax.contracts.effective_success import RequestObject, read_success_request
from feedbax.contracts.request_identity import DecodedRequest
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider


def read_stored_request(store: ImmutableArtifactBlobProvider, request: RequestObject) -> DecodedRequest:
    """Decode ``request`` from ``store``, verified against its authored ID and document closure."""
    return store.read_decoded(
        f"request:{request.id}", (request.object, *request.documents),
        lambda: read_success_request(request, store.get_object),
    )
