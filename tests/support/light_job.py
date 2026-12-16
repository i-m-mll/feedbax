"""Run one request through the light job executor, in process."""

from feedbax.contracts.effective_success import Bindings, Products
from feedbax.contracts.request_identity import DecodedRequest
from feedbax.host.light_jobs import LightDeclaration
from feedbax.host.light_worker import Failed, JobStep, run_job
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider


def _no_scratch() -> ImmutableArtifactBlobProvider:
    raise AssertionError("Every output of this job is kept.")


def computed(
    store: ImmutableArtifactBlobProvider, request: DecodedRequest, bindings: Bindings, attempt: str,
    outputs: tuple[str, ...], operation: LightDeclaration | None,
) -> Products:
    """The products of a job of ``request`` alone, every output kept; a failure is the test's."""
    (outcome,) = run_job(
        store, (JobStep(request, operation, bindings, dict.fromkeys(outputs, True)),), attempt, scratch=_no_scratch,
    ).values()
    assert not isinstance(outcome, Failed), outcome.error
    return outcome.products
