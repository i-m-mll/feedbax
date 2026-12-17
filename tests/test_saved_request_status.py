import pytest

from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.contracts.jobs import JobStatus
from feedbax.contracts.receipt_validity import InputDifference, ReceiptValidity
from feedbax.jobs import PlanJobAttempt, saved_request_status

SUCCEEDED, FAILED, STOPPED = JobStatus.SUCCEEDED, JobStatus.FAILED, JobStatus.STOPPED


def _attempt(job_id: str, status: JobStatus, reason: str | None = None, validity=None) -> PlanJobAttempt:
    return PlanJobAttempt(
        job_id=job_id, status=status, phase=None, progress=None, reason=reason, successful_receipt=None, validity=validity,
    )


def _stale() -> ReceiptValidity:
    changed = InputDifference(kind="input", role="task", member="document", before=None, after=None, detail="The task changed.")
    return ReceiptValidity(receipt=ContentObjectRef(("0" * 64, 1)), state="stale", reasons=(changed,))


@pytest.mark.parametrize("order", [
    ((SUCCEEDED, None), (FAILED, "CUDA launch error")),
    ((FAILED, "CUDA launch error"), (SUCCEEDED, None)),
    ((SUCCEEDED, None), (STOPPED, None)),
], ids=["failed after", "failed before", "stopped after"])
def test_a_succeeded_row_has_no_reason_from_another_attempt(order):
    """Caught: a succeeded row shows an earlier or later attempt's failure, or "A later attempt was stopped.", as its
    reason, though its own result is current."""
    attempts = [_attempt(f"job-{index}", status, reason) for index, (status, reason) in enumerate(order)]
    (success,) = (attempt for attempt in attempts if attempt.status is SUCCEEDED)
    assert saved_request_status(attempts, success=success) == (SUCCEEDED, None)


def test_a_stale_row_has_its_own_results_reason_alone():
    stale = _attempt("job-0", SUCCEEDED, validity=_stale())
    attempts = [stale, _attempt("job-1", FAILED, "CUDA launch error")]
    assert saved_request_status(attempts, success=stale) == (JobStatus.STALE, "The task changed.")
