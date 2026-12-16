"""Remote facts read every attempt a Store on this Mac holds, whatever its Store kept of it."""

from uuid import uuid4

import pytest

from feedbax.contracts.store_closure import StoreClosureRef
from feedbax.contracts.jobs import JobStatus
from feedbax.orchestration.session import HeldAttempt
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.web.services.remote_runs import remote_facts
from tests.support.held import interrupted

@pytest.mark.parametrize("store_kept", ["no entry", "no Store", "an unreadable entry"])
def test_an_attempt_whose_store_holds_no_checkpoint_reads_with_none(tmp_path, store_kept):
    """Caught: the Service failed to start because a collected attempt's Store had no checkpoint of it."""
    store = tmp_path / "store"
    if store_kept != "no Store":
        provider = ImmutableArtifactBlobProvider(store)
        provider.store_id
    if store_kept == "an unreadable entry":
        closure = StoreClosureRef(roots=(provider.store_object(b"not an entry"),)).model_dump(mode="json")
        assert provider.compare_and_swap_ref("jobs/lost", expected=None, replacement=closure)
    held = HeldAttempt(uuid4(), store, interrupted("lost"))

    (facts,) = remote_facts(None, (held,))[("project", str(store))].values()

    (attempt,) = facts.attempts
    if store_kept == "an unreadable entry":
        assert (attempt.status, attempt.can_resume, attempt.allowed_actions) == (JobStatus.CORRUPT, False, [])
        return
    assert (attempt.status, attempt.can_resume) == (JobStatus.INTERRUPTED, False)
    assert attempt.progress is not None and attempt.progress.completed == 0
    assert store.exists() == (store_kept == "no entry"), "a read creates no Store"
