"""What a forward walk from every root of a Store reaches: the Store's own account of what is held."""

from datetime import UTC, datetime

from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.content_retention import _target_objects
from feedbax.persistence.reachability import store_roots


def walked(
    store: ImmutableArtifactBlobProvider, *, now: datetime | None = None, retention_gaps: list[str] | None = None,
) -> set[str]:
    """Every object a forward walk from every root of ``store`` reaches at ``now``; gaps in the retention evidence are
    added to ``retention_gaps`` when it is given."""
    errors: list[str] = []
    gaps: list[str] = [] if retention_gaps is None else retention_gaps
    reached = {
        ref.sha256 for root in store_roots(store, now or datetime.now(UTC), errors, retention_gaps=gaps)
        for target in root.targets for ref in _target_objects(store, target)
    }
    assert errors == []
    return reached
