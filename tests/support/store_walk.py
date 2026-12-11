"""What the roots of a Store hold, as the collection's liveness computes it."""

from datetime import UTC, datetime

from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.liveness import CollectionPlan, Gap, list_objects, plan_collection


def held(store: ImmutableArtifactBlobProvider) -> set[str]:
    """Every object of ``store`` that a root holds, every run ref and every past result counting as one. Planned at a
    time before any object was written, so that every object nothing holds is listed as too young to remove."""
    plan = plan_collection(store, stated=None, now=datetime(1971, 1, 1, tzinfo=UTC))
    return list_objects(store).objects - {ref.sha256 for ref in plan.young}


def store_gaps(plan: CollectionPlan) -> tuple[Gap, ...]:
    """The gaps of a plan made with no project, less the one that says no project states its requests."""
    return tuple(gap for gap in plan.gaps if gap.blocks != "unstated")
