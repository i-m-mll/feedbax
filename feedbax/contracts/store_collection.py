"""Remove Past Results, Restore and Empty Trash: what Studio is shown of a collection of the project's Store."""

from __future__ import annotations

from typing import Annotated

from pydantic import Field, StringConstraints

from feedbax.contracts.base import StrictModel
from feedbax.contracts.request_refs import Sha256

PlanId = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{16}$")]


class StudioStoreFiles(StrictModel):
    count: int = Field(ge=0)
    size_bytes: int = Field(ge=0)


class StudioCollectionPlan(StrictModel):
    """What Remove Past Results removes, as `feedbax store gc` lists it: past results due, objects nothing holds,
    crash leftovers, and the removals the trash has held for its period, which it empties."""

    plan: PlanId
    """Names the plan; applying it is refused when the Store changed since."""
    results: StudioStoreFiles
    objects: StudioStoreFiles
    leftovers: StudioStoreFiles
    emptied: StudioStoreFiles


class StudioCollectionApply(StrictModel):
    plan: PlanId


class StudioCollectionApplied(StrictModel):
    """The removal a collection wrote, none when it removed nothing; and how many removals it emptied."""

    record: Sha256 | None = Field(default=None, exclude_if=lambda value: value is None)
    emptied: int = Field(ge=0)


class StudioTrashEmptied(StrictModel):
    emptied: StudioStoreFiles


class StudioRemovalRestored(StrictModel):
    """The removal Restore put back: the newest the trash held."""

    record: Sha256
