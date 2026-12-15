"""A collection of a Store: the list a collection plan is reviewed as, and what Studio is shown of Remove Past Results,
Restore and Empty Trash."""

from __future__ import annotations

from hashlib import sha256
from typing import Annotated, Literal

from pydantic import Field, StringConstraints

from feedbax.contracts.base import StrictModel
from feedbax.contracts.canonical_json import canonical_json_v2_bytes
from feedbax.contracts.request_refs import Sha256

PlanId = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{16}$")]

COLLECTION_PLANS = "collection-plans"
"""The Store's folder of the plans that can still be applied, each the bytes of its list, named by its id."""
COLLECTION_LIST_SCHEMA = "feedbax.store.collection_list.v1"


class CollectionList(StrictModel):
    """What a collection plan listed for removal, kept in the Store while the plan can be applied. An apply removes
    nothing that is not on it."""

    schema_version: Literal["feedbax.store.collection_list.v1"]
    store: str | None = None
    """The id the ``store.json`` of the Store it was made for states; None for a folder that is not a Store yet."""
    path: str
    """The real path of that Store: a copy of a Store is another Store."""
    keep: int | Literal["none"] | None = None
    """The keep period the plan was asked for in place of the project's."""
    attempts: tuple[str, ...] = ()
    """The due results, by attempt. A result leaves whole: each stands for everything its attempt owns."""
    objects: tuple[Sha256, ...] = ()
    """The unreferenced objects."""
    leftovers: tuple[str, ...] = ()
    """The crash leftovers, by path in the Store."""
    removals: tuple[str, ...] = ()
    """The earlier removals whose files the trash no longer keeps."""

    def stored(self) -> bytes:
        """Its bytes: a value equal to its default is not written."""
        return canonical_json_v2_bytes(self.model_dump(mode="json", exclude_defaults=True))

    @property
    def id(self) -> str:
        """The plan's id, the digest of its bytes."""
        return sha256(self.stored()).hexdigest()[:16]


class StudioStoreFiles(StrictModel):
    count: int = Field(ge=0)
    size_bytes: int = Field(ge=0)


class StudioCollectionPlan(StrictModel):
    """What Remove Past Results removes, as `feedbax store gc` lists it: past results due, objects nothing holds,
    crash leftovers, and the removals the trash has held for its period, which it empties."""

    plan: PlanId
    """Names the plan; applying it removes what it lists and is still removable."""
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
