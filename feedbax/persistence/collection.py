"""Apply a collection plan, put a removal back from the trash, and empty the trash.

An apply takes the Store lock, computes the plan again and requires the id the caller reviewed. It retires the due
results through the retirement's planning, so that the same refusals hold, and writes one retirement record that
also lists the unreferenced objects and leftovers it removes; every file it removes goes to ``trash/<record>/``.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from datetime import datetime
import os

from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.contracts.job_bindings import JobBinding
from feedbax.contracts.store_closure import read_store_closure_ref
from feedbax.contracts.strict_json import strict_json_loads
from feedbax.persistence import trash
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.liveness import CollectionPlan, Days, DocumentRoot, Removal, plan_collection
from feedbax.persistence.receipt_summaries import ReceiptSummaries
from feedbax.persistence.retirement import (
    RetirementRecord, RetirementRefused, Selection, StoreFile, commit, plan_retirement,
)
from feedbax.persistence.store_damage import inspect_without_recording
from feedbax.persistence.store_refs import read_ref_file
from feedbax.persistence.store_snapshot import RETIRED_REFS


class CollectionChanged(ValueError):
    """The Store changed after the collection plan the caller reviewed; nothing was removed."""

    def __init__(self, plan: CollectionPlan) -> None:
        self.plan = plan
        super().__init__(f"The plan is now {plan.id}; review it and apply that id.")


def _record(store: ImmutableArtifactBlobProvider, name: str) -> RetirementRecord | None:
    path = store._ref_path(f"{RETIRED_REFS}/{name}")
    try:
        value = read_ref_file(store, f"{RETIRED_REFS}/{name}", path)[1]
    except FileNotFoundError:
        return None
    (ref,) = read_store_closure_ref(value).roots
    assert isinstance(ref, ContentObjectRef)
    return RetirementRecord.model_validate(strict_json_loads(store.get_object(ref)))


def _size(record: RetirementRecord) -> int:
    plan = record.plan
    return sum(ref.size_bytes for ref in (*plan.objects, *plan.unreferenced)) + sum(
        file.size for file in (*(file for item in plan.attempts for file in item.files), *plan.leftovers)
    )


def removals(store: ImmutableArtifactBlobProvider) -> tuple[Removal, ...]:
    """Each removal the Store's trash holds, with when it was made and what it holds; a folder whose record is gone
    has no time and holds what is in it."""
    found = []
    for name in trash.records(store.root):
        record = _record(store, name)
        if record is None:
            size = sum((trash.folder(store.root, name) / path).lstat().st_size for path in trash.files(store.root, name))
            found.append(Removal(name, None, size))
        else:
            found.append(Removal(name, record.retired_at, _size(record)))
    return tuple(found)


@dataclass(frozen=True)
class Applied:
    record: RetirementRecord | None
    """The record of what the collection removed; None when it removed nothing."""
    emptied: tuple[Removal, ...]


def apply_collection(
    store: ImmutableArtifactBlobProvider,
    plan_id: str,
    *,
    stated: Collection[str] | None,
    documents: Sequence[DocumentRoot] = (),
    document_errors: Sequence[str] = (),
    bindings: Sequence[JobBinding] = (),
    keep: Days,
    keep_removed: Days,
    now: datetime | None = None,
    summaries: ReceiptSummaries | None = None,
) -> Applied:
    """Apply the collection plan ``plan_id`` of ``store``, computing it again under the Store lock from the same roots.

    Raises `CollectionChanged` when the plan is no longer ``plan_id``, and `RetirementRefused` when retiring its due
    results is refused; nothing is removed then."""
    summaries = summaries if summaries is not None else ReceiptSummaries(None)
    with store._exclusive_lock(create=False), inspect_without_recording():
        plan = plan_collection(
            store, stated=stated, documents=documents, document_errors=document_errors, bindings=bindings, keep=keep,
            trash=removals(store), keep_removed=keep_removed, now=now, summaries=summaries,
        )
        if plan.id != plan_id:
            raise CollectionChanged(plan)
        record = None
        if plan.due or plan.unreferenced or plan.leftovers:
            selectors = (f"gc --keep {keep.json()}",)
            planned = plan_retirement(
                store, Selection(selectors, tuple(item.attempt for item in plan.due), past=True),
                documents=documents, bindings=bindings, summaries=summaries,
            )
            if planned.refusals:
                raise RetirementRefused(planned.refusals)
            retired = {ref.sha256 for ref in (*planned.plan.objects, *planned.plan.shared)}
            record = commit(
                store,
                planned.plan.model_copy(update={
                    "unreferenced": tuple(ref for ref in plan.unreferenced if ref.sha256 not in retired),
                    "leftovers": tuple(StoreFile(path=item.path, size=item.size) for item in plan.leftovers),
                }),
                source="gc", command=None, selectors=selectors, keep_removed=keep_removed,
                reason=(
                    f"Results past for {keep.days} days, objects no root holds and crash leftovers older than a day"
                ),
            )
        for removal in plan.emptied:
            trash.empty(store.root, removal.record)
    if record is not None:
        summaries.sync(store)
        summaries.forget({ref.sha256 for ref in (*record.plan.objects, *record.plan.unreferenced)})
    return Applied(record, plan.emptied)


def empty_trash(store: ImmutableArtifactBlobProvider) -> tuple[Removal, ...]:
    """Delete every file the Store's trash holds; the removals it held."""
    with store._exclusive_lock(create=False):
        emptied = removals(store)
        for removal in emptied:
            trash.empty(store.root, removal.record)
    return emptied


@dataclass(frozen=True)
class Restored:
    record: str
    files: tuple[str, ...]
    """The Store paths put back."""
    refs: tuple[str, ...]
    """Refs written back to their value before the removal."""
    moved: tuple[str, ...]
    """Refs that changed after the removal, left as they are."""


def restore(store: ImmutableArtifactBlobProvider, record: str | None) -> Restored:
    """Put back what the removal ``record`` (its digest, or a prefix naming one; with none, the newest the trash holds)
    took out of the Store: every file the trash holds of it, and each ref it changed that is still as the removal left
    it. Its retirement record goes, since nothing it lists is removed any more."""
    with store._exclusive_lock(create=False):
        if record is None:
            held = [removal for removal in removals(store) if removal.removed_at is not None]
            if not held:
                raise ValueError("The trash holds no removal to restore")
            name = max(held, key=lambda removal: removal.removed_at).record
        else:
            names = [name for name in _retired(store) if name.startswith(record)]
            if len(names) != 1:
                raise ValueError(f"{len(names)} removals match {record!r}")
            (name,) = names
        found = _record(store, name)
        assert found is not None
        if not trash.folder(store.root, name).is_dir():
            raise ValueError(f"The trash no longer holds removal {name}")
        files = sorted(trash.files(store.root, name))
        store.journal(*(f"objects/{path.rsplit('/', 1)[1]}" for path in files if path.startswith("artifacts/")))
        put = trash.put_back(store.root, name)
        refs, moved = [], []
        for item in (*found.plan.attempts, *found.plan.releases):
            for entry in item.refs:
                if store.compare_and_swap_ref(entry.name, expected=entry.after, replacement=entry.before):
                    refs.append(entry.name)
                else:
                    moved.append(entry.name)
        value = read_ref_file(store, f"{RETIRED_REFS}/{name}", store._ref_path(f"{RETIRED_REFS}/{name}"))[1]
        store.compare_and_swap_ref(f"{RETIRED_REFS}/{name}", expected=value, replacement=None)
    return Restored(name, tuple(put), tuple(refs), tuple(moved))


def _retired(store: ImmutableArtifactBlobProvider) -> list[str]:
    try:
        return sorted(name for name in os.listdir(store.root / "refs" / RETIRED_REFS) if not name.startswith("."))
    except FileNotFoundError:
        return []

