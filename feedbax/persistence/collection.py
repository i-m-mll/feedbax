"""Keep a collection plan for its review, apply it, put a removal back from the trash, and empty the trash.

A plan is the list that was reviewed (`CollectionList`), kept in the Store's folder as ``collection-plans/<id>.json``
until an apply removes something on it or it is seven days old. An apply takes the Store lock, computes the plan again
and removes what is both on the list and in the plan as it is then: what came back into use stays, and so does what
became removable since. It retires the due results through the retirement's planning, with the refusals every removal
has (`removal_roots`), and writes one retirement record that also lists the unreferenced objects and leftovers it
removes; every file it removes goes to ``trash/<record>/``.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
import os
from pathlib import Path
import re
from typing import Literal

from pydantic import ValidationError

from feedbax._atomic import write_bytes_atomic
from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.contracts.job_bindings import JobBinding
from feedbax.contracts.refusal import Refused, RetiredBeforeConversion
from feedbax.contracts.store_collection import COLLECTION_PLANS, CollectionList
from feedbax.persistence import trash
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider, content_object_relative_path
from feedbax.persistence.committed import CommittedResults
from feedbax.persistence.liveness import (
    CollectionPlan, Days, DocumentRoot, PastResult, Refusal, Removal, due, plan_collection,
)
from feedbax.persistence.receipt_closure import ReceiptClosure
from feedbax.persistence.receipt_summaries import ReceiptSummaries
from feedbax.persistence.request_restatement import read_conversion
from feedbax.persistence.retirement import (
    RetirementPlan, RetirementRecord, RetirementRefused, Selection, StoreFile, commit, forget_removed,
    plan_retirement, retirement_record,
)
from feedbax.persistence.store_damage import inspect_without_recording
from feedbax.persistence.store_refs import read_ref_file
from feedbax.persistence.store_snapshot import RETIRED_REFS


PLAN_KEPT = timedelta(days=7)


def _plan_path(store: ImmutableArtifactBlobProvider, plan: str) -> Path:
    return store.root / COLLECTION_PLANS / f"{plan}.json"


def _drop_old_plans(store: ImmutableArtifactBlobProvider, now: datetime) -> None:
    folder = store.root / COLLECTION_PLANS
    if not folder.is_dir():
        return
    for entry in os.scandir(folder):
        try:
            if now.timestamp() - entry.stat(follow_symlinks=False).st_mtime >= PLAN_KEPT.total_seconds():
                os.unlink(entry.path)
        except FileNotFoundError:
            continue


def keep_plan(store: ImmutableArtifactBlobProvider, plan: CollectionPlan) -> CollectionList:
    """Keep what ``plan``, a plan of ``store``, lists, so that its id can be applied for seven days; the list. A
    folder that is not a Store yet, and a Store reached through a record, keep none."""
    listed = plan.listed
    if not store.recorded and plan.stored_id is not None:
        _drop_old_plans(store, datetime.now(UTC))
        write_bytes_atomic(_plan_path(store, listed.id), listed.stored())
    return listed


def read_plan(store: ImmutableArtifactBlobProvider, plan: str) -> CollectionList:
    """The list of the plan ``plan`` of ``store``; raises `ValueError` when the Store keeps no such plan, its file is not
    what the id was made from, or it was made for another Store."""
    if not re.fullmatch(r"[0-9a-f]{16}", plan):
        raise ValueError(f"{plan!r} is not the id of a collection plan")
    _drop_old_plans(store, datetime.now(UTC))
    try:
        data = _plan_path(store, plan).read_bytes()
    except FileNotFoundError:
        raise ValueError(
            f"The Store keeps no collection plan {plan}: a plan is kept until an apply removes something on it, "
            f"for at most {PLAN_KEPT.days} days. Nothing was removed"
        ) from None
    try:
        listed = CollectionList.model_validate_json(data)
    except ValidationError:
        listed = None
    if listed is None or listed.stored() != data or listed.id != plan:
        raise ValueError(f"The file of collection plan {plan} was changed after it was written; nothing was removed")
    if listed.store != store.read_stored_id() or listed.path != os.path.realpath(store.root):
        raise ValueError(f"Collection plan {plan} was made for the Store at {listed.path}; nothing was removed")
    return listed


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
        record = retirement_record(store, name)
        if record is None:
            size = sum((trash.folder(store.root, name) / path).lstat().st_size for path in trash.files(store.root, name))
            found.append(Removal(name, None, size))
        else:
            found.append(Removal(name, record.retired_at, _size(record)))
    return tuple(found)


@dataclass(frozen=True)
class Left:
    """Something on the reviewed list that the apply left, and why."""

    kind: Literal["result", "object", "leftover", "removal"]
    name: str
    """The result's attempt, the object's digest, the leftover's path or the removal's record."""
    why: str
    request: str | None = None
    """The request of a result the Store still holds."""


@dataclass(frozen=True)
class Unlisted:
    """What became removable after the plan was made: it stays, and a new plan lists it."""

    results: int
    objects: int
    leftovers: int
    removals: int


@dataclass(frozen=True)
class Applied:
    record: RetirementRecord | None
    """The record of what the collection removed; None when it removed nothing."""
    emptied: tuple[Removal, ...]
    left: tuple[Left, ...]
    unlisted: Unlisted
    usable_until: datetime | None
    """Until when the plan can still be applied; None once an apply removed something on it."""


def _left(
    store: ImmutableArtifactBlobProvider, listed: CollectionList, plan: CollectionPlan, removed: Collection[str],
    emptied: Collection[str], held: Sequence[Removal], summaries: ReceiptSummaries,
) -> tuple[Left, ...]:
    """What ``listed`` names that the apply of ``plan`` did not take: not among its due results, the objects and
    leftovers ``removed``, or the removals ``emptied``."""
    results = {item.attempt for item in plan.due}
    stays = {item.attempt: item for item in (*plan.waiting, *plan.trains)}
    details = {gap.subject: gap.detail for gap in plan.gaps}
    blocking = [gap for gap in plan.gaps if gap.blocks in ("removal", "unreferenced")]
    blocked = f"cannot tell whether it is in use: {blocking[0].subject}: {blocking[0].detail}" if blocking else None
    unstated = next((f"may be in use: {gap.detail}" for gap in plan.gaps if gap.blocks == "unstated"), "in use")
    committed, closures = CommittedResults(store), ReceiptClosure(store)
    left = []
    for attempt in listed.attempts:
        if attempt in results:
            continue
        if (ref := committed.attempt_ref(attempt)) is None:
            left.append(Left("result", attempt, "no longer in the Store"))
            continue
        if (why := details.get(f"result of attempt {attempt}")) is not None:
            left.append(Left("result", attempt, why))
            continue
        why = unstated if (item := stays.get(attempt)) is None else _waits(item, plan, blocked)
        left.append(Left("result", attempt, why, summaries.get(closures, ref).request))
    young = {ref.sha256 for ref in plan.young}
    for digest in listed.objects:
        if digest in removed:
            continue
        if not os.path.lexists(store.root / content_object_relative_path(digest)):
            why = "no longer in the Store"
        elif digest in young:
            why = "written again in the last day"
        else:
            why = blocked or "in use"
        left.append(Left("object", digest, why))
    for path in listed.leftovers:
        if path not in removed:
            there = os.path.lexists(store.root / path)
            left.append(Left("leftover", path, "written again in the last day" if there else "no longer in the Store"))
    trashed = {removal.record: removal for removal in held}
    for name in listed.removals:
        if name in emptied:
            continue
        if (removal := trashed.get(name)) is None or removal.removed_at is None:
            why = "no longer in the trash"
        else:
            why = f"kept in the trash until {(removal.removed_at + timedelta(days=plan.keep_removed.days)).date()}"
        left.append(Left("removal", name, why))
    return tuple(left)


def _waits(item: PastResult, plan: CollectionPlan, blocked: str | None) -> str:
    """Why the past result ``item`` stays."""
    if item.held_by:
        return "held by " + ", ".join(f"job {job.label or job.job} ({job.state})" for job in item.held_by)
    if item.read_by_waiting:
        return "read by a result that stays"
    if blocked is not None and due(item.since, plan.keep, plan.at):
        return blocked
    return f"not due until {item.due_at.date()}" if item.due_at is not None else "a Train's result is never due"


def apply_collection(
    store: ImmutableArtifactBlobProvider,
    listed: CollectionList,
    *,
    source: str,
    stated: Collection[str] | None,
    documents: Sequence[DocumentRoot] = (),
    refusals: Sequence[Refusal] = (),
    bindings: Sequence[JobBinding] = (),
    keep: Days,
    keep_removed: Days,
    now: datetime | None = None,
    summaries: ReceiptSummaries | None = None,
) -> Applied:
    """Remove what ``listed`` (`read_plan`) names and the plan computed under the Store lock still removes. The
    removal of anything uses up the kept plan; an apply that removes nothing leaves it to be applied again.

    ``source`` is the digest of the code that applies it. Raises `ValueError` when the Store no longer keeps the
    plan, and `RetirementRefused` when retiring a listed result is refused; nothing is removed then."""
    summaries = summaries if summaries is not None else ReceiptSummaries(None)
    with store._exclusive_lock(create=False), inspect_without_recording():
        listed = read_plan(store, listed.id)
        kept = _plan_path(store, listed.id)
        usable_until = datetime.fromtimestamp(kept.stat().st_mtime, UTC) + PLAN_KEPT
        held = removals(store)
        plan = plan_collection(
            store, stated=stated, documents=documents, refusals=refusals, bindings=bindings, keep=keep,
            only=frozenset(listed.attempts), trash=held, keep_removed=keep_removed, now=now, summaries=summaries,
        )
        on_list = frozenset((*listed.objects, *listed.leftovers, *listed.removals))
        unreferenced = tuple(ref for ref in plan.unreferenced if ref.sha256 in on_list)
        leftovers = tuple(item for item in plan.leftovers if item.path in on_list)
        emptied = tuple(removal for removal in plan.emptied if removal.record in on_list)
        record = None
        if plan.due or unreferenced or leftovers:
            selectors = (f"gc --keep {keep.json()}",)
            retiring = RetirementPlan()
            if plan.due:
                planned = plan_retirement(
                    store, Selection(selectors, tuple(item.attempt for item in plan.due)),
                    documents=documents, refusals=refusals, bindings=bindings, summaries=summaries,
                )
                if planned.refusals:
                    raise RetirementRefused(planned.refusals)
                retiring = planned.plan
            retired = {ref.sha256 for ref in (*retiring.objects, *retiring.shared)}
            record = commit(
                store,
                retiring.model_copy(update={
                    "unreferenced": tuple(ref for ref in unreferenced if ref.sha256 not in retired),
                    "leftovers": tuple(StoreFile(path=item.path, size=item.size) for item in leftovers),
                }),
                source=source, act="collection", command=None, selectors=selectors, keep_removed=keep_removed,
                reason=(
                    f"Results past for {keep.days} days, objects no root holds and crash leftovers older than a day"
                ),
                recorded=kept.unlink,
            )
        elif emptied:
            kept.unlink()
        for removal in emptied:
            trash.empty(store.root, removal.record)
        removed: tuple[ContentObjectRef, ...] = ()
        if record is not None:
            removed = (*record.plan.objects, *record.plan.unreferenced)
        left = _left(
            store, listed, plan, {*(ref.sha256 for ref in removed), *(item.path for item in leftovers)},
            {removal.record for removal in emptied}, held, summaries,
        )
    if record is not None:
        forget_removed(store, removed, summaries)
    return Applied(record, emptied, left, Unlisted(
        len(plan.unlisted), len(plan.unreferenced) - len(unreferenced), len(plan.leftovers) - len(leftovers),
        len(plan.emptied) - len(emptied),
    ), usable_until if record is None and not emptied else None)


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
        found = retirement_record(store, name)
        assert found is not None
        if name in read_conversion(store).retired:
            raise Refused(RetiredBeforeConversion(record=name))
        if not trash.folder(store.root, name).is_dir():
            raise ValueError(f"The trash no longer holds removal {name}")
        files = sorted(trash.files(store.root, name))
        store.journal(*(f"objects/{path.rsplit('/', 1)[1]}" for path in files if path.startswith("artifacts/")))
        put = trash.put_back(store.root, name)
        refs, moved = [], []
        for item in found.plan.subjects:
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

