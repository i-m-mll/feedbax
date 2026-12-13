"""The Store's stored format, and its conversion when a Store is opened.

``store.json`` states the format a Store is written in; a Store without one is format 1. A Store below the code's
format is converted once, under the exclusive lock, by one numbered step per change of stored form, each of which ends
by writing its number. A Store above it is refused: a later release wrote it. A new Store is made at the current
format.
"""

from __future__ import annotations

from collections.abc import Callable
import shutil
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from pydantic import AwareDatetime, Field

from feedbax._atomic import sync_directory

if TYPE_CHECKING:
    from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider


STORE_FORMAT = 3
INDEX_REF = "proof/effective-successes-v1"
"""Format 1's success index, which step 2 replaces by one ref per attempt."""


class StoreFormatError(ValueError):
    """The Store cannot be opened at the code's format."""


def store_format(document: dict) -> int:
    """The format ``store.json`` states."""
    value = document.get("format", 1)
    if type(value) is not int or value < 1:
        raise StoreFormatError(f"store.json states no format: {value!r}")
    return value


def open_store(store: ImmutableArtifactBlobProvider) -> None:
    """Convert ``store`` to the current format if it is below it; refuse one above it. A Store opened ``recorded`` is
    never converted: one at another format is refused."""
    from feedbax.persistence.artifact_custody import _read_store_document

    record = _read_store_document(store.root / "store.json")
    if record is None or (found := store_format(record[1])) == STORE_FORMAT:
        return
    if store.recorded:
        raise StoreFormatError(
            f"The Store at {store.root} is in format {found}; this release reads format {STORE_FORMAT}, and converts a "
            "Store only when it is opened for its own project."
        )
    with store._exclusive_lock():
        record = _read_store_document(store.root / "store.json")
        assert record is not None
        found = store_format(record[1])
        if found > STORE_FORMAT:
            raise StoreFormatError(
                f"The Store at {store.root} is in format {found}, which a later release of Feedbax wrote; this "
                f"release reads format {STORE_FORMAT}."
            )
        for step in range(found + 1, STORE_FORMAT + 1):
            _STEPS[step](store)
            _write_format(store, step)


def _write_format(store: ImmutableArtifactBlobProvider, step: int) -> None:
    from feedbax.contracts.artifact_custody import ArtifactBlobContainmentError
    from feedbax.persistence._store_metadata import write_store_metadata
    from feedbax.persistence.artifact_custody import _encode_store_document

    write_store_metadata(
        store.root, store.root / "store.json",
        _encode_store_document({"format": step, "id": store._ensure_stored_id_locked()}),
        error_factory=ArtifactBlobContainmentError,
    )


def _success_index():
    """Format 1's success index, read only by step 2."""
    from feedbax.contracts.artifact_custody import ContentObjectRef
    from feedbax.contracts.request_refs import ReferenceValue

    class SuccessIndex(ReferenceValue):
        schema_version: str
        authored: dict[str, ContentObjectRef] = Field(default_factory=dict)
        effective: dict[str, ContentObjectRef] = Field(default_factory=dict)
        attempts: dict[str, ContentObjectRef] = Field(default_factory=dict)
        supersession_times: dict[str, AwareDatetime] = Field(default_factory=dict)

    return SuccessIndex


def _finish_retiring(store: ImmutableArtifactBlobProvider, value: dict) -> dict:
    """The index with the entries of an unfinished retirement applied, after its ref edits: a record made before
    results were refs is not replayed once they are. Its files are removed when the retirement is finished."""
    from feedbax.persistence.retirement import unfinished_retirement

    record = unfinished_retirement(store)
    if record is None:
        return value
    updated = {key: dict(value.get(key, {})) for key in ("attempts", "authored", "effective", "supersession_times")}
    for item in (*record.plan.attempts, *record.plan.releases):
        for entry in item.index:
            table = updated[entry.field]
            if table.get(entry.key) == entry.before:
                if entry.after is None:
                    del table[entry.key]
                else:
                    table[entry.key] = entry.after
        for ref in item.refs:
            store.compare_and_swap_ref(ref.name, expected=ref.before, replacement=ref.after)
    return {**value, **updated}


def _accepted(store: ImmutableArtifactBlobProvider, receipt) -> datetime:
    """When a receipt the index kept no time for was accepted: its object's modification time, or now when it is
    absent. A later time only keeps a superseded result longer."""
    try:
        return datetime.fromtimestamp(store.object_path(receipt).stat().st_mtime, UTC)
    except FileNotFoundError:
        return datetime.now(UTC)


def _one_ref_per_attempt(store: ImmutableArtifactBlobProvider) -> None:
    """Step 2: the success index becomes an attempt ref for each attempt and a run ref for each current result.

    Each attempt's ref names its newest receipt, accepted at the time the index kept for that receipt, or else at its
    object's modification time. Each current result's run ref names it; a run ref with no current result in the index
    an import wrote, and is marked so. Then the index is deleted. No object is touched and no receipt is opened."""
    from feedbax.contracts.store_closure import read_store_closure_ref
    from feedbax.persistence.committed import (
        ATTEMPT_REFS, attempt_ref_name, attempt_value, run_receipt, run_ref_name, run_value,
    )

    value = store.read_ref(INDEX_REF)
    if value is None:
        return
    index = _success_index().model_validate(_finish_retiring(store, value))
    for attempt, ref in index.attempts.items():
        when = index.supersession_times.get(ref.sha256) or _accepted(store, ref)
        name = attempt_ref_name(attempt)
        store.compare_and_swap_ref(name, expected=store.read_ref(name), replacement=attempt_value(ref, when))
    for request, ref in index.authored.items():
        name = run_ref_name(request)
        current = store.read_ref(name)
        if current is None or run_receipt(read_store_closure_ref(current)).receipt != ref:
            try:
                store.compare_and_swap_ref(name, expected=current, replacement=run_value(ref))
            except (ValueError, OSError) as error:
                raise StoreFormatError(f"The run ref of {request} cannot name its current result: {error}") from error
    runs = store.root / "refs" / "runs"
    for path in sorted(runs.glob("*/*")) if runs.is_dir() else ():
        name = path.relative_to(store.root / "refs").as_posix()
        if path.name not in index.authored and (current := store.read_ref(name)) is not None:
            selection = read_store_closure_ref(current)
            if not selection.imported:
                store.compare_and_swap_ref(
                    name, expected=current, replacement=selection.model_copy(update={"imported": True}).model_dump(
                        mode="json",
                    ),
                )

    attempts = store.root / "refs" / ATTEMPT_REFS
    written = {path.name for path in attempts.iterdir()} if attempts.is_dir() else set()
    if missing := sorted(index.attempts.keys() - written):
        raise StoreFormatError(f"The Store's conversion wrote no attempt ref for {missing[0]}")
    for request, ref in index.authored.items():
        current = store.read_ref(run_ref_name(request))
        if current is None or run_receipt(read_store_closure_ref(current)).receipt != ref:
            raise StoreFormatError(f"The Store's conversion left the run ref of {request} naming another result")

    store.compare_and_swap_ref(INDEX_REF, expected=value, replacement=None)
    proof = store._ref_path(INDEX_REF).parent
    try:
        proof.rmdir()
    except OSError:
        return
    sync_directory(proof.parent)


def _without_retention_index(store: ImmutableArtifactBlobProvider) -> None:
    """Step 3: the retention index, which no longer holds anything, is deleted. No object is touched."""
    shutil.rmtree(store.root / "retention", ignore_errors=True)
    sync_directory(store.root)


_STEPS: dict[int, Callable[[ImmutableArtifactBlobProvider], None]] = {
    2: _one_ref_per_attempt, 3: _without_retention_index,
}
