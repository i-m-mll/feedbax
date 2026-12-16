"""The Store's stored format, and its conversion when a Store is opened.

``store.json`` states the format a Store is written in; a Store without one is format 1. A Store one format below the
code's is converted once, under the exclusive lock, and ``store.json`` then states the new format. Any other is
refused: an earlier release converts an older one, and a later release wrote a newer one. A new Store is made at the
current format.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider


STORE_FORMAT = 6


class StoreFormatError(ValueError):
    """The Store cannot be opened at the code's format."""


def store_format(document: dict) -> int:
    """The format ``store.json`` states."""
    value = document.get("format", 1)
    if type(value) is not int or value < 1:
        raise StoreFormatError(f"store.json states no format: {value!r}")
    return value


def open_store(store: ImmutableArtifactBlobProvider) -> None:
    """Convert ``store`` to the current format if it is one below it; refuse one at any other. A Store opened
    ``recorded`` is never converted: one at another format is refused."""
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
        if found < STORE_FORMAT - 1:
            raise StoreFormatError(
                f"The Store at {store.root} is in format {found}; this release reads format {STORE_FORMAT} and converts "
                f"only format {STORE_FORMAT - 1}."
            )
        if found < STORE_FORMAT:
            _number_step_labels(store)
            _write_format(store)


def _write_format(store: ImmutableArtifactBlobProvider) -> None:
    from feedbax.contracts.artifact_custody import ArtifactBlobContainmentError
    from feedbax.persistence._store_metadata import write_store_metadata
    from feedbax.persistence.artifact_custody import _encode_store_document

    write_store_metadata(
        store.root, store.root / "store.json",
        _encode_store_document({"format": STORE_FORMAT, "id": store._ensure_stored_id_locked()}),
        error_factory=ArtifactBlobContainmentError,
    )


def _number_step_labels(store: ImmutableArtifactBlobProvider) -> None:
    """Restate every stored result with its step labels as numbers local to its request (`step_number_rule`). Each old
    and new id, and each request set aside, is recorded in the Store (`request_restatement.RECORD_REF`). It fails if
    any ref or attempt file then states an id it replaced or set aside."""
    from feedbax.persistence.request_restatement import NoRoom, restate_requests, stating
    from feedbax.persistence.step_number_rule import StepNumberRule

    try:
        done = restate_requests(store, StepNumberRule())
    except NoRoom as error:
        raise StoreFormatError(str(error)) from error
    gone = ({old for old, new in done.ids.items() if old != new} | done.left.keys()) - set(done.ids.values())
    if found := stating(store, gone):
        raise StoreFormatError(f"The Store's conversion left {found[0]}, which states a request before it")
