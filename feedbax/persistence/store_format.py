"""The Store's stored format.

``store.json`` states the format a Store is written in; a Store without one is format 1. A Store at any format but the
code's is refused and left as it is: no release converts one. A new Store is made at the current format.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider


STORE_FORMAT = 6


class StoreFormatError(ValueError):
    """The Store is not in the code's format."""


def store_format(document: dict) -> int:
    """The format ``store.json`` states."""
    value = document.get("format", 1)
    if type(value) is not int or value < 1:
        raise StoreFormatError(f"store.json states no format: {value!r}")
    return value


def open_store(store: ImmutableArtifactBlobProvider) -> None:
    """Refuse ``store`` if it is not in the code's format. Nothing in it is changed."""
    from feedbax.persistence.artifact_custody import _read_store_document

    record = _read_store_document(store.root / "store.json")
    if record is None or (found := store_format(record[1])) == STORE_FORMAT:
        return
    which = "a later release wrote" if found > STORE_FORMAT else "an earlier release wrote, and no release converts"
    raise StoreFormatError(
        f"The Store at {store.root} is in format {found}, which {which}; this release reads format {STORE_FORMAT}."
    )
