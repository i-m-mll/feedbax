"""Whole-Store reads made without the Store lock.

Objects are immutable and leave a Store only through a retirement, which holds the lock from its record to its last
removal. A read that sees the same retirements before and after it therefore saw nothing removed while it ran, and
the lock is needed only to compare them and to write what the read decided.
"""

from collections.abc import Callable
import os
from typing import TYPE_CHECKING

from feedbax.persistence.store_damage import inspect_without_recording

if TYPE_CHECKING:
    from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider


RETIRING_REF = "retiring"
RETIRED_REFS = "retired"


def _retirements(store: "ImmutableArtifactBlobProvider") -> frozenset[str] | None:
    """The retirement records of ``store``, or None while one is unfinished. The caller holds the lock."""
    if os.path.lexists(store._ref_path(RETIRING_REF)):
        return None
    try:
        names = os.listdir(store.root / "refs" / RETIRED_REFS)
    except FileNotFoundError:
        return frozenset()
    return frozenset(name for name in names if not name.startswith("."))


def read_unlocked[T, R](
    store: "ImmutableArtifactBlobProvider", read: Callable[[], T], settle: Callable[[T], R],
) -> R:
    """Run ``read`` without the lock, then ``settle`` its result under the lock.

    ``read`` writes nothing and records no damage. It runs again under the lock, before ``settle``, when a retirement
    committed or was unfinished meanwhile; a second run may reuse what the first found about objects that remain.
    """
    with store._exclusive_lock(create=False):
        before = _retirements(store)
    with inspect_without_recording():
        result = read()
    with store._exclusive_lock(create=False):
        if before is None or _retirements(store) != before:
            result = read()
        return settle(result)
