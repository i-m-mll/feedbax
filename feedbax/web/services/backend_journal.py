"""The backend's journal: what changed in this backend process, as its windows follow it."""

from __future__ import annotations

from uuid import uuid4

from feedbax.feeds import Journal

_CAPACITY = 8192


def backend_journal() -> Journal:
    """A new journal, whose instance is this one: a cursor of another backend process is answered ``ReadAgain``."""
    return Journal(uuid4().hex, _CAPACITY)
