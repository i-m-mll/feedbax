"""Which results a Store commits, as its run refs and attempt refs state them.

A request's current result is its run ref, ``refs/runs/<kind>/<request>``; an attempt's newest receipt, and when its
result was first accepted here, is its attempt ref, ``refs/attempts/<attempt>``. A question reads the one ref it is
about, once per `CommittedResults`; only `CommittedResults.attempt_refs` lists a family, for whole-Store operations.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
import os

from pydantic import JsonValue

from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.contracts.effective_success import AttemptRef, Committed, read_attempt_ref
from feedbax.contracts.request_refs import RequestId
from feedbax.contracts.store_closure import ReceiptRoot, StoreClosureRef, read_store_closure_ref
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider


ATTEMPT_REFS = "attempts"


def run_ref_name(request_id: RequestId) -> str:
    return f"runs/{request_id.partition(':')[0]}/{request_id}"


def attempt_ref_name(attempt: str) -> str:
    return f"{ATTEMPT_REFS}/{attempt}"


def run_receipt(selection: StoreClosureRef) -> ReceiptRoot:
    """The one receipt root a run ref names."""
    if len(selection.roots) != 1 or not isinstance(root := selection.roots[0], ReceiptRoot):
        raise ValueError("A run ref requires one exact receipt root")
    return root


def run_value(receipt: ContentObjectRef) -> dict[str, JsonValue]:
    """The run ref of a result published here."""
    return StoreClosureRef(roots=(ReceiptRoot(receipt=receipt),)).model_dump(mode="json")


def attempt_value(receipt: ContentObjectRef, accepted: datetime) -> dict[str, JsonValue]:
    return AttemptRef(receipt=receipt, accepted=accepted).model_dump(mode="json")


@dataclass(frozen=True)
class Attempts:
    """Attempts with their newest receipts, held in memory: what a transfer carries, over what ``under`` commits."""

    refs: Mapping[str, ContentObjectRef]
    under: Committed | None = None

    def attempt_ref(self, attempt: str) -> ContentObjectRef | None:
        if (ref := self.refs.get(attempt)) is not None or self.under is None:
            return ref
        return self.under.attempt_ref(attempt)


class CommittedResults:
    """The results a Store commits, each ref read when first asked for and then kept: one view of the Store.

    Constructing one reads nothing."""

    def __init__(self, store: ImmutableArtifactBlobProvider) -> None:
        self.store = store
        self._runs: dict[str, StoreClosureRef | None] = {}
        self._attempts: dict[str, AttemptRef | None] = {}
        self._listed: tuple[str, ...] | None = None

    def forget(self) -> None:
        """Read every ref again when next asked: after the caller takes the Store lock, or writes."""
        self._runs.clear()
        self._attempts.clear()
        self._listed = None

    def run(self, request: RequestId) -> StoreClosureRef | None:
        """The request's run ref."""
        if request not in self._runs:
            value = self.store.read_ref(run_ref_name(request))
            self._runs[request] = None if value is None else read_store_closure_ref(value)
        return self._runs[request]

    def authored_ref(self, request: RequestId) -> ContentObjectRef | None:
        """The request's current receipt, published or admitted here; nothing for one an import wrote."""
        run = self.run(request)
        if run is None or run.imported:
            return None
        return run_receipt(run).receipt

    def attempt(self, attempt: str) -> AttemptRef | None:
        if attempt not in self._attempts:
            value = self.store.read_ref(attempt_ref_name(attempt))
            self._attempts[attempt] = None if value is None else read_attempt_ref(value)
        return self._attempts[attempt]

    def attempt_ref(self, attempt: str) -> ContentObjectRef | None:
        """The attempt's newest receipt."""
        found = self.attempt(attempt)
        return None if found is None else found.receipt

    def accepted(self, attempt: str) -> datetime | None:
        """When the attempt's result was first accepted here."""
        found = self.attempt(attempt)
        return None if found is None else found.accepted

    def attempts(self) -> tuple[str, ...]:
        """Every attempt with an attempt ref, listed once."""
        if self._listed is None:
            try:
                names = os.listdir(self.store.root / "refs" / ATTEMPT_REFS)
            except FileNotFoundError:
                names = []
            self._listed = tuple(sorted(name for name in names if not name.startswith(".")))
        return self._listed

    def attempt_refs(self) -> dict[str, ContentObjectRef]:
        """Every attempt with its newest receipt: a whole-Store operation."""
        return {attempt: ref for attempt in self.attempts() if (ref := self.attempt_ref(attempt)) is not None}
