"""What a Host job that may still run names in its Store."""

from __future__ import annotations

from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.contracts.base import StrictModel
from feedbax.contracts.effective_success import CheckpointPublicationSource, RequestObject


class JobBinding(StrictModel):
    """One job that may still run, with what its launch and its edges name in the job's Store.

    ``requests`` are request objects with their factored documents; the reader expands each to the content inputs
    inside it. ``receipts`` hold what a receipt holds. ``publications`` are the checkpoints the job reads a Model from,
    each of which holds its model tree. ``reads`` are the requests whose outputs the job reads."""

    job: str
    request: str
    state: str
    label: str | None = None
    reads: tuple[str, ...] = ()
    requests: tuple[RequestObject, ...] = ()
    objects: tuple[ContentObjectRef, ...] = ()
    receipts: tuple[ContentObjectRef, ...] = ()
    publications: tuple[CheckpointPublicationSource, ...] = ()

    @property
    def name(self) -> str:
        """The job's label, else its id."""
        return self.label or self.job
