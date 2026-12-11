"""Exact checkpoint publications and lineage bindings for the local Host."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath

from feedbax.contracts.request_refs import BatchSetMember, ProductRef, RequestId
from feedbax.persistence.completion import CompletionFileError, completion_checkpoint, verify_completion_files
from feedbax.persistence.outputs import Updates, checkpoint_read, series_gaps


@dataclass(frozen=True)
class CheckpointSelection:
    """What the walk of one attempt's lineage selects: the updates a reader reads, whether a Train must have
    catalogued them, and whether an update not saved is a gap."""

    coordinates: tuple[int, ...]
    requires_catalog: bool
    allows_gaps: bool = False
    role: str = "subject"
    producer_request: RequestId | None = None

    @staticmethod
    def of(reference: object, role: str = "subject") -> CheckpointSelection | None:
        """The selection of a reader's reference to a Train's updates, from its read; None for any other reference."""
        read = checkpoint_read(reference)
        if read is None or not isinstance(read.items, Updates):
            return None
        assert isinstance(reference, ProductRef)
        return CheckpointSelection(
            read.items.updates, isinstance(reference.select, BatchSetMember), series_gaps(reference),
            role=role, producer_request=read.producer,
        )


def selector_sha256(anchor: str, coordinates: Sequence[int]) -> str:
    return sha256(
        json.dumps([anchor, list(coordinates)], separators=(",", ":")).encode()
    ).hexdigest()


def verify_selected_publication(
    publication: dict,
    *,
    attempt: str,
    request: str,
    root: Path,
    binding_sha256: str,
) -> dict:
    try:
        product = publication["checkpoint_product"]
        pointer = completion_checkpoint(root, product["checkpoint"]).pointer
        update = pointer.completed_updates
        if (
            publication["key"] != f"checkpoint:{update}"
            or pointer.run_id != attempt
            or pointer.completed_updates != update
            or product["producer_job_id"] != attempt
            or product["request_id"] != request
            or product["binding_sha256"] != binding_sha256
        ):
            raise CompletionFileError(
                "Publication differs from the exact admitted checkpoint subject."
            )
        files = {item["path"]: item["sha256"] for item in product["files"]}
        relative = PurePosixPath("checkpoints") / attempt
        if (
            files.get(str(relative / "binding.json")) != binding_sha256
            or files.get(str(relative / pointer.manifest_relative_path))
            != pointer.manifest_sha256
        ):
            raise CompletionFileError("Publication lacks its exact binding or transaction bytes.")
        verify_completion_files(root, product, checkpoint_model=True)
        return product
    except (KeyError, TypeError, ValueError) as error:
        raise CompletionFileError(f"Invalid selected checkpoint publication: {error}") from error
