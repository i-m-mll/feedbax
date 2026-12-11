"""Exact checkpoint publications and lineage bindings for the local Host."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath

from feedbax.checkpoint_coordinates import cadence_coordinates, finite_coordinates
from feedbax.contracts.effective_success import (
    RequestObject, exact_model_checkpoint_input,
)
from feedbax.contracts.request_refs import RequestId, UpdateSeriesMember
from feedbax.persistence.completion import CompletionFileError, completion_checkpoint, verify_completion_files
from feedbax.persistence.stored_request import read_stored_request


@dataclass(frozen=True)
class CheckpointSelection:
    coordinates: tuple[int, ...]
    requires_catalog: bool
    allows_gaps: bool = False
    role: str = "subject"
    producer_request: RequestId | None = None


def requested_checkpoint_selection(request: str, launch: dict) -> CheckpointSelection | None:
    """Read the coordinate demand from the canonical input binding."""
    payload = launch["payload"]
    if request.startswith("analyze:") and "request" in payload:
        from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider

        reference = RequestObject.model_validate(payload["request"])
        if reference.id != request:
            raise ValueError("Analyze checkpoint request differs from its admitted request")
        store = ImmutableArtifactBlobProvider(Path(payload["manifest_root"]))
        exact = exact_model_checkpoint_input(read_stored_request(store, reference))
        if exact is not None:
            role, _, model = exact
            series = isinstance(model.select, UpdateSeriesMember)
            updates = model.select.updates if isinstance(model.select, UpdateSeriesMember) else (model.select.batch,)
            return CheckpointSelection(
                finite_coordinates(updates), False, allows_gaps=series,
                role=role, producer_request=model.request_id,
            )
        return None
    if request.startswith("evaluate:"):
        binding = payload.get("canonical_request") or {}
        selector = (binding.get("checkpoint") or {}).get("select")
        if not isinstance(selector, dict):
            return None
        if selector.get("kind") == "batch":
            return CheckpointSelection(finite_coordinates((selector["batch"],)), requires_catalog=False)
        if selector.get("kind") == "update_series":
            return CheckpointSelection(finite_coordinates(selector["updates"]), False, allows_gaps=True)
        if selector.get("kind") == "batch_set":
            coordinates = finite_coordinates(selector["batches"])
            if (cadence := selector.get("cadence")) is not None and coordinates != cadence_coordinates(
                cadence["every_k"], cadence["through"],
            ):
                raise ValueError("checkpoint batches differ from the bounded cadence")
            return CheckpointSelection(coordinates, requires_catalog=True)
    return None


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
