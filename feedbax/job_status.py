"""A Host job row as Studio reads it: its status and reason, and whether a succeeded row's result is intact in the
Store its record names. The job service and the Service's Activity read both read rows this way; this module imports
no registry, planner or project folder, so the Service reads the Activity without them."""

from __future__ import annotations

import os
from collections.abc import Callable
from hashlib import sha256
from pathlib import Path
from typing import Any

from feedbax._secure_fs import SecurePathRigor, directory_chain, open_existing_file, recheck_directory_chain
from feedbax.contracts import outputs
from feedbax.contracts.artifact_custody import ArtifactBlobCustodyError
from pydantic import TypeAdapter

from feedbax.contracts.jobs import JobFailure, JobReceipt, JobStatus, failure_text
from feedbax.contracts.manifest import (
    TrainingRunManifest,
    canonical_manifest_path,
    load_manifest_bytes,
    training_run_manifest_id,
)
from feedbax.contracts.refusal import ObjectInTrash, Refused
from feedbax.feeds import Cursor
from feedbax.host.protocol import HostCursor
from feedbax.persistence.outputs import Updates, checkpoint_read, launch_checkpoint, series_gaps
from feedbax.persistence.store_format import StoreFormatError
from feedbax.result_accounts import ResultNotKnown, ResultRemoved, ResultView, Unread


_FAILURE: TypeAdapter[JobFailure] = TypeAdapter(JobFailure)


def host_cursor(cursor: HostCursor) -> Cursor:
    return Cursor(cursor["instance"], cursor["position"])


def wire_cursor(cursor: Cursor | None) -> HostCursor | None:
    return None if cursor is None else {"instance": cursor.instance, "position": cursor.position}


def host_absent(error: Refused) -> bool:
    """Whether ``error`` refused a call because no Host was running to answer it."""
    return isinstance(error.__cause__, (FileNotFoundError, ConnectionRefusedError))


def is_light_request(request: str) -> bool:
    return request.partition(":")[0] in outputs.light_kinds()


def is_studio_job(row: dict[str, Any]) -> bool:
    return "run_key" in row["data"]


def recorded_view(job: dict[str, Any]) -> ResultView | ResultNotKnown:
    """A view of the Store a job's record names, opened as a recorded path: recording no damage."""
    try:
        return ResultView(Path(job["data"]["manifest_root"]), recorded=True)
    except StoreFormatError:
        return ResultNotKnown(_OTHER_FORMAT)
    except (OSError, ArtifactBlobCustodyError):
        return ResultNotKnown(_UNREADABLE_STORE)


_OTHER_FORMAT = "The Store is in a format this release does not read."


_UNREADABLE_STORE = "The Store cannot be read."


def recorded_result[T](
    view: ResultView | ResultNotKnown, job: dict[str, Any], read: Callable[[ResultView, dict], T],
) -> T | ResultNotKnown:
    """``read`` of ``job`` in a recorded Store's view, or why that Store's result is not known; another Store's rows
    are not affected."""
    if isinstance(view, ResultNotKnown):
        return view
    try:
        return read(view, job)
    except StoreFormatError:
        return ResultNotKnown(_OTHER_FORMAT)
    except OSError:
        return ResultNotKnown(_UNREADABLE_STORE)


def result_intact(view: ResultView, job: dict[str, Any]) -> bool | ResultRemoved | ObjectInTrash:
    """Whether a succeeded job's result is intact, or how a removal took it or an object of it."""
    found = view.job_standing(job)
    if isinstance(found, (ResultRemoved, ObjectInTrash)):
        return found
    if isinstance(found, str):
        return False
    return (
        not job["request"].startswith("train:") or verified_training_receipt(job, view) is not None
    )


def verified_training_receipt(
    job: dict[str, Any], view: ResultView,
) -> tuple[JobReceipt, tuple[str, ...]] | None:
    """Authenticate the successful manifest the completion of this exact Host attempt names, and name its numeric
    summary metrics."""
    try:
        receipt = JobReceipt.model_validate(((job.get("outcome") or {}).get("completion") or {}).get("receipt"))
        job_id = job["id"]
        if receipt.manifest_id != training_run_manifest_id(job_id):
            return None
        path = canonical_manifest_path("TrainingRunManifest", receipt.manifest_id, root=view.store.root)

        def names() -> tuple[str, ...]:
            view.store.record(str(path.relative_to(view.store.root)))
            return _read_training_metric_names(path, receipt, job_id)

        return receipt, view.keep(("training manifest", job_id, receipt.manifest_sha256), names)
    except (OSError, ValueError):
        return None


def _read_training_metric_names(path: Path, receipt: JobReceipt, job_id: str) -> tuple[str, ...]:
    with directory_chain(
        path.parent, create=False, error_factory=ValueError, context="training receipt"
    ) as directories:
        descriptor, _ = open_existing_file(
            path.name, dir_fd=directories[-1][1],
            rigor=SecurePathRigor.REGULAR_FILE_IDENTITY,
            error_factory=ValueError, context="training receipt",
        )
        with os.fdopen(descriptor, "rb") as stream:
            raw = stream.read()
        recheck_directory_chain(directories, error_factory=ValueError, context="training receipt")
    if sha256(raw).hexdigest() != receipt.manifest_sha256 or not raw.lstrip().startswith(b"{"):
        raise ValueError("The training manifest has changed.")
    manifest = load_manifest_bytes(raw)
    if (
        not isinstance(manifest, TrainingRunManifest)
        or (manifest.id, manifest.job_id, manifest.status) != (receipt.manifest_id, job_id, "completed")
    ):
        raise ValueError("The training manifest belongs to a different attempt.")
    return tuple(sorted(
        name for name, value in manifest.summary_metrics.items() if type(value) in (int, float)
    ))


_RAN_PHASES = frozenset({"running", "finalizing"})
"""The phases of an attempt that has started its work; before them a running attempt is starting."""


def job_phase(job: dict[str, Any]) -> str | None:
    return (job.get("phase") or {}).get("phase")


def unread_status(failure: ResultRemoved | ResultNotKnown | Unread) -> tuple[JobStatus, str | None]:
    """The status and reason of an attempt whose result cannot be read: removed, when a retirement removed it or the
    trash holds an object of it, which a restore puts back; not known, when its Store was not read; else corrupt, for
    ``failure``'s reason."""
    if isinstance(failure, str):
        return JobStatus.CORRUPT, failure
    if isinstance(failure, ResultNotKnown):
        return JobStatus.NOT_KNOWN, failure.reason
    return JobStatus.REMOVED, None


def job_status(
    job: dict[str, Any], *, result: bool | ResultRemoved | ResultNotKnown | Unread,
) -> tuple[JobStatus, str | None]:
    """A job's status and reason; ``result`` says whether a succeeded job's result is intact, or how a retirement
    removed it, which removal holds an object of it, or why it cannot be read."""
    state = job["state"]
    outcome = job.get("outcome") or {}
    reason = outcome.get("reason") or (
        failure_text(_FAILURE.validate_python(outcome["error"])) if outcome.get("error") else None
    )
    kind = job["request"].partition(":")[0]
    evaluate = kind == "evaluate"
    if state == "succeeded" and result is not True:
        label = {"train": "training", "evaluate": "evaluation"}.get(kind, kind)
        return unread_status(f"The {label} receipt is missing or has changed." if result is False else result)
    if state == "assigned" or (state == "running" and job_phase(job) not in _RAN_PHASES):
        return JobStatus.STARTING, reason
    if state == "queued":
        if is_light_request(job["request"]):
            waiting = any(not edge["satisfied"] for edge in job["edges"])
            return JobStatus.QUEUED, "Waiting for producer results." if waiting else "Waiting for a light worker slot."
        if evaluate and any(
            edge.get("authenticated_completion") and not edge["satisfied"] for edge in job["edges"]
        ):
            launch = job.get("launch") or {}
            selector = ((launch.get("payload") or {}).get("canonical_request") or {}).get("checkpoint")
            if selector and selector.get("kind") == "best_rank":
                return JobStatus.QUEUED, "Waiting for all Best candidate Train results."
            reader = launch_checkpoint(job["request"], launch.get("payload") or {})
            if reader is not None and series_gaps(reader[1]):
                read = checkpoint_read(reader[1])
                assert read is not None and isinstance(read.items, Updates)
                updates = ", ".join(map(str, read.items.updates))
                return JobStatus.QUEUED, f"Waiting for Train checkpoint selection (requested updates {updates})."
            return JobStatus.QUEUED, "Waiting for the Train checkpoint."
        return JobStatus.QUEUED, "Waiting for an evaluation slot." if evaluate else "Waiting for a training slot."
    return JobStatus(state), reason
