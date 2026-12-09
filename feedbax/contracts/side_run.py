"""Side runs: a run of one row of a step with changes stated at launch, recorded in the Store beside the step's runs.

A side run's record is an immutable Store object named by the ref ``side-runs/<project scope>/<record id>``. Its result
is an ordinary request, job and receipt; nothing in them names the side run.
"""

from __future__ import annotations

from hashlib import sha256
from typing import Annotated, Literal

from pydantic import ConfigDict, Field, TypeAdapter, ValidationError

from feedbax.contracts.base import StrictModel
from feedbax.contracts.canonical_json import canonical_json_v2_bytes
from feedbax.contracts.jobs import JobProgress, JobStatus, StudioJobSubmission, StudioSavedTrainKey, Token
from feedbax.contracts.project import Sha256
from feedbax.contracts.project_inputs import ProjectName
from feedbax.contracts.project_sweep import PatchValue, SweepTarget
from feedbax.contracts.request_refs import RequestId

SIDE_RUN_SCHEMA = "feedbax.side_run.v1"
SIDE_RUN_REFS = "side-runs"

type SideRunPatches = dict[str, PatchValue]
"""Patch paths, as a sweep value writes them, to their changes."""

_PATHS = TypeAdapter(SweepTarget)


def path_problem(path: str) -> str | None:
    """Why ``path`` is not a patch path, if it is not."""
    try:
        _PATHS.validate_python(path)
    except ValidationError as error:
        return "; ".join(item["msg"] for item in error.errors())
    return None


class SideRunRecord(StrictModel):
    """A side run as launched: the row it was launched from and its changes as the author stated them, and the request
    and authored revision the system recorded."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["feedbax.side_run.v1"]
    step: ProjectName
    row: str = Field(min_length=1)
    patches: SideRunPatches = Field(min_length=1)
    note: Annotated[str, Field(min_length=1)] | None = None
    request_id: RequestId
    revision: Sha256

    def stored(self) -> bytes:
        """The record's bytes: a value equal to its default is not written."""
        return canonical_json_v2_bytes(self.model_dump(mode="json", exclude_defaults=True))

    @property
    def id(self) -> str:
        """The record's identity, which its note is not part of."""
        return sha256(self.model_copy(update={"note": None}).stored()).hexdigest()


def side_run_scope(project_id: str) -> str:
    """The ref directory of a project's side runs, since a Store can serve several projects."""
    return f"{SIDE_RUN_REFS}/{sha256(project_id.encode()).hexdigest()}"


def side_run_address(step: str, record: str) -> str:
    """The run key of a side run's attempts, which no row of any variant has (``~`` is in no variant or row id)."""
    from feedbax.host.plan_history import plan_run_key

    return plan_run_key("~", step, f"~{record}")


class StudioSideRunLaunch(StrictModel):
    revision: Sha256
    run: StudioSavedTrainKey
    patches: SideRunPatches = Field(min_length=1)
    note: Annotated[str, Field(min_length=1)] | None = Field(default=None, exclude_if=lambda value: value is None)
    token: Token
    until: int | None = Field(default=None, ge=1, exclude_if=lambda value: value is None)
    start_trains: list[StudioSavedTrainKey] = Field(default_factory=list)


class StudioSideRunRerun(StrictModel):
    token: Token
    until: int | None = Field(default=None, ge=1, exclude_if=lambda value: value is None)
    start_trains: list[StudioSavedTrainKey] = Field(default_factory=list)


class StudioSideRun(StrictModel):
    id: Sha256
    step: ProjectName
    row: str
    patches: SideRunPatches
    note: str | None = Field(default=None, exclude_if=lambda value: value is None)
    request_id: RequestId
    revision: Sha256
    run_key: str
    """The address of its attempts in the activity."""
    status: JobStatus
    job_id: str | None = Field(default=None, exclude_if=lambda value: value is None)
    progress: JobProgress | None = Field(default=None, exclude_if=lambda value: value is None)


class StudioSideRuns(StrictModel):
    side_runs: list[StudioSideRun]


class StudioSideRunLaunched(StrictModel):
    id: Sha256
    record: SideRunRecord
    submission: StudioJobSubmission


class StudioSideRunPromoted(StrictModel):
    revision: Sha256
    run: StudioSavedTrainKey
    """The copy of the run that Promote made."""
    kept: bool
    """The side run is still listed: the step changed since its launch, so the copy has another request."""


class StudioSideRunRefusal(StrictModel):
    code: Literal[
        "unknown_run", "ambiguous_run", "side_run_kind", "side_run_path", "side_run_is_a_row", "step_changed",
        "side_run_live", "unknown_side_run",
    ]
    path: str
    detail: str
