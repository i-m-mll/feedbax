"""Keep Result, Stop Keeping Result and Recompute Result: whether the Store keeps an Analyze node's output, and making
an output it did not keep again for a viewer."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from feedbax.contracts.base import StrictModel
from feedbax.contracts.dataset import DatasetDescriptor
from feedbax.contracts.jobs import StudioJobSubmission, StudioSavedTrainKey, Token
from feedbax.contracts.project import Sha256
from feedbax.contracts.project_inputs import ProjectName
from feedbax.contracts.request_refs import RequestId
from feedbax.contracts.studio_project import CreateNamedDocument, StudioProjectFilePatch


class StudioResultKeepRequest(StrictModel):
    """Set whether the Store keeps the output of the operation ``element`` of the Analyze step ``step``, or, with no
    element, of the step's operations that do not set their own."""

    revision: Sha256
    step: ProjectName
    element: ProjectName | None = None
    keep: bool
    chosen_steps: list[ProjectName] = Field(default_factory=list)
    """The steps an edit of the element's Analysis document is for; none means every step that reads it."""


class StudioKeptResults(StrictModel):
    """The current results the Store keeps of the nodes Stop Keeping Result marks, which Remove Kept Results
    releases."""

    plan: Sha256
    """Names the results with their receipts; a release refuses when they changed since."""
    count: int = Field(ge=1)
    size_bytes: int = Field(ge=0)


class StudioResultKeepEdit(StrictModel):
    """The edit that sets ``keep``, to be saved as one change; empty when the project already has the setting."""

    files: list[StudioProjectFilePatch] = Field(default_factory=list)
    created: list[CreateNamedDocument] = Field(default_factory=list)
    reached: list[ProjectName] = Field(default_factory=list)
    """The steps whose setting the edit changes: every step that reads an edited shared Analysis document."""
    kept: StudioKeptResults | None = Field(default=None, exclude_if=lambda value: value is None)
    """For Stop Keeping Result, the kept results of the nodes it marks, when there are any."""


class StudioRemoveKeptRequest(StrictModel):
    """Remove Kept Result, or the first choice Stop Keeping Result offers once its mark is saved: release the kept
    outputs of the current results of the nodes the saved project marks not kept, of ``element`` of ``steps`` or of
    the steps' operations when there is no element."""

    command: Literal["stopKeepingResult", "removeKeptResult"]
    steps: list[ProjectName] = Field(min_length=1)
    """The step it was invoked on, then the steps the edit reached."""
    element: ProjectName | None = None
    plan: Sha256 | None = None
    """The results the edit named; refused when they changed since."""


class StudioKeptRemoved(StrictModel):
    """What a release removed: its retirement record, with how many kept results and their bytes; no record when
    there was none to remove."""

    record: Sha256 | None = Field(default=None, exclude_if=lambda value: value is None)
    count: int = Field(ge=0)
    size_bytes: int = Field(ge=0)


class StudioResultKeepHeldRequest(StrictModel):
    """Give the Store each output the Host holds of the kept requests of ``element`` of ``steps``, or of the steps'
    operations when there is no element: the addressed step and the steps its edit reached."""

    steps: list[ProjectName]
    element: ProjectName | None = None


class StudioResultsKept(StrictModel):
    """The requests whose outputs the Store now keeps, each with a kept receipt."""

    kept: list[RequestId]


class StudioResultKeepSaved(StrictModel):
    """What Keep Result or Stop Keeping Result saved: the steps whose setting changed, which are every step that reads
    a shared Analysis document, and the requests whose outputs the Store now keeps."""

    reached: list[ProjectName]
    kept: list[RequestId]
    left: StudioKeptResults | None = Field(default=None, exclude_if=lambda value: value is None)
    """For Stop Keeping Result, the kept results of the nodes it marked, left in the Store."""
    removed: list[StudioKeptRemoved] = Field(default_factory=list, exclude_if=lambda value: not value)
    """For Stop Keeping Result with ``--remove-kept``, what it released: one record for each address."""


class StudioResultRecomputeRequest(StrictModel):
    """Make the outputs of ``request_ids``, nodes of the run ``key``, again and hold them for a viewer. A request
    whose output is held or kept is not run."""

    revision: Sha256
    token: Token
    key: StudioSavedTrainKey
    request_ids: list[RequestId] = Field(min_length=1)


class StudioResultRecomputed(StrictModel):
    """The submissions that make the outputs again, one for each run; none when every output was already held or
    kept."""

    submissions: list[StudioJobSubmission] = Field(default_factory=list)


class StudioResultHoldRequest(StrictModel):
    """Place or renew a viewer's hold on the outputs of ``request_ids``; a window showing their values renews it each
    minute."""

    request_ids: list[RequestId] = Field(min_length=1)


type ResultKeepingRefusalCode = Literal["unknown_result", "not_an_operation", "read_by_heavy_step", "release_refused"]


class StudioResultKeepingRefusal(StrictModel):
    """Why a keep setting cannot be changed, stated on ``path``."""

    code: ResultKeepingRefusalCode
    path: str
    """The node or step refused."""
    detail: str
    reader: ProjectName | None = Field(default=None, exclude_if=lambda value: value is None)
    """For ``read_by_heavy_step``, the Train or Evaluate step that reads the output."""


class StudioResultNotKept(StrictModel):
    """A values read of an output the Store did not keep and the Host no longer holds: its shape remains."""

    code: Literal["not_kept"] = "not_kept"
    descriptor: DatasetDescriptor


class StudioMarkedNotKeptResult(StrictModel):
    """A result the Store keeps whose node is now marked not kept."""

    address: str
    request_id: RequestId
    size_bytes: int = Field(ge=0)


class StudioMarkedNotKept(StrictModel):
    results: list[StudioMarkedNotKeptResult]
