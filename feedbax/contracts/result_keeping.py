"""Keep Result, Stop Keeping Result and Recompute Result: whether the Store keeps an Analyze node's output or an
Evaluate's output, and making an output it did not keep again for a viewer."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from feedbax.contracts.base import StrictModel
from feedbax.contracts.jobs import StudioJobSubmission, StudioSavedTrainKey, Token
from feedbax.contracts.project import Sha256
from feedbax.contracts.project_inputs import NonemptyText, ProjectName
from feedbax.contracts.request_refs import Name, RequestId
from feedbax.contracts.studio_project import CreateNamedDocument, StudioProjectFilePatch


class StudioResultKeepRequest(StrictModel):
    """Set whether the Store keeps ``element`` of ``step``: an Analyze step's operation, or an Evaluate step's output
    by name or by a name prefix ending in ``/``; with no element, the step's outputs that set nothing of their own."""

    revision: Sha256
    step: ProjectName
    element: Name | None = None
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
    outputs of the current results of ``steps`` that the saved project marks not kept, of ``element`` when given."""

    command: Literal["stopKeepingResult", "removeKeptResult"]
    steps: list[ProjectName] = Field(min_length=1)
    """The step it was invoked on, then the steps the edit reached."""
    element: Name | None = None
    """An Analyze step's operation, or an Evaluate step's output by name or by a name prefix ending in ``/``."""
    plan: Sha256 | None = None
    """The results the edit named; refused when they changed since."""


class StudioKeptRemoved(StrictModel):
    """What a release removed: its retirement record, with how many kept results and their bytes; no record when
    there was none to remove."""

    record: Sha256 | None = Field(default=None, exclude_if=lambda value: value is None)
    count: int = Field(ge=0)
    size_bytes: int = Field(ge=0)


class StudioResultKeepHeldRequest(StrictModel):
    """Give the Store each output the Host holds that the saved project marks kept, of ``element`` of ``steps`` or of
    every output of the steps when there is no element: the addressed step and the steps its edit reached."""

    steps: list[ProjectName]
    element: Name | None = None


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
    """Make the outputs of ``request_ids``, nodes of the run ``key`` or the Evaluate run ``key`` itself, again and hold
    them for a viewer; for an Evaluate, the outputs its Scene and replay read; for a figure, the outputs its Mean reads,
    which it runs again to make. A request other than a figure's whose outputs are held or kept is not run."""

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


class StudioMarkedNotKeptOutput(StrictModel):
    """A kept output now marked not kept, with the bytes the result keeps of it."""

    name: Name
    size_bytes: int = Field(ge=0)


class StudioMarkedNotKeptResult(StrictModel):
    """A result the Store keeps with outputs now marked not kept."""

    address: str
    request_id: RequestId
    outputs: list[StudioMarkedNotKeptOutput] = Field(min_length=1)
    size_bytes: int = Field(ge=0)


class StudioMarkedNotKept(StrictModel):
    results: list[StudioMarkedNotKeptResult]


class StudioResultOutput(StrictModel):
    """One output of a result: what the receipt records of it, whether the Store keeps it, and the steps that read it."""

    role: Name
    name: Name
    size_bytes: int = Field(ge=0)
    """The bytes the receipt records."""
    custody: Literal["kept", "not_kept", "held"]
    """``held`` is an output the Store does not keep that the Host holds now."""
    read_by: list[ProjectName]
    """The steps that read it."""


class StudioPlannedOutputsRequest(StrictModel):
    """The outputs an Evaluate step's runs can make, at ``revision``."""

    revision: Sha256
    variant: ProjectName
    step: ProjectName


class StudioPlannedOutput(StrictModel):
    """One output an Evaluate step's runs can make, as Plan expects it before they run."""

    name: Name
    label: NonemptyText | None = Field(default=None, exclude_if=lambda value: value is None)
    """Plan's label for the output; none for ``summary``, the runs' totals, which is always kept."""
    size_bytes: int = Field(ge=0)
    """The bytes the step's runs make of it together."""
    kept: bool
    """Whether the Store keeps it, under the step's ``keep`` and ``keep_outputs``."""


class StudioPlannedOutputs(StrictModel):
    outputs: list[StudioPlannedOutput]
    """``summary`` first, then each output in the order a run records them."""


class StudioRunOutputsRequest(StrictModel):
    """The outputs of the current result of run ``key``."""

    key: StudioSavedTrainKey


class StudioRunOutputs(StrictModel):
    """The outputs of one result; none when the result has not been made."""

    request_id: RequestId
    outputs: list[StudioResultOutput]


class StudioResultOutputs(StudioRunOutputs):
    address: str


class StudioResultOutputList(StrictModel):
    results: list[StudioResultOutputs]
