"""Studio reads and edits the shared authored project on disk."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import AfterValidator, AwareDatetime, Field, FiniteFloat, JsonValue, model_validator

from feedbax.contracts.base import StrictModel
from feedbax.contracts.jobs import StudioCursor
from feedbax.contracts.refusal import AnyRefusal, Refusal
from feedbax.contracts.project import Document, Project, Sha256, Step, StepKind
from feedbax.contracts.project import OrderProjectValue as OrderProjectValue
from feedbax.contracts.project import ProjectValueEdit as ProjectValueEdit
from feedbax.contracts.project import RemoveProjectValue as RemoveProjectValue
from feedbax.contracts.project import SetProjectValue as SetProjectValue
from feedbax.contracts.project_inputs import NonemptyText, ProjectName
from feedbax.contracts.project_io import ProjectConfiguration
from feedbax.contracts.project_sweep import Sweep
from feedbax.contracts.report_document import ReportCompleteness


class PresentationPosition(StrictModel):
    x: FiniteFloat
    y: FiniteFloat


class PresentationCamera(PresentationPosition):
    zoom: Annotated[FiniteFloat, Field(gt=0)]


class DocumentPresentation(StrictModel):
    positions: dict[str, PresentationPosition] = Field(default_factory=dict)
    camera: PresentationCamera | None = None
    flipped: dict[str, bool] = Field(default_factory=dict)
    collapsed: dict[str, bool] = Field(default_factory=dict)
    waypoints: dict[str, list[PresentationPosition]] = Field(default_factory=dict)


class StepPresentation(StrictModel):
    sweep_order: list[ProjectName] = Field(default_factory=list)
    model_positions: dict[ProjectName, dict[str, PresentationPosition]] = Field(default_factory=dict)


def _one_entry_per_group(groups: list[GroupPresentation]) -> list[GroupPresentation]:
    names = [group.name for group in groups]
    if len(set(names)) != len(names):
        raise ValueError("a group is listed once among its siblings")
    return groups


class GroupPresentation(StrictModel):
    """How the map shows one group of steps, named by its label among its siblings, and its child groups."""

    name: NonemptyText
    collapsed: Literal[True] | None = Field(default=None, exclude_if=lambda value: value is None)
    hidden: Literal[True] | None = Field(default=None, exclude_if=lambda value: value is None)
    groups: Annotated[list[GroupPresentation], AfterValidator(_one_entry_per_group)] = Field(
        default_factory=list, exclude_if=lambda value: not value,
    )
    """The author's order of its child groups, and their state."""


class PresentationDocument(StrictModel):
    documents: dict[ProjectName, DocumentPresentation] = Field(default_factory=dict)
    steps: dict[ProjectName, StepPresentation] = Field(default_factory=dict)
    groups: Annotated[list[GroupPresentation], AfterValidator(_one_entry_per_group)] = Field(default_factory=list)
    """The author's order of the top-level groups, and their state and child groups."""


class StudioProjectRevision(StrictModel):
    project_id: ProjectName
    revision: Sha256
    presentation_revision: Sha256


class StudioProjectPlanChanged(StrictModel):
    """The subscribed folder's saved plan may have changed since its last read."""

    project_id: ProjectName


class AuthoredFileAddress(StrictModel):
    kind: Literal["document", "step", "variant", "presentation", "declaration"]
    id: ProjectName


PRESENTATION_ADDRESS = AuthoredFileAddress(kind="presentation", id="presentation")
DECLARATION_ADDRESS = AuthoredFileAddress(kind="declaration", id="declaration")


class StudioAuthoredFileRevision(StrictModel):
    address: AuthoredFileAddress
    revision: Sha256


class StudioAuthoredDeclaration(StrictModel):
    revision: Sha256
    authored_revision: Sha256


class StudioProjectMemberNames(StrictModel):
    documents: dict[str, str]
    steps: dict[str, str]

    @classmethod
    def from_project(cls, project: Project) -> StudioProjectMemberNames:
        return cls(
            documents={key: document.label for key, document in project.documents.items()},
            steps={key: step.label for key, step in project.steps.items()},
        )


class StudioReportValues(StrictModel):
    completeness: ReportCompleteness


class StudioProjectSnapshot(StudioProjectRevision):
    project: Project
    variant_names: dict[str, StudioProjectMemberNames]
    """Effective names keyed by expanded project variant."""
    presentation: PresentationDocument | None
    presentation_error: Literal["unreadable_presentation"] | None = None
    file_revisions: list[StudioAuthoredFileRevision]
    declaration: StudioAuthoredDeclaration | None = None
    settings: dict[str, JsonValue] = Field(default_factory=dict)
    default_keep_superseded_days: int | None = Field(default=None, ge=0)
    composed: dict[str, JsonValue] = Field(default_factory=dict)
    """The composed payload of each based document whose base chain composes."""
    report_values: dict[ProjectName, StudioReportValues]
    """Effective completeness of each readable Report at this revision."""
    problems: dict[ProjectName, list[AnyRefusal]] = Field(default_factory=dict)
    """By document, the Problems its composition raised, each placed where it is about."""


class StudioProjectDocumentsChanged(StrictModel):
    """Authored files of a followed folder changed: its saved revision moved from ``before`` to ``revision``."""

    project_id: ProjectName
    before: Sha256
    revision: Sha256
    presentation_revision: Sha256
    files: list[AuthoredFileAddress] = Field(min_length=1)


class StudioProjectReadAgain(StrictModel):
    """A followed folder became unreadable, or readable again: its window reads the project again."""

    project_id: ProjectName


class StudioProjectMembersRead(StrictModel):
    """The members of ``files`` at ``revision``, which a window reads when a change names them."""

    revision: Sha256
    files: list[AuthoredFileAddress] = Field(min_length=1)


class StudioProjectMembers(StudioProjectRevision):
    """The members of the named authored files of one revision, and the values of the documents based on them: what a
    save changed, or what a window reads after a change. A window merges them into the snapshot it holds.

    ``cursor`` is the backend's: the window ignores changes of the stream at or before it."""

    cursor: StudioCursor
    files: list[AuthoredFileAddress]
    """The authored files named: what the save wrote and what changed before it, or what the window asked for."""
    documents: dict[ProjectName, Document | None]
    """Each named document, None when it was removed."""
    steps: dict[ProjectName, Step | None]
    """Each named step, None when it was removed."""
    sweep: Sweep | None
    file_revisions: list[StudioAuthoredFileRevision]
    """The revision of each named file that exists."""
    declaration: StudioAuthoredDeclaration
    settings: dict[str, JsonValue]
    name: ProjectName | None = None
    """The project's name, when the declaration is among the files named; None otherwise."""
    recomposed: list[ProjectName]
    """The documents whose composed payload, report values and problems this states: the named documents and the
    documents based on them."""
    composed: dict[str, JsonValue]
    report_values: dict[ProjectName, StudioReportValues]
    problems: dict[ProjectName, list[AnyRefusal]]
    """By recomposed document, the Problems its composition raised; a recomposed document absent here raised none."""
    variant_names: dict[str, StudioProjectMemberNames]
    """The names of the named documents and steps in each variant; of every member when the sweep was named."""
    presentation: PresentationDocument | None = None
    """The presentation when it was named and can be read; None otherwise."""
    presentation_error: Literal["unreadable_presentation"] | None = None


class StudioProjectFilePatch(StrictModel):
    address: AuthoredFileAddress
    patches: list[ProjectValueEdit] = Field(min_length=1)


class StudioProjectPatch(StudioProjectFilePatch):
    revision: Sha256
    presentation_revision: Sha256 | None = None


class StudioProjectPatchBatch(StrictModel):
    revision: Sha256
    presentation_revision: Sha256 | None = None
    files: list[StudioProjectFilePatch]
    created: list[CreateNamedDocument] = Field(default_factory=list)
    """Documents created in the same transaction as the file patches."""

    @model_validator(mode="after")
    def _writes(self) -> "StudioProjectPatchBatch":
        if not self.files and not self.created:
            raise ValueError("A batch creates a document or patches a file")
        return self


class ReplayFileAddress(StrictModel):
    kind: Literal["document", "step", "variant"]
    id: ProjectName


class ReplayDeclarationAddress(StrictModel):
    kind: Literal["declaration"]
    id: Literal["declaration"]


class StudioAuthoredFileRead(StrictModel):
    """The exact revision of an authored file to read."""

    address: ReplayFileAddress | ReplayDeclarationAddress
    revision: Sha256


class StudioAuthoredFilesRead(StrictModel):
    files: list[StudioAuthoredFileRead] = Field(min_length=1)


class StudioAuthoredFile(StudioAuthoredFileRead):
    data: str
    """Base64 of the authored bytes whose digest is `revision`."""


class StudioAuthoredFiles(StrictModel):
    files: list[StudioAuthoredFile] = Field(min_length=1)


class FileRevisionUnavailable(
    Refusal, code="file_revision_unavailable", text="A revision of a project file is no longer held.",
):
    """The Service no longer holds one or more requested authored file revisions."""

    addresses: tuple[ReplayFileAddress | ReplayDeclarationAddress, ...]


class StudioReplayFile(StrictModel):
    address: ReplayFileAddress | ReplayDeclarationAddress
    before: Sha256 | None
    after: str | None


class StudioReplayPresentation(StrictModel):
    before: Sha256
    after: PresentationDocument


class StudioProjectReplay(StrictModel):
    revision: Sha256
    files: list[StudioReplayFile] = Field(min_length=1)
    presentation: StudioReplayPresentation | None = None


class StudioPresentationWrite(StrictModel):
    revision: Sha256
    presentation: PresentationDocument


class StudioProjectDocument(StrictModel):
    configuration: ProjectConfiguration
    snapshot: StudioProjectSnapshot


class StudioProjectOpened(StudioProjectDocument):
    """A window's read of its project, with the backend's cursor taken before the read: its stream opens there."""

    cursor: StudioCursor


class StudioProjectListEntry(StrictModel):
    project_id: ProjectName
    name: ProjectName
    folder: str
    modified: AwareDatetime
    """When the most recently modified authored project file was saved."""
    step_count: int = Field(ge=0)
    place: Literal["home", "opened"]
    """A home project lies in Studio's data home and can be deleted; an opened one was opened in place and is only
    listed."""
    location: str | None = None
    """The browser-served project window URL, when the launcher assigns its origin."""


class StudioUnreadableProject(StrictModel):
    """A listed project folder whose project cannot be read; opening it states why."""

    project_id: ProjectName
    folder: str
    place: Literal["home", "opened"]
    location: str | None = None
    unreadable: Literal[True]


class StudioProjectList(StrictModel):
    projects: list[StudioProjectListEntry | StudioUnreadableProject]
    open_folder: bool
    """Whether the Service shows the system's folder dialog to open a folder in place."""


class StudioOpenedFolder(StrictModel):
    location: str
    """The absolute URL of the opened folder's project window, which may be served from another origin."""


class StudioProjectNew(StrictModel):
    name: ProjectName
    example: ProjectName | None = None


class StudioProjectExample(StrictModel):
    id: ProjectName
    name: str


class StudioProjectExamples(StrictModel):
    examples: list[StudioProjectExample]


class StudioProjectRename(StrictModel):
    revision: Sha256
    name: ProjectName


type MemberFamily = Literal["documents", "steps"]
type KeyedFamily = Literal["documents", "steps", "elements"]


class RenameMember(StrictModel):
    """Set the label of a document, step, operation or figure; no key, reference, run or request changes.

    An operation or figure is named with its Analysis document, and only it is.
    """

    kind: Literal["rename"]
    family: KeyedFamily
    member: ProjectName
    document: ProjectName | None = Field(default=None, exclude_if=lambda value: value is None)
    label: NonemptyText

    @model_validator(mode="after")
    def _element_document(self) -> RenameMember:
        if (self.family == "elements") != (self.document is not None):
            raise ValueError("an operation or figure is named with its document, and only it")
        return self


class DuplicateMember(StrictModel):
    """Copy a document or step and its presentation under a new name, generated when omitted.

    A document's copy is a root document holding the source's composed content; an Analysis document's copy gives
    its operations and figures keys no other document holds.
    """

    kind: Literal["duplicate"]
    family: MemberFamily
    member: ProjectName
    name: ProjectName | None = None


class DetachMember(StrictModel):
    """Replace a based document by a root document holding its composed content."""

    kind: Literal["detach"]
    member: ProjectName


class SplitCard(StrictModel):
    """Move some of an Analyze card's operations and figures to a new card reading a new Analysis document.

    A wire the cut crosses becomes a card-to-card edge, and no request changes.
    """

    kind: Literal["split"]
    member: ProjectName
    elements: Annotated[list[ProjectName], Field(min_length=1)]


class MergeCards(StrictModel):
    """Join Analyze cards into ``member``, the inverse of Split; card-to-card edges between them become wires."""

    kind: Literal["merge"]
    member: ProjectName
    others: Annotated[list[ProjectName], Field(min_length=1)]


class StudioMemberCommand(StrictModel):
    revision: Sha256
    presentation_revision: Sha256
    command: Annotated[
        RenameMember | DuplicateMember | DetachMember | SplitCard | MergeCards, Field(discriminator="kind"),
    ]


class StudioMemberCommandResult(StrictModel):
    member: ProjectName
    members: StudioProjectMembers
    problems: list[AnyRefusal] = Field(default_factory=list)


class StudioTrainStep(Step):
    kind: Literal["train"]


class StudioSynthesizeStep(Step):
    kind: Literal["synthesize"]


class StudioEvaluateStep(Step):
    kind: Literal["evaluate"]


class StudioAnalyzeStep(Step):
    kind: Literal["analyze"]


class StudioReportStep(Step):
    kind: Literal["report"]


class StudioNewDocumentName(StrictModel):
    kind: Literal["document"]
    schema_id: NonemptyText
    label: NonemptyText | None = None


class StudioNewStepName(StrictModel):
    kind: Literal["step"]
    step: StepKind


class StudioNewElementName(StrictModel):
    kind: Literal["element"]
    document: ProjectName
    family: Literal["operations", "views"]
    label: NonemptyText


class StudioMemberNameRequest(StrictModel):
    revision: Sha256
    member: Annotated[
        StudioNewDocumentName | StudioNewStepName | StudioNewElementName,
        Field(discriminator="kind"),
    ]


class StudioMemberName(StrictModel):
    id: ProjectName
    label: NonemptyText


class CreateNamedDocument(StrictModel):
    kind: Literal["document"]
    id: ProjectName
    document: Document


class CreateNamedStep(StrictModel):
    kind: Literal["step"]
    id: ProjectName
    step: Annotated[
        StudioTrainStep | StudioSynthesizeStep | StudioEvaluateStep | StudioAnalyzeStep | StudioReportStep,
        Field(discriminator="kind"),
    ]


type NamedFileCreation = Annotated[
    CreateNamedDocument | CreateNamedStep, Field(discriminator="kind")
]


class StudioProjectCreateFiles(StrictModel):
    revision: Sha256
    files: list[NamedFileCreation] = Field(min_length=1)
