"""Keep Result, Stop Keeping Result and Recompute Result, and the results the marks would not keep.

Keep Result and Stop Keeping Result edit the project: an Analyze node's setting in its Analysis document, an Evaluate
output's in its step's ``keep_outputs``, a step's on the step. Each value is written only where it differs from the one
it would take. Keep Result then gives the Store each output now marked kept that the Host still holds, with a kept
receipt; an output already released stays released, and the next run keeps it. Stop Keeping Result removes nothing; its
edit names the kept outputs it marks, which Remove Kept Result releases from the Store, output by output, leaving the
result's other outputs as they are. Recompute Result holds a released output for a viewer and makes it again: an
Analyze node's, or the outputs an Evaluate run's Scene and replay read.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from datetime import timedelta
from hashlib import sha256
from pathlib import Path
from typing import Literal

from pydantic import JsonValue

from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.contracts.figure_document import FigureDocument
from feedbax.contracts.jobs import StudioJobSubmission, StudioSubmissionActor
from feedbax.contracts.outputs import EVALUATE_STATES, SUMMARY, Custody, custody, marked_entry
from feedbax.contracts.project import (
    DocumentReference, Project, ProjectValueEdit, RemoveProjectValue, SetProjectValue, Step, member_name, restated_keep,
    step_keep, step_kept_outputs, step_lineage,
)
from feedbax.contracts.project_sources import pointer
from feedbax.contracts.dataset import OutputNotKept
from feedbax.contracts.refusal import (
    NoSuchOutput, NotAnOperation, OutputUnreadable, Place, ProducerHasNoResult, ReadByHeavyStep, Refusal, Refused,
    ReleaseRefused, UnknownAddress, UnknownResult,
)
from feedbax.contracts.request_refs import BestRank, InputMember, ProductRef
from feedbax.contracts.result_keeping import StudioKeptResults, StudioPlannedOutput, StudioResultOutput
from feedbax.contracts.studio_project import AuthoredFileAddress, StudioProjectFilePatch, StudioProjectPatchBatch
from feedbax.contracts.project_resolution import ProjectDiagnostic, compose_document
from feedbax.contracts.stored_regions import StoredRegionResolver
from feedbax.dataset import Dataset
from feedbax.host.held_outputs import HELD_DIRECTORY
from feedbax.jobs import JobService, run_label
from feedbax.job_status import host_absent
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.dataset import dataset_member, open_stored_dataset
from feedbax.persistence.effective_success import SuccessView
from feedbax.persistence.outputs import HostFacts, read_result
from feedbax.persistence.receipt_summaries import ReceiptSummaries
from feedbax.persistence.retirement import Release, Released, RetirementRecord, kept_outputs
from feedbax.planner.project_plan import (
    HEAVY_READERS, ElementKey, PlannedElement, PlannedRun, ProjectPlan, RunKey, authored_sources, heavy_readers,
)
from feedbax.studio.selection import StoredEdit
from feedbax.web.services.project_folder import ProjectFolderService
from feedbax.web.services.project_plan import ProjectPlanService, admit_run_selection
from feedbax.web.services.analysis_scopes import composed_view, scope_pointer, split_element
from feedbax.web.services.trial_scope import document_write, lit_steps


MARKED_KINDS = frozenset({"analyze", "evaluate"})
"""The kinds of step that mark their outputs kept or not kept."""


@dataclass(frozen=True)
class MarkedNotKept:
    """A current result of an Analyze node or an Evaluate run that keeps outputs now marked not kept."""

    key: ElementKey | RunKey
    request: str
    outputs: Mapping[str, int]
    """Each output marked not kept that the result keeps, by name, with the bytes the result keeps of it."""
    label: str
    """Its step and node or run, as Studio shows them."""
    receipt: str
    """The digest of its current receipt."""

    @property
    def size(self) -> int:
        return sum(self.outputs.values())


@dataclass(frozen=True)
class ResultOutputs:
    """The outputs of the result of one run or element: none when it has not been made."""

    key: RunKey | ElementKey
    request: str
    outputs: tuple[StudioResultOutput, ...]


@dataclass(frozen=True)
class KeptResults:
    """The current results the Store keeps of some nodes marked, or to be marked, not kept: what Remove Kept Result
    releases. ``plan`` names them with their receipts, so a release refuses when the Store changed since."""

    results: tuple[MarkedNotKept, ...]

    @property
    def plan(self) -> str:
        return sha256("\n".join(sorted(
            f"{item.request} {item.receipt} {' '.join(sorted(item.outputs))}" for item in self.results
        )).encode()).hexdigest()

    @property
    def size(self) -> int:
        return sum(item.size for item in self.results)


def released(kept: KeptResults) -> dict[str, Released]:
    """What a release of ``kept`` drops, by request."""
    return {item.request: Released(item.label, frozenset(item.outputs)) for item in kept.results}


def _covers(kept: KeptResults, releases: Iterable[Release]) -> bool:
    """Whether ``releases`` release each of ``kept``'s results from the receipt it names, and no other request."""
    current = {(release.request, release.kept.sha256) for release in releases}
    chosen = {(item.request, item.receipt) for item in kept.results}
    return chosen <= current and {request for request, _ in current} == {request for request, _ in chosen}


@dataclass(frozen=True)
class KeepEdit(StoredEdit):
    """The edit Keep Result or Stop Keeping Result saves, and for Stop Keeping Result the kept results of the nodes it
    marks."""

    kept: KeptResults = KeptResults(())


def kept_results(kept: KeptResults) -> StudioKeptResults | None:
    """The results as an edit names them; None when there are none."""
    if not kept.results:
        return None
    return StudioKeptResults(plan=kept.plan, count=len(kept.results), size_bytes=kept.size)


def _refused(record: type[Refusal], path: str, detail: str) -> Refused:
    """A keep setting that cannot be changed, for a reason stated on ``path``."""
    return Refused(record(detail=detail, at=Place(path=path)))


def subject(project: Project, step: str, element: str | None) -> str:
    """Where a keep command on ``element`` of ``step`` is stated: the step, an Analyze step's operation, or an
    Evaluate step's ``keep_outputs`` entry."""
    if element is None:
        return f"/steps/{step}"
    if project.steps[step].kind == "evaluate":
        return pointer(("steps", step, "keep_outputs", element))
    return f"/steps/{step}/{element}"


type Chosen = Callable[[str], bool]
"""Which outputs of one result, by name, a command acts on."""
type Rule = Callable[[PlannedElement | PlannedRun], Chosen | None]
"""Which outputs of an Analyze node's or an Evaluate run's result a command acts on; None for none."""
type Marks = Mapping[str, Mapping[str, Step]]
"""The steps of each variant, as the marks a command reads set them."""


def _every(_: str) -> bool:
    return True


def _by_marks(marks: Marks, element: str | None, kept: bool) -> Rule:
    """The outputs ``marks`` mark kept, or not kept, under ``element``: every output of an Analyze node so marked, and
    each output of an Evaluate run so marked whose name is ``element`` or under the prefix ``element``."""

    def rule(item: PlannedElement | PlannedRun) -> Chosen | None:
        if isinstance(item, PlannedElement):
            return _every if item.keep == kept and element in (None, item.key.name) else None
        if item.kind != "evaluate":
            return None
        keep, marked = step_kept_outputs(marks[item.key.variant], item.key.step)
        return lambda name: EVALUATE_STATES.kept(name, keep, marked) == kept and (
            element is None or marked_entry(name, {element: kept}) is not None
        )

    return rule


def _steps_of(variants: Mapping[str, Project]) -> Marks:
    return {variant: authored.steps for variant, authored in variants.items()}


def _edited(variants: Mapping[str, Project], changed: Mapping[str, Step]) -> Marks:
    """Each variant's steps with the keep settings of ``changed`` in place of their own."""
    return {
        variant: {**authored.steps, **{
            name: authored.steps[name].model_copy(update={"keep": step.keep, "keep_outputs": step.keep_outputs})
            for name, step in changed.items() if name in authored.steps
        }}
        for variant, authored in variants.items()
    }


def _rule_of(steps: Mapping[str, Step], name: str) -> object:
    """The keep rule step ``name`` reads: its ``keep``, and an Evaluate's ``keep_outputs``, from its base chain."""
    return step_keep(steps, name) if steps[name].kind == "analyze" else step_kept_outputs(steps, name)


def _marks_edit(project: Project, step: str, update: Mapping[str, object]) -> tuple[StoredEdit, dict[str, Step]]:
    """Give step ``step`` the keep settings ``update``, and write each step's ``keep`` and ``keep_outputs`` where they
    then differ from what is stored, none restating what it would take. The edit, whose ``reached`` are the steps
    whose rule changes, and each step it changes."""
    steps = {**project.steps, step: project.steps[step].model_copy(update=dict(update))}
    steps |= restated_keep(steps)
    files, changed = [], {}
    for name, after in steps.items():
        before = project.steps[name]
        patches: list[ProjectValueEdit] = []
        if after.keep != before.keep:
            patches.append(RemoveProjectValue(op="remove", path="/keep") if after.keep is None else SetProjectValue(
                op="replace" if before.keep is not None else "add", path="/keep", value=after.keep,
            ))
        if after.keep_outputs != before.keep_outputs:
            patches.append(
                RemoveProjectValue(op="remove", path="/keep_outputs") if not after.keep_outputs else SetProjectValue(
                    op="replace" if before.keep_outputs else "add", path="/keep_outputs",
                    value=dict[str, JsonValue](after.keep_outputs),
                )
            )
        if patches:
            files.append(StudioProjectFilePatch(address=AuthoredFileAddress(kind="step", id=name), patches=patches))
            changed[name] = after
    reached = frozenset(name for name in project.steps if _rule_of(project.steps, name) != _rule_of(steps, name))
    return StoredEdit(files, reached=reached), changed


@dataclass(frozen=True)
class _Node:
    step: str
    element: str | None


def analysis_document(project: Project, step: str) -> str | None:
    """The Analysis document an Analyze step reads: its own, else that of the step it is based on."""
    lineage = step_lineage(project.steps, step)
    base = project.steps[lineage[-1]].base if lineage else None
    if isinstance(base, DocumentReference):
        return None if base.unresolved or base.pointer else base.document
    return None


def _operations(project: Project, regions: StoredRegionResolver, document: str) -> Mapping[str, object]:
    composed = compose_document(project.documents.get, document, regions=regions)
    if isinstance(composed, ProjectDiagnostic) or not isinstance(composed.payload, dict):
        return {}
    operations = composed.payload.get("operations")
    return operations if isinstance(operations, dict) else {}


def _operation_at(
    project: Project, regions: StoredRegionResolver, document: str, path: str,
) -> tuple[Mapping[str, object] | None, bool | None]:
    """The operation at the element path ``path`` of ``document``, inside its composites, and what it keeps when it
    sets nothing: None for its step's setting, which a top-level operation and a composite's output take unless a
    composite on the way sets its own; False for an operation inside a composite that is not one of its outputs."""
    composites, element = split_element(path)
    if not composites:
        operation = _operations(project, regions, document).get(element)
        return (operation if isinstance(operation, dict) else None), None
    composed = compose_document(project.documents.get, document, regions=regions)
    if isinstance(composed, ProjectDiagnostic):
        return None, None
    try:
        scope = composed_view(project, composed.payload, regions)
    except ValueError:
        return None, None
    keep: bool | None = None
    for depth, key in enumerate(composites):
        placed = scope.get("operations", {}).get(key) if isinstance(scope, dict) else None
        if not isinstance(placed, dict) or "base" not in placed:
            return None, None
        exported = depth == 0 or any(output.get("element") == key for output in scope.get("outputs", {}).values())
        keep = placed["keep"] if placed.get("keep") is not None else keep if exported else False
        scope = placed["base"]["inline"]
    operation = scope.get("operations", {}).get(element)
    exported = any(output.get("element") == element for output in scope.get("outputs", {}).values())
    return (operation if isinstance(operation, dict) and "operation" in operation else None), keep if exported else False


def _unset_operations(project: Project, regions: StoredRegionResolver, step: str) -> set[str]:
    """The operations of the Analyze step ``step`` that set no keep of their own, and so take the step's."""
    document = analysis_document(project, step)
    return {
        name for name, operation in (_operations(project, regions, document) if document is not None else {}).items()
        if isinstance(operation, dict) and operation.get("keep") is None
    }


def _marks_not_kept(project: Project, regions: StoredRegionResolver, step: str) -> bool:
    """Whether the Analyze step ``step`` marks one of its operations not kept, by the operation's setting or by the
    step's."""
    document = analysis_document(project, step)
    operations = _operations(project, regions, document) if document is not None else {}
    unset = step_keep(project.steps, step)
    return any(
        isinstance(operation, dict) and not (unset if operation.get("keep") is None else operation["keep"])
        for operation in operations.values()
    )


def marks_kept(project: Project, regions: StoredRegionResolver, step: str, element: str | None) -> bool:
    """Whether step ``step`` marks ``element`` kept, or, with no element, sets no mark that stops keeping an output:
    an Analyze step's operation, or an Evaluate step's output or the outputs under a name prefix. An Evaluate's kind
    default is not a mark: a step that sets nothing marks nothing not kept. A step of another kind keeps everything."""
    kind = project.steps[step].kind
    if kind == "evaluate":
        keep, marked = step_kept_outputs(project.steps, step)
        if element is None:
            return keep is not False and all(marked.values())
        under = (entry for entry in marked if element.endswith("/") and entry.startswith(element))
        return all(EVALUATE_STATES.kept(name, keep, marked) for name in (element, *under))
    if kind != "analyze":
        return True
    if element is None:
        return not _marks_not_kept(project, regions, step)
    document = analysis_document(project, step)
    operation = _operations(project, regions, document).get(element) if document is not None else None
    if not isinstance(operation, dict):
        return True
    return step_keep(project.steps, step) if operation.get("keep") is None else bool(operation["keep"])


class ResultKeeping:
    """The keep commands of the projects a backend serves."""

    def __init__(
        self, folders: ProjectFolderService, plans: ProjectPlanService, jobs: JobService,
        long_run_threshold: Callable[[], timedelta],
    ) -> None:
        self.folders = folders
        self.plans = plans
        self.jobs = jobs
        self._long_run_threshold = long_run_threshold

    def _target(self, project: Project, step: str, element: str | None) -> str | None:
        """Check that ``step`` is an Analyze step and ``element`` one of its operations, or an Evaluate step and
        ``element`` an output that is not always kept; an Analyze step's document."""
        if project.steps.get(step) is None or project.steps[step].kind not in MARKED_KINDS:
            raise _refused(UnknownResult, f"/steps/{step}", f"{step} is neither an Analyze nor an Evaluate step.")
        if project.steps[step].kind == "evaluate":
            if element in EVALUATE_STATES.always_kept:
                raise _refused(
                    NotAnOperation, subject(project, step, element), f"An Evaluate's {SUMMARY} is always kept.",
                )
            return None
        document = analysis_document(project, step)
        if element is None:
            return document
        if document is None:
            raise _refused(
                UnknownResult, f"/steps/{step}", f"{member_name(project.steps, step)} has no Analysis document.",
            )
        operation, _ = _operation_at(project, self.folders.regions, document, element)
        if operation is None:
            raise _refused(
                NotAnOperation, f"/steps/{step}/{element}",
                f"{element} is not an operation of {member_name(project.steps, step)}; a figure or table is always "
                "kept.",
            )
        return document

    def _refuse_heavy_readers(
        self, project_id: str, revision: str, project: Project, node: _Node, unkept: Mapping[str, Collection[str]],
    ) -> None:
        """Refuse Stop Keeping Result when a Train or an Evaluate, in any variant, reads a node the edit stops keeping:
        ``unkept`` names those nodes by step. Only the Train and Evaluate steps whose documents name one of those steps
        are compiled."""
        if not unkept:
            return
        variants = self.folders.read_plan(project_id, revision=revision, steps=()).plan.variant_projects
        readers = {
            (variant, name) for variant, authored in variants.items() for name, step in authored.steps.items()
            if step.kind in HEAVY_READERS and any(
                source[1] in unkept for source in authored_sources(variants, variant, name)
            )
        }
        if not readers:
            return
        plan = self.folders.read_plan(project_id, revision=revision, steps=readers).plan
        found = [
            (min(steps), run.step, name)  # The first reader by name, whatever the order compiled.
            for (run, name), steps in heavy_readers(plan.rows_of(readers)).items() if name in unkept.get(run.step, ())
        ]
        if not found:
            return
        reader, source, name = min(found)
        document = analysis_document(project, source)
        operation = _operations(project, self.folders.regions, document).get(name) if document is not None else None
        label = operation.get("label", name) if isinstance(operation, dict) else name
        raise Refused(ReadByHeavyStep(
            reader=Place(step=reader),
            detail=f"{member_name(project.steps, reader)} reads {label} from {member_name(project.steps, source)}, so it "
            "is kept.",
            at=Place(path=f"/steps/{node.step}" + ("" if node.element is None else f"/{node.element}")),
        ))

    def keep_edit(
        self, project_id: str, revision: str, step: str, element: str | None, keep: bool,
        chosen: Collection[str] = (),
    ) -> KeepEdit:
        """The edit that sets whether the Store keeps ``element`` of ``step`` (an Analyze step's operation, or an
        Evaluate step's output by name or name prefix), or the step's outputs that set nothing. Its ``reached`` are the
        steps whose setting it changes, in every variant: Stop Keeping Result is refused when a Train or an Evaluate
        reads an Analyze node of one of them that it stops keeping, and otherwise names the current results the Store
        keeps of the outputs it marks. Only those steps, what they read, and the Train and Evaluate steps that name
        them are compiled."""
        project = self.folders.read_authored_snapshot(project_id, revision=revision).project
        document = self._target(project, step, element)
        unkept: dict[str, Collection[str]] = {}
        if project.steps[step].kind == "evaluate" or element is None:
            update = {"keep": keep} if element is None else {
                "keep_outputs": {**project.steps[step].keep_outputs, element: keep},
            }
            edit, changed = _marks_edit(project, step, update)
            if not keep and project.steps[step].kind == "analyze":
                unkept = {name: _unset_operations(project, self.folders.regions, name) for name in edit.reached}
        else:
            assert document is not None
            _, unset = _operation_at(project, self.folders.regions, document, element)

            def default(name: str) -> bool:
                return step_keep(project.steps, name) if unset is None else unset

            value = None if keep == default(step) else keep
            edit, changed = self._node_edit(project, self.folders.regions, document, element, value, chosen), {}
            if not keep:
                unkept = {
                    name: {element} for name in edit.reached if not (value if value is not None else default(name))
                }
        self._refuse_heavy_readers(project_id, revision, project, _Node(step, element), unkept)
        if keep or not edit.reached:
            return KeepEdit(edit.files, edit.created, edit.reached, KeptResults(()))

        def marks(variants: Mapping[str, Project]) -> Rule:
            by_marks = _by_marks(_edited(variants, changed), element, False)
            return lambda item: (
                (_every if item.key.name in unkept.get(item.key.run.step, ()) else None)
                if isinstance(item, PlannedElement) else by_marks(item)
            )

        _, kept = self._kept_results(project_id, revision, edit.reached, marks)
        return KeepEdit(edit.files, edit.created, edit.reached, kept)

    @staticmethod
    def _node_edit(
        project: Project, regions: StoredRegionResolver, document: str, element: str, value: bool | None,
        chosen: Collection[str],
    ) -> StoredEdit:
        """Write ``value`` as the setting of the operation at the element path ``element`` in its Analysis document,
        for the ``chosen`` steps, by default every step that reads the document or one based on it. Inside a composite
        that names a document it is a difference on that placement (`placed_edits`)."""
        operation, _ = _operation_at(project, regions, document, element)
        assert operation is not None
        if operation.get("keep") == value:
            return StoredEdit([])
        composites, key = split_element(element)
        path = pointer((*scope_pointer(composites), "operations", key, "keep"))
        edit = RemoveProjectValue(op="remove", path=path) if value is None else SetProjectValue(op="add", path=path, value=value)
        readers: dict[str, set[str]] = {}
        for name, step in project.steps.items():
            if step.kind == "analyze" and (read := analysis_document(project, name)) is not None:
                readers.setdefault(read, set()).add(name)

        def users(name: str) -> frozenset[str]:
            return frozenset(readers.get(name, ()))

        return document_write(
            project, document, [edit], frozenset(chosen) or lit_steps(project.documents, users, document), users,
            regions=regions,
        )

    def set_keep(
        self, project_id: str, step: str, element: str | None, keep: bool,
    ) -> tuple[str, KeepEdit, tuple[str, ...]]:
        """Save the keep setting, for every step that reads the node's document or takes the setting from the step,
        and on Keep Result give the Store the outputs the Host holds. The saved revision, the edit, and the requests
        whose outputs the Store now keeps."""
        revision = self.folders.read_authored_snapshot(project_id, revision=None).revision
        stored = self.keep_edit(project_id, revision, step, element, keep)
        if stored.files or stored.created:
            revision = self.folders.patch(project_id, StudioProjectPatchBatch(
                revision=revision, files=stored.files, created=list(stored.created),
            )).revision
        kept = self.keep_held(project_id, {step} | stored.reached, element) if keep else ()
        return revision, stored, kept

    def remove_kept(
        self, project_id: str, steps: Collection[str], element: str | None, *, plan: str | None,
        command: Literal["stopKeepingResult", "removeKeptResult"], actor: StudioSubmissionActor,
    ) -> tuple[KeptResults, RetirementRecord | None]:
        """Release from the Store the kept outputs of the current results of ``steps`` that the saved project marks
        not kept (under ``element`` alone when given), all or none, and record the command, its subject, ``actor``, the
        saved revision and the time. With ``plan``, refused unless those results are still the ones the edit named.
        Refused while a live job reads one of the outputs from the Store; with no Host answering there is no such job
        to check. The results and the record; no record when there is nothing to release."""
        from feedbax.persistence.retirement import (
            PlanChanged, RetirementCommand, RetirementRefused, Selection, apply_retirement, plan_release,
            removal_roots,
        )
        from feedbax.application.stored_regions import StoredRegionRegistries
        from feedbax.persistence.liveness import keep_removed
        from feedbax.project_environment import source_digest
        from feedbax.validity.source import source_catalog

        (first, *_) = steps
        text = self.folders.read_authored_snapshot(project_id, revision=None)
        path = subject(text.project, first, element)
        _, kept = self._kept_results(
            project_id, text.revision, steps, lambda variants: _by_marks(_steps_of(variants), element, False),
        )
        if plan is not None and kept.plan != plan:
            raise _refused(ReleaseRefused, path, "Its kept results changed since Stop Keeping Result.")
        if not kept.results:
            return kept, None
        store = ImmutableArtifactBlobProvider(text.store_path)
        summaries = ReceiptSummaries.studio()
        roots = removal_roots(
            store, text.project, StoredRegionRegistries(self.folders.registries), self.jobs.host, summaries,
        )
        selection = Selection(selectors=(f"{command} {path}",), attempts=(), releases=released(kept))
        planned = plan_release(
            store, selection, documents=roots.documents, refusals=roots.refusals, bindings=roots.bindings,
            summaries=summaries,
        )
        recorded = RetirementCommand(command=command, subject=path, actor=actor, revision=text.revision)
        trash = keep_removed(text.configuration.settings)
        source = source_digest(source_catalog(None))
        try:
            try:
                record = apply_retirement(planned, planned.plan.id, source=source, command=recorded, keep_removed=trash)
            except PlanChanged as changed:
                # The Store changed after the plan: apply the new plan only while it still releases the results the
                # user chose, as they were.
                again = changed.planned
                if again.refusals:
                    raise RetirementRefused(again.refusals) from None
                if not _covers(kept, again.plan.releases):
                    raise
                record = apply_retirement(again, again.plan.id, source=source, command=recorded, keep_removed=trash)
        except RetirementRefused as refused:
            raise _refused(
                ReleaseRefused, path, " ".join(f"{refusal.detail}." for refusal in refused.refusals),
            ) from None
        except PlanChanged:
            raise _refused(ReleaseRefused, path, "The Store changed while it was planned.") from None
        return kept, record

    def _kept_results(
        self, project_id: str, revision: str, steps: Collection[str], marks: Callable[[Mapping[str, Project]], Rule],
    ) -> tuple[ProjectPlan, KeptResults]:
        """The current results the Store keeps of the Analyze nodes and Evaluate runs of ``steps``, in every variant,
        each once, with the outputs of each that the rule ``marks`` gives the variants chooses, and the plan that names
        them. Only those steps and the steps they read are compiled."""
        empty = self.folders.read_plan(project_id, revision=revision, steps=()).plan
        at = {
            (variant, name) for variant, authored in empty.variant_projects.items() for name in steps
            if (step := authored.steps.get(name)) is not None and step.kind in MARKED_KINDS
        }
        if not at:
            return empty, KeptResults(())
        settled = self.folders.read_plan(project_id, revision=revision, steps=at)
        rule = marks(settled.plan.variant_projects)
        view = SuccessView(ImmutableArtifactBlobProvider(settled.store_path))
        chosen: dict[str, tuple[PlannedElement | PlannedRun, Chosen]] = {}
        current: dict[str, ContentObjectRef] = {}
        for item in (*settled.plan.elements_of(at), *settled.plan.runs_of(at)):
            if item.request_id in chosen or (outputs := rule(item)) is None:
                continue
            if (ref := view.authored_ref(item.request_id)) is not None:
                chosen[item.request_id], current[item.request_id] = (item, outputs), ref
        found = []
        for request, objects in kept_outputs(view.store, current, ReceiptSummaries.studio()).items():
            item, outputs = chosen[request]
            named = {
                name: sum(ref.size_bytes for ref in refs) for name, refs in objects.items() if refs and outputs(name)
            }
            run = item.key.run if isinstance(item, PlannedElement) else item.key
            if named and (row := settled.plan.row(run)) is not None:
                label = run_label(settled.plan, row, item) if isinstance(item, PlannedElement) else run_label(
                    settled.plan, row,
                )
                found.append(MarkedNotKept(item.key, request, named, label, current[request].sha256))
        return settled.plan, KeptResults(tuple(found))

    def keep_held(self, project_id: str, steps: Collection[str], element: str | None) -> tuple[str, ...]:
        """Give the Store each output the Host holds that the saved project marks kept, of the current results of
        ``steps`` (under ``element`` alone when given), each attempt that made one with a kept receipt that supersedes
        the one that did not keep it. Keep Result names the addressed step and the steps its edit reached."""
        plan = self.folders.read_plan(project_id, revision=None, steps=()).plan
        at = {(variant, step) for variant, authored in plan.variant_projects.items() for step in steps if step in authored.steps}
        settled = self.folders.read_plan(project_id, revision=None, steps=at)
        rule = _by_marks(_steps_of(settled.plan.variant_projects), element, True)
        store = ImmutableArtifactBlobProvider(settled.store_path)
        chosen: dict[str, Chosen] = {}
        for item in (*settled.plan.elements_of(at), *settled.plan.runs_of(at)):
            if item.request_id not in chosen and (outputs := rule(item)) is not None:
                chosen[item.request_id] = outputs
        return tuple(request for request, outputs in chosen.items() if self._keep_held_outputs(store, request, outputs))

    def _keep_held_outputs(self, store: ImmutableArtifactBlobProvider, request: str, chosen: Chosen) -> bool:
        """Copy the ``chosen`` outputs of ``request``'s current result that it does not keep, and that the Host still
        holds, into the Store, verified; then publish its newest receipt with them kept, named as its job's success,
        which ends the hold placed for the copy. Whether one was kept. The held objects fall to the release rule, so a
        reader that bound a not-kept receipt goes on reading them."""
        view = SuccessView(store)
        ref = view.authored_ref(request)
        if ref is None:
            return False
        reading = read_result(view, ref)
        made = [item for item in reading.items() if item.state != "kept" and chosen(item.product.name)]
        if not made:
            return False
        try:
            held = self.jobs.host.hold_output(store.store_id, str(store.root), request, start_host=False)
        except Refused as error:
            if host_absent(error):
                return False
            raise
        names = set()
        for item in made:
            content = item.product.recorded
            if not store.object_path(ContentObjectRef((content.sha256, content.size))).exists():
                if (path := held.get(item.role, {}).get(item.product.name)) is None:
                    continue
                try:
                    store.store_file(Path(path), sha256=content.sha256, size_bytes=content.size)
                except FileNotFoundError:
                    continue
            names.add(item.product.name)
        if not names:
            return False
        published = view.keep(reading.ref, names)
        self.jobs.host.keep_success(reading.receipt.attempt, published.ref.model_dump(mode="json"))
        return True

    def hold(self, project_id: str, requests: Iterable[str], *, start_host: bool = False) -> None:
        """Place or renew a viewer's hold on the outputs of ``requests``. With no Host running, nothing is held and
        nothing needs holding, unless ``start_host``."""
        self.jobs.hold(ImmutableArtifactBlobProvider(
            self.folders.read_authored_snapshot(project_id, revision=None).store_path,
        ), requests, start_host=start_host)

    def recompute(
        self, project_id: str, revision: str, run: RunKey, requests: Collection[str], *, token: str,
        actor: StudioSubmissionActor = StudioSubmissionActor(client="studio"),
    ) -> StudioJobSubmission | None:
        """Hold the released outputs of ``requests``, of nodes of ``run`` or of the Evaluate run ``run``, for a viewer,
        and make them again; None when every one is held or kept. An Evaluate makes them in a later attempt of its
        result, which writes no kept output again. A figure among ``requests`` runs again, with the outputs its Mean
        reads held, whatever the Host holds now."""
        read = self.plans.read(project_id, revision=revision, steps={(run.variant, run.step)})
        row = read.settled.plan.row(run)
        if isinstance(row, PlannedRun) and row.kind == "evaluate":
            if row.request_id not in requests or (viewed := self._viewed_away(read.settled.store_path, row)) is None:
                return None
            self.hold(project_id, [row.request_id], start_host=True)
            return admit_run_selection(
                read, (run,), self.folders, self.jobs, token=token, long_run=self._long_run_threshold(),
                named=(run,), viewed={run: viewed}, actor=actor,
            )
        released = [
            (node, history.result.job_id) for node in read.settled.plan.elements_of({(run.variant, run.step)})
            if node.key.run == run and node.request_id in requests
            and (history := read.light.get(node.key)) is not None and history.result is not None
            and (history.result.not_kept or isinstance(node.view_document, FigureDocument))
        ]
        if not released:
            return None
        self.jobs.hold(
            ImmutableArtifactBlobProvider(read.settled.store_path),
            {held for node, job in released for held in self._read_outputs(read.settled.store_path, node, job)},
            start_host=True,
        )
        return admit_run_selection(
            read, (run,), self.folders, self.jobs, token=token, long_run=self._long_run_threshold(),
                named=(run,), again=[node.key for node, _ in released],
            actor=actor,
        )

    @staticmethod
    def _read_outputs(store: Path, node: PlannedElement, job: str) -> frozenset[str]:
        """The requests whose outputs Recompute Result on ``node`` makes again and holds: an output's own request, or
        those a figure drawn under Mean reads (`dataset_producers`) of its result ``job``."""
        if not isinstance(node.view_document, FigureDocument):
            return frozenset({node.request_id})
        from feedbax.host.light_worker import dataset_producers

        view = SuccessView(ImmutableArtifactBlobProvider(store))
        ref = view.attempt_ref(job)
        assert ref is not None
        return dataset_producers(view, view.read_receipt(ref).inputs)

    def _viewed_away(self, store: Path, run: PlannedRun) -> frozenset[str] | None:
        """The outputs Scene and trial replay read of Evaluate ``run``'s current result, when one of them is neither kept
        nor held; None when there is no result or every one is readable."""
        view = SuccessView(ImmutableArtifactBlobProvider(store))
        if (ref := view.authored_ref(run.request_id)) is None:
            return None
        result = self.jobs.read_evaluation_result(store=store, job_id=view.read_receipt(ref).attempt)
        viewed = run.viewed | result.viewed()
        return viewed if set(result.readable(viewed)) < viewed else None

    def marked_not_kept(self, project_id: str) -> tuple[ProjectPlan, list[MarkedNotKept]]:
        """Each current result the Store keeps of an Analyze node or an Evaluate run with outputs the project now marks
        not kept, with the plan that names them. Every Evaluate step is considered, whether or not it sets a mark: an
        output it once kept by a ``keep_outputs`` entry that is gone is not kept by its kind's default. An Analyze step
        is considered when it sets a mark that stops keeping an output (`marks_kept`). They are read from the plan of
        the project's compile session, which on a backend that has compiled them compiles nothing."""
        revision = self.folders.read_authored_snapshot(project_id, revision=None).revision
        variants = self.folders.read_plan(project_id, revision=revision, steps=()).plan.variant_projects
        marked = {
            name for authored in variants.values() for name, step in authored.steps.items()
            if step.kind == "evaluate" or not marks_kept(authored, self.folders.regions, name, None)
        }
        plan, kept = self._kept_results(
            project_id, revision, marked, lambda variants: _by_marks(_steps_of(variants), None, False),
        )
        return plan, list(kept.results)

    def planned_outputs(self, project_id: str, revision: str, variant: str, step: str) -> list[StudioPlannedOutput]:
        """The outputs Evaluate step ``step``'s runs can make at ``revision``, each with the bytes they make of it
        together and whether the Store keeps it. Compiles the step and what it reads, and reads no result."""
        plan = self.folders.read_plan(project_id, revision=revision, steps={(variant, step)}).plan
        runs = [row for row in plan.runs_of({(variant, step)}) if row.kept_size is not None]
        if not runs:
            return []
        sizes: Counter[str] = Counter()
        labels: dict[str, str] = {}
        for run in runs:
            assert run.kept_size is not None
            sizes.update(run.kept_size.fields)
            labels.update(run.output_labels)
        assert labels.keys() == sizes.keys() - {SUMMARY}, "Plan labels every output of an Evaluate but its summary"
        return [
            StudioPlannedOutput(
                name=name, label=labels.get(name), size_bytes=size, kept=custody(runs[0].produces, name) is Custody.KEPT,
            )
            for name, size in sizes.items()
        ]

    def outputs(
        self, project_id: str, keys: Collection[RunKey | ElementKey],
    ) -> tuple[ProjectPlan, list[ResultOutputs]]:
        """The outputs of the current results of the runs and elements ``keys``, each with the steps that read it, and
        the plan that names them. Compiles the steps of ``keys``, what they read and the steps that name them in their
        inputs; reads each result's receipts, and no output's bytes."""
        revision = self.folders.read_authored_snapshot(project_id, revision=None).revision
        variants = self.folders.read_plan(project_id, revision=revision, steps=()).plan.variant_projects
        asked = {
            (run.variant, run.step) for run in (key.run if isinstance(key, ElementKey) else key for key in keys)
        }
        readers = {
            (variant, name) for variant, authored in variants.items() for name in authored.steps
            if asked.intersection(authored_sources(variants, variant, name))
        }
        settled = self.folders.read_plan(project_id, revision=revision, steps=asked | readers)
        plan = settled.plan
        nodes = {
            key: node for key in keys if isinstance(
                node := plan.light_request(key) if isinstance(key, ElementKey) else plan.row(key),
                PlannedElement | PlannedRun,
            )
        }
        view = SuccessView(ImmutableArtifactBlobProvider(settled.store_path))
        current = {
            node.request_id: ref for node in nodes.values() if (ref := view.authored_ref(node.request_id)) is not None
        }
        facts = self._host_facts(settled.project_id, settled.store_path, current)
        found = []
        for key, node in nodes.items():
            outputs: list[StudioResultOutput] = []
            if (ref := current.get(node.request_id)) is not None:
                reads = _reads(plan, key)
                for item in read_result(view, ref, facts).items():
                    name = item.product.name
                    readers = {step for role, names, step in reads if role == item.role and (not names or name in names)}
                    outputs.append(StudioResultOutput(
                        role=item.role, name=name, size_bytes=item.product.recorded.size, custody=item.state,
                        read_by=sorted(readers),
                    ))
            found.append(ResultOutputs(key, node.request_id, tuple(outputs)))
        return plan, found

    @contextmanager
    def open_output(
        self, project_id: str, key: RunKey | ElementKey, role: str, name: str, *, address: str,
    ) -> Iterator[Dataset]:
        """The values of output ``role``/``name`` of the current result of ``key``, from the Store, or from the Host
        when the Store does not keep it. Makes nothing: an output that is neither kept nor held is refused as
        `output_not_kept`, and one that is not a dataset as an unknown address (``address`` is the text that named it)."""
        run = key.run if isinstance(key, ElementKey) else key
        revision = self.folders.read_authored_snapshot(project_id, revision=None).revision
        settled = self.folders.read_plan(project_id, revision=revision, steps={(run.variant, run.step)})
        node = settled.plan.light_request(key) if isinstance(key, ElementKey) else settled.plan.row(key)
        assert isinstance(node, PlannedElement | PlannedRun)
        request, output = node.request_id, f"{role}/{name}"
        store = ImmutableArtifactBlobProvider(settled.store_path)
        view = SuccessView(store)
        if (ref := view.authored_ref(request)) is None:
            raise Refused(ProducerHasNoResult(producer=request))
        item = read_result(view, ref, self._host_facts(settled.project_id, settled.store_path, {request: ref})).item(role, name)
        if item is None:
            raise Refused(NoSuchOutput(producer=request, output=output))
        if item.state == "not_kept":
            raise Refused(OutputNotKept(producer=request, outputs=(output,)))
        try:
            member = dataset_member(item.product)
        except ValueError as error:
            raise Refused(UnknownAddress(detail=f"{output} is not a dataset.", at=Place(path=address))) from error
        if item.state == "held":
            store = ImmutableArtifactBlobProvider(self.jobs.host.root / HELD_DIRECTORY)
        with ExitStack() as opened:
            try:
                dataset = opened.enter_context(open_stored_dataset(store, member))
            except FileNotFoundError as error:
                if item.state == "held":
                    raise Refused(OutputNotKept(producer=request, outputs=(output,))) from error
                raise Refused(OutputUnreadable(producer=request, output=output)) from error
            yield dataset

    def _host_facts(self, project: str, store: Path, current: Mapping[str, object]) -> HostFacts | None:
        """What the Host holds of the requests ``current``, or None with no Host running."""
        if not current:
            return None
        try:
            return HostFacts.from_json(self.jobs.host.output_facts(
                project=project, manifest_root=str(store), requests=list(current), start_host=False,
            ))
        except Refused as error:
            if host_absent(error):
                return None
            raise


def _reads(plan: ProjectPlan, key: RunKey | ElementKey) -> list[tuple[str, tuple[str, ...], str]]:
    """What the compiled steps read of the outputs of ``key``: for each, the output's role, the items it names (none
    for every item), and the reader's step."""
    found = []
    for reader, binding in plan.readings_of(key):
        match binding.member:
            case InputMember(reference=BestRank()):
                role = "checkpoint"
            case InputMember(reference=ProductRef(role=role)):
                pass
            case _:
                continue
        found.append((role, binding.items, (reader.run if isinstance(reader, ElementKey) else reader).step))
    return found
