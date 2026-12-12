"""Keep Result, Stop Keeping Result and Recompute Result, and the results the marks would not keep.

Keep Result and Stop Keeping Result edit the project: a node's setting in its Analysis document, a step's on the step.
Each value is written only where it differs from the one it would take. Keep Result then gives the Store each output
of the kept nodes that the Host still holds, with a kept receipt; an output already released stays released, and the
node's next run keeps its output. Stop Keeping Result removes nothing; its edit names the kept results of the nodes it
marks, which Remove Kept Result releases from the Store. Recompute Result holds a released output for a viewer and
makes it again.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Literal

from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.contracts.effective_success import NotKeptProduct, Success
from feedbax.contracts.jobs import StudioJobSubmission, StudioSubmissionActor
from feedbax.contracts.project import (
    DocumentReference, Project, RemoveProjectValue, SetProjectValue, StepBase, member_name, step_keep,
)
from feedbax.contracts.project_sources import pointer
from feedbax.contracts.refusal import NotAnOperation, Place, ReadByHeavyStep, Refusal, Refused, ReleaseRefused, UnknownResult
from feedbax.contracts.request_refs import BestRank, InputMember, ProductRef
from feedbax.contracts.result_keeping import StudioKeptResults, StudioResultOutput
from feedbax.contracts.studio_project import AuthoredFileAddress, StudioProjectFilePatch, StudioProjectPatchBatch
from feedbax.contracts.project_resolution import ProjectDiagnostic, compose_document
from feedbax.contracts.stored_regions import StoredRegionResolver
from feedbax.jobs import JobService, host_absent, run_label
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.effective_success import SuccessView
from feedbax.persistence.outputs import HostFacts, listed_outputs
from feedbax.persistence.receipt_summaries import ReceiptSummaries
from feedbax.persistence.retirement import Release, RetirementRecord, kept_outputs
from feedbax.planner.project_plan import (
    HEAVY_READERS, ElementKey, PlannedElement, PlannedRun, ProjectPlan, RunKey, authored_sources, heavy_readers,
)
from feedbax.studio.selection import StoredEdit
from feedbax.web.services.project_folder import ProjectFolderService
from feedbax.web.services.project_plan import ProjectPlanService, admit_run_selection
from feedbax.web.services.trial_scope import document_write, lit_steps


@dataclass(frozen=True)
class MarkedNotKept:
    """A current result the Store keeps whose node is now marked not kept."""

    key: ElementKey
    request: str
    size: int
    """The bytes of the kept outputs a release of it drops: its own and those of the earlier results it covers."""
    label: str
    """Its step and node, as Studio shows them."""
    receipt: str
    """The digest of its kept receipt."""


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
        return sha256("\n".join(sorted(f"{item.request} {item.receipt}" for item in self.results)).encode()).hexdigest()

    @property
    def size(self) -> int:
        return sum(item.size for item in self.results)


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


@dataclass(frozen=True)
class _Node:
    step: str
    element: str | None


def analysis_document(project: Project, step: str) -> str | None:
    """The Analysis document an Analyze step reads: its own, else that of the step it is based on."""
    seen = set()
    while step in project.steps and step not in seen:
        seen.add(step)
        base = project.steps[step].base
        if isinstance(base, DocumentReference):
            return None if base.unresolved or base.pointer else base.document
        if not isinstance(base, StepBase) or base.unresolved:
            return None
        step = base.step
    return None


def _inherited(project: Project, step: str) -> bool:
    """The keep setting step ``step`` takes when it states none."""
    base = project.steps[step].base
    if isinstance(base, StepBase) and not base.unresolved and base.step in project.steps:
        return step_keep(project.steps, base.step)
    return True


def _operations(project: Project, regions: StoredRegionResolver, document: str) -> Mapping[str, object]:
    composed = compose_document(project.documents.get, document, regions=regions)
    if isinstance(composed, ProjectDiagnostic) or not isinstance(composed.payload, dict):
        return {}
    operations = composed.payload.get("operations")
    return operations if isinstance(operations, dict) else {}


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
    """Whether the Analyze step ``step`` marks its operation ``element`` kept, or, with no element, every operation."""
    if element is None:
        return not _marks_not_kept(project, regions, step)
    document = analysis_document(project, step)
    operation = _operations(project, regions, document).get(element) if document is not None else None
    if not isinstance(operation, dict):
        return True
    return step_keep(project.steps, step) if operation.get("keep") is None else bool(operation["keep"])


def _not_kept_products(receipt: Success) -> tuple[tuple[str, NotKeptProduct], ...]:
    """Each output of ``receipt`` the Store does not keep, with its role."""
    return tuple(
        (role, product) for role, members in receipt.products.items() for product in members
        if isinstance(product, NotKeptProduct)
    )


class ResultKeeping:
    """The keep commands of the projects a backend serves."""

    def __init__(self, folders: ProjectFolderService, plans: ProjectPlanService, jobs: JobService) -> None:
        self.folders = folders
        self.plans = plans
        self.jobs = jobs

    def _target(self, project: Project, step: str, element: str | None) -> str | None:
        """Check that ``step`` is an Analyze step and ``element`` one of its operations; the step's document."""
        if project.steps.get(step) is None or project.steps[step].kind != "analyze":
            raise _refused(UnknownResult, f"/steps/{step}", f"{step} is not an Analyze step.")
        document = analysis_document(project, step)
        if element is None:
            return document
        if document is None:
            raise _refused(
                UnknownResult, f"/steps/{step}", f"{member_name(project.steps, step)} has no Analysis document.",
            )
        operation = _operations(project, self.folders.regions, document).get(element)
        if not isinstance(operation, dict):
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
        """The edit that sets whether the Store keeps the output of ``element`` of ``step``, or of the step's
        operations that set nothing. Its ``reached`` are the steps whose setting it changes, in every variant: Stop
        Keeping Result is refused when a Train or an Evaluate reads a node of one of them that it stops keeping, and
        otherwise names the current results the Store keeps of the nodes it marks. Only those steps, what they read,
        and the Train and Evaluate steps that name them are compiled."""
        project = self.folders.read_authored_snapshot(project_id, revision=revision).project
        document = self._target(project, step, element)
        if element is None:
            edit = self._step_edit(project, step, keep)
            unkept = {} if keep else {
                name: _unset_operations(project, self.folders.regions, name) for name in edit.reached
            }
        else:
            assert document is not None
            value = None if keep == step_keep(project.steps, step) else keep
            edit = self._node_edit(project, self.folders.regions, document, element, value, chosen)
            unkept = {} if keep else {
                name: {element} for name in edit.reached
                if not (value if value is not None else step_keep(project.steps, name))
            }
        self._refuse_heavy_readers(project_id, revision, project, _Node(step, element), unkept)
        kept = self._kept_results(
            project_id, revision, unkept, lambda node: node.key.name in unkept.get(node.key.run.step, ()),
        )[1] if unkept else KeptResults(())
        return KeepEdit(edit.files, edit.created, edit.reached, kept)

    @staticmethod
    def _node_edit(
        project: Project, regions: StoredRegionResolver, document: str, element: str, value: bool | None,
        chosen: Collection[str],
    ) -> StoredEdit:
        """Write ``value`` as the operation's setting in its Analysis document, for the ``chosen`` steps, by default
        every step that reads the document or one based on it."""
        operation = _operations(project, regions, document)[element]
        assert isinstance(operation, dict)
        if operation.get("keep") == value:
            return StoredEdit([])
        path = pointer(("operations", element, "keep"))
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

    @staticmethod
    def _step_edit(project: Project, step: str, keep: bool) -> StoredEdit:
        """Set the step's own value where it differs from the one it takes from its base, and remove the restated
        value of each step based on it whose value it now gives."""
        value = None if keep == _inherited(project, step) else keep
        files = []

        def write(name: str, stored: bool | None) -> None:
            patch = RemoveProjectValue(op="remove", path="/keep") if stored is None else SetProjectValue(
                op="replace" if project.steps[name].keep is not None else "add", path="/keep", value=stored,
            )
            files.append(StudioProjectFilePatch(address=AuthoredFileAddress(kind="step", id=name), patches=[patch]))

        if project.steps[step].keep != value:
            write(step, value)
        for name, other in project.steps.items():
            if isinstance(other.base, StepBase) and other.base.step == step and other.keep == keep:
                write(name, None)
        # The steps whose setting changes: this one and those that take their setting from it.
        reached, pending = ({step}, [step]) if step_keep(project.steps, step) != keep else (set(), [])
        while pending:
            source = pending.pop()
            for name, other in project.steps.items():
                if isinstance(other.base, StepBase) and other.base.step == source and other.keep is None:
                    if name not in reached:
                        reached.add(name)
                        pending.append(name)
        return StoredEdit(files, reached=frozenset(reached))

    def set_keep(
        self, project_id: str, step: str, element: str | None, keep: bool,
    ) -> tuple[str, KeepEdit, tuple[str, ...]]:
        """Save the keep setting for every step that reads the node's document, and on Keep Result give the Store the
        outputs the Host holds. The saved revision, the edit, and the requests whose outputs the Store now keeps."""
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
        """Release from the Store the kept outputs of the current results of the nodes of ``steps`` (``element``
        alone when given) that the saved project marks not kept, all or none, and record the command, the node or
        step, ``actor``, the saved revision and the time. With ``plan``, refused unless those results are still the
        ones the edit named. Refused while a live job reads one of the outputs from the Store; with no Host
        answering there is no such job to check. The results and the record; no record when there is nothing to
        release."""
        from feedbax.persistence.retirement import (
            PlanChanged, RetirementCommand, RetirementRefused, Selection, apply_retirement, finish_retirement,
            plan_release, unfinished_retirement,
        )
        from feedbax.application.stored_regions import StoredRegionRegistries
        from feedbax.persistence.liveness import document_roots, job_bindings, keep_removed
        from feedbax.project_environment import source_digest
        from feedbax.validity.source import source_catalog

        (first, *_) = steps
        path = f"/steps/{first}" + ("" if element is None else f"/{element}")
        text = self.folders.read_authored_snapshot(project_id, revision=None)
        _, kept = self._kept_results(
            project_id, text.revision, steps,
            lambda node: not node.keep and (element is None or node.key.name == element),
        )
        if plan is not None and kept.plan != plan:
            raise _refused(ReleaseRefused, path, "Its kept results changed since Stop Keeping Result.")
        if not kept.results:
            return kept, None
        store = ImmutableArtifactBlobProvider(text.store_path)
        summaries = ReceiptSummaries.studio()
        bindings, binding_errors = job_bindings(self.jobs.host, store)
        documents, document_errors = document_roots(text.project, StoredRegionRegistries(self.folders.registries))
        if unfinished_retirement(store) is not None:
            finish_retirement(store, documents=documents, bindings=bindings, summaries=summaries)
        selection = Selection(
            selectors=(f"{command} {path}",), attempts=(),
            releases={item.request: item.label for item in kept.results},
        )
        planned = plan_release(
            store, selection, documents=documents, root_errors=(*document_errors, *binding_errors),
            bindings=bindings, summaries=summaries,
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
        self, project_id: str, revision: str, steps: Collection[str], chosen: Callable[[PlannedElement], bool],
    ) -> tuple[ProjectPlan, KeptResults]:
        """The current results the Store keeps of the ``chosen`` Analyze nodes of ``steps``, in every variant, each
        once, with the plan that names them. Only those steps and the steps they read are compiled."""
        empty = self.folders.read_plan(project_id, revision=revision, steps=()).plan
        at = {
            (variant, name) for variant, authored in empty.variant_projects.items() for name in steps
            if (step := authored.steps.get(name)) is not None and step.kind == "analyze"
        }
        if not at:
            return empty, KeptResults(())
        settled = self.folders.read_plan(project_id, revision=revision, steps=at)
        store = ImmutableArtifactBlobProvider(settled.store_path)
        view = SuccessView(store)
        nodes: dict[str, PlannedElement] = {}
        current: dict[str, ContentObjectRef] = {}
        for node in settled.plan.elements_of(at):
            if node.kind != "analyze" or node.request_id in nodes or not chosen(node):
                continue
            if (ref := view.authored_ref(node.request_id)) is not None:
                nodes[node.request_id], current[node.request_id] = node, ref
        found = []
        for request, objects in kept_outputs(store, current, ReceiptSummaries.studio()).items():
            node = nodes[request]
            if objects and (row := settled.plan.row(node.key.run)) is not None:
                found.append(MarkedNotKept(
                    node.key, request, sum(item.size_bytes for item in objects),
                    run_label(settled.plan, row, node), current[request].sha256,
                ))
        return settled.plan, KeptResults(tuple(found))

    def keep_held(self, project_id: str, steps: Collection[str], element: str | None) -> tuple[str, ...]:
        """Give the Store each output the Host holds of the current results of the kept nodes of ``steps`` (of
        ``element`` alone when given), each with a kept receipt that supersedes the one that did not keep it. Keep
        Result names the addressed step and the steps its edit reached."""
        plan = self.folders.read_plan(project_id, revision=None, steps=()).plan
        at = {(variant, step) for variant, authored in plan.variant_projects.items() for step in steps if step in authored.steps}
        settled = self.folders.read_plan(project_id, revision=None, steps=at)
        requests = dict.fromkeys(
            node.request_id for node in settled.plan.elements_of(at)
            if (element is None or node.key.name == element) and node.kind == "analyze" and node.keep
        )
        store = ImmutableArtifactBlobProvider(settled.store_path)
        kept = []
        for request in requests:
            view = SuccessView(store)
            ref = view.authored_ref(request)
            if ref is None:
                continue
            receipt = view.read_receipt(ref)
            if _not_kept_products(receipt) and self._keep_receipt(store, ref, receipt):
                kept.append(request)
        return tuple(kept)

    def _keep_receipt(self, store: ImmutableArtifactBlobProvider, ref: ContentObjectRef, receipt: Success) -> bool:
        """Copy the receipt's not-kept outputs from the Host's custody into the Store, verified, then publish the kept
        receipt and name it as its job's success, which ends the hold placed for the copy; False when an output is no
        longer held. The held objects fall to the release rule, so a reader that bound the not-kept receipt goes on
        reading them."""
        held = None
        for role, product in _not_kept_products(receipt):
            content = product.recorded
            if store.object_path(ContentObjectRef((content.sha256, content.size))).exists():
                continue
            if held is None:
                try:
                    held = self.jobs.host.hold_output(store.store_id, receipt.request.id, start_host=False)
                except Refused as error:
                    if host_absent(error):
                        return False
                    raise
            if (path := held.get(role, {}).get(product.name)) is None:
                return False
            try:
                store.store_file(Path(path), sha256=content.sha256, size_bytes=content.size)
            except FileNotFoundError:
                return False
        kept = SuccessView(store).keep(ref)
        self.jobs.host.keep_success(receipt.attempt, kept.ref.model_dump(mode="json"))
        return True

    def hold(self, project_id: str, requests: Iterable[str], *, start_host: bool = False) -> None:
        """Place or renew a viewer's hold on the outputs of ``requests``. With no Host running, nothing is held and
        nothing needs holding, unless ``start_host``."""
        store_id = ImmutableArtifactBlobProvider(
            self.folders.read_authored_snapshot(project_id, revision=None).store_path,
        ).store_id
        try:
            for request in requests:
                self.jobs.host.hold_output(store_id, request, start_host=start_host)
        except Refused as error:
            if start_host or not host_absent(error):
                raise

    def recompute(
        self, project_id: str, revision: str, run: RunKey, requests: Collection[str], *, token: str,
        actor: StudioSubmissionActor = StudioSubmissionActor(client="studio"),
    ) -> StudioJobSubmission | None:
        """Hold the released outputs of ``requests``, of nodes of ``run``, for a viewer, and make them again; None
        when every one is held or kept."""
        read = self.plans.read(project_id, revision=revision, steps={(run.variant, run.step)})
        released = [
            node for node in read.settled.plan.elements_of({(run.variant, run.step)})
            if node.key.run == run and node.request_id in requests
            and (history := read.light.get(node.key)) is not None and history.result is not None
            and history.result.not_kept
        ]
        if not released:
            return None
        self.hold(project_id, [node.request_id for node in released], start_host=True)
        return admit_run_selection(
            read, (run,), self.folders, self.jobs, token=token, named=(run,), again=[node.key for node in released],
            actor=actor,
        )

    def marked_not_kept(self, project_id: str) -> tuple[ProjectPlan, list[MarkedNotKept]]:
        """Each current result the Store keeps whose node the project marks not kept, with the plan that names them.
        Only the Analyze steps with a node marked not kept are compiled, and the steps they read."""
        revision = self.folders.read_authored_snapshot(project_id, revision=None).revision
        variants = self.folders.read_plan(project_id, revision=revision, steps=()).plan.variant_projects
        marked = {
            name for authored in variants.values() for name, step in authored.steps.items()
            if step.kind == "analyze" and _marks_not_kept(authored, self.folders.regions, name)
        }
        plan, kept = self._kept_results(project_id, revision, marked, lambda node: not node.keep)
        return plan, list(kept.results)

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
                for item in listed_outputs(view, ref, facts):
                    readers = {
                        step for role, names, step in reads if role == item.role and (not names or item.name in names)
                    }
                    outputs.append(StudioResultOutput(
                        role=item.role, name=item.name, size_bytes=item.size, custody=item.custody,
                        read_by=sorted(readers),
                    ))
            found.append(ResultOutputs(key, node.request_id, tuple(outputs)))
        return plan, found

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
