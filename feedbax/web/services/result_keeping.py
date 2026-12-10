"""Keep Result, Stop Keeping Result and Recompute Result, and the results the marks would not keep.

Keep Result and Stop Keeping Result edit the project: a node's setting in its Analysis document, a step's on the step.
Each value is written only where it differs from the one it would take. Keep Result then gives the Store each output
of the kept nodes that the Host still holds, with a kept receipt; an output already released stays released, and the
node's next run keeps its output. Recompute Result holds a released output for a viewer and makes it again.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.contracts.effective_success import NotKeptProduct, Product, Products, Success
from feedbax.contracts.jobs import StudioJobSubmission, StudioSubmissionActor
from feedbax.contracts.project import (
    DocumentReference, Project, RemoveProjectValue, SetProjectValue, StepBase, member_name, step_keep,
)
from feedbax.contracts.project_sources import pointer
from feedbax.contracts.result_keeping import ResultKeepingRefusalCode
from feedbax.contracts.studio_project import AuthoredFileAddress, StudioProjectFilePatch, StudioProjectPatchBatch
from feedbax.application.stored_regions import compose_document
from feedbax.contracts.project_resolution import ProjectDiagnostic
from feedbax.host import HostError
from feedbax.jobs import JobService, host_absent
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.effective_success import SuccessView
from feedbax.planner.project_plan import ElementKey, ProjectPlan, RunKey, heavy_readers
from feedbax.studio.selection import StoredEdit
from feedbax.web.services.project_folder import ProjectFolderService
from feedbax.web.services.project_plan import ProjectPlanService, admit_run_selection
from feedbax.web.services.trial_scope import document_write, lit_steps


class ResultKeepingRefused(Exception):
    """A keep setting cannot be changed, for a reason stated on ``path``."""

    def __init__(self, code: ResultKeepingRefusalCode, path: str, detail: str) -> None:
        super().__init__(detail)
        self.code: ResultKeepingRefusalCode = code
        self.path = path
        self.detail = detail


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


def _operations(project: Project, document: str) -> Mapping[str, object]:
    composed = compose_document(project.documents.get, document)
    if isinstance(composed, ProjectDiagnostic) or not isinstance(composed.payload, dict):
        return {}
    operations = composed.payload.get("operations")
    return operations if isinstance(operations, dict) else {}


def _not_kept_products(receipt: Success) -> tuple[NotKeptProduct, ...]:
    return tuple(product for members in receipt.products.values() for product in members if isinstance(product, NotKeptProduct))


class ResultKeeping:
    """The keep commands of the projects a backend serves."""

    def __init__(self, folders: ProjectFolderService, plans: ProjectPlanService, jobs: JobService) -> None:
        self.folders = folders
        self.plans = plans
        self.jobs = jobs

    def _target(self, project: Project, step: str, element: str | None) -> str | None:
        """Check that ``step`` is an Analyze step and ``element`` one of its operations; the step's document."""
        if project.steps.get(step) is None or project.steps[step].kind != "analyze":
            raise ResultKeepingRefused("unknown_result", f"/steps/{step}", f"{step} is not an Analyze step.")
        document = analysis_document(project, step)
        if element is None:
            return document
        if document is None:
            raise ResultKeepingRefused(
                "unknown_result", f"/steps/{step}", f"{member_name(project.steps, step)} has no Analysis document.",
            )
        operation = _operations(project, document).get(element)
        if not isinstance(operation, dict):
            raise ResultKeepingRefused(
                "not_an_operation", f"/steps/{step}/{element}",
                f"{element} is not an operation of {member_name(project.steps, step)}; a figure or table is always "
                "kept.",
            )
        return document

    def _refuse_heavy_readers(self, project_id: str, revision: str, project: Project, node: _Node) -> None:
        """Refuse Stop Keeping Result on a node, or on a step's nodes that take its setting, that a Train or an
        Evaluate reads."""
        document = analysis_document(project, node.step)
        operations = _operations(project, document) if document is not None else {}
        affected = {node.element} if node.element is not None else {
            name for name, operation in operations.items()
            if isinstance(operation, dict) and operation.get("keep") is None
        }
        variants = self.folders.read_plan(project_id, revision=revision, steps=()).plan.variants
        for variant in variants:
            plan = self.folders.read_variant_plan(project_id, revision=revision, variant=variant).plan
            for (run, name), readers in heavy_readers(plan).items():
                if run.step == node.step and name in affected:
                    reader = min(readers)
                    operation = operations.get(name)
                    label = operation.get("label", name) if isinstance(operation, dict) else name
                    raise ResultKeepingRefused(
                        "read_by_heavy_step", f"/steps/{reader}/inputs",
                        f"{member_name(project.steps, reader)} reads {label} from "
                        f"{member_name(project.steps, node.step)}, so it is kept.",
                    )

    def keep_edit(
        self, project_id: str, revision: str, step: str, element: str | None, keep: bool,
        chosen: Collection[str] = (),
    ) -> StoredEdit:
        """The edit that sets whether the Store keeps the output of ``element`` of ``step``, or of the step's
        operations that set nothing; refused for Stop Keeping Result on a node that a Train or an Evaluate reads."""
        project = self.folders.read_authored_snapshot(project_id, revision=revision).project
        document = self._target(project, step, element)
        if not keep:
            self._refuse_heavy_readers(project_id, revision, project, _Node(step, element))
        if element is not None:
            assert document is not None
            return self._node_edit(project_id, revision, project, step, document, element, keep, chosen)
        return self._step_edit(project, step, keep)

    def _node_edit(
        self, project_id: str, revision: str, project: Project, step: str, document: str, element: str, keep: bool,
        chosen: Collection[str],
    ) -> StoredEdit:
        value = None if keep == step_keep(project.steps, step) else keep
        operation = _operations(project, document)[element]
        assert isinstance(operation, dict)
        if operation.get("keep") == value:
            return StoredEdit([])
        path = pointer(("operations", element, "keep"))
        edit = RemoveProjectValue(op="remove", path=path) if value is None else SetProjectValue(op="add", path=path, value=value)
        variant = self.folders.read_plan(project_id, revision=revision, steps=()).plan.variants[0]
        users_plan = self.folders.read_variant_plan(project_id, revision=revision, variant=variant).plan

        def users(name: str) -> frozenset[str]:
            return users_plan.document_users(variant, name)

        return document_write(project, document, [edit], frozenset(chosen) or lit_steps(project.documents, users, document), users)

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
        return StoredEdit(files, reached=frozenset({step}))

    def set_keep(
        self, project_id: str, step: str, element: str | None, keep: bool,
    ) -> tuple[str, tuple[str, ...]]:
        """Save the keep setting for every step that reads the node's document, and on Keep Result give the Store the
        outputs the Host holds. The saved revision, and the requests whose outputs the Store now keeps."""
        revision = self.folders.read(project_id).revision
        stored = self.keep_edit(project_id, revision, step, element, keep)
        if stored.files or stored.created:
            revision = self.folders.patch(project_id, StudioProjectPatchBatch(
                revision=revision, files=stored.files, created=list(stored.created),
            )).revision
        kept = self.keep_held(project_id, step, element) if keep else ()
        return revision, kept

    def keep_held(self, project_id: str, step: str, element: str | None) -> tuple[str, ...]:
        """Give the Store each output the Host holds of the current results of the kept nodes of ``step`` (of
        ``element`` alone when given), each with a kept receipt that supersedes the one that did not keep it."""
        variants = self.folders.read_plan(project_id, revision=None, steps=()).plan.variants
        settled = self.folders.read_plan(project_id, revision=None, steps={(variant, step) for variant in variants})
        requests = dict.fromkeys(
            node.request_id for key, node in settled.plan.elements.items()
            if key.run.step == step and (element is None or key.name == element) and node.kind == "analyze" and node.keep
        )
        store = ImmutableArtifactBlobProvider(settled.store_path)
        kept = []
        for request in requests:
            view = SuccessView(store)
            ref = view.authored_ref(request)
            if ref is None:
                continue
            receipt = view.read_receipt(ref)
            if _not_kept_products(receipt) and self._keep_receipt(store, receipt):
                kept.append(request)
        return tuple(kept)

    def _keep_receipt(self, store: ImmutableArtifactBlobProvider, receipt: Success) -> bool:
        """Put the receipt's not-kept outputs in the Store, from the Host's custody, and publish the kept receipt;
        False when an output is no longer held."""
        store_id = store.store_id
        for product in _not_kept_products(receipt):
            content = product.recorded
            if store.object_path(ContentObjectRef((content.sha256, content.size))).exists():
                continue
            try:
                given = self.jobs.host.keep_held_output(store_id, receipt.request.id, store.root)
            except HostError as error:
                if host_absent(error):
                    return False
                raise
            if given["state"] == "released":
                return False
            if given["state"] == "held":
                try:
                    store.store_file(Path(given["path"]), sha256=content.sha256, size_bytes=content.size)
                except FileNotFoundError:
                    return False
        products: Products = {
            name: tuple(
                Product(name=product.name, content=product.recorded, descriptor=product.descriptor)
                if isinstance(product, NotKeptProduct) else product
                for product in members
            )
            for name, members in receipt.products.items()
        }
        SuccessView(store).publish_bound(
            receipt.request, attempt=kept_attempt(receipt.attempt), products=products, bindings=receipt.inputs,
            provider=receipt.provider, target=receipt.target, excluded=receipt.excluded,
        )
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
        except HostError as error:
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
            key for key, node in read.settled.plan.elements.items()
            if key.run == run and node.request_id in requests
            and (history := read.light.get(key)) is not None and history.result is not None and history.result.not_kept
        ]
        if not released:
            return None
        self.hold(project_id, [read.settled.plan.elements[key].request_id for key in released], start_host=True)
        return admit_run_selection(
            read, (run,), self.folders, self.jobs, token=token, named=(run,), again=released, actor=actor,
        )

    @staticmethod
    def marked_not_kept(plan: ProjectPlan, store_path: Path) -> list[tuple[ElementKey, str, int]]:
        """Each current result the Store keeps whose node ``plan`` marks not kept: its node, request and kept bytes."""
        view = SuccessView(ImmutableArtifactBlobProvider(store_path))
        found = []
        for key, node in plan.elements.items():
            if node.keep or node.kind != "analyze" or (ref := view.authored_ref(node.request_id)) is None:
                continue
            size = sum(
                product.content.size for members in view.read_receipt(ref).products.values()
                for product in members if isinstance(product, Product)
            )
            if size:
                found.append((key, node.request_id, size))
        return found


def kept_attempt(attempt: str) -> str:
    """The attempt name of the kept receipt Keep Result publishes for the result of ``attempt``."""
    return f"{attempt}-kept"
