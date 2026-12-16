"""Launch, list, promote and dismiss side runs.

A side run's request is, by construction, the request Promote gives the step: both come from `side_run_edit`, the edit
Duplicate Run makes for the one row with the side run's changes on its copy.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from datetime import timedelta
from typing import Any

from feedbax.contracts.jobs import JobStatus, StudioJobSubmission, StudioSubmissionActor
from feedbax.contracts.project import Project
from feedbax.contracts.refusal import (
    Place, Refusal, Refused, SideRunIsARow, SideRunKind, SideRunLive, SideRunPath, StepChanged, UnknownRun, UnknownSideRun,
)
from feedbax.contracts.stored_regions import StoredRegionResolver
from feedbax.contracts.project_resolution import RunKey
from feedbax.contracts.project_sweep import PatchValue
from feedbax.contracts.side_run import (
    SIDE_RUN_SCHEMA, SideRunRecord, StudioSideRun, StudioSideRunPromoted, path_problem, side_run_scope,
)
from feedbax.contracts.step_kinds import STEP_KINDS
from feedbax.contracts.store_closure import StoreClosureRef, read_store_closure_ref
from feedbax.contracts.studio_project import StudioProjectPatchBatch
from feedbax.host.plan_history import plan_run_key
from feedbax.job_requests import JobConflict, ResumedRun
from feedbax.jobs import JobService, SideRunAdmission, resumed_run
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.planner.project_plan import PlannedRun, ProjectPlan
from feedbax.project_folder import PlanEdit, SettledProjectPlan
from feedbax.studio.selection import StoredEdit
from feedbax.web.services.project_folder import ProjectFolderService
from feedbax.project_location import ProjectFolderInvalid
from feedbax.web.services.project_plan import admit_run_selection, read_settled_project_plan, saved_resumed_run
from feedbax.web.services.set_authoring import copied_runs
from feedbax.web.services.trial_scope import preview_stored



def side_run_address(step: str, record: str) -> str:
    """The run key of a side run's attempts, which no row of any variant has (``~`` is in no variant or row id)."""
    return plan_run_key("~", step, f"~{record}")


def _refused(record: type[Refusal], path: str, detail: str) -> Refused:
    """A side run that cannot be launched or changed, for a reason stated on ``path``."""
    return Refused(record(detail=detail, at=Place(path=path)))


def stated_patches(patches: Mapping[str, PatchValue]) -> dict[str, Any]:
    """The patches as a sweep value stores them: ``op`` is not written when it is ``replace``."""
    return {path: patch.model_dump(mode="json", exclude_defaults=True) for path, patch in patches.items()}


def side_run_edit(
    project: Project, plan: ProjectPlan, step: str, row: str, patches: Mapping[str, PatchValue], *,
    regions: StoredRegionResolver,
) -> tuple[StoredEdit, RunKey]:
    """The edit Duplicate Run makes for ``row`` of ``step`` in the default variant, with ``patches`` on the copy; and
    the copy's key."""
    key = RunKey(plan.variants[0], step, row)
    try:
        stored, _, copies = copied_runs(project, plan, key, (row,), patches=stated_patches(patches), regions=regions)
    except ProjectFolderInvalid as error:
        raise _refused(UnknownRun, f"/runs/{step}@{row}", str(error)) from error
    return stored, RunKey(key.variant, step, copies[row])


def _plan_edit(
    variant: str, step: str, row: str, patches: Mapping[str, PatchValue], regions: StoredRegionResolver,
) -> PlanEdit:
    def apply(project: Project, plan: ProjectPlan) -> Project:
        return preview_stored(project, side_run_edit(project, plan, step, row, patches, regions=regions)[0])

    return PlanEdit(frozenset({(variant, step)}), apply)


def _stated_path(path: str, detail: str, patches: Mapping[str, PatchValue]) -> str:
    """The path of the change a Problem is about: one the Problem names, else, for a Problem on the copy the edit
    adds, the first change."""
    if path in patches:
        return path
    named = next((stated for stated in patches if stated in detail), None)
    if named is not None:
        return named
    return next(iter(patches)) if path.startswith("sweep.") else path


@dataclass(frozen=True)
class _Launch:
    settled: SettledProjectPlan
    edited: SettledProjectPlan
    admission: SideRunAdmission
    record: SideRunRecord


class SideRuns:
    """The side runs of the projects a backend serves."""

    def __init__(
        self, folders: ProjectFolderService, jobs: JobService, long_run_threshold: Callable[[], timedelta],
    ) -> None:
        self.folders = folders
        self.jobs = jobs
        self._long_run_threshold = long_run_threshold

    def launch(
        self, project_id: str, key: RunKey, patches: Mapping[str, PatchValue], *, note: str | None = None,
        revision: str | None = None, token: str, until: int | None = None, confirmed: Collection[RunKey] = (),
        actor: StudioSubmissionActor = StudioSubmissionActor(client="studio"),
    ) -> tuple[SideRunRecord, StudioJobSubmission]:
        """Record and admit a side run of ``key``; a result of its request that the Store already holds is reused."""
        launch = self._prepare(project_id, key, patches, note=note, revision=revision)
        return launch.record, self._admit(launch, key, token=token, until=until, confirmed=confirmed, actor=actor, again=False)

    def rerun(
        self, project_id: str, record_id: str, *, token: str, until: int | None = None,
        confirmed: Collection[RunKey] = (), actor: StudioSubmissionActor = StudioSubmissionActor(client="studio"),
    ) -> tuple[SideRunRecord, StudioJobSubmission]:
        """Run a side run's request again, refused when its edit of the step as saved now gives another request."""
        record = self.record(project_id, record_id)
        settled = self.folders.read_plan(project_id, revision=None, steps=())
        key = RunKey(settled.plan.variants[0], record.step, record.row)
        launch = self._prepare(project_id, key, record.patches, note=record.note, revision=None)
        if launch.record.request_id != record.request_id:
            raise _refused(StepChanged, f"/side-runs/{record.id}", "The step changed since this was launched.")
        launch = _Launch(launch.settled, launch.edited, launch.admission, record)
        return record, self._admit(launch, key, token=token, until=until, confirmed=confirmed, actor=actor, again=True)

    def _prepare(
        self, project_id: str, key: RunKey, patches: Mapping[str, PatchValue], *, note: str | None,
        revision: str | None,
    ) -> _Launch:
        at = (key.variant, key.step)
        path = f"/runs/{key.step}@{key.row}"
        for stated in patches:
            if (problem := path_problem(stated)) is not None:
                raise _refused(SideRunPath, stated, problem)
        settled = self.folders.read_plan(project_id, revision=revision, steps={at})
        planned = settled.plan.steps.get(at)
        if planned is None or settled.plan.row(key) is None:
            raise _refused(UnknownRun, path, "No saved run matches the selection.")
        if not STEP_KINDS[planned.kind].side_runs:
            raise _refused(SideRunKind, path, "Only a run of a Train or an Evaluate step runs with changes.")
        if key.variant != settled.plan.variants[0]:
            raise _refused(UnknownRun, path, "A run with changes is made in the default variant.")
        project = self.folders.read_authored_snapshot(project_id, revision=settled.revision).project
        _, copy = side_run_edit(project, settled.plan, key.step, key.row, patches, regions=self.folders.regions)
        edit = _plan_edit(key.variant, key.step, key.row, patches, self.folders.regions)
        edited = self.folders.edited_plan(project_id, edit, revision=settled.revision)
        problem = next((
            (problem.path, problem.detail) for problem in edited.plan.diagnostics
            if problem.step == key.step and problem.row in (copy.row, None) and problem.variant in (key.variant, None)
        ), None)
        row = edited.plan.row(copy)
        if problem is None and row is not None and row.problems:
            problem = row.problems[0].path, row.problems[0].detail
        if problem is not None:
            raise _refused(SideRunPath, _stated_path(problem[0], problem[1], patches), problem[1])
        if not isinstance(row, PlannedRun):
            raise _refused(SideRunPath, path, "The changes leave this run nothing to run.")
        same = next((
            other for other in edited.plan.runs
            if other.key != copy and (other.key.variant, other.key.step) == at and other.request_id == row.request_id
        ), None)
        if same is not None:
            raise _refused(
                SideRunIsARow, f"/runs/{same.key.step}@{same.key.row}",
                f"These changes give the request of {same.name}, a run the step already has.",
            )
        record = SideRunRecord(
            schema_version=SIDE_RUN_SCHEMA, step=key.step, row=key.row, patches=dict(patches), note=note, request_id=row.request_id,
            revision=settled.revision,
        )
        admission = SideRunAdmission(edit, copy, side_run_address(key.step, record.id), record.id)
        return _Launch(settled, edited, admission, record)

    def _admit(
        self, launch: _Launch, key: RunKey, *, token: str, until: int | None, confirmed: Collection[RunKey],
        actor: StudioSubmissionActor, again: bool,
    ) -> StudioJobSubmission:
        settled = launch.settled
        store = ImmutableArtifactBlobProvider(settled.store_path)
        name = f"{side_run_scope(settled.project_id)}/{launch.record.id}"
        created = store.read_ref(name) is None and store.compare_and_swap_ref(
            name, expected=None,
            replacement=StoreClosureRef(roots=(store.store_object(launch.record.stored()),)).model_dump(mode="json"),
        )
        try:
            read = read_settled_project_plan(
                settled, self.jobs, reads=self.jobs.open_store(settled.store_path, settled.project_root, settled.plan),
                steps=settled.plan.closure((key.variant, key.step)),
            )
            submission = admit_run_selection(
                read, (key,), self.folders, self.jobs, token=token, long_run=self._long_run_threshold(),
                named=(key,), confirmed=confirmed,
                again=(key,) if again else (),
                actor=actor, until=until, side_run=(launch.edited, launch.admission),
            )
        except BaseException:
            if created:
                self._remove(store, name)
            raise
        own = [item for item in submission.items if item.run_key == launch.admission.address]
        if created and all(item.disposition == "rejected" for item in own):
            self._remove(store, name)
        return submission

    def resumed_run(self, project_id: str, key: RunKey, job_id: str) -> ResumedRun:
        """The run a Resume of attempt ``job_id`` of row ``key`` continues as: when the attempt's job here is a side
        run's, that side run compiled from its edit of the project as saved now; else the saved row."""
        project = self.folders.project_id(project_id)
        rows = [row for row in self.jobs.host.jobs(job_id=job_id) if row["project"] == project]
        record_id = rows[0]["data"].get("side_run") if rows else None
        if record_id is None:
            return saved_resumed_run(self.folders, project_id, key)
        record = self.record(project_id, str(record_id))
        if (key.step, key.row) != (record.step, record.row):
            raise JobConflict("The run has changed since this attempt; run it again.")
        launch = self._prepare(project_id, key, record.patches, note=record.note, revision=None)
        return resumed_run(
            launch.edited, launch.admission.row, address=side_run_address(record.step, record.id), side_run=record.id,
            revision=launch.settled.revision,
        )

    def records(self, project_id: str, step: str | None = None) -> list[SideRunRecord]:
        """The project's side runs, of ``step`` when it is given. Reads the records and compiles nothing."""
        store, scope = self._store(project_id)
        directory = store.root / "refs" / scope
        found = []
        for path in sorted(directory.iterdir()) if directory.is_dir() else ():
            record = self._read(store, f"{scope}/{path.name}")
            if record is not None and (step is None or record.step == step):
                found.append(record)
        return found

    def record(self, project_id: str, record_id: str) -> SideRunRecord:
        """The side run whose id is or starts with ``record_id``."""
        store, scope = self._store(project_id)
        directory = store.root / "refs" / scope
        names = [path.name for path in directory.iterdir() if path.name.startswith(record_id)] if (
            record_id and directory.is_dir()
        ) else []
        record = self._read(store, f"{scope}/{names[0]}") if len(names) == 1 else None
        if record is None:
            detail = "matches more than one side run" if len(names) > 1 else "names no side run of this project"
            raise _refused(UnknownSideRun, f"/side-runs/{record_id}", f"{record_id} {detail}.")
        return record

    def listing(self, project_id: str, step: str | None = None) -> list[StudioSideRun]:
        """Each side run with its attempts and the status and progress of its latest one, or Done when its request has
        a result and it has no attempt. Compiles nothing."""
        records = self.records(project_id, step)
        if not records:
            return []
        text = self.folders.read_authored_snapshot(project_id, revision=None)
        project = self.folders.project_id(project_id)
        addresses = {record.id: side_run_address(record.step, record.id) for record in records}
        attempts = self.jobs.read_plan_attempts(
            project=project, store=text.store_path, requests={record.request_id for record in records},
            addresses=set(addresses.values()), project_root=text.root,
        )
        rows = self.jobs.activity_rows([
            attempt.job_id for address in addresses.values() for attempt in attempts.by_address.get(address, ())
        ])
        shown = []
        for record in records:
            address = addresses[record.id]
            own = attempts.by_address.get(address, ())
            latest = own[-1] if own else next((
                attempt for attempt in reversed(attempts.by_request.get(record.request_id, ()))
                if attempt.status is JobStatus.SUCCEEDED
            ), None)
            shown.append(StudioSideRun(
                id=record.id, step=record.step, row=record.row, patches=record.patches, note=record.note,
                request_id=record.request_id, revision=record.revision, run_key=address,
                status=latest.status if latest is not None else JobStatus.NOT_RUN,
                job_id=latest.job_id if latest is not None and own else None,
                allowed_actions=list(latest.allowed_actions) if latest is not None and own else [],
                progress=latest.progress if latest is not None and own else None,
                attempts=[rows[attempt.job_id] for attempt in own if attempt.job_id in rows],
            ))
        return shown

    def promote(self, project_id: str, record_id: str, *, revision: str | None = None) -> StudioSideRunPromoted:
        """Save the side run's edit on the step as it is now, at ``revision`` when given: a copy of its run. When the
        copy has the side run's request, the side run is no longer listed; the copy names its result."""
        record = self.record(project_id, record_id)
        text = self.folders.read_authored_snapshot(project_id, revision=revision)
        settled = self.folders.read_plan(project_id, revision=text.revision, steps=())
        variant = settled.plan.variants[0]
        settled = self.folders.read_plan(project_id, revision=text.revision, steps={(variant, record.step)})
        if settled.plan.row(RunKey(variant, record.step, record.row)) is None:
            raise _refused(
                UnknownRun, f"/side-runs/{record.id}", "The run this was launched from is no longer in the step.",
            )
        stored, copy = side_run_edit(
            text.project, settled.plan, record.step, record.row, record.patches, regions=self.folders.regions,
        )
        saved = self.folders.patch(project_id, StudioProjectPatchBatch(
            revision=text.revision, files=stored.files, created=list(stored.created),
        ))
        promoted = self.folders.read_plan(project_id, revision=saved.revision, steps={(variant, record.step)})
        row = promoted.plan.row(copy)
        kept = not isinstance(row, PlannedRun) or row.request_id != record.request_id
        if not kept:
            store, scope = self._store(project_id)
            self._remove(store, f"{scope}/{record.id}")
        return StudioSideRunPromoted(
            members=saved, run={"variant": copy.variant, "step": copy.step, "row": copy.row}, kept=kept,
        )

    def dismiss(self, project_id: str, record_id: str) -> None:
        """Remove the side run from the list. Its result stays under its request."""
        record = self.record(project_id, record_id)
        store, scope = self._store(project_id)
        text = self.folders.read_authored_snapshot(project_id, revision=None)
        attempts = self.jobs.read_plan_attempts(
            project=self.folders.project_id(project_id), store=text.store_path, requests=(),
            addresses={side_run_address(record.step, record.id)}, project_root=text.root,
        )
        if any(attempt.status in _LIVE for rows in attempts.by_address.values() for attempt in rows):
            raise _refused(SideRunLive, f"/side-runs/{record.id}", "Stop the side run first.")
        self._remove(store, f"{scope}/{record.id}")

    def _store(self, project_id: str) -> tuple[ImmutableArtifactBlobProvider, str]:
        text = self.folders.read_authored_snapshot(project_id, revision=None)
        return ImmutableArtifactBlobProvider(text.store_path), side_run_scope(self.folders.project_id(project_id))

    @staticmethod
    def _read(store: ImmutableArtifactBlobProvider, name: str) -> SideRunRecord | None:
        value = store.read_ref(name)
        if value is None:
            return None
        root, = read_store_closure_ref(value).roots
        return SideRunRecord.model_validate_json(store.get_object(root))

    @staticmethod
    def _remove(store: ImmutableArtifactBlobProvider, name: str) -> None:
        value = store.read_ref(name)
        if value is not None:
            store.compare_and_swap_ref(name, expected=value, replacement=None)


_LIVE = frozenset({JobStatus.QUEUED, JobStatus.STARTING, JobStatus.RUNNING, JobStatus.STOPPING, JobStatus.WAITING})
