"""Root evidence for a saved project's read-only Store report."""

from collections.abc import Collection, Mapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from feedbax.application.stored_regions import compose_document
from feedbax.compiler.model_assets import model_asset_refs
from feedbax.contracts.acausal import ACAUSAL_GRAPH_SCHEMA_ID, AcausalGraphSpec
from feedbax.contracts.artifact_custody import ContentObjectRef, ContentRetentionTarget
from feedbax.contracts.effective_success import TerminalTrainSubject
from feedbax.contracts.graph import GRAPH_SPEC_SCHEMA_ID, GraphSpec
from feedbax.contracts.loaded_model import LOADED_MODEL_SCHEMA_ID
from feedbax.contracts.project import LoadedModelDocument
from feedbax.contracts.project_io import TextProject
from feedbax.contracts.task_document import STORED_TASK_DOCUMENT_SCHEMA_ID
from feedbax.contracts.objective_document import STORED_OBJECTIVE_DOCUMENT_SCHEMA_ID
from feedbax.contracts.training_document import TRAINING_DOCUMENT_SCHEMA_ID
from feedbax.planner.project_plan import compile_project
from feedbax.contracts.project_resolution import BaseReaders, ProjectDiagnostic
from feedbax.contracts.request_identity import decode_request
from feedbax.contracts.request_refs import ProductRef
from feedbax.contracts.request_specs import DocumentTrainingRequestSpec
from feedbax.contracts.studio_training import PublishedTrainingCheckpoint
from feedbax.host import HostClient, HostError
from feedbax.persistence.completion import completion_checkpoint, completion_file
from feedbax.host.protocol import LIVE_STATES
from feedbax.host.records import JobsSnapshot
from feedbax.jobs import _verified_training_receipt
from feedbax.persistence.artifact_custody import (
    ImmutableArtifactBlobProvider,
    content_object_relative_path,
)
from feedbax.persistence.evaluation_subject import read_terminal_train_subject
from feedbax.persistence.receipt_content import success_content_objects
from feedbax.persistence.reachability import (
    DEFAULT_SUPERSEDED_DAYS,
    Reachability,
    RootObservation,
    Size,
    measure_store,
    object_target,
    superseded_days,
)
from feedbax.persistence.canonical_evaluate import BoundEvaluationJobInput
from feedbax.contracts.rollout_request import evaluation_objective_reference, initial_evaluation_references
from feedbax.persistence.canonical_train import BoundStudioTrainingJobInput
from feedbax.persistence.method_checkpoint import method_checkpoint_files
from feedbax.persistence.retirement import retired_attempts
from feedbax.persistence.checkpoint_errors import CheckpointCustodyError
from feedbax.persistence.project_subject import imported_model_reader
from feedbax.persistence.train_metrics import read_metric_prefix
from feedbax.result_accounts import ResultView


@dataclass(frozen=True)
class CheckpointSize:
    job: str
    transaction: str
    files: int
    bytes: int


@dataclass(frozen=True)
class ProjectRetention:
    project: str
    revision: str
    store: str
    host_cursor: int | None
    objects: Reachability
    checkpoint_files: Size
    checkpoints: tuple[CheckpointSize, ...]


def _observed(name: str, *objects: ContentObjectRef) -> RootObservation:
    return RootObservation(name, tuple(object_target(ref) for ref in objects))


def _document_roots(text: TextProject, errors: list[str], gaps: list[str]) -> list[RootObservation]:
    """The objects the project's documents name directly, read from the authored snapshot without a compile."""
    roots = []
    graph_schemas = {GRAPH_SPEC_SCHEMA_ID: GraphSpec, ACAUSAL_GRAPH_SCHEMA_ID: AcausalGraphSpec}
    for name, document in text.project.documents.items():
        if document.schema_id in (STORED_TASK_DOCUMENT_SCHEMA_ID, STORED_OBJECTIVE_DOCUMENT_SCHEMA_ID, TRAINING_DOCUMENT_SCHEMA_ID):
            continue
        model = graph_schemas.get(document.schema_id)
        loaded = document.schema_id == LOADED_MODEL_SCHEMA_ID
        if model is None and not loaded:
            gaps.append(f"document {name}: no Store-root traversal for {document.schema_id}")
            continue
        composed = compose_document(text.project.documents.get, name)
        if isinstance(composed, ProjectDiagnostic):
            errors.append(f"document {name}: {composed.detail}")
            continue
        try:
            if loaded:
                source = LoadedModelDocument.model_validate(composed.payload).lower()
                roots.append(RootObservation(f"document:{name}", (
                    object_target(source.model), ContentRetentionTarget(ref_kind="tree", tree=source.weights),
                )))
                continue
            assert model is not None
            assets = tuple(
                ref for _, ref in model_asset_refs(model.model_validate(composed.payload))
            )
        except ValueError as error:
            errors.append(f"document {name}: {error}")
        else:
            if assets:
                roots.append(_observed(f"document:{name}", *assets))
    return roots


def _compiled_roots(text: TextProject, gaps: list[str]) -> list[RootObservation]:
    """The model assets of every authored Train run, which a compile of the whole project finds."""
    roots = []
    plan = compile_project(text.project, readers=BaseReaders(imported_model=imported_model_reader(text.store_path)))
    for (_, step), planned in plan.steps.items():
        if planned.kind != "train":
            gaps.append(f"step {step}: no complete Store-root traversal for {planned.kind}")
    for problem in plan.diagnostics:
        step = plan.steps.get((problem.variant, problem.step))
        if problem.step is None or (step is not None and step.kind == "train"):
            gaps.append(
                f"authored Train roots unavailable at {problem.step or 'project'}:{problem.path}"
            )
    for run in plan.runs:
        if run.kind == "train":
            decoded = decode_request(plan.requests[run.request_id], plan.documents.__getitem__)
            assert isinstance(decoded.spec, DocumentTrainingRequestSpec)
            from feedbax.compiler.model_document import lower_model_document
            from feedbax.application.composition import load_application

            documents = decoded.spec.trial_documents
            graph = lower_model_document(documents.model, load_application().bundle.components).graph
            assets = tuple(ref for _, ref in model_asset_refs(graph))
            if assets:
                key = run.key
                roots.append(_observed(f"authored:{key.variant}/{key.step}/{key.row}", *assets))
    return roots


def _checkpoint_files(root: Path, checkpoint: PublishedTrainingCheckpoint) -> dict[Path, int]:
    pointer = checkpoint.pointer
    if Path(pointer.run_id).name != pointer.run_id or pointer.run_id in {"", ".", ".."}:
        raise ValueError("invalid checkpoint job ID")
    expected = root / "checkpoints" / pointer.run_id
    if checkpoint.checkpoint_root != expected:
        raise ValueError("checkpoint root differs from the exact published attempt")

    if pointer.completed_updates != checkpoint.completed_updates:
        raise ValueError("checkpoint coordinate differs from the retained job")
    sizes = {}
    store = ImmutableArtifactBlobProvider(root)
    for path, ref in method_checkpoint_files(expected, pointer, include_extra=True, model_store=store).items():
        with completion_file(root, path.relative_to(root).as_posix()) as (_, size):
            if size != ref.size_bytes:
                raise ValueError(f"checkpoint file size differs: {path.relative_to(root)}")
            sizes[path] = size
    return sizes


def _receipt_objects(root: Path, completion: Mapping) -> tuple[ContentObjectRef, ...]:
    files = tuple(
        ContentObjectRef((file["sha256"], file["size_bytes"]))
        for file in completion["files"]
        if file["path"] == content_object_relative_path(file["sha256"]).as_posix()
    )
    if (metrics := completion.get("metrics")) is None:
        return files
    history = read_metric_prefix(
        ImmutableArtifactBlobProvider(root),
        ContentObjectRef.model_validate(metrics), completed=completion["checkpoint"]["completed_updates"],
    )
    return (*files, *history.references)


def _job_roots(
    root: Path,
    job: dict,
    gaps: list[str],
) -> tuple[RootObservation | None, list[tuple[PublishedTrainingCheckpoint, dict[Path, int]]]]:
    name = f"job:{job['id']}"
    request = job["request"]
    payload = job["launch"]["payload"]
    refs = []
    pointers = []
    terminal = None
    if payload.get("canonical_request") is not None and request.startswith("train:"):
        binding = BoundStudioTrainingJobInput.model_validate(payload)
        if (binding.manifest_root, binding.project_id, binding.request_id) != (
            root,
            job["project"],
            request,
        ):
            raise ValueError("Train launch differs from the scoped job")
        assert binding.canonical_request is not None
        refs.extend((binding.canonical_request.request, *binding.canonical_request.documents))
        if (imported := binding.canonical_request.imported_model) is not None:
            refs.extend(success_content_objects(ImmutableArtifactBlobProvider(root), imported))
        from feedbax.compiler.model_document import lower_model_document
        from feedbax.application.composition import load_application

        documents = binding.spec.trial_documents
        graph = lower_model_document(documents.model, load_application().bundle.components).graph
        refs.extend(ref for _, ref in model_asset_refs(graph))
        if binding.resume is not None:
            pointers.append(binding.resume)
        if binding.checkpoint_input is not None:
            pointers.append(binding.checkpoint_input.checkpoint)
    elif payload.get("canonical_request") is not None and request.startswith("evaluate:"):
        binding = BoundEvaluationJobInput.model_validate(payload)
        if (binding.manifest_root, binding.project_id, binding.request_id) != (
            root,
            job["project"],
            request,
        ):
            raise ValueError("Evaluate launch differs from the scoped job")
        refs.append(binding.canonical_request.request)
        terminal = binding.canonical_request.terminal
        store = ImmutableArtifactBlobProvider(root)
        decoded = decode_request(store.get_object(binding.canonical_request.request), store.get_object)
        if binding.canonical_request.initial_model is not None:
            for content in initial_evaluation_references(decoded.inputs).values():
                refs.extend(success_content_objects(store, content))
        elif (objective := evaluation_objective_reference(decoded.inputs)) is not None:
            refs.extend(success_content_objects(store, objective))
    else:
        gaps.append(f"{name}: no typed canonical launch binding")

    for edge in job["edges"]:
        if edge.get("authenticated_completion") and edge["satisfied"]:
            bound = edge["binding"]
            if "terminal" in bound:
                terminal = TerminalTrainSubject.model_validate(bound["terminal"])
                continue
            members = (
                bound["checkpoint_selection"]["members"]
                if "checkpoint_selection" in bound
                else (bound["completion"],)
            )
            for member in members:
                refs.extend(_receipt_objects(root, member))
                pointers.append(completion_checkpoint(root, member["checkpoint"]))

    if terminal is not None:
        checkpoint = ProductRef.model_validate(payload["canonical_request"]["checkpoint"])
        store = ImmutableArtifactBlobProvider(root)
        producer, _ = read_terminal_train_subject(store, terminal, checkpoint.request_id)
        refs.extend((
            terminal.receipt, producer.request.object, *producer.request.documents,
            *success_content_objects(store, terminal.model),
        ))

    outcome = job.get("outcome") or {}
    completion = outcome.get("completion")
    if completion is not None:
        if (
            completion["request_id"],
            completion["producer_job_id"],
        ) != (request, job["id"]):
            raise ValueError("terminal completion differs from the scoped job")
        refs.extend(_receipt_objects(root, completion))
    elif job["state"] == "succeeded":
        if terminal is not None and outcome.get("store_success") is not None:
            refs.append(ContentObjectRef.model_validate(outcome["store_success"]))
        else:
            gaps.append(f"{name}: canonical terminal product closure is unavailable")

    if job.get("checkpoint") is not None:
        pointers.append(PublishedTrainingCheckpoint.model_validate(job["checkpoint"]))
        gaps.append(f"{name}: the Host snapshot carries the latest checkpoint only")
    checkpoints = {}
    for checkpoint in pointers:
        pointer = checkpoint.pointer
        key = (pointer.run_id, pointer.transaction_id)
        if key in checkpoints:
            if checkpoints[key][0] != checkpoint:
                gaps.append(f"{name}: conflicting checkpoint evidence for {pointer.transaction_id}")
            continue
        try:
            checkpoints[key] = checkpoint, _checkpoint_files(root, checkpoint)
        except (CheckpointCustodyError, ValueError, OSError) as error:
            gaps.append(f"{name} checkpoint {pointer.transaction_id}: {error}")
    return _observed(name, *refs) if refs else None, list(checkpoints.values())


@dataclass(frozen=True)
class ProjectObservations:
    """The roots a saved project and its Host name in a Store, read without the Store lock.

    ``errors`` name roots that exist and could not be walked; ``gaps`` name evidence that is incomplete."""

    roots: tuple[RootObservation, ...]
    errors: tuple[str, ...]
    gaps: tuple[str, ...]
    snapshot: JobsSnapshot | None
    checkpoint_files: Size
    checkpoints: tuple[CheckpointSize, ...]
    host_error: str | None = None
    """Why the Host's job roots could not be read: a retirement refuses, and a release has no live reader to check."""

    @property
    def retirement_errors(self) -> tuple[str, ...]:
        return self.errors if self.host_error is None else (*self.errors, self.host_error)

    def live_reads(self) -> dict[str, tuple[str, str]]:
        """The requests whose outputs a live job (queued, assigned, running or stopping) reads, each with the label
        (else the id) and state of one such job: by an edge to a job of the request, or by the request's receipt pinned
        in its delivery's ``retained``."""
        if self.snapshot is None:
            return {}
        jobs: dict[str, dict[str, Any]] = {job["id"]: job for job in cast(list[dict[str, Any]], self.snapshot["jobs"])}
        found: dict[str, str] = {}
        for job in jobs.values():
            if job["state"] not in LIVE_STATES:
                continue
            requests: set[str] = {
                jobs[edge["job_id"]]["request"] for edge in job.get("edges", ()) if edge["job_id"] in jobs
            }
            requests.update(job.get("launch", {}).get("payload", {}).get("retained", {}))
            for request in requests:
                found.setdefault(request, (job["data"].get("label") or job["id"], job["state"]))
        return found


def _snapshot(
    host: HostClient, project: str, store_id: str | None, requests: Collection[str] | None = None,
) -> JobsSnapshot:
    return host.jobs_snapshot(
        project=project,
        start_host=False,
        include_launch=True,
        **({"live_store_id": store_id} if store_id is not None else {}),
        **({"reading": sorted(requests)} if requests is not None else {}),
    )


def project_observations(
    text: TextProject, host: HostClient, *, requests: Collection[str] | None,
    retired: frozenset[str] = frozenset(),
) -> ProjectObservations:
    """Read the roots the project and its Host name in its Store, skipping the jobs of ``retired`` attempts.

    With ``requests``, only what bears on them: the objects the project's documents name, and the Host's jobs of
    those requests and the jobs that read them. With None, everything: every authored Train run's model assets, which
    takes a compile of the project, and every job of the project."""
    store = ImmutableArtifactBlobProvider(text.store_path)
    project = text.root.name
    errors: list[str] = []
    gaps: list[str] = []
    roots = _document_roots(text, errors, gaps)
    if requests is None:
        roots.extend(_compiled_roots(text, gaps))
    summaries = {}
    checkpoint_files = {}
    snapshot = None
    host_error = None
    try:
        snapshot = _snapshot(host, project, store.read_store_id(), requests)
    except HostError as error:
        host_error = f"Host job roots unavailable: {error}"
    else:
        jobs = {
            job["id"]: job
            for job in snapshot["jobs"]
            if job["project"] == project and job["data"].get("manifest_root") == str(store.root)
            and job["id"] not in retired
        }
        for job in snapshot["jobs"]:
            if job["id"] not in jobs and job["id"] not in retired and job.get("launch", {}).get("payload", {}).get(
                "manifest_root"
            ) == str(store.root):
                gaps.append(f"job:{job['id']}: Store scope lacks a supported Host authority")
        successes = set()
        view = ResultView(store.root)
        for job in reversed(jobs.values()):
            request = job["request"]
            if job["state"] == "succeeded":
                if request.startswith("train:"):
                    available = _verified_training_receipt(job, view) is not None
                elif request.startswith("evaluate:"):
                    available = not isinstance(view.job_standing(job), str)
                else:
                    available = False
                if not available:
                    gaps.append(f"job:{job['id']}: successful receipt authority is unavailable")
                elif request in successes:
                    gaps.append(
                        f"request {request}: exact supersession links and timestamps are unavailable"
                    )
                else:
                    successes.add(request)
            elif job["state"] not in LIVE_STATES and request in successes:
                continue
            try:
                observation, checkpoints = _job_roots(store.root, job, gaps)
            except (ValueError, TypeError, KeyError, OSError) as error:
                errors.append(f"job:{job['id']}: {error}")
                continue
            if observation is not None:
                roots.append(observation)
            for checkpoint, files in checkpoints:
                pointer = checkpoint.pointer
                summaries[pointer.run_id, pointer.transaction_id] = CheckpointSize(
                    pointer.run_id,
                    pointer.transaction_id,
                    len(files),
                    sum(files.values()),
                )
                checkpoint_files.update(files)
    return ProjectObservations(
        tuple(roots), tuple(errors), tuple(gaps), snapshot,
        Size(len(checkpoint_files), sum(checkpoint_files.values())),
        tuple(summary for _, summary in sorted(summaries.items())), host_error,
    )


def inspect_project_retention(text: TextProject, host: HostClient) -> ProjectRetention:
    """Read scoped Host evidence, then measure the Store under its existing lock."""
    now = datetime.now(UTC)
    days = superseded_days(
        text.configuration.settings.get("keep_superseded", DEFAULT_SUPERSEDED_DAYS)
    )
    store = ImmutableArtifactBlobProvider(text.store_path)
    project = text.root.name
    observed = project_observations(text, host, requests=None, retired=retired_attempts(store))
    objects = measure_store(
        store,
        now=now,
        keep_superseded_days=days,
        observations=observed.roots,
        gaps=(*observed.retirement_errors, *observed.gaps),
    )
    if objects.eligible is not None and objects.eligible.objects:
        try:
            stable = observed.snapshot == _snapshot(host, project, store.read_store_id())
        except HostError:
            stable = False
        if not stable:
            objects = replace(
                objects,
                unclassified=objects.eligible,
                eligible=None,
                eligible_digests=None,
                roots=tuple(replace(root, unshared=None) for root in objects.roots),
                gaps=("Host root evidence changed or became unavailable during the Store read",),
            )
    return ProjectRetention(
        project,
        text.revision,
        str(store.root),
        observed.snapshot["cursor"] if observed.snapshot is not None else None,
        objects,
        observed.checkpoint_files,
        observed.checkpoints,
    )
