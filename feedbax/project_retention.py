"""Root evidence for a saved project's read-only Store report."""

from collections.abc import Collection, Mapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from feedbax.application.bundle import ApplicationRegistryBundle
from feedbax.application.stored_regions import StoredRegionRegistries
from feedbax.compiler.model_assets import model_asset_refs
from feedbax.component_registry import ComponentRegistry
from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.contracts.effective_success import HeldTrainSubject, TerminalTrainSubject, read_success_object
from feedbax.contracts.document_kinds import NAMES_NOTHING, document_kinds
from feedbax.contracts.project import Project
from feedbax.contracts.project_io import TextProject
from feedbax.planner.project_plan import compile_project
from feedbax.contracts.project_resolution import BaseReaders, ProjectDiagnostic, compose_document
from feedbax.contracts.stored_regions import StoredRegionResolver
from feedbax.contracts.request_identity import decode_request
from feedbax.contracts.request_specs import DocumentTrainingRequestSpec
from feedbax.contracts.studio_training import PublishedTrainingCheckpoint
from feedbax.contracts.refusal import Refused
from feedbax.host import HostClient
from feedbax.persistence.completion import completion_file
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
from feedbax.persistence.canonical_train import CanonicalTrainRequestBinding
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
    objects: Reachability
    checkpoint_files: Size
    checkpoints: tuple[CheckpointSize, ...]


def _observed(name: str, *objects: ContentObjectRef) -> RootObservation:
    return RootObservation(name, tuple(object_target(ref) for ref in objects))


def _document_roots(project: Project, regions: StoredRegionResolver, errors: list[str]) -> list[RootObservation]:
    """The objects the project's documents name directly, read from the authored snapshot without a compile.

    A document of a kind that names objects whose objects cannot be read is an error, which retirement and release
    refuse on."""
    roots = []
    for name, document in project.documents.items():
        traverse = document_kinds()[document.schema_id].store_roots
        if traverse == NAMES_NOTHING:
            continue
        composed = compose_document(project.documents.get, name, regions=regions)
        if isinstance(composed, ProjectDiagnostic):
            errors.append(f"document {name}: {composed.detail}")
            continue
        try:
            targets = traverse(composed.payload)
        except ValueError as error:
            errors.append(f"document {name}: {error}")
            continue
        if targets:
            roots.append(RootObservation(f"document:{name}", targets))
    return roots


def _compiled_roots(text: TextProject, registries: ApplicationRegistryBundle, gaps: list[str]) -> list[RootObservation]:
    """The model assets of every authored Train run, which a compile of the whole project finds."""
    roots = []
    plan = compile_project(
        text.project, registries, readers=BaseReaders(imported_model=imported_model_reader(text.store_path)),
    )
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

            documents = decoded.spec.trial_documents
            graph = lower_model_document(documents.model, registries.components).graph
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
    components: ComponentRegistry,
    gaps: list[str],
) -> tuple[RootObservation | None, list[tuple[PublishedTrainingCheckpoint, dict[Path, int]]]]:
    name = f"job:{job['id']}"
    request = job["request"]
    payload = job["launch"]["payload"]
    refs = []
    pointers = []
    terminal = None
    if payload.get("canonical_request") is not None and request.startswith("train:"):
        # A terminal job's launch may be of an earlier form; only the fields every form has are read.
        if (Path(payload["manifest_root"]), payload["project_id"], payload["request_id"]) != (
            root,
            job["project"],
            request,
        ):
            raise ValueError("Train launch differs from the scoped job")
        canonical = CanonicalTrainRequestBinding.model_validate(payload["canonical_request"])
        refs.extend((canonical.request, *canonical.documents))
        store = ImmutableArtifactBlobProvider(root)
        if (imported := canonical.imported_model) is not None:
            refs.extend(success_content_objects(store, imported))
        from feedbax.compiler.model_document import lower_model_document

        decoded = decode_request(store.get_object(canonical.request), store.get_object)
        assert isinstance(decoded.spec, DocumentTrainingRequestSpec)
        graph = lower_model_document(decoded.spec.trial_documents.model, components).graph
        refs.extend(ref for _, ref in model_asset_refs(graph))
        if (resume := payload.get("resume")) is not None:
            pointers.append(PublishedTrainingCheckpoint.model_validate(resume))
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
        if binding.canonical_request.held is not None:
            refs.extend(_held_objects(ImmutableArtifactBlobProvider(root), binding.canonical_request.held))
        store = ImmutableArtifactBlobProvider(root)
        decoded = decode_request(store.get_object(binding.canonical_request.request), store.get_object)
        if binding.canonical_request.initial_model is not None:
            for content in initial_evaluation_references(decoded.inputs).values():
                refs.extend(success_content_objects(store, content))
        elif (objective := evaluation_objective_reference(decoded.inputs)) is not None:
            refs.extend(success_content_objects(store, objective))
    else:
        gaps.append(f"{name}: no typed canonical launch binding")

    ranked: list[ContentObjectRef] = []
    for edge in job["edges"]:
        if edge.get("authenticated_completion") and edge["satisfied"]:
            bound = edge["binding"]
            if "terminal" in bound:
                terminal = TerminalTrainSubject.model_validate(bound["terminal"])
                ranked.extend(
                    TerminalTrainSubject.model_validate(claim["terminal"]).receipt
                    for claim in bound.get("best_rank", {}).get("candidates", ())
                )
                continue
            if "held" in bound:
                refs.extend(_held_objects(ImmutableArtifactBlobProvider(root), HeldTrainSubject.model_validate(bound["held"])))

    if terminal is not None:
        store = ImmutableArtifactBlobProvider(root)
        producer, _ = read_terminal_train_subject(store, terminal)
        refs.extend((
            terminal.receipt, producer.request.object, *producer.request.documents,
            *success_content_objects(store, terminal.model),
        ))
        for receipt in ranked:
            candidate = read_success_object(receipt, store.get_object)
            refs.extend((
                receipt, candidate.request.object, *candidate.request.documents,
                *success_content_objects(store, candidate.products["metrics"][0]),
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
        (else the id) and state of one such job: by an edge to a job of the request, as a candidate of its Best
        selection, or by the request's receipt pinned in its delivery's ``retained``."""
        if self.snapshot is None:
            return {}
        jobs: dict[str, dict[str, Any]] = {job["id"]: job for job in cast(list[dict[str, Any]], self.snapshot["jobs"])}
        found: dict[str, str] = {}
        for job in jobs.values():
            if job["state"] not in LIVE_STATES:
                continue
            requests: set[str] = {
                jobs[edge["job_id"]]["request"] for edge in job.get("edges", ())
                if edge["job_id"] in jobs and edge["job_id"] != job["id"]
            }
            payload = job.get("launch", {}).get("payload", {})
            requests.update(payload.get("retained", {}))
            checkpoint = (payload.get("canonical_request") or {}).get("checkpoint") or {}
            if checkpoint.get("kind") == "best_rank":
                requests.update(candidate["reference"]["request_id"] for candidate in checkpoint["candidates"])
            for request in requests:
                found.setdefault(request, (job["data"].get("label") or job["id"], job["state"]))
        return found


def _held_objects(store: ImmutableArtifactBlobProvider, pin: HeldTrainSubject) -> list[ContentObjectRef]:
    """What an Evaluate's held Train checkpoints keep: each publication with its Model, the Train request, and the
    closure with its run manifest."""
    from feedbax.persistence.checkpoint_publication import model_product, read_retained_checkpoint

    refs = [pin.producer.object, *pin.producer.documents]
    for source in pin.checkpoints:
        manifest, _ = read_retained_checkpoint(store, source, pin.producer)
        refs.extend((source.transaction, source.train_binding, *success_content_objects(store, model_product(manifest).content)))
    if (closure := pin.closure) is not None:
        refs.extend((closure.checkpoint.transaction, closure.checkpoint.train_binding))
        if closure.receipt is not None:
            refs.append(closure.receipt)
    return refs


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
    text: TextProject, host: HostClient, registries: ApplicationRegistryBundle, *, requests: Collection[str] | None,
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
    roots = _document_roots(text.project, StoredRegionRegistries(registries), errors)
    if requests is None:
        roots.extend(_compiled_roots(text, registries, gaps))
    summaries = {}
    checkpoint_files = {}
    snapshot = None
    host_error = None
    try:
        snapshot = _snapshot(host, project, store.read_store_id(), requests)
    except Refused as error:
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
                observation, checkpoints = _job_roots(store.root, job, registries.components, gaps)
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


def inspect_project_retention(
    text: TextProject, host: HostClient, registries: ApplicationRegistryBundle,
) -> ProjectRetention:
    """Read scoped Host evidence, then measure the Store under its existing lock."""
    now = datetime.now(UTC)
    days = superseded_days(
        text.configuration.settings.get("keep_superseded", DEFAULT_SUPERSEDED_DAYS)
    )
    store = ImmutableArtifactBlobProvider(text.store_path)
    project = text.root.name
    observed = project_observations(text, host, registries, requests=None, retired=retired_attempts(store))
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
        except Refused:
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
        objects,
        observed.checkpoint_files,
        observed.checkpoints,
    )
