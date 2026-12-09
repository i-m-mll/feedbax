"""The saved Plan admits an exact Train request to the real local daemon and worker."""

import json
from contextlib import ExitStack
from copy import deepcopy
from hashlib import sha256
import os
from pathlib import Path
from textwrap import dedent

import numpy as np
import pytest
from fastapi.testclient import TestClient

from feedbax.contracts.checkpoint_projection import ContinuationEncoding
from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.contracts.effective_success import Product
from feedbax.contracts.jobs import JobReceipt, StudioSubmissionActor, StudioTrainMetricHistory
from feedbax.contracts.manifest import canonical_manifest_path, load_manifest
from feedbax.planner.project_plan import RunKey
from feedbax.contracts.request_identity import decode_request
from feedbax.contracts.request_refs import ContentRef, NamedMember, ProductRef
from feedbax.contracts.store_closure import ReceiptRoot, StoreClosureRef, read_store_closure_ref
from feedbax.contracts.studio_project import StudioProjectCreateFiles, StudioProjectPatch
from feedbax.contracts.studio_training import PublishedTrainingCheckpoint
from feedbax.host import HostError, Job, Launch
from feedbax.persistence.completion import CompletionFileError
from feedbax.persistence.best_selection import rank_train_metric
from feedbax.host.job_completion import verify_bound_training_completion, verify_training_model_product
from feedbax.jobs import JobConflict, JobService, _result_intact
from feedbax.result_accounts import ResultView
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.effective_success import SuccessView, run_ref_name
from feedbax.persistence.method_checkpoint import read_method_checkpoint_manifest
from feedbax.persistence.receipt_closure import ReceiptClosure
from feedbax.persistence.store_sync import sync_store
from feedbax.persistence.train_metrics import manifest_metric_history, metric_segments, read_final_train_metrics, read_metric_prefix, train_metrics_ref
from feedbax.application.composition import load_application
from feedbax.persistence.canonical_train import BoundStudioTrainingJobInput, StoredTrainBinding, verify_training_request_binding
from feedbax.persistence.evidence import receipt_evidence_objects
from feedbax.web.app import create_app
from feedbax.web.services.project_folder import ProjectFolderService
from tests.support.checked_runs import whole_train_runs
from tests.support.managed_train_fixture import managed_stored_train_payload
from tests.support.finite_train import install_inline_finite_gate
from tests.support.host import admit, held_until_released, job_row, restart, inline_job, run_job, token, wait_until
from tests.support.host import no_guards


@pytest.fixture
def host(inline_host):
    return inline_host


def test_completed_short_train_metrics_plot_exact_updates(host, tmp_path, monkeypatch):
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(host.root))
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    host.policy(compute=1)
    release = tmp_path / "release"
    with TestClient(create_app(projects_dir=tmp_path / "projects", automatic_run="off")) as client:
        folders = client.app.state.project_folders
        snapshot = folders.new("metric-history").snapshot
        project = snapshot.project_id
        snapshot = folders.create_files(project, StudioProjectCreateFiles.model_validate({
            "revision": snapshot.revision,
            "files": [{
                "kind": "step", "id": "train",
                "step": {"label": "Train", "kind": "train", "base": {"inline": managed_stored_train_payload(batches=3)}},
            }],
        })).snapshot
        gate = inline_job(token("metric-history-gate"), held_until_released(release), project=project)
        admit(host, token("metric-history-gate-admission"), gate)
        try:
            wait_until(lambda: job_row(host, gate.id, "running"))
            submission = client.post(f"/api/projects/{project}/train-runs", json={
                "revision": snapshot.revision, "token": token("metric-history-train"),
                "run_keys": [{"variant": "default", "step": "train", "row": "default"}],
            })
            assert submission.status_code == 202, submission.text
            (attempt,) = submission.json()["items"]
            assert attempt["disposition"] == "admitted", attempt
            job_id = attempt["job_id"]
            endpoint = f"/api/jobs/{job_id}/training-metrics"
            assert client.get(endpoint, params={"project": project}).status_code == 422
            for intervals in (0, 1025):
                assert client.get(endpoint, params={"project": project, "intervals": intervals}).status_code == 422
            assert client.get(endpoint, params={"project": project, "intervals": 256}).status_code == 404
        finally:
            release.touch()

        row = wait_until(lambda: (
            observed if (observed := job_row(host, job_id)) and observed["outcome"] is not None else None
        ))
        assert row["state"] == "succeeded", row["outcome"]
        store = ImmutableArtifactBlobProvider(Path(row["data"]["manifest_root"]))
        checkpoint = PublishedTrainingCheckpoint.model_validate(row["checkpoint"])
        transaction = read_method_checkpoint_manifest(checkpoint.checkpoint_root, checkpoint.pointer)
        success = SuccessView(store).read_attempt(job_id)
        head = train_metrics_ref(success.receipt)
        assert head == transaction.metrics_prefix
        manifest_info = row["outcome"]["receipt"]
        manifest = load_manifest(canonical_manifest_path("TrainingRunManifest", manifest_info["manifest_id"], root=store.root))
        assert manifest_metric_history(manifest) == (head, 1)
        history = read_metric_prefix(store, head, completed=3, origin=0)
        owned = ReceiptClosure(store).owned_objects(success.ref)
        assert all(ref in owned for ref in history.references)
        assert not list(checkpoint.checkpoint_root.glob("**/*.jsonl"))

        response = client.get(endpoint, params={"project": project, "intervals": 256})
        assert response.status_code == 200, response.text
        result = StudioTrainMetricHistory.model_validate_json(response.content)
        assert result.job_id == job_id and result.start_exclusive == 0 and result.ends == [1, 2, 3]
        loss, = (item for item in result.metrics if item.path == ["train_loss"])
        assert loss.mean == loss.min == loss.max and loss.final == loss.mean[-1]
        stored = np.concatenate([arrays[("train_loss",)] for arrays in metric_segments(store, history)])
        np.testing.assert_array_equal(np.asarray(loss.mean, dtype=stored.dtype), stored)
        assert float(stored[-1]) == manifest.summary_metrics["train_loss"]
        request_id = success.receipt.request.id
        condition = read_final_train_metrics(store, success.receipt, request_id)
        altered_summary = manifest.model_copy(update={"summary_metrics": {"train_loss": -123.0}})
        altered_receipt = altered_summary.model_dump_json().encode()
        best = rank_train_metric(store, altered_receipt, JobReceipt(
            manifest_id=manifest.id, manifest_sha256=sha256(altered_receipt).hexdigest(),
        ), job_id, "train_loss")
        assert best.value == condition("train_loss") == float(stored[-1])
        assert client.get(endpoint, params={"project": "another-project", "intervals": 256}).status_code == 404

        store.object_path(history.chunks[0][1].container).unlink()
        assert client.get(endpoint, params={"project": project, "intervals": 256}).status_code == 409

        legacy_blob = store.store_object(b'{"update":1,"metrics":{"train_loss":19}}\n')
        legacy = SuccessView(store).publish_bound(
            success.receipt.request, attempt="legacy-train", bindings=success.receipt.inputs,
            continuation=success.receipt.continuation, products={**success.receipt.products, "metrics": (
                Product(name="updates", content=ContentRef(
                    sha256=legacy_blob.sha256, size=legacy_blob.size_bytes, media_type="application/x-ndjson",
                )),
            )},
        )
        legacy_row = row | {"id": legacy.receipt.attempt, "outcome": row["outcome"] | {
            "store_success": legacy.ref.model_dump(mode="json"),
        }}
        jobs = client.app.state.job_service
        jobs_snapshot = jobs.host.jobs_snapshot

        def legacy_snapshot(**kwargs):
            observed = jobs_snapshot(**kwargs)
            return observed | {"jobs": [legacy_row if item["id"] == job_id else item for item in observed["jobs"]]}

        monkeypatch.setattr(jobs.host, "jobs_snapshot", legacy_snapshot)
        fresh_host = tmp_path / "fresh-host"

        def read(reader):
            (train,) = whole_train_runs(reader, project, snapshot.revision)["rows"]
            assert train["result"] is None and train["status"] == "corrupt" and train["reason"]
            return train["status"], train["reason"]

        def fresh_read():
            with monkeypatch.context() as env:
                env.setenv("FEEDBAX_HOST_ROOT", str(fresh_host))
                with TestClient(create_app(projects_dir=tmp_path / "projects", automatic_run="off")) as fresh:
                    train = read(fresh)
            assert not fresh_host.exists()
            return train

        before = fresh_read()
        assert read(client) == before
        assert not _result_intact(ResultView(store.root), legacy_row)
        assert fresh_read() == before


@pytest.mark.real_process(
    "The Host dies inside the terminal Store commit of a real Train, and the next Host "
    "republishes it over the committed receipt, or fails it when the committed state is "
    "damaged."
)
@pytest.mark.parametrize("damage_committed_state", [False, True], ids=["recover", "corrupt"])
def test_saved_train_admission_uses_exact_plan_request_through_terminal_custody(
    private_host, tmp_path, monkeypatch, damage_committed_state,
):
    host = private_host
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    registries = load_application().bundle
    jobs = JobService(host, registries)
    folders = ProjectFolderService(
        tmp_path / "projects", components=registries.components,
        functions=registries.expression_functions, python_tasks=registries.python_tasks,
        training_methods=registries.training_methods,
    )
    snapshot = folders.new("admission").snapshot
    project = snapshot.project_id
    payload = managed_stored_train_payload()
    for name in ("train", "stable"):
        snapshot = folders.create_files(
            project,
            StudioProjectCreateFiles.model_validate(
                {
                    "revision": snapshot.revision,
                    "files": [{
                        "kind": "step",
                        "id": name,
                        "step": {"label": "Step", "kind": "train", "base": {"inline": payload}},
                    }],
                }
            ),
        ).snapshot

    train = RunKey("default", "train", "default")
    stable = RunKey("default", "stable", "default")
    reviewed = folders.read_plan(project, revision=snapshot.revision, source_runs=(train, stable))
    assert not reviewed.plan.diagnostics
    ids = {row.key: row.request_id for row in reviewed.plan.runs}
    request_id = ids[train]
    assert request_id == ids[stable] and request_id.startswith("train:")
    assert not reviewed.store_path.exists()

    host.policy(compute=1)
    release = tmp_path / "release"
    gate = run_job(
        "gate",
        held_until_released(release),
        project=project,
    )
    admit(host, "gate", gate)
    wait_until(lambda: job_row(host, gate.id, "running"))
    submitted = jobs.admit_plan(folders, reviewed, run_keys=(train,), token="saved-train")
    (item,) = submitted.items
    assert item.disposition == "admitted"
    attempt = item.job_id
    (row,) = host.jobs(job_id=attempt, include_launch=True)
    assert row["request"] == request_id and row["state"] == "queued"
    launch = BoundStudioTrainingJobInput.model_validate(row["launch"]["payload"])
    assert launch.request_id == request_id and launch.manifest_root == reviewed.store_path
    assert launch.canonical_request is not None
    store = ImmutableArtifactBlobProvider(reviewed.store_path)
    encoded = store.get_object(launch.canonical_request.request)
    assert encoded == reviewed.plan.requests[request_id]
    refs = {ref.sha256: ref for ref in launch.canonical_request.documents}
    assert all(
        store.get_object(ref) == reviewed.plan.documents[digest] for digest, ref in refs.items()
    )
    decoded = decode_request(encoded, lambda digest: store.get_object(refs[digest]))
    assert decoded.id == request_id
    assert launch.spec == decoded.spec

    edited = folders.patch(
        project,
        StudioProjectPatch.model_validate(
            {
                "revision": snapshot.revision,
                "address": {"kind": "step", "id": "train"},
                "patches": [
                    {
                        "op": "add",
                        "path": "/base/inline/seed",
                        "value": 7,
                    }
                ],
            }
        ),
    )
    current = folders.read_plan(project, revision=edited.revision)
    current_ids = {row.key: row.request_id for row in current.plan.runs}
    assert current_ids[train] != request_id and current_ids[stable] == request_id
    assert jobs.admit_plan(folders, reviewed, run_keys=(train,), token="saved-train") == submitted
    with pytest.raises(JobConflict):
        jobs.admit_plan(folders, reviewed, run_keys=(stable,), token="saved-train")
    stale = jobs.admit_plan(folders, reviewed, run_keys=(train, stable), token="old-plan")
    rejected, attached = stale.items
    assert rejected.disposition == "rejected" and rejected.job_id is None
    assert "payload.seed" in rejected.reason
    assert attached.disposition == "attached" and attached.job_id == attempt

    foreign_store = ImmutableArtifactBlobProvider(tmp_path / "foreign-store")
    foreign_store_id = foreign_store.store_id
    foreign_launch = Launch(
        **(
            row["launch"]
            | {
                "payload": row["launch"]["payload"] | {"manifest_root": str(foreign_store.root)},
            }
        )
    )
    foreign = Job("foreign", project, request_id, foreign_launch)
    (foreign_item,) = admit(host, "foreign-store", foreign)["items"]
    assert (foreign_item["disposition"], foreign_item["job_id"]) == ("admitted", foreign.id)
    assert job_row(host, foreign.id)["store_id"] == foreign_store_id != job_row(host, attempt)["store_id"]
    host.stop((foreign.id,), "force")
    wait_until(lambda: job_row(host, foreign.id, "stopped"))

    # Interrupt the Store-to-Host commit, including a missing run ref after index commit.
    probe = tmp_path / "terminal-probe"
    probe.mkdir()
    marker = probe / "committed"
    (probe / "sitecustomize.py").write_text(dedent(f"""\
        import os
        from pathlib import Path
        from feedbax.host.store import Store
        from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
        from feedbax.persistence.effective_success import SuccessView

        finished = Store.finished
        publish_ref = SuccessView._publish_run_ref

        def interrupt(self, row, outcome):
            marker = Path({str(marker)!r})
            if {damage_committed_state!r} and row['id'] == {attempt!r} and 'store_success' in outcome and not marker.exists():
                store = ImmutableArtifactBlobProvider(Path({str(reviewed.store_path)!r}))
                receipt = SuccessView(store).read_attempt(row['id']).receipt
                store.object_path(receipt.continuation.state.extra.object).unlink()
                marker.touch()
                os._exit(81)
            return finished(self, row, outcome)

        def interrupt_ref(self, request_id, *args, **kwargs):
            marker = Path({str(marker)!r})
            if not {damage_committed_state!r} and request_id == {request_id!r} and not marker.exists():
                marker.touch()
                os._exit(81)
            return publish_ref(self, request_id, *args, **kwargs)

        Store.finished = interrupt
        SuccessView._publish_run_ref = interrupt_ref
        """))
    repo = Path(__file__).resolve().parents[1]
    with monkeypatch.context() as env:
        env.setenv("PYTHONPATH", os.pathsep.join((str(probe), str(repo), os.environ.get("PYTHONPATH", ""))))
        restart(host)
        release.touch()
        def interrupted():
            if marker.exists():
                return True
            try:
                row = job_row(host, attempt)
            except HostError as error:
                if error.code != "disconnected":
                    raise
                return marker.exists()
            if row and row["state"] in {"failed", "blocked", "stopped"}:
                pytest.fail(str(row["outcome"]))
            return False

        wait_until(interrupted)
        if not damage_committed_state:
            committed = SuccessView(store).read_attempt(attempt)
            assert committed is not None
            assert store.read_ref(run_ref_name(request_id)) is None

        def recovered():
            try:
                return job_row(host, attempt, "failed" if damage_committed_state else "succeeded")
            except HostError as error:
                if error.code != "disconnected":
                    raise
                return None

        finished = wait_until(recovered)
    if damage_committed_state:
        assert finished["delivery"] == 1
        assert finished["outcome"]["error"]["code"] == "publication_failed"
        return
    assert finished["delivery"] == 1 and finished["request"] == request_id
    root = read_store_closure_ref(store.read_ref(run_ref_name(request_id))).roots[0]
    assert root.receipt == committed.ref
    completion = finished["outcome"]["completion"]
    assert completion["request_id"] == request_id and completion["producer_job_id"] == attempt
    assert completion["checkpoint"]["completed_updates"] == 2
    verify_bound_training_completion(reviewed.store_path, completion)
    receipt = completion["receipt"]
    path = canonical_manifest_path(
        "TrainingRunManifest", receipt["manifest_id"], root=reviewed.store_path
    )
    assert sha256(path.read_bytes()).hexdigest() == receipt["manifest_sha256"]
    manifest = load_manifest(path)
    assert manifest.job_id == attempt
    assert manifest.provenance.metadata["request_id"] == launch.request_id
    assert manifest.provenance.metadata["binding_sha256"] == completion["binding_sha256"]
    binding = reviewed.store_path / "checkpoints" / attempt / "binding.json"
    saved = binding.read_bytes()
    assert b'"spec"' not in saved and str(reviewed.store_path).encode() not in saved
    assert StoredTrainBinding.model_validate_json(saved).launch(store).model_dump() == launch.model_dump(exclude={"project_id"})
    assert sha256(binding.read_bytes()).hexdigest() == completion["binding_sha256"]

    (extra,) = [
        reviewed.store_path / file["path"] for file in completion["files"] if "/blobs/" in file["path"]
    ]
    latest = binding.with_name("latest.json")
    with ExitStack() as held:
        for source in (extra, latest):
            temporary = source.with_suffix(".held")
            source.rename(temporary)
            held.callback(temporary.rename, source)
        product, model = verify_training_model_product(reviewed.store_path, completion)
        with pytest.raises(CompletionFileError):
            verify_bound_training_completion(reviewed.store_path, completion)

    assert product.name == "model" and product.content.tree
    assert (product.content.sha256, product.content.size) == (
        model.tree.descriptor.sha256, model.tree.descriptor.size_bytes,
    )
    assert product.descriptor == model.encoding.model_dump(mode="json")
    tree = model.provider.get_tree(model.tree)
    success = SuccessView(store).read_attempt(attempt)
    assert success == committed
    assert success.ref.model_dump(mode="json") == finished["outcome"]["store_success"]
    assert success.receipt.products["checkpoint"] == (product,)
    metrics = train_metrics_ref(success.receipt)
    history = read_metric_prefix(store, metrics, completed=2, origin=0)
    assert sum(len(segment[("train_loss",)]) for segment in metric_segments(store, history)) == 2
    assert metrics == ContentObjectRef.model_validate(completion["metrics"])
    request = success.receipt.request
    assert store.get_object(request.object) == encoded
    assert {ref.sha256: ref for ref in request.documents} == refs
    selected = StoreClosureRef(roots=(ReceiptRoot(
        receipt=success.ref,
        product=ProductRef(request_id=request_id, role="checkpoint", select=NamedMember(member="model")),
    ),))
    packet_store = ImmutableArtifactBlobProvider(tmp_path / "selected-model-packet")
    destination = ImmutableArtifactBlobProvider(tmp_path / "selected-model-destination")
    sync_store(store, packet_store, selected, destination_ref="packets/model")
    sync_store(packet_store, destination, "packets/model", destination_ref="packets/model")
    packet_ref = destination.read_ref("packets/model")
    assert packet_ref is not None
    packet = read_store_closure_ref(packet_ref)
    expected = (
        success.ref, request.object, *request.documents, *receipt_evidence_objects(store, success.receipt),
        model.tree.descriptor, *(member.object for member in tree.files),
    )
    transferred = ReceiptClosure(destination).walk(packet)
    assert {ref.sha256 for ref in transferred} == {ref.sha256 for ref in expected}
    excluded = {file["sha256"] for file in completion["files"] if "/blobs/" in file["path"]}
    assert excluded.isdisjoint(path.name for path in destination.root.glob("artifacts/sha256/*/*"))
    for ref in transferred:
        destination.verify_object(ref)

    altered = launch.model_copy(update={"spec": launch.spec.model_copy(update={"seed": 512})})
    with pytest.raises(ValueError, match="admitted execution settings"):
        verify_training_request_binding(altered)

    document, *_ = launch.canonical_request.documents
    object_path = store.object_path(document)
    moved_object = object_path.with_suffix(".held")
    object_path.rename(moved_object)
    try:
        with pytest.raises(CompletionFileError):
            verify_bound_training_completion(reviewed.store_path, completion)
    finally:
        moved_object.rename(object_path)

    restart(host)
    reopened = JobService(host, registries)
    assert (
        reopened.admit_plan(folders, reviewed, run_keys=(train,), token="saved-train") == submitted
    )
    (admitted,) = [job for job in host.jobs(project=project) if job["id"] not in (gate.id, foreign.id)]
    assert admitted["id"] == attempt and admitted["delivery"] == 1
    (terminal,) = [
        event
        for event in host.events(projects=(project,))["events"]
        if event["job_id"] == attempt and event["kind"] == "terminal"
    ]
    assert terminal["request"] == request_id and terminal["data"]["receipt"] == receipt
    (raw_submission,) = host.submissions(token="saved-train")
    assert raw_submission["record"]["command"]["requests"][item.run_key] == request_id
    assert json.loads(item.run_key) == ["default", "train", "default"]


def _saved_step(folders, snapshot, name, step):
    return folders.create_files(
        snapshot.project_id,
        StudioProjectCreateFiles.model_validate(
            {
                "revision": snapshot.revision,
                "files": [{"kind": "step", "id": name, "step": step}],
            }
        ),
    ).snapshot


def _checkpoint(job):
    checkpoint = PublishedTrainingCheckpoint.model_validate(job["checkpoint"])
    return read_method_checkpoint_manifest(checkpoint.checkpoint_root, checkpoint.pointer)


_CHAIN_UPDATES = 4


def _saved_chain(folders, *, updates=_CHAIN_UPDATES, every=2):
    """A saved prefix Train of ``updates`` updates with a checkpoint every ``every``, and a child continuing it."""
    snapshot = folders.new("saved-chain").snapshot
    payload = managed_stored_train_payload(batches=updates)
    payload["settings"]["optimizer"] = {"type": "adam", "learning_rate": {"type": "constant_schedule", "value": 0.002}}
    payload["training_config"]["checkpoints"] = [{"every": every}]
    snapshot = _saved_step(
        folders,
        snapshot,
        "prefix",
        {
            "label": "Train",
            "kind": "train",
            "base": {"inline": payload},
        },
    )
    snapshot = _saved_step(
        folders,
        snapshot,
        "child",
        {
            "label": "Train",
            "kind": "train",
            "base": {"step": "prefix"},
            "inputs": {"checkpoint": {"step": "prefix", "checkpoint": "last"}},
            "deltas": [
                {
                    "layer_id": "initialize",
                    "patches": [
                        {
                            "path": "checkpoint_initialization",
                            "op": "add",
                            "value": "initialize_from",
                        },
                        {"path": "seed", "op": "add", "value": 7},
                        {
                            "path": "settings.optimizer.learning_rate.value",
                            "value": 0.0005,
                        },
                    ],
                }
            ],
        },
    )
    prefix = RunKey("default", "prefix", "default")
    child = RunKey("default", "child", "default")
    reviewed = folders.read_plan(snapshot.project_id, revision=snapshot.revision)
    assert not reviewed.plan.diagnostics, reviewed.plan.diagnostics
    return reviewed, prefix, child


def test_saved_train_successor_waits_for_and_reuses_exact_completion(host, tmp_path, monkeypatch, request):
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    registries = load_application().bundle
    jobs = JobService(host, registries)
    folders = ProjectFolderService(
        tmp_path / "projects", components=registries.components,
        functions=registries.expression_functions, python_tasks=registries.python_tasks,
        training_methods=registries.training_methods,
    )
    reviewed, prefix, child = _saved_chain(folders)
    project = reviewed.project_id
    plan_rows = {row.key: row for row in reviewed.plan.runs}
    source_input = plan_rows[child].inputs["checkpoint"]
    assert source_input.producer == prefix

    host.policy(compute=1)
    gate = pytest.MonkeyPatch()
    request.addfinalizer(gate.undo)
    install_inline_finite_gate(gate, tmp_path, stop_at=_CHAIN_UPDATES // 2, resume_at=_CHAIN_UPDATES + 1)
    actor = StudioSubmissionActor(client="cli", label="original chain")
    submitted = jobs.admit_plan(folders, reviewed, run_keys=(child, prefix), token=token("chain"), actor=actor)
    child_item, parent_item = submitted.items
    assert parent_item.disposition == child_item.disposition == "admitted"
    prefix_id, child_id = parent_item.job_id, child_item.job_id
    prefix_running = wait_until(lambda: job_row(host, prefix_id, "running"))
    assert prefix_running["request"] == plan_rows[prefix].request_id
    waiting = job_row(host, child_id, "queued")
    assert waiting["delivery"] == 0 and not waiting["edges"][0]["satisfied"]
    assert waiting["edges"][0]["job_id"] == prefix_id

    wait_until(lambda: (tmp_path / "before-stop").exists())
    (tmp_path / "before-stop").unlink()
    jobs.stop([prefix_id], "checkpoint")
    stopped_prefix = wait_until(lambda: job_row(host, prefix_id, "stopped"))
    assert 0 < stopped_prefix["outcome"]["checkpoint"]["completed_updates"] < _CHAIN_UPDATES
    waiting = job_row(host, child_id, "queued")
    assert waiting["delivery"] == 0 and waiting["edges"][0]["binding"] is None

    restart(host)
    assert jobs.admit_plan(folders, reviewed, run_keys=(child, prefix), token=token("chain")) == submitted
    prefix_resume = jobs.resume(prefix_id, token=token("resume-prefix"), guards=no_guards)
    assert prefix_resume.actor == StudioSubmissionActor(client="studio")
    attempts = {job.job_id: job for job in jobs.jobs(project=project).jobs}
    assert attempts[prefix_id].actor == actor
    succeeded = wait_until(lambda: job_row(host, prefix_resume.job_id, "succeeded"))
    producer = succeeded["outcome"]["completion"]
    verify_bound_training_completion(reviewed.store_path, producer)
    assert producer["checkpoint"]["completed_updates"] == _CHAIN_UPDATES
    child_running = wait_until(lambda: job_row(host, child_id, "running"))
    assert child_running["request"] == plan_rows[child].request_id
    assert child_running["edges"][0]["binding"] == {
        "dependency_job_id": prefix_id,
        "completion": producer,
    }

    wait_until(lambda: (tmp_path / "before-stop").exists())
    jobs.stop([child_id], "checkpoint")
    stopped_child = wait_until(lambda: job_row(host, child_id, "stopped"))
    child_outcome = stopped_child["outcome"]
    child_checkpoint = _checkpoint(stopped_child)
    assert 0 < child_checkpoint.clock.completed_updates < _CHAIN_UPDATES
    assert child_checkpoint.clock.seed == 7 and child_checkpoint.clock.segment_start == 0
    manifest = load_manifest(canonical_manifest_path(
        "TrainingRunManifest", child_outcome["receipt"]["manifest_id"], root=reviewed.store_path,
    ))
    initialization = manifest.provenance.metadata["checkpoint_initialization"]
    assert initialization["id"] == producer["checkpoint"]["transaction_id"]
    assert initialization["metadata"]["manifest_sha256"] == producer["checkpoint"]["manifest_sha256"]

    restart(host)
    resumed = jobs.resume(child_id, token=token("resume-child"), guards=no_guards)
    assert jobs.resume(child_id, token=token("resume-child"), guards=no_guards).job_id == resumed.job_id
    child_done = wait_until(lambda: job_row(host, resumed.job_id, "succeeded"))
    verify_bound_training_completion(reviewed.store_path, child_done["outcome"]["completion"])
    store = SuccessView(ImmutableArtifactBlobProvider(reviewed.store_path))
    parent_success = store.read_attempt(prefix_resume.job_id)
    child_success = store.read_attempt(resumed.job_id)
    assert parent_success is not None and child_success is not None
    assert store.read_attempt(prefix_id) is None and store.read_attempt(child_id) is None
    (bound_input,) = child_success.receipt.inputs["checkpoint"]
    assert bound_input.selection.receipt == parent_success.ref
    assert bound_input.content == parent_success.receipt.products["checkpoint"][0].content
    assert child_done["edges"][0]["binding"] == child_running["edges"][0]["binding"]
    (bound,) = [
        event
        for event in host.events(projects=(project,))["events"]
        if event["job_id"] == child_id and event["kind"] == "dependency_bound"
    ]
    assert bound["data"] == child_done["edges"][0]["binding"]
    resumed_checkpoint = _checkpoint(child_done)
    assert child_success.receipt.recovery.transaction_id == child_checkpoint.transaction_id
    gate.undo()
    uninterrupted = jobs.admit_plan(folders, reviewed, run_keys=(child,), token=token("control"))
    (control_item,) = uninterrupted.items
    control = wait_until(lambda: job_row(host, control_item.job_id, "succeeded"))
    assert _checkpoint(control).state_sha256 == resumed_checkpoint.state_sha256


def test_saved_stateful_train_fork(host, tmp_path, monkeypatch):
    """Two forks of one Train, one preserving its state, schedule and seed and one resetting them, and a fork whose
    optimizer cannot take the preserved state."""
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    registries = load_application().bundle
    jobs = JobService(host, registries)
    folders = ProjectFolderService(
        tmp_path / "projects", components=registries.components,
        functions=registries.expression_functions, python_tasks=registries.python_tasks,
        training_methods=registries.training_methods,
    )
    snapshot = folders.new("authored-source").snapshot
    source_payload = managed_stored_train_payload(batches=4)
    source_payload["seed"] = 12
    snapshot = _saved_step(folders, snapshot, "prefix", {
        "label": "Train",
        "kind": "train", "base": {"inline": source_payload},
    })
    forks = {}
    for state_policy in ("preserve", "reset"):
        preserve = state_policy == "preserve"
        child = deepcopy(source_payload)
        child["seed"] = 19
        child["training_config"]["n_batches"] = 3
        child["checkpoint_initialization"] = {
            "mode": "continue_from", "source_completed_updates": 4, "state": state_policy,
            "schedule": "restart" if preserve else "continue",
            "rng": "carry" if preserve else "reset",
        }
        child["settings"]["optimizer"]["learning_rate"]["value"] = 0.0005
        if not preserve:
            child["settings"]["optimizer"]["type"] = "adamw"
            child["trial_documents"]["model"]["interior"]["components"]["cell"]["fields"]["trainable"] = False
        forks[state_policy] = child
        snapshot = _saved_step(folders, snapshot, state_policy, {
            "label": "Train",
            "kind": "train", "base": {"inline": child},
            "inputs": {"checkpoint": {"step": "prefix", "checkpoint": "last"}},
        })
    incompatible = deepcopy(forks["preserve"])
    incompatible["checkpoint_initialization"]["state"] = "preserve"
    incompatible["settings"]["optimizer"]["type"] = "sgd"
    snapshot = _saved_step(folders, snapshot, "incompatible", {
        "label": "Train",
        "kind": "train", "base": {"inline": incompatible},
        "inputs": {"checkpoint": {"step": "prefix", "checkpoint": "last"}},
    })
    reviewed = folders.read_plan(snapshot.project_id, revision=snapshot.revision)
    names = ("prefix", "preserve", "reset", "incompatible")
    keys = tuple(RunKey("default", name, "default") for name in names)
    submitted = jobs.admit_plan(folders, reviewed, run_keys=keys, token=token("stateful"))
    attempts = dict(zip(names, (item.job_id for item in submitted.items), strict=True))

    def settled(job_id):
        def read():
            row = job_row(host, job_id)
            return row if row and row["state"] in {"succeeded", "failed", "blocked", "stopped"} else None

        return wait_until(read)

    for state_policy in ("preserve", "reset"):
        preserve = state_policy == "preserve"
        finished = settled(attempts[state_policy])
        assert finished["state"] == "succeeded", finished["outcome"]
        checkpoint = _checkpoint(finished)
        assert checkpoint.clock.segment_start == 4
        assert checkpoint.clock.completed_updates == 7
        assert checkpoint.clock.schedule_origin == (4 if preserve else 0)
        assert checkpoint.clock.seed == (12 if preserve else 19)
        store = SuccessView(ImmutableArtifactBlobProvider(reviewed.store_path))
        (bound,) = store.read_attempt(attempts[state_policy]).receipt.inputs["checkpoint"]
        projection = ContinuationEncoding.model_validate(bound.descriptor)
        assert (projection.state is not None) == preserve
        assert projection.seed == (12 if preserve else None)

    incompatible_result = settled(attempts["incompatible"])
    assert incompatible_result["state"] == "failed", incompatible_result["outcome"]
    assert "checkpoint" in incompatible_result["outcome"]["error"]["message"].lower()


def test_a_train_that_lists_values_updates_only_those(host, tmp_path, monkeypatch):
    import equinox as eqx
    import jax

    from feedbax.compiler.trainability import model_trainability

    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    registries = load_application().bundle
    jobs = JobService(host, registries)
    folders = ProjectFolderService(
        tmp_path / "projects", components=registries.components,
        functions=registries.expression_functions, python_tasks=registries.python_tasks,
        training_methods=registries.training_methods,
    )
    snapshot = folders.new("selected-values").snapshot
    source = managed_stored_train_payload(batches=2)
    snapshot = _saved_step(folders, snapshot, "prefix", {"label": "Train", "kind": "train", "base": {"inline": source}})
    child = deepcopy(source)
    child["seed"] = 19
    child["training_config"]["n_batches"] = 3
    child["checkpoint_initialization"] = {
        "mode": "continue_from", "source_completed_updates": 2, "state": "reset",
        "schedule": "continue", "rng": "reset",
    }
    child["settings"]["optimizer"] = {
        "type": "adamw", "weight_decay": {"type": "constant_schedule", "value": 0.5}, "learning_rate": {"type": "constant_schedule", "value": 0.01},
    }
    child["trial_documents"]["model"]["interior"]["components"]["cell"]["fields"]["trainable"] = ["recurrent_kernel"]
    snapshot = _saved_step(folders, snapshot, "selected", {
        "label": "Train", "kind": "train", "base": {"inline": child},
        "inputs": {"checkpoint": {"step": "prefix", "checkpoint": "last"}},
    })
    reviewed = folders.read_plan(snapshot.project_id, revision=snapshot.revision)
    assert not reviewed.plan.diagnostics, reviewed.plan.diagnostics
    names = ("prefix", "selected")
    submitted = jobs.admit_plan(
        folders, reviewed, run_keys=tuple(RunKey("default", name, "default") for name in names), token=token("selected"),
    )
    attempts = dict(zip(names, (item.job_id for item in submitted.items), strict=True))

    def finished(name):
        row = wait_until(lambda: (
            observed if (observed := job_row(host, attempts[name])) and observed["outcome"] is not None else None
        ))
        assert row["state"] == "succeeded", row["outcome"]
        return row["outcome"]["completion"]

    def values(completion):
        _, slot = verify_training_model_product(reviewed.store_path, completion)
        return slot, {name: np.asarray(tensor) for name, tensor in slot.read_replica(0).tensors.items()}

    _, before = values(finished("prefix"))
    completion = finished("selected")
    slot, after = values(completion)
    cell = {name for name in before if name.startswith("/v1/model/value/cell/")}
    assert {name for name in cell if not np.array_equal(before[name], after[name])} == {
        "/v1/model/value/cell/recurrent_kernel",
    }
    assert all(before[name].tobytes() == after[name].tobytes() for name in cell - {"/v1/model/value/cell/recurrent_kernel"})
    assert any(name.startswith("/v1/model/value/readout/") and not np.array_equal(before[name], after[name]) for name in before)

    receipt = completion["receipt"]
    manifest = load_manifest(canonical_manifest_path("TrainingRunManifest", receipt["manifest_id"], root=reviewed.store_path))
    assert sorted(manifest.provenance.metadata["trained"]) == ["cell.recurrent_kernel", "readout"]

    model = slot.restore()
    _, trainable = model_trainability(model)
    seen = jax.tree.leaves(eqx.filter(model.nodes["cell"], trainable.nodes["cell"]))
    assert len(seen) == 1 and seen[0] is model.nodes["cell"].cell.weight_hh
