"""Resume a Train lost with its machine on a second machine, through the API Studio uses."""

from contextlib import ExitStack
from functools import partial
from pathlib import Path
import sys
import time
from uuid import uuid4

import numpy as np
import pytest
from fastapi.testclient import TestClient

from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.contracts.checkpoint_projection import CheckpointOccurrenceRef
from feedbax.contracts.execution_target import SessionTargetProfile
from feedbax.contracts.jobs import JobStatus
from feedbax.jobs import JobService
from feedbax.orchestration.session import KeepOpen, SessionAuthorization, SessionDriver
from feedbax.orchestration.session_jobs import SessionJobs
from feedbax.orchestration.targets import TargetRegistry
from feedbax.orchestration.venue_jobs import VenueJobs
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.effective_success import SuccessView
from feedbax.persistence.train_job import held_train_job_ref, read_train_job
from feedbax.persistence.train_metrics import metric_segments, read_metric_prefix, train_metrics_ref
from feedbax.web.app import create_app
from feedbax.web.services.project_folder import ProjectFolderService
from feedbax.web.services.project_plan import ProjectPlanService
from feedbax.web.services.remote_runs import ProjectRemoteRuns, StudioRemoteRuns, StudioVenue, StudioVenueQuote
from tests.support.host import wait_until
from tests.support.publication_gate import publication_gate
from tests.support.session_venue import ENVIRONMENT, LocalVenueProvider, evidence, open_approved, verify_authorization
from tests.support.store_transport import loopback_store
from tests.support.canonical_train_admission import saved_chain
from tests.support.application_registry import application_registries, new_application_registry_bundle
from tests.support.held import held_attempts

ISSUER_KEY = b"fixture issuing key for Resume on a machine"


def _authorization(request, *, expires_at_ms: int) -> SessionAuthorization:
    fields = {
        "operator": "local-operator", "method": "test-issuer", "request_digest": request.digest,
        "expires_at_ms": expires_at_ms, "ceiling_microusd": request.maximum_microusd,
    }
    return SessionAuthorization(**fields, evidence=evidence(fields, ISSUER_KEY))


def _metrics(provider, receipt):
    segments = tuple(metric_segments(provider, read_metric_prefix(provider, train_metrics_ref(receipt))))
    return {path: np.concatenate([segment[path] for segment in segments]) for path in segments[0]}


@pytest.mark.real_process(
    "A Train lost with its machine resumes on a second machine from the checkpoint held here, and comes home."
)
def test_a_lost_train_resumes_on_a_second_machine(private_host, tmp_path, monkeypatch):
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(private_host.root))
    local_jobs = JobService(private_host, new_application_registry_bundle())

    gate = tmp_path / "gate"
    provider = LocalVenueProvider(tmp_path / "provider", host_environment=publication_gate(gate))
    driver = SessionDriver(
        tmp_path / "controller", provider, verify_authorization=partial(verify_authorization, key=ISSUER_KEY),
    )
    transport = loopback_store(tmp_path / "transfer", tmp_path / "ssh").endpoint.connection

    def venue_jobs(driver, session_id):
        directory = provider.directory(driver.record(session_id).venue)
        return SessionJobs(driver, session_id, VenueJobs(
            transport, python=sys.executable, cwd=Path.cwd(), host_root=directory / "host",
            projects_root=directory / "projects", stores_root=directory / "stores",
        ))

    profile = SessionTargetProfile(
        kind="session", id="cpu-rehearsal", label="CPU rehearsal", driver=provider.target,
        resources={"compute": 1}, lifecycle=KeepOpen(kind="keep-open"), maximum_microusd=120_000,
    )
    owner = StudioRemoteRuns(
        (profile,), (StudioVenue(driver, ENVIRONMENT, venue_jobs, 90, lambda _: StudioVenueQuote(provider.rate)),),
        attest=lambda quote, request: _authorization(request, expires_at_ms=quote.expires_at_ms),
    )
    remote = ProjectRemoteRuns(owner)

    with ExitStack() as cleanup, TestClient(create_app(projects_dir=tmp_path / "projects")) as client:
        cleanup.callback(owner.stop_collection)
        cleanup.callback(lambda: [provider.remove(resource) for resource in provider.inventory()])
        app = client.app
        app.state.remote_runs = remote
        folders = app.state.project_folders
        reviewed, prefix, child = saved_chain(folders, updates=64, every=16)
        project = reviewed.project_id
        destination = ImmutableArtifactBlobProvider(reviewed.store_path)

        def observe():
            owner.observe(local_jobs)

        def machine(run_keys):
            opening = TargetRegistry((profile,), (provider,)).session_request(
                profile.id, session_id=uuid4(), environment=ENVIRONMENT,
            )
            authorization = _authorization(opening, expires_at_ms=time.time_ns() // 1_000_000 + 600_000)
            _, submission = open_approved(
                driver, venue_jobs, folders, folders.read_plan(project, revision=None), run_keys,
                request=opening, authorization=authorization,
            )
            return driver.record(opening.id), submission.items

        # The control is the same project run whole on this Mac in a Store of its own, so the cut's request has no
        # result here before its continuation comes home.
        control_folders = ProjectFolderService(tmp_path / "control-projects", application_registries())
        control_plan, _, _ = saved_chain(control_folders, updates=64, every=16)
        assert control_plan.plan.requests == reviewed.plan.requests
        control_items = local_jobs.admit_plan(control_folders, control_plan, run_keys=(prefix, child), token="control").items
        (control_row,) = wait_until(lambda: (
            rows := private_host.jobs(job_id=control_items[1].job_id)
        ) and rows[0]["outcome"] and rows)
        assert control_row["state"] == "succeeded", control_row["outcome"]
        control_store = ImmutableArtifactBlobProvider(control_plan.store_path)
        control = SuccessView(control_store).read_owned_success(
            ContentObjectRef.model_validate(control_row["outcome"]["store_success"]),
        ).receipt

        # The prefix trains here: a Train collected from a machine keeps no checkpoint a second machine could start from.
        (producer,) = local_jobs.admit_plan(folders, reviewed, run_keys=(prefix,), token="producer").items
        wait_until(lambda: [row["state"] for row in private_host.jobs(job_id=producer.job_id)] == ["succeeded"])

        # The cut Train is held after its second checkpoint, which reaches this Mac; then the machine is lost.
        (gate / "hold-32").touch()
        opened, (cut_item,) = machine((child,))
        cut = cut_item.job_id
        wait_until(lambda: (gate / "at-32").exists())
        wait_until(lambda: observe() or (
            (ref := held_train_job_ref(destination, cut)) is not None
            and read_train_job(destination, cut, expected=ref).recovery.pointer.completed_updates == 32
        ))
        held = read_train_job(destination, cut)
        provider.lose(opened.venue)
        (gate / "hold-32").unlink()
        lost = wait_until(lambda: observe() or [
            held.attempt for held in held_attempts(owner.controllers) if held.attempt["id"] == cut
        ])
        assert [attempt["state"] for attempt in lost] == ["interrupted"]
        assert not private_host.jobs(job_id=cut), "a collected attempt has no row on this Host"

        revision = folders.read_plan(project, revision=None).revision
        key = {"variant": child.variant, "step": child.step, "row": child.row}
        quoted = client.post(f"/api/projects/{project}/train-runs/quote", json={
            "revision": revision, "run_keys": [key], "target": profile.id, "continues": cut,
        })
        assert quoted.status_code == 200, quoted.text
        assert [row["key"] for row in quoted.json()["rows"]] == [key], "the approval names the run it resumes"
        approved = client.post(f"/api/projects/{project}/train-runs/approve", json={"quote": quoted.json()["id"]})
        assert approved.status_code == 202, approved.text
        second = approved.json()["session_id"]

        # Approved for a machine, the attempt cannot also resume here or on a third machine.
        here = client.post(f"/api/projects/{project}/jobs/{cut}/resume", json={"run": key, "token": "here"})
        assert here.status_code == 409, here.text
        again = client.post(f"/api/projects/{project}/train-runs/quote", json={
            "revision": revision, "run_keys": [key], "target": profile.id, "continues": cut,
        })
        assert again.status_code == 409, again.text

        def continuation():
            # The continuation on the second machine, as that machine reports it, once its success is collected here.
            owner.advance_openings()
            observe()
            jobs = [job for machine in owner.state().machines for job in machine.jobs if job.continues == cut]
            ref = SuccessView(destination).attempt_ref(jobs[0].job_id) if jobs else None
            return ref is not None and (jobs[0], ref)

        resumed, resumed_ref = wait_until(continuation)
        assert str(resumed.target.session_id) == second
        assert not private_host.jobs(job_id=resumed.job_id), "a collected attempt has no row on this Host"
        result = SuccessView(destination).read_owned_success(resumed_ref).receipt
        recovered = held.recovery.pointer
        assert result.recovery == CheckpointOccurrenceRef(
            run_id=recovered.run_id, transaction_id=recovered.transaction_id, manifest_sha256=recovered.manifest_sha256,
        ), "the second machine starts from the held checkpoint, not from update 0"
        assert result.request == control.request and result.inputs == held.inputs
        assert result.continuation.clock == control.continuation.clock
        resumed_metrics, control_metrics = _metrics(destination, result), _metrics(control_store, control)
        assert resumed_metrics.keys() == control_metrics.keys()
        for path, values in control_metrics.items():
            np.testing.assert_allclose(resumed_metrics[path], values, rtol=1e-5, atol=1e-7, err_msg=str(path))

        history = ProjectPlanService(folders, local_jobs).read(project, revision=revision).history[child]
        assert history.status == JobStatus.SUCCEEDED
        assert history.result.receipt.manifest_sha256 == resumed_ref.sha256, (
            "the continuation's result is the request's result here"
        )
