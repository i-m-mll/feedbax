"""Rehearse Train collection from a machine while it trains, and Resume here after the machine is lost."""

from contextlib import ExitStack
from functools import partial
import json
import os
from pathlib import Path
import signal
import sys
import time
from uuid import uuid4

import numpy as np
import pytest

from feedbax.contracts.artifact_custody import ArtifactBlobCustodyError, ContentObjectRef
from feedbax.contracts.checkpoint_projection import CheckpointOccurrenceRef
from feedbax.contracts.execution_target import SessionTargetProfile
from feedbax.contracts.method_checkpoint import MethodCheckpointManifest, method_checkpoint_extra_path
from feedbax.contracts.store_closure import read_store_closure_ref
from feedbax.contracts.refusal import JobMissing, Refused
from feedbax.jobs import JobService, take_custody
from feedbax.orchestration.session import KeepOpen, SessionAuthorization, SessionDriver, SessionError
from feedbax.orchestration.session_jobs import SessionJobs
from feedbax.orchestration.targets import TargetRegistry
from feedbax.orchestration.venue_jobs import VenueJobs
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.effective_success import SuccessView
from feedbax.persistence.committed import CommittedResults
from feedbax.persistence.evidence import read_result_evidence
from feedbax.persistence.liveness import Days
from feedbax.persistence.receipt_closure import ReceiptClosure
from feedbax.persistence.retirement import apply_retirement, plan_retirement, select_attempts
from feedbax.persistence.ssh_store import SSHStoreConnection
from feedbax.persistence.train_job import (
    attempt_checkpoints, held_train_job_ref, held_train_tip, read_train_job,
)
from feedbax.persistence.train_metrics import metric_segments, read_metric_prefix, train_metrics_ref
from feedbax.web.services.project_folder import ProjectFolderService
from feedbax.orchestration.venue_history import MACHINE_LOST
from feedbax.web.services.remote_runs import (
    ProjectRemoteRuns, StudioRemoteRuns, StudioVenue, StudioVenueQuote, remote_facts, remote_project_attempts,
)
from tests.support.application_registry import application_registries, new_application_registry_bundle
from tests.support.host import restart, wait_until
from tests.support.publication_gate import publication_gate
from tests.support.session_venue import ENVIRONMENT, LocalVenueProvider, evidence, open_approved, verify_authorization
from tests.support.store_damage import writable_store_object
from tests.support.store_transport import loopback_store
from tests.support.canonical_train_admission import saved_chain
from tests.support.host import no_guards, resume
from tests.support.held import held_attempts

ISSUER_KEY = b"fixture issuing key for portable Train collection"


@pytest.mark.real_process(
    "A Train on a machine sends each checkpoint home while it runs, and resumes on this Mac after the machine is lost."
)
def test_collect_train_and_resume_a_lost_successor_after_venue_removal(private_host, tmp_path, monkeypatch):
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(private_host.root))
    registries = new_application_registry_bundle()
    folders = ProjectFolderService(tmp_path / "projects", application_registries())
    reviewed, prefix, child = saved_chain(folders, updates=64, every=16)
    project = reviewed.project_id
    destination = ImmutableArtifactBlobProvider(reviewed.store_path)
    local_jobs = JobService(private_host, registries)

    gate = tmp_path / "gate"
    provider = LocalVenueProvider(tmp_path / "provider", host_environment=publication_gate(gate))
    driver = SessionDriver(
        tmp_path / "controller", provider, verify_authorization=partial(verify_authorization, key=ISSUER_KEY),
    )
    transport = loopback_store(tmp_path / "transfer", tmp_path / "ssh").endpoint.connection

    attached = []

    def venue_jobs(driver, session_id):
        attached.append(session_id)
        directory = provider.directory(driver.record(session_id).venue)
        return SessionJobs(driver, session_id, VenueJobs(
            transport, python=sys.executable, cwd=Path.cwd(), host_root=directory / "host",
            projects_root=directory / "projects", stores_root=directory / "stores",
        ))

    profile = SessionTargetProfile(
        kind="session", id="cpu-rehearsal", label="CPU rehearsal", driver=provider.target,
        resources={"compute": 1}, lifecycle=KeepOpen(kind="keep-open"), maximum_microusd=120_000,
    )

    def authorize(request):
        fields = {
            "operator": "local-operator", "method": "test-issuer", "request_digest": request.digest,
            "expires_at_ms": time.time_ns() // 1_000_000 + 600_000, "ceiling_microusd": request.maximum_microusd,
        }
        return SessionAuthorization(**fields, evidence=evidence(fields, ISSUER_KEY))

    owner = StudioRemoteRuns(
        (profile,), (StudioVenue(driver, ENVIRONMENT, venue_jobs, 90, lambda _: StudioVenueQuote(provider.rate)),),
        attest=lambda _, request: authorize(request),
    )
    remote = ProjectRemoteRuns(owner)

    def machine(run_keys):
        """Open a machine for ``run_keys`` as an approved quote does: its request, record, jobs, Store and items."""
        request = TargetRegistry((profile,), (provider,)).session_request(
            profile.id, session_id=uuid4(), environment=ENVIRONMENT,
        )
        session, submission = open_approved(
            driver, venue_jobs, folders, reviewed, run_keys, request=request, authorization=authorize(request),
        )
        state = driver.record(request.id)
        source = ImmutableArtifactBlobProvider(provider.directory(state.venue) / "stores" / project)
        return request, state, session, source, submission.items

    def observe():
        owner.observe(local_jobs)

    def venue_row(session, job):
        (row,) = session.host.jobs(job_id=job, include_launch=True)
        return row

    def entry_at(job, update):
        ref = held_train_job_ref(destination, job)
        return ref is not None and read_train_job(destination, job, expected=ref).recovery.pointer.completed_updates == update

    def released(update):
        (gate / f"hold-{update}").unlink()

    def recorded_metrics(provider, receipt):
        segments = tuple(metric_segments(provider, read_metric_prefix(provider, train_metrics_ref(receipt))))
        return {path: np.concatenate([segment[path] for segment in segments]) for path in segments[0]}

    with ExitStack() as cleanup:
        cleanup.callback(owner.stop_collection)
        cleanup.callback(lambda: [provider.remove(resource) for resource in provider.inventory()])
        # The prefix trains here: a Train collected from a machine keeps no checkpoint another machine could start from.
        (producer_item,) = local_jobs.admit_plan(folders, reviewed, run_keys=(prefix,), token="producer").items
        wait_until(lambda: [row["state"] for row in private_host.jobs(job_id=producer_item.job_id)] == ["succeeded"])

        _, _, session, source, (control_item,) = machine((child,))
        assert control_item.disposition == "admitted"
        wait_until(lambda: venue_row(session, control_item.job_id)["outcome"])
        control_entry = ContentObjectRef.model_validate(venue_row(session, control_item.job_id)["train_entry"])
        control_ref = wait_until(lambda: observe() or (
            held_train_job_ref(destination, control_item.job_id) == control_entry
            and SuccessView(destination).attempt_ref(control_item.job_id)
        ))
        assert [row["id"] for row in private_host.jobs(project=project)] == [producer_item.job_id], "a collected success has no row here"
        control = SuccessView(destination).read_owned_success(control_ref).receipt
        control_metrics = recorded_metrics(destination, control)
        final = read_train_job(destination, control_item.job_id, expected=control_entry)
        assert [c.pointer.completed_updates for c in attempt_checkpoints(destination, final)] == [0, 16, 32, 48, 64]
        # The run's scene is its last frame on the machine, kept here when it was observed.
        assert (remote.venue_frame(str(control_item.job_id)) or {}).get("completed_updates") == 64
        assert held_train_tip(destination, final.request.id) == final.ref
        # The control's result is retired: a request with a result here is not resumed, and its held attempts end.
        selection = select_attempts(destination, attempts=(str(control_item.job_id),), selectors=("control",))
        planned = plan_retirement(destination, selection)
        assert not planned.refusals, planned.refusals
        apply_retirement(planned, planned.plan.id, reason="control", source="test", keep_removed=Days(0))
        assert CommittedResults(destination).authored_ref(final.request.id) is None

        # Observation keeps one attachment to an open machine, and attaches again after a pass that failed.
        observe()
        attached.clear()
        with monkeypatch.context() as unreachable:
            def unanswered(*args, **kwargs):
                raise SessionError("The venue Host did not answer.")

            unreachable.setattr(SessionJobs, "poll", unanswered)
            observe()
        for _ in range(3):
            observe()
        assert len(attached) == 1, "observation attaches to the machine once per reachable stretch"

        # A Train that fails after a publication leaves an entry; the machine cannot close until it is collected.
        (gate / "fail-16").touch()
        _, _, session, source, (failed_item,) = machine((child,))
        failed_id = failed_item.job_id
        failed = wait_until(lambda: (row := venue_row(session, failed_id))["outcome"] and row)
        (gate / "fail-16").unlink()
        assert failed["state"] == "failed" and failed["train_entry"] is not None
        assert session.host.session_status()["pending"] == {failed_id: failed["train_entry"][0]}
        failed_ref = ContentObjectRef.model_validate(failed["train_entry"])

        def collect(attempt):
            return take_custody(source, attempt, project=project, store=reviewed.store_path).ref

        def ended(job):
            """The collected attempt as its machine last reported it, and the Activity row Studio shows for it."""
            (attempt,) = [held.attempt for held in held_attempts(owner.controllers) if held.attempt["id"] == job] or (None,)
            shown = {row.job_id: row for row in remote_project_attempts(remote_facts(owner.state(), held_attempts(owner.controllers)), reviewed)}.get(job)
            return attempt and (attempt, shown)

        wrong = failed | {"train_entry": control_ref.model_dump(mode="json")}
        with pytest.raises((OSError, ValueError), match="observed Store reference"):
            collect(wrong)
        assert held_train_job_ref(destination, failed_id) is None

        with monkeypatch.context() as interrupted:
            clone = ImmutableArtifactBlobProvider._clone_object_from
            recovery_tree = read_train_job(source, failed_id).recovery.content.tree

            def interrupt_after_checkpoint_descriptor(provider, other, ref):
                copied = clone(provider, other, ref)
                if ref == recovery_tree.descriptor:
                    raise InterruptedError("collection connection interrupted")
                return copied

            interrupted.setattr(ImmutableArtifactBlobProvider, "_clone_object_from", interrupt_after_checkpoint_descriptor)
            with pytest.raises(InterruptedError, match="connection interrupted"):
                collect(failed)
        assert held_train_job_ref(destination, failed_id) is None and not private_host.jobs(job_id=failed_id)

        entry = read_train_job(source, failed_id)
        members = {file.relative_path: file.object for file in source.get_tree(entry.recovery.content.tree).files}
        manifest_path = Path(entry.recovery.pointer.manifest_relative_path)
        manifest = MethodCheckpointManifest.model_validate_json(source.get_object(members[manifest_path.as_posix()]))
        damaged = members[(manifest_path.parent / method_checkpoint_extra_path(manifest.extra)).as_posix()]
        with writable_store_object(source.object_path(damaged)) as path:
            raw = path.read_bytes()
            path.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
            with pytest.raises((ArtifactBlobCustodyError, OSError, ValueError)):
                collect(failed)
            path.write_bytes(raw)
            source.verify_object(damaged)
        assert held_train_job_ref(destination, failed_id) is None and not private_host.jobs(job_id=failed_id)

        assert collect(failed) == failed_ref
        assert held_train_job_ref(destination, failed_id) == failed_ref and not private_host.jobs(job_id=failed_id)
        assert session.host.session_status()["pending"], "the machine still holds an unacknowledged entry"

        copies = []
        with monkeypatch.context() as counted:
            copy = SSHStoreConnection.copy_objects

            def count(connection, source_root, target, objects, *, pull):
                copies.extend(objects)
                return copy(connection, source_root, target, objects, pull=pull)

            counted.setattr(SSHStoreConnection, "copy_objects", count)
            wait_until(lambda: observe() or not session.host.session_status()["pending"])
        assert not copies, "a held entry is not transferred again"
        attempt, shown = wait_until(lambda: observe() or ended(failed_id))
        assert attempt["state"] == "failed" and attempt["checkpoint"]["completed_updates"] == 16
        assert shown.status == "failed" and shown.can_resume, "a collected failure is shown, resumable, from its record"
        assert not private_host.jobs(job_id=failed_id), "a collected attempt has no row on this Host"

        # The successor is held after each publication; what reaches this Mac while it runs is collected.
        for update in (16, 32, 48, 64):
            (gate / f"hold-{update}").touch()
        request, state, session, source, (cut_item,) = machine((child,))
        cut = cut_item.job_id
        wait_until(lambda: (gate / "at-16").exists())

        # The machine publishes again while its first checkpoint is collected: the newer one follows with no pass.
        def published(update):
            ref = held_train_job_ref(source, cut)
            return ref is not None and read_train_job(source, cut, expected=ref).recovery.pointer.completed_updates == update

        advanced = []
        with monkeypatch.context() as advancing:
            copy = SSHStoreConnection.copy_objects

            def advance_during_collection(connection, source_root, target, objects, *, pull):
                if not advanced:
                    advanced.append(True)
                    released(16)
                    wait_until(lambda: published(32))
                return copy(connection, source_root, target, objects, pull=pull)

            advancing.setattr(SSHStoreConnection, "copy_objects", advance_during_collection)
            wait_until(lambda: venue_row(session, cut)["train_entry"])
            observe()
            wait_until(lambda: advanced)
            wait_until(lambda: entry_at(cut, 32))
            wait_until(lambda: not owner._collecting)
        assert venue_row(session, cut)["state"] == "running"
        held = read_train_job(destination, cut)
        assert wait_until(lambda: session.history.custody(request.id).get(cut)) == held.object_ref.sha256
        earlier = {
            ref.sha256 for ref in ReceiptClosure(destination).walk(read_store_closure_ref(destination.read_ref(f"jobs/{cut}")))
        }

        # The venue publishes again between the observation and the transfer: the newer entry is taken.
        session.poll()
        (observed_row,) = [row for row in session.observation()[1]["jobs"] if row["id"] == cut]
        observed = ContentObjectRef.model_validate(observed_row["train_entry"])
        released(32)
        wait_until(lambda: (gate / "at-48").exists())
        wait_until(lambda: venue_row(session, cut)["train_entry"] != observed.model_dump(mode="json"))
        copies.clear()
        with monkeypatch.context() as counted:
            counted.setattr(SSHStoreConnection, "copy_objects", count)
            (taken,) = session.collect_delegated(project=project, store=reviewed.store_path, pending={cut: observed.sha256})
        assert entry_at(cut, 48)
        assert taken.sha256 == session.history.custody(request.id)[cut] == held_train_job_ref(destination, cut).sha256
        assert copies and not {ref.sha256 for ref in copies} & earlier, "a later sync moves no object of an earlier checkpoint"
        advanced = attempt_checkpoints(destination, read_train_job(destination, cut))
        before = attempt_checkpoints(destination, held)
        assert advanced[:len(before)] == before, ([c.pointer.completed_updates for c in advanced], [c.pointer.completed_updates for c in before])

        # The machine publishes once more, then stops answering while the provider still reports it on.
        released(48)
        wait_until(lambda: (gate / "at-64").exists())
        session.poll()
        venue_host = json.loads((provider.directory(state.venue) / "host-process.json").read_bytes())["pid"]
        os.kill(venue_host, signal.SIGKILL)
        for _ in range(2):
            observe()
        assert [listed.reachable for listed in owner.state().machines if listed.session.id == request.id] == [False]
        assert not private_host.jobs(job_id=cut)
        with pytest.raises(Refused) as missing:
            resume(local_jobs, reviewed, cut, "early-resume", guards=no_guards, remote=remote)
        assert isinstance(missing.value.refusals[0], JobMissing)

        # The provider removes the machine without Stop or Close: the run is interrupted here at its held entry.
        provider.remove(state.venue)
        released(64)
        lost, shown = wait_until(lambda: observe() or ended(cut))
        assert lost["state"] == "interrupted" and lost["outcome"]["error"]["code"] == "machine_lost"
        assert read_train_job(destination, cut).recovery.pointer.completed_updates == 48, "it resumes from its held entry"
        # Its reason is the custody record's: the machine was lost. How far it got is its held entry's.
        assert shown.reason == MACHINE_LOST["message"] and shown.can_resume
        assert shown.progress is not None and shown.progress.completed == 48
        assert not private_host.jobs(job_id=cut)

        restart(private_host)
        resumed = resume(local_jobs, reviewed, cut, "local-resume", guards=no_guards, remote=remote)
        assert resumed.continues == cut, "the continuation names the collected attempt, which has no row here"
        (row,) = wait_until(lambda: (rows := private_host.jobs(job_id=resumed.job_id)) and rows[0]["outcome"] and rows)
        assert row["state"] == "succeeded", row["outcome"]
        result = SuccessView(destination).read_owned_success(ContentObjectRef.model_validate(row["outcome"]["store_success"])).receipt
        assert read_result_evidence(destination, result) is not None
        exact = read_train_job(destination, cut)
        assert result.request == exact.request and result.inputs == exact.inputs
        assert read_train_job(destination, resumed.job_id).inputs == exact.inputs
        recovered = exact.recovery.pointer
        assert result.recovery == CheckpointOccurrenceRef(
            run_id=recovered.run_id, transaction_id=recovered.transaction_id, manifest_sha256=recovered.manifest_sha256,
        )
        assert result.products.keys() == control.products.keys() == {"checkpoint", "metrics"}
        metrics = recorded_metrics(destination, result)
        assert metrics.keys() == control_metrics.keys()
        for path, values in metrics.items():
            np.testing.assert_allclose(values, control_metrics[path], rtol=1e-6)
        assert result.continuation.clock == control.continuation.clock
