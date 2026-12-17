"""Detached M4 rehearsal with the real saved-plan admission, workers and Store."""

from __future__ import annotations

import json
import os
import secrets
import shutil
import signal
import sqlite3
import subprocess
import sys
from contextlib import ExitStack, closing
from dataclasses import asdict, replace
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from feedbax.contracts.refusal import Refused
from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.contracts.execution_target import SessionTargetProfile
from feedbax.contracts.project import Project
from feedbax.contracts.project_io import ProjectConfiguration, dump_text_project
from feedbax.host import HostClient
from feedbax.host.session import initialize_session
from feedbax.jobs import held_activity
from feedbax.orchestration.session import KeepOpen, ProviderResource, SessionError, SessionRealization
from feedbax.orchestration.session_jobs import ApprovedSessionRuns, freeze_saved_delegation
from feedbax.orchestration.targets import TargetRegistry
from feedbax.orchestration.venue_jobs import VenueJobs
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.effective_success import SuccessView
from feedbax.web.app import create_app
from feedbax.web.services.project_folder import ProjectFolderService
from feedbax.web.services.project_plan import ProjectPlanService
from feedbax.web.services.remote_runs import ProjectRemoteRuns, StudioRemoteRuns, StudioVenue, StudioVenueQuote
from tests.support.session_venue import ENVIRONMENT, LocalVenueProvider, venue_attach
from tests.support.store_transport import loopback_connection, loopback_store
from tests.support.canonical_evaluate_admission import managed_evaluation_definition
from tests.support.host import HELD_UNTIL_STOPPED, admit, run_job, wait_until, stream_start
from tests.support.inline_host import inline_host_at
from tests.support.hang import HANG_SECONDS
from tests.support.session_rehearsal import EVALUATE, PROJECT, TRAIN, _authorization, _driver, _jobs, _request, terminal_without_rpc
from tests.support.application_registry import application_registries, application_regions


TOKEN = "save-train-and-evaluate"


class _LostAcquisitionReply(LocalVenueProvider):
    def acquire(self, launch):
        super().acquire(launch)
        raise ConnectionError("provider reply lost")


class _VenueInProcess(LocalVenueProvider):
    """A local venue whose Host is served in this process, with process workers, and reached over its socket."""

    def __init__(self, root: Path):
        super().__init__(root)
        self.served = ExitStack()

    def acquire(self, launch):
        resource = ProviderResource(id=launch.request.id.hex, intent=launch.intent, kind="venue")
        self._write_resource(resource)
        return resource

    def realize(self, resource, launch, *, adoption_token, controller_token, opening):
        directory = self.directory(resource)
        if (directory / "realization.json").exists():
            return self.realization(resource)
        opening("starting_host")
        initialize_session(
            directory / "host", session_id=str(launch.request.id), operator=launch.authorization.operator,
            expires_at=launch.ends_at_ms / 1000, adoption_token=adoption_token, controller_token=controller_token,
        )
        self.served.enter_context(inline_host_at(directory / "host", executor=None))
        realized = SessionRealization(
            launch=launch, environment=ENVIRONMENT, probe={"python": sys.executable, "placement": {"device": "cpu"}},
        )
        (directory / "realization.json").write_text(realized.model_dump_json())
        return realized

    def client(self, resource, access):
        client = HostClient(self.directory(resource) / "host", interpreter=None, session=access)
        client.prohibit_start()
        return client

    def remove(self, resource):
        self.served.close()
        shutil.rmtree(self.directory(resource))


class _AdmissionReplyLost(VenueJobs):
    def start(self, *args, **kwargs):
        super().start(*args, **kwargs)
        raise ConnectionError("admission reply lost")


def _controller(root: Path, provider_root: Path, transport: Path, session_id):
    """Deliver an approved opening's runs, lose the admission reply, then exit the controller process."""
    provider = LocalVenueProvider(provider_root)
    attach = venue_attach(provider, loopback_connection(transport), jobs=_AdmissionReplyLost)
    try:
        ApprovedSessionRuns(_driver(root, provider), attach).resume(session_id)
    except ConnectionError as error:
        assert str(error) == "admission reply lost"
    else:
        raise AssertionError("Didn't interrupt the accepted delivery.")


def test_remote_stop_accepts_before_contacting_the_venue(private_inline_host, tmp_path, monkeypatch):
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(private_inline_host.root))
    provider = _VenueInProcess(tmp_path / "provider")
    driver = _driver(tmp_path / "controller", provider)
    profile = SessionTargetProfile(
        kind="session", id="cpu-rehearsal", label="CPU rehearsal", driver=provider.target,
        resources={"compute": 1}, lifecycle=KeepOpen(kind="keep-open"), maximum_microusd=120_000,
    )
    request = TargetRegistry((profile,), (provider,)).session_request(
        profile.id, session_id=uuid4(), environment=ENVIRONMENT,
    )
    accepting = False
    deliveries = []

    attach = venue_attach(provider, loopback_store(tmp_path / "transfer", tmp_path / "ssh").endpoint.connection)

    def jobs(driver, session_id):
        assert not accepting, "The stop endpoint contacted the venue before acknowledging the request."
        session = attach(driver, session_id)
        send = session.host.stop

        def deliver(job_ids, mode):
            deliveries.append((tuple(job_ids), mode))
            return send(job_ids, mode)

        session.host.stop = deliver
        return session

    remote = StudioRemoteRuns(
        (profile,), (StudioVenue(driver, ENVIRONMENT, jobs, 90, lambda req: StudioVenueQuote(provider.rate)),),
        attest=lambda _, req: _authorization(req),
    )
    venue = None
    ids = []
    try:
        driver.open(request, _authorization(request), adoption_token=secrets.token_urlsafe())
        venue = driver.attach(request.id)
        held = []
        for index in range(3):
            name = f"remote-stop-{index}"
            job = run_job(name, HELD_UNTIL_STOPPED, project=PROJECT, request=f"train:{name}")
            held.append(replace(job, data={
                "run_key": name, "stage_id": "train", "scenario_id": "default", "label": name, "coordinates": {},
            }))
        ids = [job.id for job in held]
        admit(venue, "remote-stop", *held)

        # Advance the same observer the app runs in the background, at deterministic boundaries.
        with TestClient(create_app(projects_dir=tmp_path / "projects")) as client:
            app = client.app
            app.state.remote_runs = ProjectRemoteRuns(remote)
            remote.observe(app.state.job_service)
            rows = {row["job_id"]: row for row in client.get("/api/jobs", params={"machines": True}).json()["jobs"] if row["job_id"] in ids}
            assert rows.keys() == set(ids)
            ended = {
                id_: (row["status"], row["reason"], row["outcome"]) for id_, row in rows.items() if row["ended_at_ms"]
            }
            assert not ended, (ended, venue.events(stream_start(venue))["events"])
            submitted = {id_: row["submitted_at_ms"] for id_, row in rows.items()}
            accepting = True
            body = {"job_ids": ids, "mode": "force"}
            for _ in range(2):
                response = client.post("/api/jobs/stop", json=body)
                assert response.status_code == 202, response.text
                assert [(item["job_id"], item["error"]) for item in response.json()] == [(id_, None) for id_ in ids]
            assert not deliveries

            accepting = False
            remote.observe(app.state.job_service)
            assert deliveries == [(tuple(ids), "force")]
            wait_until(lambda: all(row["state"] == "stopped" for row in venue.jobs()))
            remote.observe(app.state.job_service)
            assert deliveries == [(tuple(ids), "force")]
            rows = {row["job_id"]: row for row in client.get("/api/jobs", params={"machines": True}).json()["jobs"] if row["job_id"] in ids}
            assert {id_: row["status"] for id_, row in rows.items()} == dict.fromkeys(ids, "stopped")
            venue_times = {
                (event["job_id"], event["kind"]): int(event["time"] * 1000)
                for event in venue.events(stream_start(venue))["events"] if event["job_id"] in ids
            }
            for id_, row in rows.items():
                assert row["submitted_at_ms"] == submitted[id_] == venue_times[id_, "queued"]
                assert row["ended_at_ms"] == venue_times[id_, "terminal"]
    finally:
        remote.stop_collection()
        if venue is not None:
            venue.stop(ids, "force")
            wait_until(lambda: not venue.session_status()["live_jobs"])
            driver.close(request.id)
        for resource in provider.inventory():
            provider.remove(resource)


@pytest.mark.real_process(
    "A controller process exits after delivering an approved opening's runs to a venue Host of its own, whose real "
    "Train and Evaluate are collected exactly."
)
def test_session_rehearses_saved_train_and_evaluate_after_controller_exit(host, tmp_path, monkeypatch):
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_ENABLE_X64", "0")
    provider_root = tmp_path / "provider"
    controller_root = tmp_path / "controller"
    provider = _LostAcquisitionReply(provider_root)
    driver = _driver(controller_root, provider)
    transport = tmp_path / "ssh"
    attach = venue_attach(provider, loopback_store(tmp_path / "transfer", transport).endpoint.connection)
    profile = SessionTargetProfile(
        kind="session", id="cpu-rehearsal", label="CPU rehearsal", driver=provider.target,
        resources={"compute": 1}, lifecycle=KeepOpen(kind="keep-open"), maximum_microusd=120_000,
    )
    registry = TargetRegistry((profile,), (provider,))
    request = registry.session_request(profile.id, session_id=uuid4(), environment=ENVIRONMENT)
    authorization = _authorization(request)
    adoption = secrets.token_urlsafe()

    with pytest.raises(SessionError, match="different session"):
        driver.open(request.model_copy(update={"profile": "another-profile"}), authorization, adoption_token=adoption)
    with pytest.raises(SessionError, match="cost ceiling"):
        driver.open(request, _authorization(request, ceiling_microusd=1), adoption_token=adoption)
    with pytest.raises(SessionError, match="issuer authentication"):
        driver.open(request, authorization.model_copy(update={"evidence": "forged"}), adoption_token=adoption)
    assert driver.inventory() == ()

    folders = ProjectFolderService(tmp_path / "projects", application_registries())
    destination_store = tmp_path / "collected-results"
    authored = Project.model_validate(managed_evaluation_definition())
    configuration = ProjectConfiguration(project=PROJECT, store=str(destination_store))
    for name, data in dump_text_project(authored, configuration, registries=application_regions()).items():
        path = folders.root / PROJECT / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    local_plan = folders.read_plan(PROJECT, revision=None)
    project_id = local_plan.project_id
    openings = ApprovedSessionRuns(driver, attach)
    openings.stage(
        freeze_saved_delegation(folders, local_plan, (TRAIN, EVALUATE), environment=None),
        request=request, authorization=authorization, hourly_microusd=provider.rate,
    )

    try:
        with pytest.raises(ConnectionError, match="provider reply lost"):
            openings.resume(request.id)
        assert driver.record(request.id).phase == "opening"
        process = subprocess.run(
            [sys.executable, "-m", __name__, str(controller_root), str(provider_root), str(transport), str(request.id)],
            capture_output=True, text=True, timeout=HANG_SECONDS,
        )
        assert process.returncode == 0, process.stdout + process.stderr
        state = driver.record(request.id)
        assert state.phase == "open" and state.venue is not None
        venue = provider.directory(state.venue)
        source = ImmutableArtifactBlobProvider(venue / "stores" / project_id)
        with driver.connection() as db:
            (adoption,) = db.execute(
                "SELECT adoption_token FROM session_openings WHERE session=?", (str(request.id),),
            ).fetchone()
        secret = ProviderResource(id="session-secret", intent=state.launch.intent, kind="secret")
        provider._write_resource(secret)
        foreign = ProviderResource(id="foreign", intent=None, kind="volume")
        provider._write_resource(foreign)
        other = ProviderResource(id="other-session", intent="feedbax-session-" + "f" * 64, kind="venue")
        provider._write_resource(other)

        rows = wait_until(lambda: terminal_without_rpc(venue / "host" / "host.sqlite"))
        assert [row[1] for row in rows] == ["succeeded", "succeeded"], str(rows)
        train_id, evaluation_id = (row[0] for row in rows)
        # Caught: a venue Host deleting a succeeded Train's progress rows, which the page reads until collection.
        with closing(sqlite3.connect(f"{(venue / 'host' / 'host.sqlite').as_uri()}?mode=ro", uri=True)) as venue_db:
            assert venue_db.execute(
                "SELECT count(*) FROM events WHERE job=? AND kind='progress'", (train_id,),
            ).fetchone()[0] > 0

        # The controller recovers the delivery whose reply was lost, without admitting the runs again.
        submission = openings.resume(request.id)
        assert {item.job_id for item in submission.items} == {train_id, evaluation_id}
        assert submission.project_id == project_id
        assert submission.target == state.placement
        assert state.placement.realization.placement == {"device": "cpu"}

        session = attach(driver, request.id)
        first = session.poll(limit=1)
        assert len(first["events"]) == 1
        reconnected = attach(_driver(controller_root, provider), request.id)
        second = reconnected.poll(limit=1)
        assert second["events"][0]["cursor"] > first["cursor"]["position"]
        assert len(reconnected.host.jobs()) == 2
        with TestClient(create_app(projects_dir=folders.root, targets=registry)) as client:
            response = client.post(f"/api/projects/{project_id}/train-runs", json={
                "revision": local_plan.revision, "run_keys": [asdict(TRAIN), asdict(EVALUATE)],
                "token": "elsewhere", "target": profile.id,
            })
            assert response.status_code == 409, response.text
        with pytest.raises(Refused) as busy:
            driver.close(request.id)
        assert busy.value.refusals[0].code == "session_busy"

        reconnected.poll()
        attempts = reconnected.host.jobs_snapshot(include_launch=True)["jobs"]
        receipts = {
            row["id"]: ContentObjectRef.model_validate(row["outcome"]["store_success"]) for row in attempts
        }
        original = {key: source.get_object(ref) for key, ref in receipts.items()}
        (edge,) = attempts[1]["edges"]
        assert edge["job_id"] == train_id and edge["authenticated_completion"]
        assert edge["binding"]["terminal"]["receipt"] == receipts[train_id].model_dump(mode="json")
        request_ids = {run.key: run.request_id for run in local_plan.plan.runs}
        assert {row["request"] for row in attempts} == {request_ids[TRAIN], request_ids[EVALUATE]}
        assert all(row["project"] == project_id for row in attempts)
        assert all(row["data"]["target"] == state.placement.model_dump(mode="json") for row in attempts)
        assert all(SuccessView(source).read_receipt(ref).target == state.placement for ref in receipts.values())
        pending = {key: ref.sha256 for key, ref in receipts.items()}

        ack = reconnected.host.acknowledge_collection

        def lose_ack_reply(job_id, digest):
            ack(job_id, digest)
            raise ConnectionError("acknowledgement reply lost")

        reconnected.host.acknowledge_collection = lose_ack_reply
        with pytest.raises(ConnectionError, match="acknowledgement reply lost"):
            reconnected.collect_delegated(project=project_id, store=destination_store, pending=pending)
        assert reconnected.host.session_status()["collections"] == {train_id: receipts[train_id].sha256}
        resumed = attach(_driver(controller_root, provider), request.id)
        assert {item.attempt_id: item.sha256 for item in resumed.collect_delegated(
            project=project_id, store=destination_store, pending=pending,
        )} == pending
        assert not resumed.host.session_status()["pending"]
        with driver.connection() as db:
            (stored,) = db.execute(
                "SELECT request FROM session_delegations WHERE session=?", (str(request.id),),
            ).fetchone()
        assert "files" not in json.loads(stored)
        (listed,) = openings.visibility()
        assert {row.job_id for row in listed.rows} == {train_id, evaluation_id}
        local_jobs = _jobs(host)
        for attempt in attempts:
            mirrored = held_activity(attempt, destination_store)
            assert mirrored.target == state.placement
            assert (mirrored.submitted_at_ms, mirrored.ended_at_ms) == (attempt["submitted_at_ms"], attempt["ended_at_ms"])

        adopted = _driver(tmp_path / "new-controller", provider)
        assert adopted.adopt(request, authorization, adoption_token=adoption).epoch == state.epoch + 1
        with pytest.raises(Refused) as stale:
            reconnected.host.stop((train_id,), "force")
        assert stale.value.refusals[0].code == "session_fenced"
        with pytest.raises(Refused) as stale:
            driver.close(request.id)
        assert stale.value.refusals[0].code == "session_fenced"
        assert set(provider.inventory()) == {state.venue, secret, other, foreign}

        make_client = provider.client

        def client_with_lost_close_reply(resource, access):
            client = make_client(resource, access)
            claim = client.claim_session_close

            def lose_close_reply():
                claim()
                raise ConnectionError("close claim reply lost")

            client.claim_session_close = lose_close_reply
            return client

        with monkeypatch.context() as faults:
            faults.setattr(provider, "client", client_with_lost_close_reply)
            with pytest.raises(ConnectionError, match="close claim reply lost"):
                adopted.close(request.id)
        assert adopted.record(request.id).phase == "open"
        assert set(provider.inventory()) == {state.venue, secret, other, foreign}

        recovered = _driver(tmp_path / "recovered-controller", provider)
        with pytest.raises(SessionError, match="adoption capability"):
            recovered.recover_close(request, authorization, adoption_token=secrets.token_urlsafe())
        remove = provider.remove
        with monkeypatch.context() as faults:
            faults.setattr(provider, "remove", lambda item: None if item == secret else remove(item))
            with pytest.raises(SessionError, match="Owned resources remain"):
                recovered.recover_close(request, authorization, adoption_token=adoption)
        assert recovered.record(request.id).close_evidence.remaining == (secret,)
        evidence = recovered.close(request.id)
        assert set(evidence.owned) == {state.venue, secret}
        assert not evidence.remaining
        assert recovered.close(request.id) == evidence
        assert set(provider.inventory()) == {other, foreign}
        assert not venue.exists()

        destination = ImmutableArtifactBlobProvider(destination_store)
        assert {key: destination.get_object(ref) for key, ref in receipts.items()} == original
        plan = ProjectPlanService(folders, local_jobs).read(project_id, revision=local_plan.revision)
        (observed,) = plan.attempts_by_run[EVALUATE]
        assert observed.job_id == evaluation_id
        assert observed.detail is not None and observed.detail.read().checkpoint_source.job_id == train_id
        result = local_jobs.read_evaluation_result(store=destination_store, job_id=evaluation_id)
        with result.open(verify=True) as recorded:
            assert recorded.descriptor.dimensions["checkpoint"] == 1
            assert recorded.descriptor.dimensions["trial"] > 0
    finally:
        for resource in provider.inventory():
            provider.remove(resource)


@pytest.mark.real_process(
    "The venue's Host is killed, and the watchdog closes the venue at a real cost ceiling some seconds later."
)
def test_watchdog_closes_venue_at_cost_ceiling_after_host_dies(tmp_path):
    provider = LocalVenueProvider(tmp_path / "provider")
    driver = _driver(tmp_path / "controller", provider)
    # Fixed when the venue is acquired, the ceiling must cover the venue Host's start, up to about
    # 2.5 s on a loaded machine.
    request = _request(provider, maximum=6_000)
    state = driver.open(request, _authorization(request), adoption_token=secrets.token_urlsafe())
    assert state.launch.ends_at_ms == state.launch.acquired_at_ms + 6_000
    venue = driver.attach(request.id)
    os.kill(venue.ping()["pid"], signal.SIGKILL)
    wait_until(lambda: not driver.inventory())
    assert driver.close(request.id).remaining == ()


if __name__ == "__main__":
    from uuid import UUID

    _controller(*(Path(argument) for argument in sys.argv[1:4]), UUID(sys.argv[4]))
