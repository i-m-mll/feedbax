from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from pathlib import Path
from urllib.parse import quote
from uuid import uuid4

import httpx
import pytest

from feedbax.contracts.execution_target import VenueObservation
from feedbax.orchestration import runpod, runpod_session_provider
from feedbax.orchestration.repo_snapshot import RepoSnapshotRecord, SealedRepoSnapshot
from feedbax.orchestration.runpod_session import RunPodEnvironment, RunPodSessionProvider
from feedbax.orchestration.runpod_session_provider import (
    RunPodAcquisition, RunPodResources, SshIdentity, _BOOT_COMMAND, _BOOT_KEY, _fresh_boot_host_key,
)
from feedbax.orchestration.session import (
    KeepOpen, ProviderBill, ProviderResource, ProviderUnreachable, SessionAuthorization, SessionDriver, SessionError, SessionLaunch,
    SessionOpeningFailed, SessionOpeningRejected, SessionRequest,
)
from tests.support.runpod_session import FakeRunPod, FakeRunPodCutoff, runpod_platform, runpod_resources
from tests.support.hang import HANG_SECONDS


def _launch(resources: RunPodResources, *, environment: str = "e" * 64) -> SessionLaunch:
    now = time.time_ns() // 1_000_000
    request = SessionRequest(
        id=uuid4(), target="runpod", resources=resources.model_dump(mode="json"),
        environment=environment, lifecycle=KeepOpen(kind="keep-open"), maximum_microusd=100_000,
    )
    authorization = SessionAuthorization(
        request_digest=request.digest, operator="local", method="fixture", evidence="fixture",
        expires_at_ms=now + 120_000, ceiling_microusd=request.maximum_microusd,
    )
    return SessionLaunch(
        request=request, authorization=authorization, adoption_sha256="b" * 64, acquired_at_ms=now,
        hourly_microusd=resources.hourly_microusd,
    )


def _provider(tmp_path: Path, handle, cutoff: FakeRunPodCutoff | None) -> RunPodAcquisition:
    return RunPodAcquisition(
        tmp_path / "acquisition records", runpod.SubprocessRunPodTransport(http_transport=httpx.MockTransport(handle)),
        api_key="fixture-api-key", identity=SshIdentity(tmp_path / "operator-key", "ssh-ed25519 AAAA"),
        running_cutoff=cutoff,
    )


def test_runpod_gate_guards_all_mutations(tmp_path):
    resources = runpod_resources()
    fake = FakeRunPod(resources)
    launch = _launch(resources)
    with pytest.raises(SessionError, match="preboot cutoff"):
        _provider(tmp_path, fake.handle, None).acquire(launch)
    assert fake.requests == []
    quote = _provider(tmp_path, fake.handle, None).review_quote(launch.request)
    assert quote["gpu_hourly_usd"] == fake.quoted_rate
    assert quote["ephemeral_disk_gb"] == resources.ephemeral_disk_gb
    assert quote["authorized_total_hourly_microusd"] == resources.hourly_microusd

    def unavailable(request):
        assert request.method == "GET"
        raise httpx.ConnectError("fixture outage", request=request)

    with pytest.raises(ProviderUnreachable, match="transport failed"):
        _provider(tmp_path, unavailable, None).review_quote(launch.request)

    cutoff = FakeRunPodCutoff(("/usr/bin/true",))
    fake.quoted_rate *= 2
    with pytest.raises(SessionError, match="hourly price is above"):
        _provider(tmp_path, fake.handle, cutoff).acquire(launch)
    assert not any(method == "POST" for method, _ in fake.requests)
    assert cutoff.launches == []


def test_machine_status_reports_runpods_pod_billing_once_off_and_never_treats_price_as_billed_cost(tmp_path):
    launch = _launch(runpod_resources())
    resource = ProviderResource(id="pod", intent=launch.intent, kind="venue")
    body = {
        "id": resource.id, "name": resource.intent, "status": "RUNNING", "desiredStatus": "EXITED",
        "costPerHr": 0.75, "createdAt": "2026-01-01T00:00:00Z",
    }
    billing = httpx.Response(200, json={"records": [
        {"podId": "pod", "totalAmount": 0.1234567, "timeBilledMs": 600_000},
        {"podId": "pod", "totalAmount": 0.5, "timeBilledMs": 2_400_000},
    ]})
    billed_reads = []

    def read(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        if request.url.path == "/v2/billing/pods":
            billed_reads.append(request.url.params["podId"])
            return billing
        assert request.url.path == "/v2/pods/pod"
        return httpx.Response(200, json=body)

    provider = _provider(tmp_path, read, None)
    running = provider.machine_observation(resource)
    assert running.state == "on"
    assert running.billing_started_at_ms == 1767225600000
    assert running.bill is None and billed_reads == []
    body["status"] = "EXITED"
    off = provider.machine_observation(resource)
    assert (off.state, off.bill, billed_reads) == ("off", ProviderBill(microusd=623_457, billed_ms=3_000_000), ["pod"])
    body["status"] = "ERROR"
    for unreadable in (
        httpx.Response(403, json={"title": "Forbidden"}),
        httpx.Response(200, json={"records": [{"podId": "pod", "totalAmount": "n/a"}]}),
    ):
        billing = unreadable
        assert (provider.machine_observation(resource).state, provider.machine_observation(resource).bill) == ("off", None)
    body["name"] = "foreign"
    with pytest.raises(SessionError, match="intent changed"):
        provider.machine_observation(resource)


def test_runpod_boot_installs_pinned_key_and_arms_guard_before_start(tmp_path):
    private, public = _fresh_boot_host_key()
    identity = SshIdentity.ensure(tmp_path / "control")
    login = tmp_path / "root" / ".ssh"
    start = tmp_path / "start"
    start.write_text(
        '#!/bin/bash\ntest -z "${RUNPOD_API_KEY:-}${LD_LIBRARY_PATH:-}" && test "$PUBLIC_KEY" = "$CLIENT"'
        ' && printf "start\\n"\n'
    )
    start.chmod(0o700)
    command = ["/bin/bash", "-c", _BOOT_COMMAND, "feedbax-host-key", public, str(tmp_path),
               identity.public_key, str(login), str(start)]
    environment = {
        **{key: value for key, value in os.environ.items() if key != "PUBLIC_KEY"}, _BOOT_KEY: private,
        "RUNPOD_API_KEY": "fixture-pod-token", "LD_LIBRARY_PATH": "/image/cuda", "CLIENT": identity.public_key,
    }
    unarmed = subprocess.run(
        [*command, "/usr/bin/false"], env=environment, timeout=HANG_SECONDS, capture_output=True, text=True,
    )
    assert unarmed.returncode != 0 and unarmed.stdout == ""
    armed = subprocess.run([
        *command, "/bin/bash", "-c",
        'test -z "${FEEDBAX_BOOT_SSH_KEY:-}${LD_LIBRARY_PATH:-}" && test "$RUNPOD_API_KEY" = fixture-pod-token'
        ' && test ! -e "$1" && printf "armed\\n"',
        "guard", str(tmp_path / "ssh_host_ed25519_key"),
    ], env=environment, timeout=HANG_SECONDS, capture_output=True, text=True, check=True)
    assert armed.stdout.splitlines() == ["armed", "start"]
    assert armed.stderr.splitlines() == ["RunPod venue cutoff guard armed.", "RunPod pinned SSH host key installed."]
    assert (tmp_path / "ssh_host_ed25519_key.pub").read_text() == public + "\n"
    assert (login / "authorized_keys").read_text().splitlines() == [identity.public_key]
    assert (login / "authorized_keys").stat().st_mode & 0o077 == 0
    derived = subprocess.run(["ssh-keygen", "-y", "-f", str(identity.private_key)], capture_output=True,
                             text=True, check=True, timeout=HANG_SECONDS).stdout.split()[:2]
    assert " ".join(derived) == identity.public_key
    assert identity.private_key.stat().st_mode & 0o077 == 0
    assert SshIdentity.ensure(tmp_path / "control") == identity


@pytest.mark.parametrize("path, commit", [
    ("/v2/account/secrets", True),
    ("/v2/pods", True),
    ("/v2/pods", False),
])
def test_runpod_recovers_exactly_one_create_or_leaves_it_unresolved(tmp_path, path, commit):
    resources = runpod_resources()
    fake = FakeRunPod(resources)
    cutoff = FakeRunPodCutoff(("/usr/bin/true",))
    launch = _launch(resources)
    attempted = False

    def lose_reply(request: httpx.Request) -> httpx.Response:
        nonlocal attempted
        if request.method == "POST" and request.url.path == path:
            assert not attempted
            attempted = True
            journal = tmp_path / "acquisition records" / f"{launch.intent}.json"
            expected = "secret-requested" if path.endswith("secrets") else "pod-requested"
            text = journal.read_text()
            assert expected in text and "fixture-api-key" not in text
            if expected == "pod-requested":
                assert "dataCenterIds" not in json.loads(request.content)
                assert json.loads(text)["quote"]["availability"] == "LOW"
                assert json.loads(text)["quote"]["region_stock"] == {"US-TEST-1": "HIGH", "EU-TEST-2": "LOW"}
            if commit:
                fake.handle(request)
            raise httpx.ReadTimeout("lost create response", request=request)
        return fake.handle(request)

    with pytest.raises(SessionError, match="transport failed"):
        _provider(tmp_path, lose_reply, cutoff).acquire(launch)
    assert attempted
    resumed = _provider(tmp_path, lose_reply, cutoff)
    if not commit:
        with pytest.raises(SessionError, match="pod creation remains unresolved"):
            resumed.acquire(launch)
        assert not fake.pods
        return
    venue = resumed.acquire(launch)
    assert venue.id == fake.pod_id
    assert venue.intent == launch.intent
    assert cutoff.launches == [launch]
    assert fake.requests.count(("POST", "/v2/account/secrets")) == 1
    assert fake.requests.count(("POST", "/v2/pods")) == 1


@pytest.mark.parametrize(("field", "value"), [
    ("cost", 0.76),
    ("cloud", "COMMUNITY"),
    ("cudaVersion", "12.6"),
    ("disk", 41),
    ("gpu", {"id": "wrong-device", "count": 1}),
    ("dataCenterId", None),
])
def test_runpod_checks_realized_offer_before_ssh(tmp_path, monkeypatch, field, value):
    resources = runpod_resources()
    fake = FakeRunPod(resources)
    provider = _provider(tmp_path, fake.handle, FakeRunPodCutoff(("/usr/bin/true",)))
    venue = provider.acquire(_launch(resources))
    assert "dataCenterIds" not in fake.created_pod
    fake.pods[venue.id][field] = value

    def unexpected_ssh(*args, **kwargs):
        pytest.fail("The controller contacted a venue outside the approved offer.")

    monkeypatch.setattr(runpod, "_run_command", unexpected_ssh)
    with pytest.raises(SessionError, match="differs from the authorized placement"):
        provider.endpoint(venue, opening=True)
    assert fake.requests.count(("POST", "/v2/pods")) == 1


@pytest.mark.parametrize("failure", ["deadline", "read-deadline", 400, 429, "ambiguous"])
def test_runpod_open_closes_only_definitive_uninitialized_openings(tmp_path, monkeypatch, failure):
    resources = runpod_resources()
    fake = FakeRunPod(resources)
    fake.pods["other"] = {"id": "other", "name": "unrelated"}
    record = RepoSnapshotRecord(
        commit="a" * 40, dirty=False, content_sha256="b" * 64, source_state_sha256="c" * 64, file_count=0,
    )
    snapshot = SealedRepoSnapshot("fixture", tmp_path, tmp_path, record)
    environment = RunPodEnvironment(
        platform=runpod_platform(), workspace=str(tmp_path), bootstrap_python="/usr/bin/python3", uv="/usr/bin/uv",
        uv_version="1.2.3", snapshot=record, feedbax_wheel_sha256="d" * 64, backend="gpu",
    )
    launch = _launch(resources, environment=environment.digest)
    lost_read = False

    def fail(request: httpx.Request) -> httpx.Response:
        nonlocal lost_read
        if failure == "read-deadline" and not lost_read and (
            request.method, request.url.path
        ) == ("GET", f"/v2/pods/{fake.pod_id}"):
            lost_read = True
            expired = launch.acquired_at_ms + (resources.startup_seconds + 1) * 1000
            monkeypatch.setattr(runpod_session_provider, "_epoch_ms", lambda: expired)
            raise httpx.ReadTimeout("SSH readiness poll timed out", request=request)
        if (request.method, request.url.path) == ("POST", "/v2/pods"):
            if isinstance(failure, int):
                return httpx.Response(failure, json={
                    "status": failure,
                    "title": "Request rejected",
                    "detail": "entrypoint exceeded its allowed length for fixture-api-key",
                    "errors": ["Schema error: custom error text", *[f"field {i}" for i in range(9)]],
                }, headers={"Content-Type": "application/problem+json"})
            if failure == "ambiguous":
                raise httpx.ReadTimeout("lost create response", request=request)
            response = fake.handle(request)
            if failure == "deadline":
                expired = launch.acquired_at_ms + (resources.startup_seconds + 1) * 1000
                monkeypatch.setattr(runpod_session_provider, "_epoch_ms", lambda: expired)
            return response
        return fake.handle(request)

    cutoff = FakeRunPodCutoff(("/usr/bin/true",))
    acquisition = _provider(tmp_path, fail, cutoff)
    provider = RunPodSessionProvider(acquisition, environment, snapshot)
    driver = SessionDriver(tmp_path / "driver", provider, verify_authorization=lambda _: None)
    expected = f"RunPod HTTP {failure}" if isinstance(failure, int) else {
        "deadline": "SSH readiness exceeded", "read-deadline": "SSH readiness exceeded",
        "ambiguous": "transport failed",
    }[failure]
    with pytest.raises(SessionError, match=expected):
        driver.open(launch.request, launch.authorization, adoption_token="x" * 32)
    session = driver.record(launch.request.id)
    assert set(fake.pods) == {"other"}
    if isinstance(failure, int):
        record_path = tmp_path / "acquisition records" / f"{launch.intent}.json"
        assert json.loads(record_path.read_text())["rejection"] == {
            "call": "pod", "status": failure, "title": "Request rejected",
            "detail": "entrypoint exceeded its allowed length for [redacted]",
            "errors": ["Schema error: custom error text", *[f"field {i}" for i in range(7)]],
        }
        assert session.opening_failure is not None
        assert session.opening_failure.splitlines()[1] == "Schema error: custom error text"
        assert "fixture-api-key" not in session.opening_failure
    if failure == "ambiguous":
        assert session.phase == "opening" and set(fake.secrets) == {fake.secret_id}
        with pytest.raises(SessionError, match="no reconciled venue identity"):
            driver.close(launch.request.id)
        assert not any(method == "DELETE" for method, _ in fake.requests)
    else:
        assert session.phase == "closed" and not fake.secrets
        assert session.close_evidence is not None and not session.close_evidence.remaining


def test_runpod_redacts_actual_boot_secret_and_keeps_unfamiliar_provider_vocabulary(tmp_path, monkeypatch):
    resources = runpod_resources()
    fake = FakeRunPod(resources)
    launch = _launch(resources)
    private_key = "private/input=="
    monkeypatch.setattr(runpod_session_provider, "_fresh_boot_host_key", lambda: (private_key, "ssh-ed25519 YWJj"))

    def reject(request):
        if (request.method, request.url.path) == ("POST", "/v2/account/secrets"):
            assert json.loads(request.content)["value"] == private_key
            return httpx.Response(422, json={
                "status": 422, "title": "Unexpected credential field",
                "detail": f"Unknown FieldName\u202e\n{private_key} {quote(private_key, safe='')} fixture-api-key",
                "errors": ["arbitrary vocabulary" + "x" * 700],
            }, headers={"Content-Type": "application/problem+json"})
        return fake.handle(request)

    provider = _provider(tmp_path, reject, FakeRunPodCutoff(("/usr/bin/true",)))
    with pytest.raises(SessionError, match=r"Unknown FieldName\s+\[redacted\]") as error:
        provider.acquire(launch)
    journal = (tmp_path / "acquisition records" / f"{launch.intent}.json").read_text()
    rejection = json.loads(journal)["rejection"]
    assert rejection["call"] == "boot-secret"
    assert "Unexpected credential field" in rejection["title"]
    assert len(rejection["errors"][0]) == 500
    for record in (journal, str(error.value)):
        for secret in (private_key, quote(private_key, safe=""), "fixture-api-key", "\u202e"):
            assert secret not in record
    assert ("POST", "/v2/pods") not in fake.requests


@pytest.mark.parametrize("late", ["never", "before-end", "after-end", "inventory-unavailable"])
def test_unconfirmed_create_fails_at_startup_but_preserves_cleanup_until_end(tmp_path, monkeypatch, late):
    resources = runpod_resources()
    fake = FakeRunPod(resources)
    fake.pods["other"] = {"id": "other", "name": "foreign"}
    cutoff = FakeRunPodCutoff(("/usr/bin/true",))
    snapshot = RepoSnapshotRecord(
        commit="a" * 40, dirty=False, content_sha256="b" * 64, source_state_sha256="c" * 64, file_count=0,
    )
    environment = RunPodEnvironment(
        platform=runpod_platform(), workspace=str(tmp_path), bootstrap_python="/usr/bin/python3", uv="/usr/bin/uv",
        uv_version="1.2.3", snapshot=snapshot, feedbax_wheel_sha256="d" * 64, backend="gpu",
    )
    launch = _launch(resources, environment=environment.digest)
    now = launch.acquired_at_ms
    monkeypatch.setattr(runpod_session_provider, "_epoch_ms", lambda: now)
    captured = []
    unavailable = False
    next_intent = None

    def handle(request):
        if (request.method, request.url.path) == ("POST", "/v2/pods"):
            if json.loads(request.content)["name"] == next_intent:
                return httpx.Response(400, json={
                    "status": 400, "title": "No stock", "detail": "No capacity for the next run.",
                }, headers={"content-type": "application/problem+json"})
            assert not captured
            captured.append(request.content)
            return httpx.Response(502, json={"error": "bad gateway"})
        if unavailable and (request.method, request.url.path) == ("GET", "/v2/pods"):
            raise httpx.ConnectError("inventory outage", request=request)
        return fake.handle(request)

    def driver():
        api = _provider(tmp_path, handle, cutoff)
        provider = RunPodSessionProvider(api, environment, SealedRepoSnapshot("fixture", tmp_path, tmp_path, snapshot))
        return SessionDriver(tmp_path / "driver", provider, verify_authorization=lambda _: None, clock_ms=lambda: now)

    def open_session(service):
        return service.open(launch.request, launch.authorization, adoption_token="x" * 32)

    def publish_late():
        request = httpx.Request("POST", "https://api.runpod.io/v2/pods", content=captured[0])
        fake.handle(request)

    with pytest.raises(SessionError, match="remains unresolved"):
        open_session(driver())
    with pytest.raises(SessionError, match="remains unresolved"):
        open_session(driver())
    assert set(fake.secrets) == {fake.secret_id}
    now += resources.startup_seconds * 1000
    unavailable = late == "inventory-unavailable"
    with pytest.raises(SessionError, match="did not confirm creation"):
        open_session(driver())
    record = driver().record(launch.request.id)
    assert record.phase == "closing" and record.unconfirmed_create
    assert record.opening_failure == "RunPod did not confirm creation."
    assert set(fake.secrets) == {fake.secret_id}
    assert set(fake.pods) == {"other"}
    with pytest.raises(SessionError, match="can only reconcile and close"):
        driver().adopt(launch.request, launch.authorization, adoption_token="x" * 32)
    if late == "never":
        subsequent = _launch(resources, environment=environment.digest)
        next_intent = subsequent.intent
        assert next_intent != launch.intent
        first_secret = fake.secret_id
        fake.secret_id = "next-secret"
        with pytest.raises(SessionError, match="No capacity for the next run"):
            driver().open(subsequent.request, subsequent.authorization, adoption_token="y" * 32)
        fake.secret_id = first_secret
        assert set(fake.secrets) == {first_secret}
        assert driver().record(launch.request.id).phase == "closing"
    if late == "before-end":
        publish_late()
        with pytest.raises(SessionError, match="approved end time"):
            driver().close(launch.request.id)
        assert set(fake.pods) == {"other"} and set(fake.secrets) == {fake.secret_id}

    now = record.launch.ends_at_ms
    if unavailable:
        with pytest.raises(ProviderUnreachable):
            driver().close(launch.request.id)
        assert driver().record(launch.request.id).phase == "closing"
        assert set(fake.secrets) == {fake.secret_id}
        unavailable = False
    closed = driver().close(launch.request.id)
    assert driver().record(launch.request.id).phase == "closed"
    assert bool(closed.note) == (late != "before-end")
    assert set(fake.pods) == {"other"} and not fake.secrets
    if late == "after-end":
        publish_late()
        driver().reconcile_unconfirmed_creates()
        assert set(fake.pods) == {"other"}
        assert driver().record(launch.request.id).close_evidence.note is None
    assert len(captured) == 1


def test_runpod_waits_for_direct_ssh_on_the_same_running_pod(tmp_path, monkeypatch):
    resources = RunPodResources.model_validate(runpod_resources().model_dump() | {"startup_seconds": 240})
    fake = FakeRunPod(resources)
    launch = _launch(resources)
    cutoff = FakeRunPodCutoff(("/usr/bin/true",))
    provider = _provider(tmp_path, fake.handle, cutoff)
    venue = provider.acquire(launch)
    pod = fake.pods[venue.id]
    ready = pod["ssh"]
    pod["ssh"] = {"direct": None}
    pod["status"] = "PROVISIONING"
    sleeps = []

    def publish_direct_endpoint(seconds: float) -> None:
        sleeps.append(seconds)
        after_cold_pull = launch.acquired_at_ms + 91_000
        monkeypatch.setattr(runpod_session_provider, "_epoch_ms", lambda: after_cold_pull)
        pod.update(ssh=ready, status="RUNNING", startedAt="2026-01-01T00:01:30Z")

    monkeypatch.setattr(runpod_session_provider.time, "sleep", publish_direct_endpoint)
    probe = f"{resources.gpu_id}, 570.86.10, 8.9, GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee\n"
    monkeypatch.setattr(runpod, "_run_command", lambda *_args, **_kwargs: runpod.CommandResult(0, probe, ""))

    observed: list[VenueObservation] = []
    endpoint = provider.endpoint(venue, opening=True, observe=observed.append)
    assert endpoint.host == "root@127.0.0.1" and endpoint.opening_deadline is not None
    assert len(sleeps) == 1
    started = 1_767_225_690_000
    assert observed == [
        VenueObservation(status="PROVISIONING", ssh="unpublished"),
        VenueObservation(status="RUNNING", ssh="published", started_at_ms=started),
        VenueObservation(status="RUNNING", ssh="answered", started_at_ms=started),
    ]
    assert fake.requests.count(("POST", "/v2/pods")) == 1
    assert not any(method == "DELETE" for method, _ in fake.requests)


def test_runpod_pins_endpoint_and_removes_only_the_exact_owned_resources(tmp_path, monkeypatch):
    resources = runpod_resources()
    fake = FakeRunPod(resources)
    launch = _launch(resources)
    fake.pods["other"] = {"id": "other", "name": "unrelated"}
    fake.secrets["other"] = {"id": "other", "name": "unrelated", "description": "unrelated"}
    cutoff = FakeRunPodCutoff(("/usr/bin/true",))
    provider = _provider(tmp_path, fake.handle, cutoff)
    venue = provider.acquire(launch)
    created = fake.created_pod
    assert created["fixtureRunningCutoffMs"] == launch.ends_at_ms
    assert created["entrypoint"][-2:] == ["/start.sh", "/usr/bin/true"]
    probe_calls: list[list[str]] = []

    def probe(argv: list[str], *, timeout_seconds: float) -> runpod.CommandResult:
        probe_calls.append(argv)
        assert timeout_seconds <= 8
        assert argv[-2] == "root@127.0.0.1" and argv[-1].startswith("nvidia-smi ")
        known_hosts = provider.root / f"{launch.intent}.known-hosts"
        assert known_hosts.read_text() == f"[127.0.0.1]:2222 {created['entrypoint'][4]}\n"
        output = f"{resources.gpu_id}, 570.86.10, 8.9, GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee\n"
        return runpod.CommandResult(0, output, "")

    monkeypatch.setattr(runpod, "_run_command", probe)
    endpoint = provider.endpoint(venue)
    assert endpoint.host == "root@127.0.0.1"
    assert "StrictHostKeyChecking=yes" in endpoint.ssh_argv
    assert "HostKeyAlgorithms=ssh-ed25519" in endpoint.ssh_argv
    assert "-n" not in endpoint.ssh_argv
    assert len(probe_calls) == 1
    assert endpoint.placement["device"] == resources.gpu_id
    assert endpoint.placement["region"] == fake.realized_region
    assert endpoint.placement["realized_hourly_usd"] == fake.quoted_rate
    expired = launch.acquired_at_ms + (resources.startup_seconds + 1) * 1000
    monkeypatch.setattr(runpod_session_provider, "_epoch_ms", lambda: expired)
    with pytest.raises(SessionError, match="SSH readiness exceeded"):
        provider.endpoint(venue, opening=True)
    assert len(probe_calls) == 1
    assert provider.endpoint(venue).opening_deadline is None
    provider.begin_completion(venue, launch)
    assert provider.claim_uninitialized(venue, launch) is None

    secret = ProviderResource(id=fake.secret_id, intent=launch.intent, kind="secret")
    with pytest.raises(SessionError, match="owned pod remains"):
        provider.remove(secret)
    fake.pods[fake.pod_id]["name"] = "unrelated"
    with pytest.raises(SessionError, match="intent changed"):
        provider.remove(venue)
    assert not any(method == "DELETE" for method, _ in fake.requests)
    fake.pods[fake.pod_id]["name"] = launch.intent
    provider.remove(venue)
    provider.remove(venue)
    provider.remove(secret)
    assert [(item.id, item.intent) for item in provider.inventory()] == [("other", None), ("other", None)]
    assert fake.requests.count(("DELETE", f"/v2/pods/{fake.pod_id}")) == 1
    with pytest.raises(SessionError, match="pod creation remains unresolved"):
        provider.acquire(launch)


def test_the_catalog_lists_secure_single_gpu_offers_on_the_release_cuda_cheapest_first(tmp_path):
    fake = FakeRunPod(runpod_resources())
    fake.catalog.append({"id": "NVIDIA L4", "name": "L4", "memory": 24, "secure": True, "price": {"secure": 0.39}})
    provider = _provider(tmp_path, fake.handle, None)
    offers = provider.catalog("12.8")
    assert [(offer.name, offer.memory_gb, offer.hourly_microusd, offer.stock) for offer in offers] == [
        ("L4", 24, 390_000, "unreported"), ("A40", 48, 400_000, "high"), ("RTX 4090", 24, 750_000, "low"),
    ]
    assert fake.catalog_queries == [{"include": "AVAILABILITY", "product": "POD", "cloud": "SECURE", "minCudaVersion": "12.8"}]
    assert not any(method != "GET" for method, _ in fake.requests)
    fake.handle = lambda request: httpx.Response(403)
    with pytest.raises(ProviderUnreachable):
        _provider(tmp_path, fake.handle, None).catalog("12.8")


@pytest.mark.parametrize("host_cuda", ["12.8", "13.2", "12.10"])
def test_a_host_at_or_above_the_release_cuda_version_quotes_and_opens(tmp_path, monkeypatch, host_cuda):
    resources = runpod_resources()
    fake = FakeRunPod(resources)
    fake.host_cuda = host_cuda
    launch = _launch(resources)
    provider = _provider(tmp_path, fake.handle, FakeRunPodCutoff(("/usr/bin/true",)))
    assert provider.review_quote(launch.request)["cuda_versions"] == [host_cuda]
    venue = provider.acquire(launch)
    probe = f"{resources.gpu_id}, 580.65.06, 8.9, GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee\n"
    monkeypatch.setattr(runpod, "_run_command", lambda *_args, **_kwargs: runpod.CommandResult(0, probe, ""))
    assert provider.endpoint(venue).placement["cuda_version"] == host_cuda


@pytest.mark.parametrize(("host_cuda", "stock", "failed"), [
    ("12.6", "LOW", "no host on CUDA 12.8 or newer is free."),
    ("13.2", None, "RunPod did not report stock."),
    ("13.2", "NONE", "RunPod has no stock."),
])
def test_a_quote_refusal_names_the_condition_that_failed(tmp_path, host_cuda, stock, failed):
    resources = runpod_resources()
    fake = FakeRunPod(resources)
    fake.host_cuda, fake.stock = host_cuda, stock
    launch = _launch(resources)
    cutoff = FakeRunPodCutoff(("/usr/bin/true",))
    provider = _provider(tmp_path, fake.handle, cutoff)
    with pytest.raises(SessionError) as refused:
        provider.review_quote(launch.request)
    assert str(refused.value) == f"This machine cannot be quoted: {failed}"
    with pytest.raises(SessionError, match=failed):
        provider.acquire(launch)
    assert not fake.pods and cutoff.launches == []


def _runpod_driver(tmp_path: Path, handle, **clock) -> tuple[SessionDriver, RunPodEnvironment]:
    record = RepoSnapshotRecord(
        commit="a" * 40, dirty=False, content_sha256="b" * 64, source_state_sha256="c" * 64, file_count=0,
    )
    environment = RunPodEnvironment(
        platform=runpod_platform(), workspace=str(tmp_path), bootstrap_python="/usr/bin/python3", uv="/usr/bin/uv",
        uv_version="1.2.3", snapshot=record, feedbax_wheel_sha256="d" * 64, backend="gpu",
    )
    provider = RunPodSessionProvider(
        _provider(tmp_path, handle, FakeRunPodCutoff(("/usr/bin/true",))), environment,
        SealedRepoSnapshot("fixture", tmp_path, tmp_path, record),
    )
    return SessionDriver(tmp_path / "driver", provider, verify_authorization=lambda _: None, **clock), environment


def test_a_machine_runs_to_its_own_end_and_an_expired_approval_opens_nothing(tmp_path):
    resources = runpod_resources()
    fake = FakeRunPod(resources)
    launch = _launch(resources)
    last_moment = launch.model_copy(update={"acquired_at_ms": launch.authorization.expires_at_ms - 1_000})
    _provider(tmp_path, fake.handle, FakeRunPodCutoff(("/usr/bin/true",))).acquire(last_moment)
    # US$0.10 at US$0.75 an hour runs 480 s, past the approval's expiry.
    assert fake.created_pod["fixtureRunningCutoffMs"] == last_moment.acquired_at_ms + 480_000

    unused = FakeRunPod(resources)
    driver, environment = _runpod_driver(tmp_path / "expired", unused.handle, clock_ms=lambda: expiry)
    late = _launch(resources, environment=environment.digest)
    expiry = late.authorization.expires_at_ms
    with pytest.raises(SessionOpeningRejected, match="expired"):
        driver.open(late.request, late.authorization, adoption_token="x" * 32)
    assert unused.requests == [] and driver.records() == ()


def test_no_pod_is_created_with_less_than_its_startup_allowance_left(tmp_path, monkeypatch):
    slow = RunPodResources.model_validate(runpod_resources().model_dump() | {"startup_seconds": 600})
    fake = FakeRunPod(slow)
    launch = _launch(slow)
    provider = _provider(tmp_path, fake.handle, FakeRunPodCutoff(("/usr/bin/true",)))
    with pytest.raises(SessionError, match="runs it for 480 s, less than the 600 s"):
        provider.review_quote(launch.request)
    with pytest.raises(SessionOpeningFailed, match="600 s"):
        provider.acquire(launch)
    assert fake.requests == []

    resources = runpod_resources()
    fake = FakeRunPod(resources)
    launch = _launch(resources)

    def late_secret(request: httpx.Request) -> httpx.Response:
        if (request.method, request.url.path) == ("POST", "/v2/account/secrets"):
            monkeypatch.setattr(runpod_session_provider, "_epoch_ms", lambda: launch.ends_at_ms - 59_000)
        return fake.handle(request)

    with pytest.raises(SessionOpeningFailed, match="60 s"):
        _provider(tmp_path / "late", late_secret, FakeRunPodCutoff(("/usr/bin/true",))).acquire(launch)
    assert set(fake.secrets) == {fake.secret_id} and ("POST", "/v2/pods") not in fake.requests


def test_a_pod_still_waiting_for_ssh_can_be_removed(tmp_path, monkeypatch):
    resources = runpod_resources()
    fake = FakeRunPod(resources)
    provider = _provider(tmp_path, fake.handle, FakeRunPodCutoff(("/usr/bin/true",)))
    venue = provider.acquire(_launch(resources))
    fake.pods[venue.id].update(status="PROVISIONING", ssh={"direct": None})
    monkeypatch.setattr(runpod_session_provider, "_SSH_POLL_SECONDS", 0.05)
    polled = threading.Event()
    failures: list[SessionError] = []

    def wait_for_ssh() -> None:
        try:
            provider.endpoint(venue, opening=True, observe=lambda _venue: polled.set())
        except SessionError as error:
            failures.append(error)

    waiting = threading.Thread(target=wait_for_ssh)
    waiting.start()
    assert polled.wait(HANG_SECONDS)
    provider.remove(venue)
    waiting.join(HANG_SECONDS)
    assert not fake.pods and [str(error) for error in failures] == ["RunPod venue is absent."]


def test_an_opening_whose_boot_secret_was_never_created_closes_owning_nothing(tmp_path):
    resources = runpod_resources()
    fake = FakeRunPod(resources)
    lost = False

    def lose_secret(request: httpx.Request) -> httpx.Response:
        nonlocal lost
        if (request.method, request.url.path) == ("POST", "/v2/account/secrets") and not lost:
            lost = True
            raise httpx.ConnectError("lost before RunPod received it", request=request)
        return fake.handle(request)

    driver, environment = _runpod_driver(tmp_path, lose_secret)
    launch = _launch(resources, environment=environment.digest)
    with pytest.raises(ProviderUnreachable):
        driver.open(launch.request, launch.authorization, adoption_token="x" * 32)
    with pytest.raises(SessionOpeningFailed, match="did not create the boot secret"):
        driver.open(launch.request, launch.authorization, adoption_token="x" * 32)
    record = driver.record(launch.request.id)
    assert record.phase == "closed" and record.close_evidence is not None and record.close_evidence.owned == ()
    assert not fake.secrets and not fake.pods and ("POST", "/v2/pods") not in fake.requests
