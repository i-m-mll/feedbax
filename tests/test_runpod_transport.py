"""Independent RunPod transport and response classification tests."""

from __future__ import annotations

import httpx
import pytest

from feedbax.orchestration.runpod import (
    SubprocessRunPodTransport,
    classify_pod_state,
    endpoint_classification,
    project_runpod_provision_facts,
)


def test_classifies_secure_endpoint_shapes_and_dead_states() -> None:
    ready = {
        "desiredStatus": "RUNNING",
        "ssh": {"ip": "203.0.113.10", "port": 2222, "ssh_command": "ssh root@203.0.113.10 -p 2222"},
    }
    assert classify_pod_state(ready).status == "ready"
    assert endpoint_classification(ready).kind == "ssh_command"

    command_only = {"ssh": {"ssh_command": "ssh -i key -p 39125 root@213.1.2.3"}}
    endpoint = endpoint_classification(command_only)
    assert endpoint.kind == "ssh_command"
    assert endpoint.ip == "213.1.2.3"
    assert endpoint.port == 39125

    assert (
        classify_pod_state(
            {"desiredStatus": "EXITED", "lastStatusChange": "Exited by Runpod"}
        ).status
        == "dead"
    )


def test_subprocess_transport_detaches_ssh_stdin() -> None:
    transport = SubprocessRunPodTransport(ssh_host="198.51.100.10", ssh_port=2222)

    assert transport._ssh_base(detach_stdin=True)[:2] == ["ssh", "-n"]
    assert transport._ssh_base()[0:2] != ["ssh", "-n"]
    assert (
        classify_pod_state({"desiredStatus": "RUNNING", "ssh": {"error": "pod not ready"}}).status
        == "not_ready"
    )


def test_projects_provision_facts_from_existing_pod_response() -> None:
    facts = project_runpod_provision_facts(
        {
            "dataCenter": {"id": "CA-MTL-1"},
            "machine": {"costPerHr": "0.74"},
            "template": {"imageName": "runpod/pytorch@sha256:" + "a" * 64},
            "createdAt": "2026-07-19 18:05:00.898 +0000 UTC",
        }
    )

    assert facts == {
        "provider": "runpod",
        "region": "CA-MTL-1",
        "immutable_image_id": "runpod/pytorch@sha256:" + "a" * 64,
        "hourly_rate": 0.74,
        "hourly_rate_raw": "0.74",
        "billing_started_at": "2026-07-19T18:05:00.898000+00:00",
        "billing_started_at_raw": "2026-07-19 18:05:00.898 +0000 UTC",
        "currency": "USD",
        "provider_observation_basis": "runpodctl pod get response",
    }


@pytest.mark.parametrize("raw_rate", ["invalid", "nan", "inf"])
def test_projects_raw_malformed_or_non_finite_provision_rate(raw_rate: str) -> None:
    facts = project_runpod_provision_facts(
        {
            "imageName": "runpod/pytorch@sha256:" + "b" * 64,
            "costPerHr": raw_rate,
        }
    )

    assert facts["hourly_rate_raw"] == raw_rate
    assert facts["hourly_rate"] is None
    assert facts["immutable_image_id"] == "runpod/pytorch@sha256:" + "b" * 64


@pytest.mark.parametrize(
    ("raw_timestamp", "canonical"),
    [
        ("2026-07-19T18:05:00.898Z", "2026-07-19T18:05:00.898000+00:00"),
        ("2026-07-19T14:05:00.898-04:00", "2026-07-19T18:05:00.898000+00:00"),
        ("2026-07-19 18:05:00 +0000 UTC", "2026-07-19T18:05:00+00:00"),
        ("2026-07-19 18:05:00.898 +0000 UTC", "2026-07-19T18:05:00.898000+00:00"),
        ("2026-07-19 18:05:00.898 UTC", None),
        ("not-a-timestamp", None),
        (None, None),
    ],
)
def test_projects_canonical_and_raw_runpod_billing_timestamp(
    raw_timestamp: str | None,
    canonical: str | None,
) -> None:
    facts = project_runpod_provision_facts({"createdAt": raw_timestamp})

    assert facts["billing_started_at"] == canonical
    assert facts["billing_started_at_raw"] == raw_timestamp


@pytest.mark.parametrize("digest_matches", [True, False])
def test_image_probe_verifies_the_immutable_manifest(digest_matches: bool) -> None:
    digest = "sha256:" + "a" * 64
    requests = []

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.host == "auth.docker.io":
            assert request.method == "GET"
            assert request.url.params["scope"] == "repository:runpod/base:pull"
            return httpx.Response(200, json={"token": "public-read-token"})
        assert request.method == "HEAD"
        assert request.url.host == "registry-1.docker.io"
        assert request.url.path == f"/v2/runpod/base/manifests/{digest}"
        assert request.headers["Authorization"] == "Bearer public-read-token"
        return httpx.Response(
            200, headers={"Docker-Content-Digest": digest if digest_matches else "other"}
        )

    transport = SubprocessRunPodTransport(http_transport=httpx.MockTransport(handle))
    assert not transport.image_exists("runpod/base:latest")
    assert not requests
    assert transport.image_exists(f"runpod/base@{digest}") is digest_matches
    assert len(requests) == 2


def test_provision_projection_does_not_invent_declared_image() -> None:
    facts = project_runpod_provision_facts({"costPerHr": 0.5})

    assert facts["immutable_image_id"] is None
