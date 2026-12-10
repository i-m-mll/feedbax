"""Independent RunPod transport and response classification tests."""

from __future__ import annotations

import httpx
import pytest

from feedbax.orchestration.runpod import (
    SubprocessRunPodTransport,
    _canonical_runpod_timestamp,
    classify_pod_state,
)


def test_classifies_the_direct_endpoint_and_dead_states() -> None:
    ready = classify_pod_state({
        "status": "RUNNING", "ssh": {"direct": {"username": "root", "host": "203.0.113.10", "port": 2222}},
    })
    assert (ready.status, ready.ip, ready.port) == ("ready", "203.0.113.10", 2222)
    assert classify_pod_state({
        "status": "RUNNING", "ssh": {"direct": {"username": "user", "host": "203.0.113.10", "port": 2222}},
    }).status == "not_ready"
    assert classify_pod_state({"status": "RUNNING", "ssh": {"error": "pod not ready"}}).status == "not_ready"
    assert classify_pod_state({"desiredStatus": "EXITED", "lastStatusChange": "Exited by Runpod"}).status == "dead"


def test_subprocess_transport_detaches_ssh_stdin() -> None:
    transport = SubprocessRunPodTransport(ssh_host="198.51.100.10", ssh_port=2222)

    assert transport._ssh_base(detach_stdin=True)[:2] == ["ssh", "-n"]
    assert transport._ssh_base()[0:2] != ["ssh", "-n"]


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
def test_canonical_runpod_timestamp(raw_timestamp: str | None, canonical: str | None) -> None:
    assert _canonical_runpod_timestamp(raw_timestamp) == canonical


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
