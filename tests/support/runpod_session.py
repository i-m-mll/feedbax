"""Local HTTP fixtures for the RunPod SessionDriver adapter."""

from __future__ import annotations

from base64 import urlsafe_b64encode
from dataclasses import dataclass
from hashlib import sha256
import json
import re
from collections.abc import Callable
from typing import Any

import httpx

from feedbax.orchestration.runpod_session_provider import RunPodCutoffArm, RunPodPlatform, RunPodResources
from feedbax.orchestration.session import ProviderResource, SessionLaunch


def runpod_platform() -> RunPodPlatform:
    return RunPodPlatform(
        image=f"runpod/pytorch@sha256:{'a' * 64}", cuda_version="12.8", min_compute_capability="8.0",
        min_driver_major=570, ephemeral_disk_gb=40,
    )


def runpod_resources() -> RunPodResources:
    return RunPodResources(**dict(runpod_platform()), gpu_id="NVIDIA GeForce RTX 4090", hourly_microusd=750_000)


class FakeRunPodCutoff:
    def __init__(self, terminate_argv: tuple[str, ...]):
        self.command = terminate_argv
        self.launches: list[SessionLaunch] = []

    def arm(self, launch: SessionLaunch) -> RunPodCutoffArm:
        self.launches.append(launch)
        return RunPodCutoffArm(
            create_terms={"fixtureRunningCutoffMs": launch.ends_at_ms}, boot_argv=("/usr/bin/true",),
        )

    def terminate_argv(self, resource: ProviderResource, launch: SessionLaunch) -> tuple[str, ...]:
        assert resource.intent == launch.intent
        return self.command


@dataclass
class EmailAttempt:
    email: str
    key_name: str
    challenge: str
    wrong: int = 0
    open: bool = True
    """False once the attempt expired, issued its key, or locked."""


class FakeSignup:
    """RunPod's email-code routes, as the REST v2 OpenAPI document describes them: ``POST
    /v2/signup/authentication-attempts`` and ``POST …/{id}/verify``, with no API key."""

    code = "246810"
    """The code every attempt emails."""

    def __init__(self) -> None:
        self.attempts: dict[str, EmailAttempt] = {}
        self.sign_in_refused: set[str] = set()
        """Addresses of accounts with SSO, two-factor sign-in or an organization."""
        self.issued: list[str] = []

    def expire(self) -> None:
        for attempt in self.attempts.values():
            attempt.open = False

    @staticmethod
    def _problem(status: int, detail: str) -> httpx.Response:
        return httpx.Response(status, json={"title": "Error", "status": status, "detail": detail},
                              headers={"Content-Type": "application/problem+json"})

    def handle(self, request: httpx.Request) -> httpx.Response:
        assert "Authorization" not in request.headers
        body = json.loads(request.content)
        path = request.url.path
        if path == "/v2/signup/authentication-attempts":
            assert 1 <= len(request.headers["Idempotency-Key"]) <= 128
            assert set(body) == {"email", "keyName", "codeChallenge"}
            assert re.fullmatch(r"[A-Za-z0-9_-]{43}", body["codeChallenge"]) and 1 <= len(body["keyName"]) <= 64
            if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", body["email"]):
                return self._problem(422, "Request validation failed.")
            attempt = f"att_{len(self.attempts)}"
            self.attempts[attempt] = EmailAttempt(body["email"], body["keyName"], body["codeChallenge"])
            return httpx.Response(201, json={
                "attemptId": attempt, "expiresAt": "2099-01-01T00:10:00Z", "resendAfter": "2099-01-01T00:00:30Z",
            })
        attempt_id = path.removeprefix("/v2/signup/authentication-attempts/").removesuffix("/verify")
        assert set(body) == {"code", "codeVerifier"} and re.fullmatch(r"[A-Za-z0-9._~-]{43,128}", body["codeVerifier"])
        attempt = self.attempts.get(attempt_id)
        challenge = urlsafe_b64encode(sha256(body["codeVerifier"].encode()).digest()).rstrip(b"=").decode()
        if attempt is None or not attempt.open or attempt.challenge != challenge:
            return self._problem(404, "authentication attempt not found")
        if not re.fullmatch(r"[0-9]{6}", body["code"]) or body["code"] != self.code:
            attempt.wrong += 1
            attempt.open = attempt.wrong < 5
            return self._problem(422, "invalid verification code")
        if attempt.email in self.sign_in_refused:
            return self._problem(403, "account requires SSO; sign in through the console")
        attempt.open = False
        self.issued.append(f"emailed-key-{len(self.issued)}")
        return httpx.Response(200, json={
            "userId": "user_fixture", "credential": {"id": f"key_{len(self.issued)}", "apiKey": self.issued[-1]},
        }, headers={"Cache-Control": "no-store"})


def _cuda_admits(host: str, minimum: str | None, allowed: list[str] | None) -> bool:
    """RunPod's documented matching: ``minCudaVersion`` compares numerically, ``allowedCudaVersions`` exactly."""
    if minimum is not None:
        return tuple(map(int, host.split("."))) >= tuple(map(int, minimum.split(".")))
    return allowed is None or host in allowed


class FakeRunPod:
    pod_id = "pod-1"
    secret_id = "secret-1"

    def __init__(self, resources: RunPodResources, *, on_delete: Callable[[str], None] | None = None):
        self.resources = resources
        self.on_delete = on_delete
        self.pods: dict[str, dict[str, Any]] = {}
        self.secrets: dict[str, dict[str, Any]] = {}
        self.requests: list[tuple[str, str]] = []
        self.created_pod: dict[str, Any] = {}
        self.quoted_rate = resources.hourly_microusd / 1_000_000
        self.realized_region = "EU-TEST-2"
        self.stock: str | None = "LOW"
        self.host_cuda = resources.cuda_version
        """The CUDA version of the one host that has the GPU type free."""
        self.region_stock = {"US-TEST-1": "HIGH", self.realized_region: "LOW"}
        self.catalog: list[dict[str, Any]] = [
            {"id": resources.gpu_id, "name": "RTX 4090", "memory": 24, "secure": True, "community": True,
             "price": {"secure": self.quoted_rate, "community": 0.31}, "availability": "LOW"},
            {"id": "NVIDIA A40", "name": "A40", "memory": 48, "secure": True, "community": False,
             "price": {"secure": 0.4, "community": 0}, "availability": "HIGH"},
            {"id": "NVIDIA GeForce RTX 3090", "name": "RTX 3090", "memory": 24, "secure": False, "community": True,
             "price": {"secure": 0, "community": 0.22}, "availability": "HIGH"},
        ]
        self.catalog_queries: list[dict[str, str]] = []
        self.email = "owner@example.com"
        self.balance = 42.18
        self.refused: set[str] = set()
        """Paths the key lacks the permission for."""
        self.signup = FakeSignup()

    def handle(self, request: httpx.Request) -> httpx.Response:
        method, path = request.method, request.url.path
        self.requests.append((method, path))
        resources = self.resources
        if request.url.host == "auth.docker.io" and (method, path) == ("GET", "/token"):
            return httpx.Response(200, json={"token": "fixture-docker-token"})
        if request.url.host == "registry-1.docker.io" and method == "HEAD":
            return httpx.Response(200, headers={"Docker-Content-Digest": resources.image.split("@")[1]})
        assert request.url.host == "api.runpod.io", request.url
        if path.startswith("/v2/signup/") and method == "POST":
            return self.signup.handle(request)
        if (method, path) == ("GET", "/v2/catalog/gpus"):
            self.catalog_queries.append(dict(request.url.params))
            return httpx.Response(200, json={"gpus": self.catalog})
        if path in self.refused:
            return httpx.Response(403, json={"title": "Forbidden", "status": 403, "detail": "access denied"})
        if (method, path) == ("GET", "/v2/account"):
            return httpx.Response(200, json={"id": "user_fixture", "email": self.email})
        if (method, path) == ("GET", "/v2/billing/balance"):
            return httpx.Response(200, json={"balanceAmount": self.balance, "billingMode": "PREPAID"})
        if (method, path) == ("GET", f"/v2/catalog/gpus/{resources.gpu_id}"):
            exact = request.url.params.get("cudaVersions")
            if not _cuda_admits(
                self.host_cuda, request.url.params.get("minCudaVersion"), exact.split(",") if exact else None,
            ):
                return httpx.Response(200, json={
                    "id": resources.gpu_id, "price": {"secure": self.quoted_rate}, "availability": "NONE",
                })
            quoted = {
                "id": resources.gpu_id, "price": {"secure": self.quoted_rate},
                "cudaVersions": [{"version": self.host_cuda, "available": True}],
                "dataCenters": [
                    {"id": region, "availability": stock} for region, stock in self.region_stock.items()
                ],
            }
            return httpx.Response(200, json=quoted if self.stock is None else quoted | {"availability": self.stock})
        if path == "/v2/pods":
            if method == "GET":
                return httpx.Response(200, json={
                    "pods": list(self.pods.values()), "pagination": {"hasNextPage": False},
                })
            assert method == "POST" and self.pod_id not in self.pods
            self.created_pod = body = json.loads(request.content)
            if not _cuda_admits(self.host_cuda, body["gpu"].get("minCudaVersion"), body["gpu"].get("allowedCudaVersions")):
                return httpx.Response(500, json={"error": "There are no instances currently available"})
            self.pods[self.pod_id] = {
                "id": self.pod_id, "name": body["name"], "image": body["image"], "cloud": body["cloud"],
                "status": "RUNNING", "disk": body["disk"], "ports": body["ports"],
                "dataCenterId": self.realized_region, "cudaVersion": self.host_cuda,
                "gpu": {"id": body["gpu"]["id"], "count": body["gpu"]["count"]},
                "mounts": {}, "cost": self.quoted_rate, "createdAt": "2026-11-16T00:00:00Z",
                "ssh": {"direct": {"username": "root", "host": "127.0.0.1", "port": 2222}},
            }
            return httpx.Response(201, json={"id": self.pod_id})
        if path == "/v2/account/secrets":
            if method == "GET":
                name = request.url.params.get("name")
                rows = [row for row in self.secrets.values() if name is None or row["name"] == name]
                return httpx.Response(200, json={"secrets": rows})
            assert method == "POST" and self.secret_id not in self.secrets
            body = json.loads(request.content)
            secret = {"id": self.secret_id, "name": body["name"], "description": body["description"]}
            self.secrets[self.secret_id] = secret
            return httpx.Response(201, json=secret)
        if (method, path) == ("GET", "/v2/billing/pods"):
            return httpx.Response(200, json={"records": [], "metadata": {"recordCount": 0}})
        for prefix, rows in (("/v2/pods/", self.pods), ("/v2/account/secrets/", self.secrets)):
            if not path.startswith(prefix):
                continue
            item_id = path.removeprefix(prefix)
            if item_id not in rows:
                return httpx.Response(404)
            if method == "GET":
                return httpx.Response(200, json=rows[item_id])
            assert method == "DELETE"
            del rows[item_id]
            if rows is self.pods and self.on_delete is not None:
                self.on_delete(item_id)
            return httpx.Response(204)
        raise AssertionError(f"Unexpected RunPod fixture request {method} {path}.")


class MemoryCredentials:
    """The launcher's Keychain item, in memory."""

    def __init__(self, secret: str | None = None) -> None:
        self.secret = secret

    def read(self) -> str | None:
        return self.secret

    def write(self, secret: str) -> None:
        self.secret = secret

    def delete(self) -> None:
        self.secret = None
