"""RunPod client, transport, and provider response normalization."""

from __future__ import annotations

import math
import os
import re
import signal
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Protocol

import httpx

from feedbax.contracts.strict_json import strict_json_loads


@dataclass(frozen=True)
class ProviderPodInventoryRecord:
    """Typed provider inventory row retaining both identity and name tag."""

    pod_id: str
    name: str


_SAFE_POD_ID_PATTERN = re.compile(r"^[A-Za-z0-9._-]{1,128}$")


_CHILD_TERMINATION_GRACE_SECONDS = 1.0


_RUNPOD_GO_UTC_PATTERN = re.compile(
    r"^(?P<instant>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}(?:\.\d+)?) \+0000 UTC$"
)


class RunPodDriverError(RuntimeError):
    """Raised when the RunPod driver cannot complete a requested action."""


def _canonical_runpod_timestamp(value: Any) -> str | None:
    """Return a canonical UTC instant for a RunPod client timestamp."""
    if not isinstance(value, str) or not value:
        return None
    match = _RUNPOD_GO_UTC_PATTERN.fullmatch(value)
    candidate = f"{match.group('instant')}+00:00" if match is not None else value
    try:
        parsed = datetime.fromisoformat(candidate.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return None
    return parsed.astimezone(timezone.utc).isoformat()


@dataclass(frozen=True)
class CommandResult:
    """Captured command result from a RunPod transport."""

    returncode: int
    stdout: str = ""
    stderr: str = ""

    def check(self, context: str) -> "CommandResult":
        """Raise a driver error if the command failed."""
        if self.returncode != 0:
            detail = self.stderr.strip() or self.stdout.strip() or f"exit={self.returncode}"
            raise RunPodDriverError(f"{context} failed: {detail}")
        return self


@dataclass(frozen=True)
class RunPodApiReply:
    """A response from the fixed RunPod control-plane origin."""

    status: int
    body: Mapping[str, Any] | None
    media_type: str
    error_text: str = field(default="", repr=False)


class RunPodTransport(Protocol):
    """Transport surface for the RunPod client."""

    def image_exists(self, image: str) -> bool:
        """Return whether the exact declared container manifest exists."""

    def api_request(
        self,
        method: Literal["GET", "POST", "DELETE"],
        path: str,
        *,
        api_key: str | None,
        params: Mapping[str, str | int] | None = None,
        body: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        timeout_seconds: float = 8,
    ) -> RunPodApiReply:
        """Send one request to the RunPod v2 control plane; ``api_key`` is None only for its public routes."""

    def ssh(self, command: str, *, timeout_seconds: float | None = None) -> CommandResult:
        """Run one command over SSH on the pod."""

DOCKER_HUB_REGISTRY = "https://registry-1.docker.io"
IMAGE_MANIFEST_TYPES = (
    "application/vnd.oci.image.manifest.v1+json, application/vnd.oci.image.index.v1+json, "
    "application/vnd.docker.distribution.manifest.v2+json, application/vnd.docker.distribution.manifest.list.v2+json"
)


def docker_hub_pull_token(client: httpx.Client, repository: str) -> str | None:
    """An anonymous Docker Hub token to read ``repository``; raises httpx errors on transport failure."""
    token = client.get(
        "https://auth.docker.io/token",
        params={"service": "registry.docker.io", "scope": f"repository:{repository}:pull"},
    ).raise_for_status().json()
    bearer = token.get("token") if isinstance(token, dict) else None
    return bearer if isinstance(bearer, str) and bearer else None


@dataclass(frozen=True)
class SubprocessRunPodTransport:
    """Subprocess-backed RunPod transport."""

    ssh_host: str | None = None
    ssh_port: int | None = None
    ssh_key_path: Path | str = Path("~/.runpod/ssh/RunPod-Key-Go")
    ssh_user: str = "root"
    strict_ssh_host_key: bool = False
    ssh_known_hosts_path: str | None = None
    ssh_boot_public_key: str | None = None
    http_transport: httpx.BaseTransport | None = field(default=None, repr=False)
    ssh_executable: str = "ssh"

    def api_request(
        self,
        method: Literal["GET", "POST", "DELETE"],
        path: str,
        *,
        api_key: str | None,
        params: Mapping[str, str | int] | None = None,
        body: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        timeout_seconds: float = 8,
    ) -> RunPodApiReply:
        if not path.startswith("/v2/") or api_key == "" or not 0 < timeout_seconds <= 60:
            raise RunPodDriverError("invalid RunPod API request configuration")
        sent = {"Accept": "application/json", **(headers or {})}
        if api_key is not None:
            sent["Authorization"] = f"Bearer {api_key}"
        try:
            with httpx.Client(
                base_url="https://api.runpod.io",
                timeout=timeout_seconds,
                trust_env=False,
                transport=self.http_transport,
            ) as client, client.stream(
                method,
                path,
                headers=sent,
                params=params,
                json=body,
            ) as response:
                media_type = response.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
                size_limit = 8192 if response.is_error else 4 * 1024 * 1024
                payload = bytearray()
                oversized = False
                for chunk in response.iter_bytes(chunk_size=8192):
                    remaining = size_limit - len(payload)
                    payload.extend(chunk[:remaining])
                    if len(chunk) > remaining:
                        oversized = True
                        break
                try:
                    decoded = strict_json_loads(bytes(payload)) if payload and not oversized else None
                except (ValueError, RecursionError):
                    decoded = None
                return RunPodApiReply(
                    response.status_code,
                    decoded if isinstance(decoded, Mapping) else None,
                    media_type,
                    error_text=payload.decode("utf-8", errors="replace") if response.is_error else "",
                )
        except httpx.HTTPError:
            raise RunPodDriverError("RunPod v2 transport failed") from None

    def image_exists(self, image: str) -> bool:
        match = re.fullmatch(
            r"(?:docker\.io/)?([a-z0-9][a-z0-9_.-]*/[a-z0-9][a-z0-9_.-]*)"
            r"(?::[A-Za-z0-9_.-]+)?@(sha256:[0-9a-f]{64})",
            image,
        )
        if not match:
            return False
        repository, digest = match.groups()
        try:
            with httpx.Client(timeout=10, trust_env=False, transport=self.http_transport) as client:
                bearer = docker_hub_pull_token(client, repository)
                if bearer is None:
                    return False
                manifest = client.head(
                    f"{DOCKER_HUB_REGISTRY}/v2/{repository}/manifests/{digest}",
                    headers={"Authorization": f"Bearer {bearer}", "Accept": IMAGE_MANIFEST_TYPES},
                )
                return manifest.status_code == 200 and manifest.headers.get(
                    "Docker-Content-Digest"
                ) == digest
        except (httpx.HTTPError, ValueError):
            return False

    def ssh(self, command: str, *, timeout_seconds: float | None = None) -> CommandResult:
        host = self._require_host()
        args = self._ssh_base(detach_stdin=True)
        if timeout_seconds is not None:
            args.extend(["-o", f"ConnectTimeout={max(1, math.ceil(timeout_seconds))}"])
        return _run_command([*args, host, command], timeout_seconds=timeout_seconds)

    def _require_host(self) -> str:
        if not self.ssh_host or self.ssh_port is None:
            raise RunPodDriverError("ssh host and port are required")
        return f"{self.ssh_user}@{self.ssh_host}"

    def pinned_ssh_argv(self) -> tuple[str, ...]:
        """Forward stdio to a pinned host and bound the time to detect a dead connection."""
        if not self.strict_ssh_host_key or not self.ssh_boot_public_key:
            raise RunPodDriverError("Session SSH requires an exact boot host pin")
        return (*self._ssh_base(), "-T", "-o", "ServerAliveInterval=5", "-o", "ServerAliveCountMax=2")

    def _ssh_base(self, *, detach_stdin: bool = False) -> list[str]:
        key = str(Path(self.ssh_key_path).expanduser())
        if self.ssh_port is None:
            raise RunPodDriverError("ssh port is required")
        args = [self.ssh_executable]
        if detach_stdin:
            args.append("-n")
        args.extend(["-i", key, "-p", str(self.ssh_port)])
        if self.strict_ssh_host_key:
            args.extend(["-o", "StrictHostKeyChecking=yes", "-o", "BatchMode=yes"])
            if self.ssh_known_hosts_path is not None:
                args.extend([
                    "-F", "/dev/null", "-o", "IdentitiesOnly=yes",
                    "-o", "GlobalKnownHostsFile=/dev/null",
                    "-o", f'UserKnownHostsFile="{self.ssh_known_hosts_path}"',
                ])
            if self.ssh_boot_public_key is not None:
                self._write_boot_host_pin()
                args.extend(["-o", "HostKeyAlgorithms=ssh-ed25519", "-o", "UpdateHostKeys=no"])
        else:
            args.extend(["-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null"])
        return args

    def _write_boot_host_pin(self) -> None:
        host, port, public = self.ssh_host, self.ssh_port, self.ssh_boot_public_key
        if (
            not host or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.:-]*", host)
            or port is None or not 1 <= port <= 65535
            or not public or not re.fullmatch(r"ssh-ed25519 [A-Za-z0-9+/]+={0,2}", public)
            or self.ssh_known_hosts_path is None
            or not re.fullmatch(r"/[A-Za-z0-9/_. -]+", self.ssh_known_hosts_path)
        ):
            raise RunPodDriverError("missing or invalid boot SSH host pin")
        endpoint = host if port == 22 else f"[{host}]:{port}"
        path = Path(self.ssh_known_hosts_path)
        with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as stream:
            temporary = Path(stream.name)
            try:
                stream.write(f"{endpoint} {public}\n")
                stream.flush()
                os.replace(temporary, path)
            finally:
                temporary.unlink(missing_ok=True)


RUNPOD_DEAD_STATUSES = frozenset({"EXITED", "TERMINATED", "FAILED", "ERROR"})
"""Pod statuses after which the pod runs nothing again."""


@dataclass(frozen=True)
class PodStateClassification:
    """A RunPod pod's state, with its direct SSH endpoint once it publishes one."""

    status: Literal["ready", "not_ready", "dead", "unknown"]
    ip: str | None = None
    port: int | None = None
    reason: str | None = None


def classify_pod_state(pod: Mapping[str, Any] | None) -> PodStateClassification:
    """Classify a RunPod pod object as ready, not-ready, dead, or unknown."""
    if not isinstance(pod, Mapping):
        return PodStateClassification("unknown")
    statuses = {str(pod.get(key) or "").upper() for key in ("desiredStatus", "status")}
    ssh = pod.get("ssh") if isinstance(pod.get("ssh"), Mapping) else {}
    ssh_status = str(ssh.get("status") or "").upper() if isinstance(ssh, Mapping) else ""
    if statuses & RUNPOD_DEAD_STATUSES:
        reason = str(pod.get("lastStatusChange") or ssh.get("error") or "exited")
        return PodStateClassification("dead", reason=_safe_reason(reason))
    if ssh_status in RUNPOD_DEAD_STATUSES:
        return PodStateClassification("dead", reason=f"ssh_{ssh_status.lower()}")
    direct = ssh.get("direct") if isinstance(ssh, Mapping) else None
    if isinstance(direct, Mapping) and direct.get("username") == "root":
        host, port = direct.get("host"), direct.get("port")
        if (
            isinstance(host, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.:-]*", host)
            and type(port) is int and 1 <= port <= 65535
        ):
            return PodStateClassification("ready", host, port)
    return PodStateClassification("not_ready")


def _run_command(args: Sequence[str], *, timeout_seconds: float | None = None) -> CommandResult:
    try:
        process = subprocess.Popen(
            args,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
    except OSError as exc:
        return CommandResult(127, "", str(exc))
    try:
        stdout, stderr = process.communicate(timeout=timeout_seconds)
    except subprocess.TimeoutExpired:
        stdout, _stderr = _terminate_process_group(process)
        return CommandResult(124, stdout, f"timed out after {timeout_seconds:g}s")
    except BaseException:
        _terminate_process_group(process)
        raise
    return CommandResult(process.returncode, stdout, stderr)


def _terminate_process_group(process: subprocess.Popen[str]) -> tuple[str, str]:
    """Boundedly terminate one supervised child process group and drain output."""
    if process.poll() is None:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    try:
        return process.communicate(timeout=_CHILD_TERMINATION_GRACE_SECONDS)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        return process.communicate(timeout=_CHILD_TERMINATION_GRACE_SECONDS)


def _decode_runpod_pod_inventory(pods: list[object]) -> tuple[ProviderPodInventoryRecord, ...]:
    records: list[ProviderPodInventoryRecord] = []
    for pod in pods:
        if not isinstance(pod, Mapping):
            raise TypeError("RunPod inventory entries must be objects")
        candidates = [pod.get("id"), pod.get("podId")]
        nested = pod.get("pod")
        if isinstance(nested, Mapping):
            candidates.append(nested.get("id"))
        identities = {value for value in candidates if isinstance(value, str) and value}
        if len(identities) != 1:
            raise ValueError("RunPod inventory entry has ambiguous pod identity")
        pod_id = identities.pop()
        if _SAFE_POD_ID_PATTERN.fullmatch(pod_id) is None:
            raise ValueError("RunPod inventory entry has unsafe pod identity")
        names = [pod.get("name"), pod.get("podName")]
        if isinstance(nested, Mapping):
            names.append(nested.get("name"))
        pod_names = {value for value in names if isinstance(value, str) and value}
        if len(pod_names) != 1:
            raise ValueError("RunPod inventory entry has ambiguous or missing pod name")
        records.append(ProviderPodInventoryRecord(pod_id=pod_id, name=pod_names.pop()))
    pod_ids = [record.pod_id for record in records]
    if len(pod_ids) != len(set(pod_ids)):
        raise ValueError("RunPod inventory contains duplicate pod identities")
    return tuple(sorted(records, key=lambda record: record.pod_id))


def _safe_reason(reason: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "_.:/=@,+-" else "_" for ch in reason).rstrip("_")
