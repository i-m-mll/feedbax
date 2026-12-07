"""RunPod acquisition and teardown for the ordinary SessionDriver."""

from __future__ import annotations

import base64
import fcntl
import hashlib
import json
import re
import tempfile
import time
import unicodedata
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from decimal import ROUND_CEILING, Decimal
from pathlib import Path
from typing import Annotated, Literal, Protocol, TypeGuard
from urllib.parse import quote
from uuid import UUID

from pydantic import Field, SecretStr, TypeAdapter

from feedbax.contracts.execution_target import VenueObservation
from feedbax.contracts.jobs import GPU_COMPUTE_SLOTS, ComputeSlots, RunPodMachineOffer
from feedbax.contracts.strict_json import strict_validate_json
from feedbax.host.io import private_directory, sync_directory, write_json
from feedbax.host.protocol import JsonObject
from feedbax.orchestration.runpod import (
    RUNPOD_DEAD_STATUSES,
    RunPodApiReply,
    RunPodDriverError,
    RunPodTransport,
    SubprocessRunPodTransport,
    _canonical_runpod_timestamp,
    _decode_runpod_pod_inventory,
    _run_command,
    classify_pod_state,
    project_runpod_provision_facts,
)
from feedbax.orchestration.session import (
    Nonempty, Positive, ProviderBill, ProviderMachineObservation, ProviderResource, ProviderUnreachable, SessionError,
    SessionLaunch, SessionModel, SessionOpeningFailed, SessionOpeningUnconfirmed, SessionRequest, running_ms,
)


_INTENT = re.compile(r"feedbax-session-[0-9a-f]{64}")
_RESOURCE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_PODS = "/v2/pods"
_SECRETS = "/v2/account/secrets"
_POD_BILLING = "/v2/billing/pods"
_CREATE_REJECTIONS = frozenset({400, 401, 402, 403, 404, 409, 413, 422, 429})
_AVAILABLE_STOCK = ("LOW", "MEDIUM", "HIGH")
_BOOT_KEY = "FEEDBAX_BOOT_SSH_KEY"
_BOOT_COMMAND = """set +x
set -euo pipefail
umask 077
key="${FEEDBAX_BOOT_SSH_KEY:-}"
unset FEEDBAX_BOOT_SSH_KEY LD_LIBRARY_PATH
"${@:6}"
unset RUNPOD_API_KEY
printf '%s\n' 'RunPod venue cutoff guard armed.' >&2
hold_for_guard() {
    printf '%s\n' 'RunPod SSH key setup failed; the active cutoff guard is still running.' >&2
    if [[ -n "${temporary:-}" ]]; then rm -f -- "$temporary"; fi
    exec /bin/sleep infinity
}
trap hold_for_guard ERR
test -n "$key"
temporary=$(mktemp "$2/.feedbax-host.XXXXXX")
trap 'rm -f -- "$temporary"' EXIT
printf '%s' "$key" | base64 -d >"$temporary"
unset key
derived=$(ssh-keygen -y -f "$temporary")
read -r algorithm blob _ <<<"$derived"
public="$algorithm $blob"
test "$public" = "$1"
mv -f -- "$temporary" "$2/ssh_host_ed25519_key"
printf '%s\n' "$public" >"$2/ssh_host_ed25519_key.pub"
mkdir -p -- "$4"
printf '%s\n' "$3" >>"$4/authorized_keys"
chmod 600 "$4/authorized_keys"
trap - EXIT ERR
printf '%s\n' 'RunPod pinned SSH host key installed.' >&2
# The image's start.sh starts sshd only when PUBLIC_KEY is set; an account may register none.
export PUBLIC_KEY="${PUBLIC_KEY:-$3}"
exec "$5"
"""
_SSH_NOT_READY = (
    "connection refused", "connection timed out", "connection reset", "no route to host",
    "operation timed out", "connection closed", "network is unreachable",
)
_SSH_POLL_SECONDS = 2
_GPU_PROBE = "nvidia-smi --query-gpu=name,driver_version,compute_cap,uuid --format=csv,noheader"


def _venue_observation(pod: Mapping[str, object], ssh: Literal["unpublished", "published"]) -> VenueObservation:
    status, started = pod.get("status"), _canonical_runpod_timestamp(pod.get("startedAt"))
    return VenueObservation(
        status=status if isinstance(status, str) and status else "unreported", ssh=ssh,
        started_at_ms=round(datetime.fromisoformat(started).timestamp() * 1000) if started is not None else None,
    )


class _ControlPlaneUnavailable(ProviderUnreachable):
    """A bounded RunPod REST request failed in transport."""


type MajorMinor = Annotated[str, Field(pattern=r"^[0-9]+\.[0-9]+$")]


def _version(value: str) -> tuple[int, ...]:
    return tuple(int(part) for part in value.split("."))


def _cuda_at_least(value: object, minimum: str) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9]+\.[0-9]+", value) is not None and (
        _version(value) >= _version(minimum)
    )


class RunPodPlatform(SessionModel):
    """What a release runs on: its image by digest and the oldest CUDA version, driver and GPU it supports.

    ``cuda_version`` is a minimum: a host on a newer CUDA version runs the release's older CUDA runtime.
    """

    image: Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._:/-]*@sha256:[0-9a-f]{64}$")]
    cuda_version: MajorMinor
    min_compute_capability: MajorMinor
    min_driver_major: Positive
    ephemeral_disk_gb: Positive
    startup_seconds: Annotated[int, Field(gt=0, le=900, strict=True)] = 60
    """How long a new pod may take from creation to answering SSH; no pod is created with less time left."""


class RunPodResources(RunPodPlatform):
    """Exact single-device boot configuration and all-in hourly bound."""

    gpu_id: Nonempty
    hourly_microusd: Positive
    compute_slots: ComputeSlots = Field(
        default=GPU_COMPUTE_SLOTS, exclude_if=lambda value: value == GPU_COMPUTE_SLOTS,
    )
    """How many compute jobs the venue Host runs at once."""


class RunPodCutoffArm(SessionModel):
    create_terms: JsonObject
    boot_argv: Annotated[tuple[Nonempty, ...], Field(min_length=1)]


class RunPodRunningCutoff(Protocol):
    """Bind the running session deadline before submitting pod creation.

    The capability covers the interval before authenticated SSH is available.
    Its image-local boot command arms the active guard and returns before sshd
    starts. Both its boot and termination commands act only on the owned pod.
    Neither saved command nor create terms may contain credentials. Repeated
    calls for one intent must preserve its original cutoff.
    """

    def arm(self, launch: SessionLaunch) -> RunPodCutoffArm: ...

    def terminate_argv(self, resource: ProviderResource, launch: SessionLaunch) -> tuple[str, ...]: ...


@dataclass(frozen=True)
class RunPodEndpoint:
    host: str
    ssh_argv: tuple[str, ...]
    placement: JsonObject
    opening_deadline: float | None = None


class _Intent(SessionModel):
    launch: SessionLaunch
    public_key: Annotated[str, Field(pattern=r"^ssh-ed25519 [A-Za-z0-9+/]+={0,2}$")]
    cutoff: RunPodCutoffArm
    opening_aborted: bool = False
    quote: JsonObject | None = Field(default=None, exclude_if=lambda value: value is None)


class _CreateRejection(SessionModel):
    call: Literal["boot-secret", "pod"]
    status: int
    title: str
    detail: str
    errors: tuple[str, ...]

    def opening_failure(self) -> SessionOpeningFailed:
        action = " creating the boot secret" if self.call == "boot-secret" else ""
        summary = f"RunPod HTTP {self.status}{action}: {self.detail or self.title or 'Request rejected'}"
        return SessionOpeningFailed("\n".join((summary, *self.errors)))


def _create_rejection(
    reply: RunPodApiReply, call: Literal["boot-secret", "pod"], *secrets: str,
) -> _CreateRejection | None:
    if reply.status not in _CREATE_REJECTIONS:
        return None

    def scrub(value: str) -> str:
        for secret in secrets:
            if secret:
                for spelling in (secret, quote(secret, safe=""), json.dumps(secret)[1:-1]):
                    value = value.replace(spelling, "[redacted]")
        return "".join(" " if unicodedata.category(char).startswith("C") else char for char in value)[:500].strip()

    problem = reply.body or {}
    title, detail, errors = problem.get("title"), problem.get("detail"), problem.get("errors", [])
    if (
        reply.media_type != "application/problem+json"
        or type(problem.get("status")) is not int or problem["status"] != reply.status
        or not isinstance(title, str) or not isinstance(detail, str) or "id" in problem
        or not isinstance(errors, list) or any(not isinstance(error, str) for error in errors)
    ):
        return _CreateRejection(
            call=call, status=reply.status, title="", detail=scrub(reply.error_text), errors=(),
        )
    return _CreateRejection(
        call=call, status=reply.status, title=scrub(title), detail=scrub(detail),
        errors=tuple(line for error in errors[:8] if (line := scrub(error))),
    )


class _SecretRequested(_Intent):
    state: Literal["secret-requested"] = "secret-requested"
    secret_id: Nonempty | None = None
    rejection: _CreateRejection | None = Field(default=None, exclude_if=lambda value: value is None)


class _PodRequested(_Intent):
    state: Literal["pod-requested"] = "pod-requested"
    secret_id: Nonempty
    pod_id: str | None = None
    startup_deadline_ms: Positive | None = None
    boot_verified_at_ms: Positive | None = None
    completion_requested: bool | None = None


_Journal = TypeAdapter(Annotated[_SecretRequested | _PodRequested, Field(discriminator="state")])


def _absolute_command(argv: tuple[str, ...]) -> tuple[str, ...]:
    if not argv or not argv[0].startswith("/") or any("\0" in part for part in argv):
        raise SessionError("RunPod cutoff requires an absolute venue executable.")
    return argv


def _secret_metadata(intent: str) -> dict[str, str]:
    return {
        "name": f"feedbax-host-{hashlib.sha256(intent.encode()).hexdigest()}",
        "description": f"Feedbax acquisition {intent}",
    }


def _identity(value: object) -> str:
    if not isinstance(value, str) or not _RESOURCE_ID.fullmatch(value):
        raise SessionError("RunPod returned an invalid resource identity.")
    return value


def _secret_resource(body: Mapping[str, object]) -> ProviderResource:
    description = body.get("description")
    intent = description.removeprefix("Feedbax acquisition ") if isinstance(description, str) else ""
    owned = bool(_INTENT.fullmatch(intent)) and all(
        body.get(key) == value for key, value in _secret_metadata(intent).items()
    )
    return ProviderResource(id=_identity(body.get("id")), intent=intent if owned else None, kind="secret")


def _generate_ed25519(key: Path, purpose: str) -> str:
    result = _run_command(
        ["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "", "-f", str(key)],
        timeout_seconds=5,
    )
    if result.returncode:
        raise SessionError(f"Could not generate {purpose}.")
    return " ".join(key.with_suffix(".pub").read_text(encoding="ascii").split()[:2])


def _fresh_boot_host_key() -> tuple[str, str]:
    with tempfile.TemporaryDirectory(prefix="feedbax-ssh-key-") as directory:
        key = Path(directory) / "host"
        public = _generate_ed25519(key, "an ephemeral RunPod host key")
        return base64.b64encode(key.read_bytes()).decode("ascii"), public


@dataclass(frozen=True)
class SshIdentity:
    """Feedbax's own client key, installed into each pod by its boot command."""

    private_key: Path
    public_key: str

    @classmethod
    def ensure(cls, directory: Path) -> SshIdentity:
        """Read the identity kept in ``directory``, generating it on first need."""
        directory = private_directory(directory)
        key = directory / "id_ed25519"
        if not key.is_file():
            with tempfile.TemporaryDirectory(prefix=".generating-", dir=directory) as scratch:
                fresh = Path(scratch) / key.name
                _generate_ed25519(fresh, "the Feedbax SSH identity")
                fresh.with_suffix(".pub").replace(key.with_suffix(".pub"))
                fresh.replace(key)
            sync_directory(directory)
        public = " ".join(key.with_suffix(".pub").read_text(encoding="ascii").split()[:2])
        return cls(key, public)


def _rate_within_cap(rate: object, cap_microusd: int) -> TypeGuard[int | float]:
    if type(rate) not in (int, float):
        return False
    value = Decimal(str(rate))
    return value.is_finite() and 0 < value * 1_000_000 <= cap_microusd


def _epoch_ms() -> int:
    return time.time_ns() // 1_000_000


def _microusd(rate: object) -> int | None:
    if type(rate) not in (int, float):
        return None
    value = Decimal(str(rate))
    if not value.is_finite() or value <= 0:
        return None
    return int((value * 1_000_000).to_integral_value(rounding=ROUND_CEILING))


def _catalog_offer(row: object) -> RunPodMachineOffer | None:
    if not isinstance(row, Mapping) or row.get("secure") is not True:
        return None
    price = row.get("price")
    hourly = _microusd(price.get("secure")) if isinstance(price, Mapping) else None
    gpu_id, name, memory, stock = row.get("id"), row.get("name"), row.get("memory"), row.get("availability")
    if not (
        hourly is not None and isinstance(gpu_id, str) and gpu_id and isinstance(name, str) and name
        and type(memory) is int and memory > 0 and stock in (None, "NONE", *_AVAILABLE_STOCK)
    ):
        return None
    return RunPodMachineOffer(
        gpu=gpu_id, name=name, memory_gb=memory, hourly_microusd=hourly,
        stock="unreported" if stock is None else stock.lower(),
    )


class RunPodAcquisition:
    target = "runpod"

    def __init__(
        self, root: Path, transport: RunPodTransport, *, api_key: str, identity: SshIdentity,
        running_cutoff: RunPodRunningCutoff | None = None, ssh_executable: str = "ssh",
    ) -> None:
        self.root = private_directory(root.resolve())
        sync_directory(self.root.parent)
        self.transport = transport
        self._api_key = SecretStr(api_key)
        self._identity = identity
        self._running_cutoff = running_cutoff
        self._ssh_executable = ssh_executable

    @property
    def enforces_cutoff(self) -> bool:
        return self._running_cutoff is not None

    @property
    def running_cutoff(self) -> RunPodRunningCutoff | None:
        return self._running_cutoff

    def terminate_argv(self, resource: ProviderResource, launch: SessionLaunch) -> tuple[str, ...]:
        if self._running_cutoff is None or resource.kind != "venue" or resource.intent != launch.intent:
            raise SessionError("RunPod termination requires the owned pod and scoped cutoff capability.")
        _identity(resource.id)
        return _absolute_command(self._running_cutoff.terminate_argv(resource, launch))

    def hourly_microusd(self, request: SessionRequest) -> int:
        return RunPodResources.model_validate(request.resources).hourly_microusd

    def catalog(self, min_cuda_version: str) -> tuple[RunPodMachineOffer, ...]:
        """The GPU types a single-GPU Secure Cloud pod can be created with on ``min_cuda_version`` or newer, cheapest first."""
        reply = self._api("GET", "/v2/catalog/gpus", params={
            "include": "AVAILABILITY", "product": "POD", "cloud": "SECURE", "minCudaVersion": min_cuda_version,
        })
        if reply.status in (401, 403, 408, 429) or reply.status >= 500:
            raise ProviderUnreachable(f"RunPod could not list its GPU types (HTTP {reply.status}).")
        rows = (reply.body or {}).get("gpus")
        if reply.status != 200 or not isinstance(rows, list):
            raise SessionError("RunPod did not list its GPU types.")
        offers = (_catalog_offer(row) for row in rows)
        return tuple(sorted((offer for offer in offers if offer is not None), key=lambda offer: (offer.hourly_microusd, offer.name)))

    def review_quote(self, request: SessionRequest) -> JsonObject:
        """Fetch exact GPU compute pricing without creating provider resources."""
        if request.target != self.target:
            raise SessionError("RunPod quote requires a RunPod session request.")
        config = RunPodResources.model_validate(request.resources)
        seconds = running_ms(request.maximum_microusd, config.hourly_microusd) // 1000
        if seconds < config.startup_seconds:
            raise SessionError(
                f"This machine cannot be quoted: its maximum runs it for {seconds} s,"
                f" less than the {config.startup_seconds} s it may take to open.",
            )
        return self._verify_quote(config, timeout_seconds=8)

    def _api(
        self, method: Literal["GET", "POST", "DELETE"], path: str, *,
        params: Mapping[str, str | int] | None = None, body: Mapping[str, object] | None = None,
        timeout_seconds: float = 8,
    ) -> RunPodApiReply:
        try:
            return self.transport.api_request(
                method, path, api_key=self._api_key.get_secret_value(), params=params,
                body=body, timeout_seconds=timeout_seconds,
            )
        except (OSError, RunPodDriverError):
            raise _ControlPlaneUnavailable("RunPod control-plane transport failed.") from None

    def _pages(self, path: str, key: str, *, paginated: bool) -> Iterator[object]:
        params: dict[str, str | int] = {"limit": 100} if paginated else {}
        seen: set[str] = set()
        deadline = time.monotonic() + 15
        for _ in range(5):
            reply = self._api("GET", path, params=params, timeout_seconds=self._remaining(deadline))
            body = reply.body or {}
            page, pagination = body.get(key), body.get("pagination")
            if reply.status != 200 or not isinstance(page, list):
                raise SessionError(f"RunPod did not return a complete {key} inventory.")
            yield from page
            if pagination is None and not paginated:
                return
            if isinstance(pagination, Mapping):
                if pagination.get("hasNextPage") is False:
                    return
                cursor = pagination.get("nextCursor")
                if pagination.get("hasNextPage") is True and isinstance(cursor, str) and cursor and cursor not in seen:
                    seen.add(cursor)
                    params["cursor"] = cursor
                    continue
            raise SessionError(f"RunPod returned an invalid {key} inventory cursor.")
        raise SessionError(f"RunPod {key} inventory exceeded five pages.")

    def _venues(self) -> tuple[ProviderResource, ...]:
        try:
            pods = _decode_runpod_pod_inventory(list(self._pages(_PODS, "pods", paginated=True)))
        except (ValueError, TypeError):
            raise SessionError("RunPod pod inventory contains invalid entries.") from None
        return tuple(ProviderResource(
            id=_identity(row.pod_id), intent=row.name if _INTENT.fullmatch(row.name) else None, kind="venue",
        ) for row in pods)

    def inventory(self) -> tuple[ProviderResource, ...]:
        pods = self._venues()
        rows = list(self._pages(_SECRETS, "secrets", paginated=False))
        if any(not isinstance(row, Mapping) for row in rows):
            raise SessionError("RunPod secret inventory contains invalid entries.")
        secrets = tuple(_secret_resource(row) for row in rows if isinstance(row, Mapping))
        if len({item.id for item in secrets}) != len(secrets):
            raise SessionError("RunPod secret inventory repeats a resource identity.")
        return (*pods, *secrets)

    def _journal_path(self, intent: str) -> Path:
        if not _INTENT.fullmatch(intent):
            raise SessionError("RunPod resource has an invalid acquisition intent.")
        return self.root / f"{intent}.json"

    @contextmanager
    def _exclusive(self, intent: str) -> Iterator[Path]:
        path = self._journal_path(intent)
        deadline = time.monotonic() + 8
        with path.with_suffix(".lock").open("ab") as lock:
            while True:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    time.sleep(min(0.05, self._remaining(deadline)))
            yield path

    def _secret(self, intent: str, *, timeout_seconds: float = 8) -> ProviderResource | None:
        """The intent's boot secret, or None when RunPod lists none, so it was never created."""
        reply = self._api("GET", _SECRETS, params={"name": _secret_metadata(intent)["name"]},
                          timeout_seconds=timeout_seconds)
        rows = (reply.body or {}).get("secrets")
        if reply.status == 200 and rows == []:
            return None
        if reply.status != 200 or not isinstance(rows, list) or len(rows) != 1 or not isinstance(rows[0], Mapping):
            raise SessionError("RunPod boot secret creation remains unresolved for this intent.")
        resource = _secret_resource(rows[0])
        if resource.intent != intent:
            raise SessionError("RunPod boot secret does not match the acquisition intent.")
        return resource

    @staticmethod
    def _cutoff_remaining(launch: SessionLaunch) -> float:
        seconds = (launch.ends_at_ms - _epoch_ms()) / 1000
        if seconds <= 0:
            raise SessionOpeningFailed("RunPod acquisition exhausted the authorized cutoff.")
        return seconds

    @classmethod
    def _before_cutoff(cls, launch: SessionLaunch) -> float:
        return min(8, cls._cutoff_remaining(launch))

    @staticmethod
    def _check_startup_allowance(launch: SessionLaunch, config: RunPodResources) -> None:
        if launch.ends_at_ms - _epoch_ms() < 1000 * config.startup_seconds:
            raise SessionOpeningFailed(
                f"RunPod did not submit pod creation: less than the {config.startup_seconds} s a pod may take"
                " to open remains before the machine's end.",
            )

    @staticmethod
    def _remaining(deadline: float) -> float:
        seconds = deadline - time.monotonic()
        if seconds <= 0:
            raise SessionError("RunPod operation exceeded its deadline.")
        return min(8, seconds)

    def _verify_quote(self, config: RunPodResources, *, timeout_seconds: float) -> JsonObject:
        reply = self._api("GET", f"/v2/catalog/gpus/{quote(config.gpu_id, safe='')}", params={
            "include": "AVAILABILITY", "product": "POD", "cloud": "SECURE", "count": 1,
            "minCudaVersion": config.cuda_version,
        }, timeout_seconds=timeout_seconds)
        if reply.status in (401, 403, 408, 429) or reply.status >= 500:
            raise ProviderUnreachable(f"RunPod could not answer the quote request (HTTP {reply.status}).")
        body = reply.body or {}
        price = body.get("price")
        hourly = price.get("secure") if isinstance(price, Mapping) else None
        versions = body.get("cudaVersions")
        availability = body.get("availability")
        regions = body.get("dataCenters")
        region_stock: dict[str, str] = {}
        if isinstance(regions, list):
            for row in regions:
                if not isinstance(row, Mapping):
                    continue
                region, stock = row.get("id"), row.get("availability")
                if (
                    isinstance(region, str) and _RESOURCE_ID.fullmatch(region)
                    and isinstance(stock, str) and stock in (*_AVAILABLE_STOCK, "NONE")
                ):
                    region_stock[region] = stock
        cuda_versions = sorted({
            row["version"] for row in (versions if isinstance(versions, list) else ())
            if isinstance(row, Mapping) and row.get("available") is True
            and _cuda_at_least(row.get("version"), config.cuda_version)
        }, key=_version)
        failed: list[str] = []
        if reply.status != 200 or body.get("id") != config.gpu_id:
            failed.append("RunPod did not quote this GPU type")
        else:
            if type(hourly) not in (int, float):
                failed.append("RunPod listed no price")
            elif not _rate_within_cap(hourly, config.hourly_microusd):
                failed.append("the hourly price is above the machine's hourly ceiling")
            if not cuda_versions:
                failed.append(f"no host on CUDA {config.cuda_version} or newer is free")
            elif availability is None:
                failed.append("RunPod did not report stock")
            elif availability not in _AVAILABLE_STOCK:
                failed.append("RunPod has no stock")
        if failed:
            raise SessionError(f"This machine cannot be quoted: {'; '.join(failed)}.")
        return {
            "gpu_id": config.gpu_id, "min_cuda_version": config.cuda_version, "cuda_versions": cuda_versions,
            "gpu_hourly_usd": hourly, "ephemeral_disk_gb": config.ephemeral_disk_gb,
            "authorized_total_hourly_microusd": config.hourly_microusd,
            "availability": availability,
            "region_stock": dict(region_stock),
            "observed_at_ms": _epoch_ms(),
        }

    def _pod_body(self, state: _Intent, config: RunPodResources) -> JsonObject:
        secret = _secret_metadata(state.launch.intent)["name"]
        exact: JsonObject = {
            "name": state.launch.intent, "image": config.image, "cloud": "SECURE",
            "disk": config.ephemeral_disk_gb, "gpu": {
                "id": config.gpu_id, "count": 1, "minCudaVersion": config.cuda_version,
            },
            "ports": ["22/tcp"], "startSsh": True,
            "env": {_BOOT_KEY: "{{ RUNPOD_SECRET_" + secret + " }}"},
            "entrypoint": ["/bin/bash", "-c", _BOOT_COMMAND, "feedbax-host-key",
                           state.public_key, "/etc/ssh", self._identity.public_key, "/root/.ssh", "/start.sh",
                           *_absolute_command(state.cutoff.boot_argv)],
            "cmd": [],
        }
        protected = exact.keys() | {
            "dataCenterIds",
            "queue", "queueId", "mounts", "volumes", "volumeId", "volumeInGb", "volumeMountPath",
            "networkVolumeId", "networkVolumeIds", "template", "templateId",
            "environment", "dockerEnv", "args", "dockerArgs", "dockerEntrypoint", "dockerStartCmd",
        }
        if protected & state.cutoff.create_terms.keys():
            raise SessionError("RunPod cutoff terms conflict with the authorized pod configuration.")
        return exact | state.cutoff.create_terms

    def acquire(self, launch: SessionLaunch) -> ProviderResource:
        """Create each resource once for a durable SessionDriver launch intent."""
        if self._running_cutoff is None:
            raise SessionError("RunPod has no verified independent preboot cutoff capability.")
        config = RunPodResources.model_validate(launch.request.resources)
        if launch.request.target != self.target or launch.hourly_microusd != config.hourly_microusd:
            raise SessionError("RunPod launch differs from the authorized target or hourly rate.")
        self._check_startup_allowance(launch, config)
        with self._exclusive(launch.intent) as path:
            try:
                state = strict_validate_json(_Journal, path.read_bytes())
            except FileNotFoundError:
                if any(item.intent == launch.intent for item in self.inventory()):
                    raise SessionError("RunPod already lists a resource for an unjournaled launch intent.")
                if not self.transport.image_exists(config.image):
                    raise SessionError("RunPod could not verify the authorized immutable image.")
                try:
                    self._verify_quote(config, timeout_seconds=self._before_cutoff(launch))
                except ProviderUnreachable:
                    raise
                except SessionError as error:
                    raise SessionOpeningFailed(f"RunPod did not submit pod creation: {error}") from error
                self._before_cutoff(launch)
                cutoff = self._running_cutoff.arm(launch)
                private, public = _fresh_boot_host_key()
                state = _SecretRequested(launch=launch, public_key=public, cutoff=cutoff)
                self._pod_body(state, config)
                self._before_cutoff(launch)
                write_json(path, state.model_dump(mode="json"))
                reply = self._api("POST", _SECRETS, body={**_secret_metadata(launch.intent), "value": private},
                                  timeout_seconds=self._before_cutoff(launch))
                if rejection := _create_rejection(reply, "boot-secret", self._api_key.get_secret_value(), private):
                    write_json(path, state.model_copy(update={"rejection": rejection}).model_dump(mode="json"))
                    raise rejection.opening_failure()
                if reply.status != 201 or reply.body is None:
                    raise SessionError("RunPod boot secret creation remains unresolved for this intent.")
                secret = _secret_resource(reply.body)
                if secret.intent != launch.intent:
                    raise SessionError("Created RunPod boot secret lacks the acquisition intent.")
            else:
                if state.launch != launch:
                    raise SessionError("RunPod journal is bound to a different session launch.")
                if isinstance(state, _SecretRequested) and state.rejection is not None:
                    raise state.rejection.opening_failure()
                if state.opening_aborted:
                    raise SessionOpeningFailed("RunPod opening was already closed.")
                if isinstance(state, _PodRequested):
                    return self._reconcile_pod(state, path)
                found = self._secret(launch.intent, timeout_seconds=self._before_cutoff(launch))
                if found is None:
                    raise SessionOpeningFailed("RunPod did not create the boot secret.")
                secret = found

            if state.secret_id is not None and secret.id != state.secret_id:
                raise SessionError("RunPod boot secret differs from the recorded identity.")
            if state.secret_id is None:
                state = state.model_copy(update={"secret_id": secret.id})
                write_json(path, state.model_dump(mode="json"))
            try:
                observed_quote = self._verify_quote(config, timeout_seconds=self._before_cutoff(launch))
            except SessionError as error:
                raise SessionOpeningFailed(f"RunPod did not submit pod creation: {error}") from error
            pod_body = self._pod_body(state, config)
            self._check_startup_allowance(launch, config)
            submitted = _PodRequested(
                launch=state.launch, public_key=state.public_key, cutoff=state.cutoff, secret_id=secret.id,
                startup_deadline_ms=_epoch_ms() + 1000 * config.startup_seconds,
                completion_requested=False, quote=observed_quote,
            )
            write_json(path, submitted.model_dump(mode="json"))
            reply = self._api("POST", _PODS, body=pod_body, timeout_seconds=self._before_cutoff(launch))
            if rejection := _create_rejection(reply, "pod", self._api_key.get_secret_value()):
                state = state.model_copy(update={"rejection": rejection, "quote": observed_quote})
                write_json(path, state.model_dump(mode="json"))
                raise rejection.opening_failure()
            if reply.status != 201 or reply.body is None:
                raise SessionError(f"RunPod pod creation remains unresolved for this intent (HTTP {reply.status}).")
            pod_id = _identity(reply.body.get("id"))
            write_json(path, submitted.model_copy(update={"pod_id": pod_id}).model_dump(mode="json"))
            return ProviderResource(id=pod_id, intent=launch.intent, kind="venue")

    def _check_pending_pod_deadline(self, state: _PodRequested) -> None:
        if state.pod_id is not None:
            return
        config = RunPodResources.model_validate(state.launch.request.resources)
        startup_deadline = min(
            state.startup_deadline_ms or state.launch.acquired_at_ms + 1000 * config.startup_seconds,
            state.launch.ends_at_ms,
        )
        if startup_deadline <= _epoch_ms():
            raise SessionOpeningUnconfirmed("RunPod did not confirm creation.")

    def check_opening_deadline(self, launch: SessionLaunch) -> None:
        with self._exclusive(launch.intent) as path:
            try:
                state = strict_validate_json(_Journal, path.read_bytes())
            except FileNotFoundError:
                return
            if state.launch != launch:
                raise SessionError("RunPod journal is bound to a different session launch.")
            if isinstance(state, _PodRequested):
                self._check_pending_pod_deadline(state)

    def _reconcile_pod(self, state: _PodRequested, path: Path) -> ProviderResource:
        self._check_pending_pod_deadline(state)
        matches = [row for row in self._venues() if row.intent == state.launch.intent]
        self._check_pending_pod_deadline(state)
        if len(matches) != 1 or (state.pod_id is not None and matches[0].id != state.pod_id):
            raise SessionError("RunPod pod creation remains unresolved for this intent.")
        resource = matches[0]
        if state.pod_id is None:
            write_json(path, state.model_copy(update={"pod_id": resource.id}).model_dump(mode="json"))
        return resource

    def _owned_detail(
        self, item: ProviderResource, path: str, *, timeout_seconds: float = 8,
    ) -> Mapping[str, object] | None:
        reply = self._api("GET", path, timeout_seconds=timeout_seconds)
        if reply.status == 404:
            return None
        body = reply.body
        if reply.status != 200 or body is None or body.get("id") != item.id:
            raise SessionError("RunPod detail did not establish the exact resource identity.")
        intent = body.get("name") if item.kind == "venue" else _secret_resource(body).intent
        if intent != item.intent:
            raise SessionError("RunPod resource intent changed before use.")
        return body

    def machine_observation(self, resource: ProviderResource) -> ProviderMachineObservation:
        if resource.kind != "venue" or resource.intent is None or _INTENT.fullmatch(resource.intent) is None:
            raise SessionError("Machine status requires an owned RunPod venue.")
        pod = self._owned_detail(resource, f"{_PODS}/{_identity(resource.id)}")
        observed = _epoch_ms()
        if pod is None:
            return ProviderMachineObservation(state="off", observed_at_ms=observed, bill=self._bill(resource))
        actual = pod.get("status")
        if actual in RUNPOD_DEAD_STATUSES:
            state = "off"
        elif actual == "RUNNING":
            state = "on"
        elif actual in ("CREATED", "STARTING", "PENDING", "INITIALIZING"):
            state = "starting"
        else:
            raise SessionError("RunPod did not report the venue's current power state.")
        started = project_runpod_provision_facts(pod)["billing_started_at"]
        return ProviderMachineObservation(
            state=state, observed_at_ms=observed,
            bill=self._bill(resource) if state == "off" else None,
            billing_started_at_ms=round(datetime.fromisoformat(started).timestamp() * 1000)
            if isinstance(started, str) else None,
        )

    def _bill(self, resource: ProviderResource) -> ProviderBill | None:
        """What RunPod's pod billing history says the pod cost, or None when it gives no readable bill for it.

        Read only once the pod is off. RunPod may not yet bill all of the pod's time; Studio judges whether it does.
        """
        try:
            reply = self._api("GET", _POD_BILLING, params={
                "podId": _identity(resource.id), "bucketSize": "day", "lastN": 31,
            })
        except ProviderUnreachable:
            return None
        records = (reply.body or {}).get("records")
        if reply.status != 200 or not isinstance(records, list):
            # A key without billing:read is refused here; Studio then estimates the cost from billed time.
            return None
        try:
            billed_ms = sum(int(record["timeBilledMs"]) for record in records)
            total = sum(Decimal(str(record["totalAmount"])) for record in records)
        except (KeyError, TypeError, ValueError, ArithmeticError):
            return None
        if billed_ms <= 0 or not total.is_finite() or total < 0:
            return None
        return ProviderBill(microusd=int((total * 1_000_000).to_integral_value()), billed_ms=billed_ms)

    @staticmethod
    def _pod_state(resource: ProviderResource, path: Path) -> _PodRequested:
        if resource.kind != "venue" or resource.intent is None:
            raise SessionError("RunPod SSH requires an owned venue.")
        pod_id = _identity(resource.id)
        try:
            state = strict_validate_json(_Journal, path.read_bytes())
        except FileNotFoundError:
            raise SessionError("RunPod SSH has no persisted boot key pin for this intent.") from None
        if not isinstance(state, _PodRequested) or state.launch.intent != resource.intent:
            raise SessionError("RunPod SSH has no pod submission for this intent.")
        if state.pod_id is not None and state.pod_id != pod_id:
            raise SessionError("RunPod venue differs from the recorded pod identity.")
        return state

    def begin_completion(self, resource: ProviderResource, launch: SessionLaunch) -> None:
        """Record that the Host fence may be initialized before sending the request."""
        with self._exclusive(launch.intent) as path:
            state = self._pod_state(resource, path)
            if state.launch != launch:
                raise SessionError("RunPod completion requires the exact launch.")
            if state.opening_aborted:
                raise SessionOpeningFailed("RunPod opening was already closed.")
            self._before_cutoff(launch)
            if state.completion_requested is not True:
                write_json(path, state.model_copy(update={"completion_requested": True}).model_dump(mode="json"))

    def claim_uninitialized(
        self, resource: ProviderResource | None, launch: SessionLaunch,
    ) -> tuple[ProviderResource, ...] | None:
        """Fence completion locally if its remote request was never submitted."""
        with self._exclusive(launch.intent) as path:
            try:
                state = strict_validate_json(_Journal, path.read_bytes())
            except FileNotFoundError:
                # Every provider mutation is preceded by a journal write.
                return () if resource is None else None
            if state.launch != launch:
                raise SessionError("RunPod opening close requires the exact launch.")
            if isinstance(state, _PodRequested):
                if state.completion_requested is not False:
                    return None
                secret = ProviderResource(id=state.secret_id, intent=launch.intent, kind="secret")
                if resource is None and state.pod_id is None:
                    if _epoch_ms() < launch.ends_at_ms:
                        return None
                    resources = (secret,)
                else:
                    if resource is None:
                        assert state.pod_id is not None
                        resource = ProviderResource(id=state.pod_id, intent=launch.intent, kind="venue")
                    if (
                        resource.intent != launch.intent or resource.kind != "venue"
                        or (state.pod_id is not None and resource.id != state.pod_id)
                    ):
                        raise SessionError("RunPod opening close requires the exact venue identity.")
                    resources = (resource, secret)
            else:
                if resource is not None:
                    raise SessionError("RunPod observed a venue without a local pod submission.")
                secret_id = state.secret_id
                if secret_id is None and not state.opening_aborted and state.rejection is None:
                    found = self._secret(launch.intent)
                    secret_id = found.id if found is not None else None
                    state = state.model_copy(update={"secret_id": secret_id})
                resources = (
                    (ProviderResource(id=secret_id, intent=launch.intent, kind="secret"),)
                    if secret_id is not None else ()
                )
            closed = state.model_copy(update={"opening_aborted": True})
            if isinstance(state, _PodRequested) and state.pod_id is None and resource is not None:
                closed = closed.model_copy(update={"pod_id": resource.id})
            if closed != state:
                write_json(path, closed.model_dump(mode="json"))
            return resources

    @staticmethod
    def _opening_remaining(deadline_ms: int, phase: str) -> float:
        remaining = (deadline_ms - _epoch_ms()) / 1000
        if remaining <= 0:
            raise SessionOpeningFailed(f"RunPod {phase} exceeded its opening deadline.")
        return remaining

    def endpoint(
        self, resource: ProviderResource, *, opening: bool = False, realization_seconds: int = 345,
        observe: Callable[[VenueObservation], None] = lambda _venue: None,
    ) -> RunPodEndpoint:
        """Use a persisted readiness deadline for opening, or a fresh RPC budget for reconnection.

        ``observe`` receives what RunPod reports about the pod on each poll, and when its SSH first answers.
        The journal is locked only to read and to record the verified boot, so the pod can be removed while it opens.
        """
        if resource.intent is None:
            raise SessionError("RunPod SSH requires an owned venue.")
        with self._exclusive(resource.intent) as path:
            state = self._pod_state(resource, path)
        pod_id = resource.id
        config = RunPodResources.model_validate(state.launch.request.resources)
        if opening and state.opening_aborted:
            raise SessionOpeningFailed("RunPod opening was already closed.")
        startup_deadline = min(
            state.launch.ends_at_ms,
            state.startup_deadline_ms or state.launch.acquired_at_ms + config.startup_seconds * 1000,
        )
        ready_at = state.boot_verified_at_ms
        if opening and ready_at is None:
            deadline = time.monotonic() + self._opening_remaining(startup_deadline, "SSH readiness")
        else:
            deadline = time.monotonic() + 8

        def remaining() -> float:
            seconds = deadline - time.monotonic()
            if opening and ready_at is None:
                if seconds <= 0:
                    raise SessionOpeningFailed("RunPod SSH readiness exceeded its opening deadline.")
                seconds = min(seconds, self._opening_remaining(startup_deadline, "SSH readiness"))
            elif opening and ready_at is not None:
                realization_deadline = min(state.launch.ends_at_ms, ready_at + 1000 * realization_seconds)
                seconds = min(seconds, self._opening_remaining(realization_deadline, "realization"))
            if seconds <= 0:
                raise SessionError("RunPod SSH reconnect exceeded its RPC deadline.")
            return min(8, seconds)

        while True:
            try:
                pod = self._owned_detail(resource, f"{_PODS}/{pod_id}", timeout_seconds=remaining())
            except _ControlPlaneUnavailable:
                if not opening or ready_at is not None:
                    raise
                time.sleep(min(_SSH_POLL_SECONDS, remaining()))
                continue
            if pod is None:
                raise SessionOpeningFailed("RunPod venue is absent.")
            status = classify_pod_state(pod)
            ssh = pod.get("ssh")
            # RunPod can report RUNNING before it publishes the direct SSH mapping.
            ip, port = status.ip, status.port
            published = pod.get("status") == "RUNNING" and isinstance(ssh, Mapping) and "direct" in ssh
            venue = _venue_observation(
                pod, "published" if published and ip is not None and port is not None else "unpublished",
            )
            observe(venue)
            if status.status == "dead":
                raise SessionOpeningFailed("RunPod venue exited during SSH readiness.")
            if published and ip is not None and port is not None:
                if ":" in ip:
                    raise SessionOpeningFailed("RunPod did not expose an authenticated direct SSH endpoint.")
                endpoint = self._probe_endpoint(
                    state, config, resource, pod, ip, port, remaining(),
                    answered=lambda: observe(venue.model_copy(update={"ssh": "answered"})),
                )
                if endpoint is not None:
                    remaining()
                    if opening:
                        verified_at = ready_at if ready_at is not None else _epoch_ms()
                        realization_deadline = min(state.launch.ends_at_ms, verified_at + 1000 * realization_seconds)
                        endpoint = RunPodEndpoint(
                            endpoint.host, endpoint.ssh_argv, endpoint.placement,
                            opening_deadline=time.monotonic() + self._opening_remaining(
                                realization_deadline, "realization",
                            ),
                        )
                    else:
                        verified_at = ready_at
                    if state.pod_id is None or ready_at != verified_at:
                        self._record_boot(resource, state, verified_at, opening=opening)
                    return endpoint
            time.sleep(min(_SSH_POLL_SECONDS, remaining()))

    def _record_boot(
        self, resource: ProviderResource, read: _PodRequested, verified_at: int | None, *, opening: bool,
    ) -> None:
        assert resource.intent is not None
        with self._exclusive(resource.intent) as path:
            state = self._pod_state(resource, path)
            if state.launch != read.launch:
                raise SessionError("RunPod journal changed launch while its pod opened.")
            if opening and state.opening_aborted:
                raise SessionOpeningFailed("RunPod opening was closed while its pod opened.")
            updated = state.model_copy(update={"pod_id": resource.id, "boot_verified_at_ms": verified_at})
            if updated != state:
                write_json(path, updated.model_dump(mode="json"))

    def _probe_endpoint(
        self, state: _PodRequested, config: RunPodResources, resource: ProviderResource,
        pod: Mapping[str, object], ip: str, port: int, seconds: float, *, answered: Callable[[], None],
    ) -> RunPodEndpoint | None:
        gpu, mounts = pod.get("gpu"), pod.get("mounts")
        region, hourly, cuda = pod.get("dataCenterId"), pod.get("cost"), pod.get("cudaVersion")
        if not (
            pod.get("image") == config.image and pod.get("cloud") == "SECURE"
            and isinstance(region, str) and _RESOURCE_ID.fullmatch(region)
            and _cuda_at_least(cuda, config.cuda_version)
            and type(pod.get("disk")) is int and pod["disk"] == config.ephemeral_disk_gb
            and pod.get("ports") == ["22/tcp"] and isinstance(gpu, Mapping) and gpu.get("id") == config.gpu_id
            and type(gpu.get("count")) is int and gpu["count"] == 1 and isinstance(mounts, Mapping)
            and not any(mounts.get(kind) for kind in ("persistent", "network", "global"))
            and _rate_within_cap(hourly, config.hourly_microusd)
        ):
            raise SessionOpeningFailed("RunPod venue differs from the authorized placement.")
        transport = SubprocessRunPodTransport(
            ssh_host=ip, ssh_port=port, ssh_key_path=self._identity.private_key,
            strict_ssh_host_key=True, ssh_known_hosts_path=str(self.root / f"{resource.intent}.known-hosts"),
            ssh_boot_public_key=state.public_key, ssh_executable=self._ssh_executable,
        )
        host = f"root@{ip}"
        result = transport.ssh(_GPU_PROBE, timeout_seconds=seconds)
        if result.returncode == 124 or (
            result.returncode == 255 and any(message in result.stderr.lower() for message in _SSH_NOT_READY)
        ):
            return None
        answered()
        lines = result.stdout.strip().splitlines()
        fields = [part.strip() for part in lines[0].split(",")] if len(lines) == 1 else []
        if result.returncode or len(fields) != 4:
            raise SessionOpeningFailed("Pinned RunPod SSH could not attest exactly one GPU.")
        name, driver, capability, device_id = fields
        if not (
            name == config.gpu_id and re.fullmatch(r"[0-9]+\.[0-9]+", capability)
            and _version(capability) >= _version(config.min_compute_capability)
            and re.fullmatch(r"[0-9]+(?:\.[0-9]+)+", driver)
            and int(driver.split(".", 1)[0]) >= config.min_driver_major
            and device_id.startswith("GPU-")
        ):
            raise SessionOpeningFailed("RunPod device probe differs from the authorized GPU and driver.")
        try:
            UUID(device_id.removeprefix("GPU-"))
        except ValueError:
            raise SessionOpeningFailed("RunPod device probe did not report a GPU UUID.") from None
        facts = project_runpod_provision_facts(pod)
        return RunPodEndpoint(host, transport.pinned_ssh_argv(), {
            "pod_id": resource.id, "intent": resource.intent, "device": name, "device_uuid": device_id,
            "driver": driver, "compute_capability": capability, "region": region,
            "cuda_version": cuda, "image": config.image, "ephemeral_disk_gb": config.ephemeral_disk_gb,
            "hourly_microusd": config.hourly_microusd, "realized_hourly_usd": hourly,
            "billing_started_at": facts["billing_started_at"],
        })

    def remove(self, resource: ProviderResource) -> None:
        """Delete exactly one owned resource and verify that it is gone."""
        if resource.intent is None or resource.kind == "volume":
            raise SessionError("RunPod removal requires an owned pod or boot secret.")
        prefix = _PODS if resource.kind == "venue" else _SECRETS
        path = f"{prefix}/{_identity(resource.id)}"
        with self._exclusive(resource.intent):
            deadline = time.monotonic() + 15
            if self._owned_detail(resource, path, timeout_seconds=self._remaining(deadline)) is None:
                return
            if resource.kind == "secret" and any(row.intent == resource.intent for row in self._venues()):
                raise SessionError("RunPod cannot release the boot secret while an owned pod remains.")
            try:
                reply = self._api("DELETE", path, timeout_seconds=self._remaining(deadline))
            except SessionError:
                if self._owned_detail(resource, path, timeout_seconds=self._remaining(deadline)) is None:
                    return
                raise
            if reply.status not in {204, 404}:
                raise SessionError(f"RunPod resource deletion returned HTTP {reply.status}.")
            while self._owned_detail(resource, path, timeout_seconds=self._remaining(deadline)) is not None:
                time.sleep(min(0.25, self._remaining(deadline)))
