"""RunPod realization and transport for the ordinary Host session driver."""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import Annotated, Literal, cast
from uuid import UUID

from pydantic import Field, field_validator, model_validator

from feedbax.contracts import strict_json
from feedbax.contracts.canonical_json import canonical_json_v2_bytes
from feedbax.contracts.strict_json import strict_json_loads, strict_model_validate_json
from feedbax.contracts.worker_environment import worker_environment
from feedbax.host import watchdog
from feedbax.host.client import HostClient, StdioAttachment
from feedbax.host.io import private_directory
from feedbax.host.protocol import HostError, JsonObject, SessionAccess
from feedbax.orchestration import repo_tree, runpod_bootstrap
from feedbax.orchestration.project_lock import REMOTE_GROUP, ProjectLock, seal_project_lock
from feedbax.orchestration.repo_snapshot import (
    RepoSnapshotError, RepoSnapshotRecord, SealedRepoSnapshot, repo_snapshot_path, verify_repo_snapshot,
)
from feedbax.orchestration.runpod_cutoff import NativeRunPodCutoff
from feedbax.orchestration.runpod_session_provider import RunPodAcquisition, RunPodPlatform, RunPodResources
from feedbax.orchestration.session import (
    Digest, OpeningReport, Positive, ProviderMachineObservation, ProviderResource, SessionDriver, SessionError, SessionLaunch, SessionModel,
    SessionOpeningFailed, SessionRealization, SessionRequest,
)
from feedbax.orchestration.session_jobs import SessionJobs
from feedbax.orchestration.venue_jobs import VenueJobs
from feedbax.persistence.ssh_store import SSHStoreConnection


type DependencyName = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]*$")]


class RunPodEnvironment(SessionModel):
    platform: RunPodPlatform
    workspace: str
    bootstrap_python: str
    uv: str | None = None
    uv_sha256: Digest | None = None
    uv_version: Annotated[str, Field(pattern=r"^\d+\.\d+\.\d+$")]
    snapshot: RepoSnapshotRecord
    feedbax_wheel_sha256: Digest
    """The release's Feedbax wheel, built from ``snapshot``'s commit, which a venue installs beside a project."""
    backend: Literal["cpu", "gpu"]
    groups: tuple[DependencyName, ...] = ()
    extras: tuple[DependencyName, ...] = ()
    enable_x64: bool = False

    @field_validator("workspace", "bootstrap_python", "uv")
    @classmethod
    def _absolute(cls, value: str | None) -> str | None:
        if value is None:
            return None
        path = PurePosixPath(value)
        if not path.is_absolute() or ".." in path.parts or path.as_posix() != value or "\x00" in value:
            raise ValueError("RunPod environment requires canonical absolute venue paths.")
        return value

    @model_validator(mode="after")
    def _uv_source(self) -> RunPodEnvironment:
        if (self.uv is None) == (self.uv_sha256 is None):
            raise ValueError("Declare an image uv path or a staged uv SHA-256.")
        return self

    @property
    def digest(self) -> str:
        uv_source = "uv_sha256" if self.uv_sha256 is None else "uv"
        declaration = self.model_dump(mode="json", exclude={uv_source})
        return hashlib.sha256(canonical_json_v2_bytes(declaration)).hexdigest()

    @property
    def worker_environment(self) -> dict[str, str]:
        return worker_environment(self.backend, floating_point_bits=64 if self.enable_x64 else 32)


def _checked_wheel(wheel: Path, digest: str) -> Path:
    """The release's Feedbax wheel, alone in its directory, which is copied whole to a venue."""
    wheel = wheel.resolve(strict=True)
    if not re.fullmatch(r"feedbax-[^/]+\.whl", wheel.name) or not wheel.is_file():
        raise SessionError("RunPod requires the release's Feedbax wheel file.")
    if [entry.name for entry in wheel.parent.iterdir()] != [wheel.name]:
        raise SessionError("The release's Feedbax wheel must be alone in its folder.")
    with wheel.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise SessionError("The release's Feedbax wheel differs from the authorized SHA-256.")
    return wheel


@dataclass(frozen=True)
class _Layout:
    root: PurePosixPath

    @property
    def python(self) -> str:
        return str(self.root / "venv" / "bin" / "python")

    @property
    def host(self) -> PurePosixPath:
        return self.root / "host"


class RunPodSessionProvider:
    """Realize a session over its pinned SSH connection and expose ordinary Host RPCs."""

    target = "runpod"
    supports_idle_close = False
    supports_suspension = False

    def __init__(
        self, acquisition: RunPodAcquisition, environment: RunPodEnvironment,
        snapshot: SealedRepoSnapshot, *,
        uv_binary: Path | None = None, feedbax_wheel: Path | None = None, lock_uv: Path | None = None,
        rsync_executable: str = "rsync", install_timeout: Positive = 300,
    ):
        if snapshot.record != environment.snapshot:
            raise SessionError("RunPod repository snapshot differs from the declared environment.")
        if type(install_timeout) is not int or install_timeout <= 0:
            raise ValueError("RunPod environment installation timeout must be positive.")
        self._lock_uv = lock_uv
        """This Mac's uv, which checks a project's lock before it is sealed."""
        self._uv_binary: Path | None = None
        if uv_binary is not None:
            if environment.uv_sha256 is None:
                raise SessionError("A local uv binary requires a staged uv SHA-256.")
            if not uv_binary.is_file():
                raise SessionError("RunPod staged uv requires a regular local binary.")
            with uv_binary.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != environment.uv_sha256:
                    raise SessionError("Local uv binary differs from the authorized SHA-256.")
            self._uv_binary = uv_binary.resolve()
        self._feedbax_wheel: Path | None = None
        if feedbax_wheel is not None:
            self._feedbax_wheel = _checked_wheel(feedbax_wheel, environment.feedbax_wheel_sha256)
        cutoff = acquisition.running_cutoff
        self._native_cutoff = cutoff if isinstance(cutoff, NativeRunPodCutoff) else None
        if self._native_cutoff is not None and (
            self._native_cutoff.workspace != environment.workspace
            or self._native_cutoff.bootstrap_python != environment.bootstrap_python
        ):
            raise SessionError("Native RunPod cutoff must use the declared venue root and interpreter.")
        self.acquisition = acquisition
        self.environment = environment
        self.snapshot = snapshot
        self._rsync = rsync_executable
        self._install_timeout = install_timeout
        self._bootstrap = "\n".join((
            Path(strict_json.__file__).read_text(),
            Path(repo_tree.__file__).read_text(),
            Path(runpod_bootstrap.__file__).read_text(),
            "bootstrap(snapshot_tree_identity, strict_json_loads)",
        ))
        self._watchdog = Path(watchdog.__file__).read_text()

    @property
    def enforces_cutoff(self) -> bool:
        return self.acquisition.enforces_cutoff

    def hourly_microusd(self, request: SessionRequest) -> int:
        self._check_environment(request)
        return self.acquisition.hourly_microusd(request)

    def review_quote(self, request: SessionRequest) -> JsonObject:
        self._check_environment(request)
        return self.acquisition.review_quote(request)

    def _check_environment(self, request: SessionRequest) -> None:
        if self.environment.digest != request.environment:
            raise SessionError("The RunPod session names a different environment declaration.")

    @property
    def _project_cache(self) -> Path:
        return self.acquisition.root / "projects"

    def seal_project(self, root: Path) -> ProjectLock:
        if self._lock_uv is None:
            raise SessionError("This RunPod venue has no uv on This Mac to check a project's lock.")
        self._wheel()
        return seal_project_lock(root, private_directory(self._project_cache), uv=self._lock_uv)

    def _sync(self, project: ProjectLock | None) -> dict[str, object]:
        """What the venue ships and syncs: the project's sealed repository, or this venue's own Feedbax."""
        if project is None:
            options = [option for group in self.environment.groups for option in ("--group", group)]
            options += [option for extra in self.environment.extras for option in ("--extra", extra)]
            record = self.environment.snapshot
            return {"directory": ".", "sync_options": options, "feedbax": record.commit,
                    "content_sha256": record.content_sha256, "file_count": record.file_count}
        return {"directory": project.project_dir,
                "sync_options": ["--group", REMOTE_GROUP, "--no-editable", "--no-install-package", "feedbax"],
                "feedbax": project.feedbax, "content_sha256": project.snapshot.content_sha256,
                "file_count": project.snapshot.file_count,
                "feedbax_wheel": {"filename": self._wheel().name, "sha256": self.environment.feedbax_wheel_sha256}}

    def _wheel(self) -> Path:
        if self._feedbax_wheel is None:
            raise SessionError("This RunPod venue has no Feedbax wheel to install beside a project.")
        return self._feedbax_wheel

    def inventory(self) -> tuple[ProviderResource, ...]:
        return tuple(self.acquisition.inventory())

    def machine_observation(self, resource: ProviderResource) -> ProviderMachineObservation:
        return self.acquisition.machine_observation(resource)

    def check_opening_deadline(self, launch: SessionLaunch) -> None:
        self.acquisition.check_opening_deadline(launch)

    def acquire(self, launch: SessionLaunch) -> ProviderResource:
        self._check_environment(launch.request)
        self._check_uv_binary()
        if not self.enforces_cutoff:
            raise SessionError("RunPod running-session cutoff is not qualified.")
        return self.acquisition.acquire(launch)

    def _check_uv_binary(self) -> None:
        if self.environment.uv_sha256 is not None and self._uv_binary is None:
            raise SessionError("Opening requires the local binary for the authorized staged uv.")

    def remove(self, resource: ProviderResource) -> None:
        self.acquisition.remove(resource)

    def claim_opening_close(
        self, resource: ProviderResource | None, launch: SessionLaunch,
    ) -> tuple[ProviderResource, ...] | None:
        if resource is not None and resource.intent != launch.intent:
            raise SessionError("RunPod setup close requires the exact acquisition intent.")
        unopened = self.acquisition.claim_uninitialized(resource, launch)
        if unopened is not None or resource is None:
            return unopened
        raw = self._call(self._connection(resource), self._layout(resource), "close-opening")
        return (resource,) if strict_json_loads(raw) is True else None

    def _layout(self, resource: ProviderResource) -> _Layout:
        if resource.kind != "venue" or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", resource.id):
            raise SessionError("Expected the exact RunPod venue identity.")
        return _Layout(PurePosixPath(self.environment.workspace) / "feedbax-sessions" / resource.id)

    def _connection(self, resource: ProviderResource) -> SSHStoreConnection:
        endpoint = self.acquisition.endpoint(resource)
        return SSHStoreConnection(endpoint.host, endpoint.ssh_argv, self._rsync)

    def _call(
        self, connection: SSHStoreConnection, layout: _Layout, operation: str,
        settings: dict[str, object] | None = None,
    ) -> bytes:
        return connection.run(
            [self.environment.bootstrap_python, "-I", "-c", self._bootstrap, operation, str(layout.root)],
            json.dumps(settings, allow_nan=False).encode(),
        )

    def _read(self, connection: SSHStoreConnection, layout: _Layout) -> SessionRealization | None:
        raw = self._call(connection, layout, "read")
        return strict_model_validate_json(SessionRealization, raw) if raw else None

    def realization(self, resource: ProviderResource) -> SessionRealization:
        realization = self._read(self._connection(resource), self._layout(resource))
        if realization is None or realization.launch.intent != resource.intent:
            raise SessionError("RunPod venue has no matching realized session.")
        return realization

    def realize(
        self, resource: ProviderResource, launch: SessionLaunch, *,
        adoption_token: str, controller_token: str, opening: OpeningReport,
    ) -> SessionRealization:
        self._check_environment(launch.request)
        if resource.intent != launch.intent or not self.enforces_cutoff:
            raise SessionError("RunPod realization requires the owned venue and scoped cutoff authority.")
        endpoint = self.acquisition.endpoint(
            resource, opening=True, realization_seconds=self._install_timeout + 45,
            observe=lambda venue: opening("connecting", venue),
        )
        connection = SSHStoreConnection(endpoint.host, endpoint.ssh_argv, self._rsync)
        deadline = endpoint.opening_deadline
        assert deadline is not None
        try:
            return self._realize(
                resource, launch, connection, endpoint.placement, deadline,
                adoption_token=adoption_token, controller_token=controller_token, opening=opening,
            )
        except SessionOpeningFailed:
            raise
        except (SessionError, OSError, RepoSnapshotError, ValueError) as error:
            raise SessionOpeningFailed(f"RunPod realization failed: {error}") from error

    def _realize(
        self, resource: ProviderResource, launch: SessionLaunch, connection: SSHStoreConnection,
        placement: JsonObject, deadline: float, *, adoption_token: str, controller_token: str,
        opening: OpeningReport,
    ) -> SessionRealization:
        def remaining() -> float:
            seconds = min(deadline - time.monotonic(), launch.ends_at_ms / 1000 - time.time())
            if seconds <= 0:
                raise SessionOpeningFailed("RunPod realization exceeded its opening deadline.")
            return seconds

        def bounded() -> SSHStoreConnection:
            return replace(connection, timeout_seconds=min(connection.timeout_seconds, remaining()))

        layout = self._layout(resource)
        compute_slots = RunPodResources.model_validate(launch.request.resources).compute_slots
        native = self._native_cutoff
        cutoff_proof = native.read_proof(
            bounded().run(native.proof_argv(resource, launch), b""), resource, launch,
        ) if native is not None else None
        realized = self._read(bounded(), layout)
        project = launch.request.project
        identity = project.model_dump(mode="json") if project is not None else None
        if realized is None:
            self._check_uv_binary()
            prepare: dict[str, object] = {}
            if native is None:
                prepare = {
                    "watchdog": self._watchdog,
                    "worker_env": self.environment.worker_environment,
                    "policy": {
                        "ends_at_ms": launch.ends_at_ms,
                        "host_root": str(layout.host),
                        "host_python": layout.python,
                        "ready_file": str(layout.root / "ready"),
                        "terminate_argv": self.acquisition.terminate_argv(resource, launch),
                    },
                }
            prepare["uv_sha256"] = self.environment.uv_sha256
            prepared = strict_json_loads(self._call(bounded(), layout, "prepare", prepare))
            if prepared["send_uv"] or prepared["send"]:
                opening("copying")
            if prepared["send_uv"]:
                digest, binary = self.environment.uv_sha256, self._uv_binary
                assert digest is not None and binary is not None
                self._send(connection, binary, layout.root / runpod_bootstrap.UV_INCOMING, remaining)
                bounded().run([
                    self.environment.bootstrap_python, "-I", "-c", self._bootstrap,
                    "stage-uv", str(layout.root), digest,
                ], b"")
            if prepared["send"]:
                record = self.snapshot.record if project is None else project.snapshot
                local = self.snapshot.staging_root if project is None else repo_snapshot_path(
                    self._project_cache, "project", record.content_sha256,
                )
                verify_repo_snapshot(local, content_sha256=record.content_sha256, file_count=record.file_count)
                self._send(connection, local, layout.root / "incoming", remaining)
                if project is not None:
                    self._send(connection, self._wheel().parent, layout.root / runpod_bootstrap.FEEDBAX_WHEEL, remaining)
            opening("installing")
            install_seconds = remaining()
            probe = self._call(replace(connection, timeout_seconds=install_seconds), layout, "install", {
                **self._sync(project),
                "timeout": min(self._install_timeout, install_seconds),
                "uv": self.environment.uv,
                "uv_sha256": self.environment.uv_sha256,
                "uv_version": self.environment.uv_version,
                "backend": self.environment.backend,
                "worker_env": self.environment.worker_environment,
                "project": identity,
            })
            evidence = strict_json_loads(probe) | {"placement": placement | {"compute_slots": compute_slots}}
            if self.environment.uv_sha256 is not None:
                evidence["uv_sha256"] = self.environment.uv_sha256
            if cutoff_proof is not None:
                evidence["running_cutoff"] = cutoff_proof
            realized = SessionRealization(
                launch=launch, environment=self.environment.digest, probe=cast(JsonObject, evidence),
            )
        if realized.launch != launch or realized.environment != self.environment.digest:
            raise SessionError("Existing RunPod realization identifies a different authorized launch.")
        if realized.probe.get("project") != identity:
            raise SessionError("RunPod realization differs from the authorized project.")
        if native is not None:
            proof = native.read_proof(
                bounded().run(native.proof_argv(resource, launch), b""), resource, launch,
            )
            if realized.probe.get("running_cutoff") != proof:
                raise SessionError("RunPod realization has different running cutoff evidence.")
        capability = SessionAccess(str(launch.request.id), 0, controller_token)
        opening("starting_host")
        remaining()
        self.acquisition.begin_completion(resource, launch)
        self._call(bounded(), layout, "complete", {
            "fence": {
                "session_id": capability.session_id, "operator": launch.authorization.operator,
                "expires_at": launch.ends_at_ms / 1000,
                "adoption_token": adoption_token, "controller_token": controller_token,
            },
            "realization": realized.model_dump_json(),
        })
        host = self._client(connection, layout, capability)
        ping_deadline = time.monotonic() + min(60, remaining())
        while True:
            try:
                timeout = min(5, remaining(), ping_deadline - time.monotonic())
                if timeout <= 0:
                    raise SessionOpeningFailed("RunPod Host did not respond during opening.")
                host.ping(timeout=timeout)
                remaining()
                host.policy(compute=compute_slots)
                return realized
            except HostError as error:
                if error.code != "disconnected":
                    raise
                time.sleep(min(.05, remaining(), max(0, ping_deadline - time.monotonic())))

    @staticmethod
    def _send(
        connection: SSHStoreConnection, source: Path, destination: PurePosixPath, remaining: Callable[[], float],
    ) -> None:
        """Copy bytes to the machine, failing on a stall or at the opening deadline."""
        try:
            connection.send(source, destination, limit_seconds=remaining())
        except TimeoutError as error:
            raise SessionOpeningFailed("RunPod realization exceeded its opening deadline.") from error

    @staticmethod
    def _client(connection: SSHStoreConnection, layout: _Layout, access: SessionAccess | None) -> HostClient:
        attach = connection.command([
            layout.python, "-I", "-B", "-m", "feedbax.host", "--root", str(layout.host), "attach", "--no-start",
        ])
        return HostClient(interpreter=None, attachment=StdioAttachment(lambda _: attach), session=access)

    def client(self, resource: ProviderResource, access: SessionAccess | None) -> HostClient:
        return self._client(self._connection(resource), self._layout(resource), access)

    def jobs(self, driver: SessionDriver, session_id: UUID) -> SessionJobs:
        record = driver.record(session_id)
        resource = record.venue
        if driver.provider is not self or resource is None:
            raise SessionError("Saved-plan submission requires this RunPod venue.")
        layout = self._layout(resource)
        project = record.launch.request.project
        return SessionJobs(driver, session_id, venue_jobs=VenueJobs(
            self._connection(resource), python=layout.python,
            cwd=layout.root / "repo" / (project.project_dir if project is not None else "."),
            host_root=layout.host, projects_root=layout.root / "projects", stores_root=layout.root / "stores",
            worker_environment=self.environment.worker_environment,
        ))
