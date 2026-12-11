"""Compose the installed Studio service's owner of remote runs, with the RunPod venue while an account is connected."""

from __future__ import annotations

from functools import partial
import hashlib
from pathlib import Path
import subprocess

from feedbax._distribution_provenance import load_and_verify_provenance
from feedbax.desktop.attestation import DesktopApproval
from feedbax.desktop.credentials import LauncherCredentials
from feedbax.desktop.machines import SettingsMachines
from feedbax.desktop.release import AppPaths, Release
from feedbax.host.io import private_directory
from feedbax.orchestration.repo_snapshot import SealedRepoSnapshot, verify_repo_snapshot
from feedbax.orchestration.runpod import SubprocessRunPodTransport
from feedbax.orchestration.runpod_account import RunPodEmailCodes, check_runpod_account
from feedbax.orchestration.runpod_cutoff import NativeRunPodCutoff
from feedbax.orchestration.runpod_session import RunPodEnvironment, RunPodSessionProvider
from feedbax.orchestration.runpod_session_provider import RunPodAcquisition, SshIdentity
from feedbax.orchestration.project_lock import ProjectLock
from feedbax.orchestration.session import SessionDriver, SessionError, SessionRequest, session_records
from feedbax.web.services.remote_runs import StudioRemoteRuns, StudioVenue, StudioVenueQuote
from feedbax.web.services.runpod_connection import CredentialStore, RunPodConnection


def runpod_environment(release: Release) -> RunPodEnvironment:
    return RunPodEnvironment.model_validate_json(release.resource("runpod_environment").read_bytes())


def runpod_root(paths: AppPaths) -> Path:
    return private_directory(paths.state / "jobs" / "runpod")


def studio_ssh_identity(paths: AppPaths) -> SshIdentity:
    return SshIdentity.ensure(paths.control / "ssh")


def computer_name() -> str:
    """This Mac's name as Sharing settings show it."""
    return subprocess.run(
        ("/usr/sbin/scutil", "--get", "ComputerName"), check=True, capture_output=True, text=True, timeout=5,
    ).stdout.strip()


def runpod_key_name(computer: str) -> str:
    """The name of a key RunPod issues to Studio by email code; RunPod allows 64 characters."""
    return f"Feedbax Studio ({computer[:47]})"


def runpod_credentials(release: Release) -> LauncherCredentials:
    """The launcher's Keychain item for the RunPod account's key."""
    return LauncherCredentials(release.resource("launcher"), "runpod")


def load_remote_runs(
    paths: AppPaths, release: Release, *, credentials: CredentialStore | None = None,
) -> StudioRemoteRuns:
    """The app's owner of remote runs, with the machines in Studio's settings; ``credentials`` defaults to
    :func:`runpod_credentials`."""
    environment = runpod_environment(release)
    root = runpod_root(paths)
    approval = DesktopApproval(root / "studio-approval.json", release.resource("launcher"))
    transport = SubprocessRunPodTransport()
    runpod = RunPodConnection(
        credentials if credentials is not None else runpod_credentials(release),
        partial(check_runpod_account, transport),
        partial(_runpod_venue, paths, environment, release, root, transport, approval),
        RunPodEmailCodes(transport, runpod_key_name(computer_name())),
    )
    remote = StudioRemoteRuns(
        (), (), attest=approval, spending=approval, runpod=runpod,
        machines=SettingsMachines(paths.settings, environment.platform), controllers=(root / "controller",),
    )
    approval.spend = remote.session_spend
    return remote


def _sealed_source(environment: RunPodEnvironment, release: Release) -> SealedRepoSnapshot:
    source = release.resource("feedbax_project")
    record = environment.snapshot
    if record.dirty or record.commit != release.document["source_commit"]:
        raise ValueError("The RunPod snapshot must match the installed Studio source commit.")
    verify_repo_snapshot(source, content_sha256=record.content_sha256, file_count=record.file_count)
    provenance, revision = load_and_verify_provenance(source / "feedbax")
    if revision != record.commit or hashlib.sha256(provenance).hexdigest() != record.distribution_provenance_sha256:
        raise ValueError("The RunPod snapshot provenance differs from the installed release.")
    return SealedRepoSnapshot("feedbax", source, source, record)


def _open_projects(controller: Path) -> tuple[ProjectLock, ...]:
    """The projects of the sessions the driver at ``controller`` has not closed."""
    return tuple(
        record.launch.request.project for record in session_records(controller)
        if record.phase != "closed" and record.launch.request.project is not None
    )


def _runpod_venue(
    paths: AppPaths, environment: RunPodEnvironment, release: Release, root: Path,
    transport: SubprocessRunPodTransport, approval: DesktopApproval, api_key: str,
) -> tuple[StudioVenue, ...]:
    cutoff = NativeRunPodCutoff(environment.workspace, environment.bootstrap_python)
    acquisition = RunPodAcquisition(
        root / "provider", transport, api_key=api_key, identity=studio_ssh_identity(paths), running_cutoff=cutoff,
    )
    provider = RunPodSessionProvider(
        acquisition, environment, _sealed_source(environment, release),
        lock_uv=release.resource("uv"), install_timeout=480, open_projects=partial(_open_projects, root / "controller"),
    )
    driver = SessionDriver(root / "controller", provider, verify_authorization=approval.verify)

    def review_quote(request: SessionRequest) -> StudioVenueQuote:
        facts = provider.review_quote(request)
        stock = facts["availability"]
        if not isinstance(stock, str):
            raise SessionError("RunPod did not report stock for this offer.")
        return StudioVenueQuote(
            provider.hourly_microusd(request), {"cloud": "Secure", "region": "Any", "stock": stock.title()},
        )

    return (StudioVenue(
        driver, environment.digest, provider.jobs, approval.quote_seconds,
        review_quote=review_quote, seal_project=provider.seal_project,
        offers=partial(acquisition.catalog, environment.platform.cuda_version),
    ),)
