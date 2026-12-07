"""Compose the installed Studio service's owner of remote runs, with the RunPod venue while an account is connected."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
import hashlib
from pathlib import Path
import subprocess
from typing import Annotated, Literal

from pydantic import Field

from feedbax._distribution_provenance import load_and_verify_provenance
from feedbax.contracts.base import StrictModel
from feedbax.contracts.execution_target import SessionTargetProfile
from feedbax.desktop.attestation import DesktopApproval
from feedbax.desktop.credentials import LauncherCredentials
from feedbax._private_json import read_private_json
from feedbax.desktop.release import AppPaths, Release
from feedbax.host.io import private_directory
from feedbax.orchestration.repo_snapshot import SealedRepoSnapshot, verify_repo_snapshot
from feedbax.orchestration.runpod import SubprocessRunPodTransport
from feedbax.orchestration.runpod_account import RunPodEmailCodes, check_runpod_account
from feedbax.orchestration.runpod_cutoff import NativeRunPodCutoff
from feedbax.orchestration.runpod_session import RunPodEnvironment, RunPodSessionProvider
from feedbax.orchestration.runpod_session_provider import RunPodAcquisition, RunPodResources, SshIdentity
from feedbax.orchestration.session import Positive, SessionDriver, SessionError, SessionRequest
from feedbax.web.services.remote_runs import StudioRemoteRuns, StudioVenue, StudioVenueQuote
from feedbax.web.services.runpod_connection import CredentialStore, RunPodConnection


class DesktopRunPod(StrictModel):
    schema_id: Literal["feedbax.desktop.runpod.v1"]
    profiles: Annotated[tuple[SessionTargetProfile, ...], Field(min_length=1)]
    authorization_seconds: Positive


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


def _no_venue(_key: str) -> tuple[StudioVenue, ...]:
    return ()


def desktop_runpod(paths: AppPaths) -> DesktopRunPod | None:
    try:
        document = read_private_json(paths.control / "runpod.json")
    except FileNotFoundError:
        return None
    # The key is the RunPod account's, kept by the launcher, and the SSH identity is Studio's own;
    # an earlier file named where to read each.
    document.pop("runpod_config", None)
    document.pop("ssh_identity", None)
    return DesktopRunPod.model_validate(document)


def load_remote_runs(
    paths: AppPaths, release: Release, *, credentials: CredentialStore | None = None,
) -> StudioRemoteRuns:
    """The app's owner of remote runs; ``credentials`` defaults to the launcher's Keychain item for RunPod."""
    config = desktop_runpod(paths)
    root = private_directory(paths.state / "jobs" / "runpod")
    approval = DesktopApproval(root / "studio-approval.json", release.resource("launcher"))
    transport = SubprocessRunPodTransport()
    profiles: list[SessionTargetProfile] = []
    compose: Callable[[str], tuple[StudioVenue, ...]] = _no_venue
    if config is not None:
        environment = RunPodEnvironment.model_validate_json(release.resource("runpod_environment").read_bytes())
        source = release.resource("runpod_source")
        record = environment.snapshot
        if record.dirty or record.commit != release.document["source_commit"]:
            raise ValueError("The RunPod snapshot must match the installed Studio source commit.")
        verify_repo_snapshot(
            source, content_sha256=record.content_sha256, file_count=record.file_count,
        )
        provenance, revision = load_and_verify_provenance(source / "feedbax")
        if revision != record.commit or hashlib.sha256(provenance).hexdigest() != record.distribution_provenance_sha256:
            raise ValueError("The RunPod snapshot provenance differs from the installed release.")
        for profile in config.profiles:
            if profile.driver != RunPodSessionProvider.target:
                raise ValueError("Studio RunPod profiles must use the RunPod session driver.")
            # A saved desktop profile can predate the any-region offer.
            resources = RunPodResources.model_validate({
                key: value for key, value in profile.resources.items() if key != "datacenter"
            })
            profiles.append(profile.model_copy(update={
                "resources": resources.model_dump(mode="json"),
            }))
        compose = partial(_runpod_venue, config, paths, environment, SealedRepoSnapshot("feedbax", source, source, record),
                          release, root, transport, approval)
    runpod = RunPodConnection(
        credentials if credentials is not None else LauncherCredentials(release.resource("launcher"), "runpod"),
        partial(check_runpod_account, transport), compose, RunPodEmailCodes(transport, runpod_key_name(computer_name())),
    )
    remote = StudioRemoteRuns(profiles, (), attest=approval, spending=approval, runpod=runpod)
    approval.spend = remote.session_spend
    return remote


def _runpod_venue(
    config: DesktopRunPod, paths: AppPaths, environment: RunPodEnvironment, snapshot: SealedRepoSnapshot, release: Release,
    root: Path, transport: SubprocessRunPodTransport, approval: DesktopApproval, api_key: str,
) -> tuple[StudioVenue, ...]:
    cutoff = NativeRunPodCutoff(environment.workspace, environment.bootstrap_python)
    acquisition = RunPodAcquisition(
        root / "provider", transport, api_key=api_key,
        identity=studio_ssh_identity(paths), running_cutoff=cutoff,
    )
    provider = RunPodSessionProvider(
        acquisition, environment, snapshot,
        uv_binary=release.resource("runpod_uv"), install_timeout=480,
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
        driver, environment.digest, provider.jobs, config.authorization_seconds,
        review_quote=review_quote, seal_project=provider.seal_project,
    ),)
