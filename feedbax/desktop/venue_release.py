"""Stage the Feedbax project shipped with a Studio release, describe the RunPod environment, and check the release's
macOS uv against its pin."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import feedbax
from feedbax.host.source import host_source
from feedbax.orchestration.repo_snapshot import seal_repo_snapshot
from feedbax.orchestration.runpod_session import RunPodEnvironment
from feedbax.orchestration.runpod_session_provider import RunPodPlatform

UV_VERSION = "0.13.8"
UV_URL = "https://github.com/astral-sh/uv/releases/download/{version}/uv-{target}.tar.gz"
UV_MACOS_SHA256 = "f98066c132dc37b83a8861f9b538d732b5aad41d3b3a69e47abf27cdaef842a9"
UV_SHA256 = "4a7607589912d9c20e86b860b032f7c7f2913c9a3e76f46aef136885387452b8"
"""The ``uv`` binary in the Linux x86-64 archive, which a machine fetches from ``UV_URL``."""

RUNPOD_IMAGE_TAG = "runpod/pytorch:1.0.3-cu1281-torch290-ubuntu2204"
RUNPOD_IMAGE = "runpod/pytorch@sha256:fb935dcd4cba5f8d819e47bbd71dff77756b02c419a45224d1b954eb565700f7"
"""Written by ``scripts/pin_runpod_image.py``; the remote smoke run qualifies a new pin."""
RUNPOD_PLATFORM = RunPodPlatform(
    image=RUNPOD_IMAGE, cuda_version="13.0", min_driver_major=580,
    min_compute_capability="5.2", ephemeral_disk_gb=40, startup_seconds=600,
)
"""The venue runs the locked ``jax[cuda13]``, which brings its own CUDA 13 runtime and needs a host on CUDA 13.0 or
newer with driver 580 or newer, whatever CUDA the image carries. JAX on CUDA supports compute capability 5.2 and newer.
One measured opening took 221 s; a pod is allowed 600 s from creation to answering SSH."""


def stage_feedbax_project(source: Path, project: Path, environment_path: Path, revision: str) -> None:
    """Snapshot `source` at `revision` as the release's read-only Feedbax project at `project`, refusing one whose
    ``feedbax`` package differs from the Feedbax this process imports, which is the release's own; and describe at
    `environment_path` the RunPod environment that ships it."""
    with TemporaryDirectory(prefix=".feedbax-project-", dir=project.parent) as directory:
        snapshot = seal_repo_snapshot(
            "feedbax", source, snapshot_parent=directory, exclude_gitlinks=("vendor/window-shell",),
        )
        if snapshot.record.dirty or snapshot.record.commit != revision:
            raise ValueError("The release's Feedbax project differs from the Studio release commit.")
        snapshot.staging_root.chmod(0o755)
        snapshot.staging_root.rename(project).chmod(0o555)
    if host_source(project / "feedbax")["sha256"] != host_source(Path(feedbax.__file__).parent)["sha256"]:
        raise ValueError("The release's Feedbax project differs from the Feedbax the release runs.")
    environment = RunPodEnvironment(
        platform=RUNPOD_PLATFORM, workspace="/root/feedbax-m4", bootstrap_python="/usr/bin/python3.12",
        uv_version=UV_VERSION, uv_url=UV_URL.format(version=UV_VERSION, target="x86_64-unknown-linux-gnu"),
        uv_sha256=UV_SHA256, snapshot=snapshot.record,
        backend="gpu", groups=("mjx-warp",), extras=("web",),
    )
    environment_path.parent.mkdir(exist_ok=True)
    environment_path.write_text(environment.model_dump_json() + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("project", type=Path, help="where the release's Feedbax project goes")
    parser.add_argument("environment", type=Path, help="where the RunPod environment's description goes")
    parser.add_argument("revision")
    parser.add_argument("uv_macos", type=Path, help="the macOS uv staged unsigned in the release")
    arguments = parser.parse_args()
    stage_feedbax_project(arguments.source, arguments.project, arguments.environment, arguments.revision)
    with arguments.uv_macos.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != UV_MACOS_SHA256:
            raise ValueError(f"Studio (macOS arm64) requires the qualified uv {UV_VERSION} binary.")


if __name__ == "__main__":
    main()
