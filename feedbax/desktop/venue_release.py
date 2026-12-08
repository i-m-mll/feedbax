"""Stage the RunPod source shipped with a Studio release and check its macOS uv against its pin."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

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


def stage_runpod_venue(source: Path, destination: Path, revision: str) -> None:
    """Snapshot `source` at `revision` into `destination` beside its Feedbax wheel, and describe the RunPod
    environment."""
    (wheel,) = (destination / "wheel").iterdir()
    with wheel.open("rb") as stream:
        wheel_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    with TemporaryDirectory(prefix=".runpod-source-", dir=destination.parent) as directory:
        snapshot = seal_repo_snapshot(
            "feedbax", source, snapshot_parent=directory, exclude_gitlinks=("vendor/window-shell",),
        )
        if snapshot.record.dirty or snapshot.record.commit != revision:
            raise ValueError("The RunPod venue source differs from the Studio release commit.")
        snapshot.staging_root.chmod(0o755)
        snapshot.staging_root.rename(destination / "source").chmod(0o555)
    environment = RunPodEnvironment(
        platform=RUNPOD_PLATFORM, workspace="/root/feedbax-m4", bootstrap_python="/usr/bin/python3.12",
        uv_version=UV_VERSION, uv_url=UV_URL.format(version=UV_VERSION, target="x86_64-unknown-linux-gnu"),
        uv_sha256=UV_SHA256, snapshot=snapshot.record, feedbax_wheel_sha256=wheel_sha256,
        backend="gpu", groups=("mjx-warp",), extras=("web",),
    )
    (destination / "environment.json").write_text(environment.model_dump_json() + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument(
        "destination", type=Path, help="the release's runpod folder, holding its Feedbax wheel",
    )
    parser.add_argument("revision")
    parser.add_argument("uv_macos", type=Path, help="the macOS uv staged unsigned beside the runpod folder")
    arguments = parser.parse_args()
    stage_runpod_venue(arguments.source, arguments.destination, arguments.revision)
    with arguments.uv_macos.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != UV_MACOS_SHA256:
            raise ValueError(f"Studio (macOS arm64) requires the qualified uv {UV_VERSION} binary.")


if __name__ == "__main__":
    main()
