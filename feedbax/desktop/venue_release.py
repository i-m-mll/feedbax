"""Stage the source and uv toolchains shipped with a Studio release."""

from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from feedbax.orchestration.repo_snapshot import seal_repo_snapshot
from feedbax.orchestration.runpod_session import RunPodEnvironment
from feedbax.orchestration.runpod_session_provider import RunPodPlatform

UV_VERSION = "0.13.8"
UV_MACOS_SHA256 = "f98066c132dc37b83a8861f9b538d732b5aad41d3b3a69e47abf27cdaef842a9"
UV_SHA256 = "4a7607589912d9c20e86b860b032f7c7f2913c9a3e76f46aef136885387452b8"

RUNPOD_IMAGE_TAG = "runpod/pytorch:1.0.3-cu1281-torch290-ubuntu2204"
RUNPOD_IMAGE = "runpod/pytorch@sha256:fb935dcd4cba5f8d819e47bbd71dff77756b02c419a45224d1b954eb565700f7"
RUNPOD_CUDA_VERSION = "12.8"
RUNPOD_MIN_DRIVER_MAJOR = 570
RUNPOD_PLATFORM = RunPodPlatform(
    image=RUNPOD_IMAGE, cuda_version=RUNPOD_CUDA_VERSION, min_driver_major=RUNPOD_MIN_DRIVER_MAJOR,
    min_compute_capability="5.2", ephemeral_disk_gb=40, startup_seconds=300,
)
"""Written by ``scripts/pin_runpod_image.py``; the remote smoke run qualifies a new pin. JAX on CUDA 12 supports compute
capability 5.2 and newer; CUDA 12.8 needs driver 570. A fresh host can take minutes to pull the image, so the opening gets
the 300 s maximum until a measured opening sets it."""


def stage_runpod_venue(source: Path, destination: Path, revision: str, uv_linux: Path) -> None:
    destination.mkdir()
    toolchain = destination / "uv"
    shutil.copyfile(uv_linux, toolchain)
    with toolchain.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != UV_SHA256:
            raise ValueError(f"RunPod requires the qualified Linux x86-64 uv {UV_VERSION} binary.")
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
        uv_version=UV_VERSION, uv_sha256=UV_SHA256, snapshot=snapshot.record,
        backend="gpu", groups=("mjx-warp",), extras=("web",),
    )
    (destination / "environment.json").write_text(environment.model_dump_json() + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("revision")
    parser.add_argument("uv_linux", type=Path)
    parser.add_argument("uv_macos", type=Path)
    arguments = parser.parse_args()
    stage_runpod_venue(arguments.source, arguments.destination, arguments.revision, arguments.uv_linux)
    with arguments.uv_macos.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != UV_MACOS_SHA256:
            raise ValueError(f"Studio requires the qualified macOS arm64 uv {UV_VERSION} binary.")
    shutil.copy(arguments.uv_macos, arguments.destination.parent / "uv").chmod(0o755)


if __name__ == "__main__":
    main()
