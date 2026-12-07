"""Pin the RunPod image a Studio release runs on: resolve an official RunPod image tag to its digest.

Reads Docker Hub anonymously and rewrites the pin in ``feedbax/desktop/venue_release.py``. Commit the change; the remote
smoke run qualifies the new pin. The platform's CUDA and driver minimums follow the locked JAX runtime, not the image.
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import httpx

from feedbax.orchestration.runpod import DOCKER_HUB_REGISTRY, IMAGE_MANIFEST_TYPES, docker_hub_pull_token

PIN_FILE = Path(__file__).resolve().parents[1] / "feedbax/desktop/venue_release.py"
_TAG = re.compile(r"(runpod/[a-z0-9][a-z0-9_.-]*):([A-Za-z0-9_][A-Za-z0-9_.-]{0,127})")


@dataclass(frozen=True)
class Pin:
    tag: str
    image: str


def resolve(tag: str, client: httpx.Client) -> Pin:
    """The digest ``tag`` names now, once it has a linux/amd64 image."""
    match = _TAG.fullmatch(tag)
    if match is None:
        raise ValueError(f"{tag} is not an official RunPod image tag (runpod/<name>:<tag>).")
    repository, reference = match.groups()
    bearer = docker_hub_pull_token(client, repository)
    if bearer is None:
        raise ValueError(f"Docker Hub gave no read token for {repository}.")
    headers = {"Authorization": f"Bearer {bearer}", "Accept": IMAGE_MANIFEST_TYPES}

    def get(path: str) -> httpx.Response:
        return client.get(f"{DOCKER_HUB_REGISTRY}/v2/{repository}/{path}", headers=headers).raise_for_status()

    top = get(f"manifests/{reference}")
    manifest = top.json()
    if "manifests" in manifest and not any(
        (entry.get("platform", {}).get("architecture"), entry.get("platform", {}).get("os")) == ("amd64", "linux")
        for entry in manifest["manifests"]
    ):
        raise ValueError(f"{tag} has no linux/amd64 image.")
    return Pin(tag, f"{repository}@{top.headers['Docker-Content-Digest']}")


def write_pin(source: str, pin: Pin) -> str:
    for name, value in (("RUNPOD_IMAGE_TAG", pin.tag), ("RUNPOD_IMAGE", pin.image)):
        source, count = re.subn(rf"^{name} = .*$", f'{name} = "{value}"', source, flags=re.MULTILINE)
        if count != 1:
            raise ValueError(f"The pin file has no single {name}.")
    return source


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag", help="an official RunPod image tag, such as runpod/pytorch:1.0.3-cu1281-torch290-ubuntu2204")
    arguments = parser.parse_args(argv)
    with httpx.Client(timeout=20, trust_env=False, follow_redirects=True) as client:
        pin = resolve(arguments.tag, client)
    PIN_FILE.write_text(write_pin(PIN_FILE.read_text(encoding="utf-8"), pin), encoding="utf-8")
    print(f"{pin.tag} -> {pin.image}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
