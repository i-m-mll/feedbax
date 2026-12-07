"""Pin the RunPod image a Studio release runs on: resolve an official RunPod image tag to its digest and CUDA version.

Reads Docker Hub anonymously and rewrites the pin in ``feedbax/desktop/venue_release.py``. Commit the change; the remote
smoke run qualifies the new pin. A pin on another CUDA version needs ``--min-driver``, the oldest driver that runs it.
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
    cuda_version: str


def resolve(tag: str, client: httpx.Client) -> Pin:
    """The digest ``tag`` names now, with the CUDA version its linux/amd64 image declares."""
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
    digest = top.headers["Docker-Content-Digest"]
    manifest = top.json()
    if "manifests" in manifest:
        (entry,) = (
            entry for entry in manifest["manifests"]
            if (entry.get("platform", {}).get("architecture"), entry.get("platform", {}).get("os")) == ("amd64", "linux")
        )
        manifest = get(f"manifests/{entry['digest']}").json()
    config = get(f"blobs/{manifest['config']['digest']}").json()
    environment = dict(item.split("=", 1) for item in config["config"].get("Env", []))
    cuda = re.match(r"([0-9]+\.[0-9]+)", environment.get("CUDA_VERSION", ""))
    if cuda is None:
        raise ValueError(f"{tag} declares no CUDA_VERSION.")
    return Pin(tag, f"{repository}@{digest}", cuda.group(1))


def _assignment(name: str, value: str | int) -> tuple[re.Pattern[str], str]:
    text = f'"{value}"' if isinstance(value, str) else str(value)
    return re.compile(rf"^{name} = .*$", re.MULTILINE), f"{name} = {text}"


def write_pin(source: str, pin: Pin, min_driver: int | None) -> str:
    current = re.search(r'^RUNPOD_CUDA_VERSION = "([^"]+)"$', source, re.MULTILINE)
    if current is None:
        raise ValueError("The pin file has no RUNPOD_CUDA_VERSION.")
    if current.group(1) != pin.cuda_version and min_driver is None:
        raise ValueError(f"{pin.tag} uses CUDA {pin.cuda_version}, not {current.group(1)}: give --min-driver.")
    values: dict[str, str | int] = {
        "RUNPOD_IMAGE_TAG": pin.tag, "RUNPOD_IMAGE": pin.image, "RUNPOD_CUDA_VERSION": pin.cuda_version,
    }
    if min_driver is not None:
        values["RUNPOD_MIN_DRIVER_MAJOR"] = min_driver
    for name, value in values.items():
        pattern, line = _assignment(name, value)
        source, count = pattern.subn(line, source)
        if count != 1:
            raise ValueError(f"The pin file has no single {name}.")
    return source


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag", help="an official RunPod image tag, such as runpod/pytorch:1.0.3-cu1281-torch290-ubuntu2204")
    parser.add_argument("--min-driver", type=int, help="the oldest NVIDIA driver major version the image's CUDA runs on")
    arguments = parser.parse_args(argv)
    with httpx.Client(timeout=20, trust_env=False, follow_redirects=True) as client:
        pin = resolve(arguments.tag, client)
    PIN_FILE.write_text(write_pin(PIN_FILE.read_text(encoding="utf-8"), pin, arguments.min_driver), encoding="utf-8")
    print(f"{pin.tag} -> {pin.image} (CUDA {pin.cuda_version})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
