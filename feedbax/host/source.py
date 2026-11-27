"""Identify the package bytes supplying a local Host."""

from hashlib import sha256
from pathlib import Path
from typing import TypedDict


class HostSource(TypedDict):
    package: str
    sha256: str


BUILD_WRITTEN = frozenset({"_distribution_provenance.json"})
"""Files a build adds to the package, which are not its source."""


def host_source(package: Path = Path(__file__).resolve().parents[1]) -> HostSource:
    """Identify the Feedbax package at ``package``, by default the one this process imports."""
    identity = sha256()
    for path in sorted(package.rglob("*")):
        if (
            path.suffix in {".py", ".json", ".yaml", ".yml", ".feedbax", ".sh"} and path.name not in BUILD_WRITTEN
            and path.is_file()
        ):
            identity.update(path.relative_to(package).as_posix().encode())
            identity.update(b"\0")
            identity.update(sha256(path.read_bytes()).digest())
    return {"package": str(package), "sha256": identity.hexdigest()}
