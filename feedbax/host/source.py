"""Identify the package bytes supplying a local Host."""

from hashlib import sha256
from pathlib import Path
import stat
from typing import TypedDict

from feedbax.validity.occurrence import stamped_sha256


class HostSource(TypedDict):
    package: str
    sha256: str


BUILD_WRITTEN = frozenset({"_distribution_provenance.json"})
"""Files a build adds to the package, which are not its source."""


def host_source(package: Path = Path(__file__).resolve().parents[1]) -> HostSource:
    """Identify the Feedbax package at ``package``, by default the one this process imports.

    The package is listed and its files stamped each time; a file is read only when it is new to the process or its
    stamp has changed since it was last read, so an unchanged package is identified without reading it.
    """
    identity = sha256()
    for path in sorted(package.rglob("*")):
        if path.suffix in {".py", ".json", ".yaml", ".yml", ".feedbax", ".sh"} and path.name not in BUILD_WRITTEN:
            try:
                info = path.stat()
            except FileNotFoundError:
                continue
            if not stat.S_ISREG(info.st_mode):
                continue
            identity.update(path.relative_to(package).as_posix().encode())
            identity.update(b"\0")
            identity.update(bytes.fromhex(stamped_sha256(path, info)))
    return {"package": str(package), "sha256": identity.hexdigest()}
