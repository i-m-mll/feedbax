"""Which projects were in use when the Service last stopped, kept so that a Service started by an update knows which
to read again.

A project is in use while a window follows it, a job of it runs, or either did within the backends' idle period. The
read after an update is no use of its project, so one update's read does not make the next update read it again."""

from __future__ import annotations

from collections.abc import Iterable
import logging
from pathlib import Path
import time

from feedbax._private_json import read_private_json, write_private_json
from feedbax.contracts.base import StrictModel
from feedbax.project_location import ProjectFolderLocation

_LOG = logging.getLogger("uvicorn.error")


class UsedProject(StrictModel):
    path: Path
    inode: int
    used: float
    """When it was last used, in seconds since the epoch."""

    @property
    def location(self) -> ProjectFolderLocation:
        return ProjectFolderLocation(self.path, self.inode)


class InUse(StrictModel):
    source: str
    """The SHA-256 of the Feedbax source of the Service that stopped."""
    projects: tuple[UsedProject, ...]

    @classmethod
    def take(cls, path: Path) -> InUse | None:
        """What the last Service kept at ``path``, which is then gone: a Service that ends without keeping any leaves
        none for a later update to read."""
        try:
            return cls.model_validate(read_private_json(path, max_bytes=1024 * 1024))
        except FileNotFoundError:
            return None
        except (OSError, ValueError) as error:
            _LOG.warning("Could not read which projects were in use: %s", error)
            return None
        finally:
            path.unlink(missing_ok=True)

    def write(self, path: Path) -> None:
        write_private_json(path, self.model_dump(mode="json"))


def used_within(period: float, projects: Iterable[UsedProject]) -> tuple[UsedProject, ...]:
    """The last use of each project used within ``period`` seconds, the latest first."""
    now = time.time()
    latest: dict[ProjectFolderLocation, UsedProject] = {}
    for project in sorted(projects, key=lambda project: project.used, reverse=True):
        if now - project.used < period:
            latest.setdefault(project.location, project)
    return tuple(latest.values())
