"""When each project was last used at this home, so that a Service started by an update knows which to read again.

A project is used while a window follows it, a command reads it or a job of it runs. The read after an update is no
use of its project. Each use is recorded as the Service learns of it, so the record outlives a Service that does not
end by itself; an entry goes once it is older than the home's Plan After Update."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from datetime import timedelta
import logging
from pathlib import Path
from threading import Lock
import time

from feedbax._private_json import read_private_json, write_private_json
from feedbax.contracts.base import StrictModel
from feedbax.project_location import ProjectFolderLocation

_MAX_BYTES = 1024 * 1024
_LOG = logging.getLogger("uvicorn.error")


class UsedProject(StrictModel):
    path: Path
    inode: int
    used: float
    """When it was last used, in seconds since the epoch."""

    @property
    def location(self) -> ProjectFolderLocation:
        return ProjectFolderLocation(self.path, self.inode)


class _Record(StrictModel):
    source: str | None = None
    """The SHA-256 of the Feedbax source of the last Service to start."""
    projects: tuple[UsedProject, ...] = ()
    """The latest used first."""


class LastUses:
    """The home's record, in the file at ``path``, of the projects used within ``period``, which is read at each
    change. Only the home's one Service writes it. Losing it costs only the next update's read, so a record that cannot
    be read or written is logged and refuses nothing."""

    def __init__(self, path: Path, period: Callable[[], timedelta]) -> None:
        self._path = path
        self._period = period
        self._lock = Lock()
        self._record = _Record()
        try:
            self._record = _Record.model_validate(read_private_json(path, max_bytes=_MAX_BYTES))
        except FileNotFoundError:
            pass
        except (OSError, ValueError) as error:
            _LOG.warning("Could not read when projects were last used: %s", error)

    def started(self, source: str) -> tuple[UsedProject, ...]:
        """Record that the Service that runs ``source`` started, and give the projects to read again, the latest used
        first: none unless the last Service ran other source."""
        with self._lock:
            updated = self._record.source not in (None, source)
            self._change(source, ())
            return self._record.projects if updated else ()

    def used(self, projects: Iterable[UsedProject]) -> None:
        with self._lock:
            self._change(self._record.source, projects)

    def _change(self, source: str | None, projects: Iterable[UsedProject]) -> None:
        try:
            since = time.time() - self._period().total_seconds()
            latest: dict[Path, UsedProject] = {}
            for project in sorted((*projects, *self._record.projects), key=lambda each: each.used, reverse=True):
                if project.used > since:
                    latest.setdefault(project.path, project)
            record = _Record(source=source, projects=tuple(latest.values()))
            if record != self._record:
                self._record = record
                write_private_json(self._path, record.model_dump(mode="json"))
        except (OSError, ValueError) as error:
            _LOG.warning("Could not record when projects were last used: %s", error)
