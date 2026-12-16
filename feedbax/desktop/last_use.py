"""When each project was last used at this home, so that a Service started by an update knows which to read again.

A project is used while a window follows it, a command reads it or a job of it runs. The read after an update is no
use of its project. Each use is recorded as the Service learns of it, so the record outlives a Service that does not
end by itself; an entry goes once it is older than the home's Plan After Update. Each entry also says under which
source its project was last read again, recorded when that read has ended, so that one cut short is made again."""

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
    read: str | None = None
    """The SHA-256 of the Feedbax source under which it was last read again after an update; None before one has been."""

    @property
    def location(self) -> ProjectFolderLocation:
        return ProjectFolderLocation(self.path, self.inode)


class _Record(StrictModel):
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

    def unread(self, source: str) -> tuple[UsedProject, ...]:
        """The projects used within the period that have not been read again under ``source``, the latest used
        first."""
        with self._lock:
            since = self._since()
            return tuple(project for project in self._record.projects if project.used > since and project.read != source)

    def used(self, projects: Iterable[UsedProject]) -> None:
        with self._lock:
            read = {(project.path, project.inode): project.read for project in self._record.projects}
            self._change(
                project.model_copy(update={"read": read.get((project.path, project.inode))}) for project in projects
            )

    def read(self, project: UsedProject, source: str) -> None:
        """Record that ``project`` has been read again under ``source``. It is no use of the project."""
        with self._lock:
            self._change(
                each.model_copy(update={"read": source})
                for each in self._record.projects if (each.path, each.inode) == (project.path, project.inode)
            )

    def _since(self) -> float:
        return time.time() - self._period().total_seconds()

    def _change(self, projects: Iterable[UsedProject]) -> None:
        try:
            since = self._since()
            latest: dict[Path, UsedProject] = {}
            for project in sorted((*projects, *self._record.projects), key=lambda each: each.used, reverse=True):
                if project.used > since:
                    latest.setdefault(project.path, project)
            record = _Record(projects=tuple(latest.values()))
            if record != self._record:
                self._record = record
                write_private_json(self._path, record.model_dump(mode="json"))
        except (OSError, ValueError) as error:
            _LOG.warning("Could not record when projects were last used: %s", error)
