"""Where a Studio project's folder is: its recorded location, its id, and the locating of a folder, a declaration or an
id for a window or a command. It reads only the filesystem, so the Service routes a ticket without the planner."""

from __future__ import annotations

import fcntl
import os
import re
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cached_property, lru_cache
from pathlib import Path
from threading import Lock
from types import MappingProxyType

from pydantic import Field, TypeAdapter, ValidationError

from feedbax._private_json import read_private_json_value
from feedbax._secure_fs import DirectoryRecord, close_directory_chain, open_directory_chain, recheck_directory_chain
from feedbax.contracts.base import StrictModel, sha256_bytes
from feedbax.contracts.project_inputs import ProjectName
from feedbax.contracts.project_io import PROJECT_DECLARATION_SUFFIX, ProjectReadError, read_text_project_declaration
from feedbax.contracts.refusal import ProjectFolderReplaced, ProjectMissing, Refused
from feedbax.home import KEPT_PROJECT_IDS_VARIABLE


class ProjectFolderInvalid(ValueError):
    """The folder or the requested edit is invalid."""


_FOLDER_ID = TypeAdapter(ProjectName)
CANONICAL_PROJECT_ID = re.compile(r"external-[0-9a-f]{64}")


class KeptProjectId(StrictModel):
    id: str = Field(pattern=f"^{CANONICAL_PROJECT_ID.pattern}$")
    path: Path
    inode: int


_KEPT_PROJECT_IDS = TypeAdapter(list[KeptProjectId])


@lru_cache(maxsize=1)
def _kept_project_ids(file: str | None) -> Mapping[tuple[Path, int], str]:
    if file is None:
        return {}
    try:
        raw = read_private_json_value(Path(file), max_bytes=1024 * 1024)
    except FileNotFoundError:
        return {}
    return MappingProxyType({(entry.path, entry.inode): entry.id for entry in _KEPT_PROJECT_IDS.validate_python(raw)})


@dataclass(frozen=True)
class ProjectFolderLocation:
    """A project folder as it is recorded: its canonical path and its inode. The device number is not part of it,
    because a volume's changes when it is mounted again."""

    path: Path
    inode: int

    @cached_property
    def project_id(self) -> str:
        """The id the Studio home keeps for this folder, or else one derived from its path and inode."""
        kept = _kept_project_ids(os.environ.get(KEPT_PROJECT_IDS_VARIABLE)).get((self.path, self.inode))
        if kept is not None:
            return kept
        locator = os.fsencode(self.path) + b"\0" + str(self.inode).encode("ascii")
        return f"external-{sha256_bytes(locator)}"

    @classmethod
    def selected(cls, path: Path) -> ProjectFolderLocation:
        with project_directory_chain(path) as chain:
            opened, descriptor, info = chain[-1]
            if hasattr(fcntl, "F_GETPATH"):
                # APFS can open a differently cased spelling of the same folder.
                spelling = fcntl.fcntl(descriptor, fcntl.F_GETPATH, bytes(1024))
                opened = Path(os.fsdecode(spelling.split(b"\0", 1)[0]))
            return cls(opened, info.st_ino)

    def verify_declaration(self, *, expected: str | None = None) -> Path:
        """Recognize a Studio project before preparing anything in its environment."""
        with project_directory_chain(self.path) as chain:
            _, directory, info = chain[-1]
            if self.inode != info.st_ino:
                raise Refused(ProjectFolderReplaced())
            try:
                return read_text_project_declaration(self.path, directory, expected=expected)
            except (OSError, ProjectReadError) as error:
                raise ProjectFolderInvalid(str(error)) from error


@contextmanager
def project_directory_chain(path: Path) -> Iterator[list[DirectoryRecord]]:
    try:
        chain = open_directory_chain(
            path, create=False, error_factory=ProjectFolderInvalid, context="Project folder",
        )
    except FileNotFoundError as error:
        raise Refused(ProjectMissing(project=path.name)) from error
    try:
        yield chain
    finally:
        close_directory_chain(chain)


class ProjectLocations:
    """The folders of the projects a process has located: those under ``root``, each folder named to it, and the
    ``recorded`` ones, which are read only when an id is found nowhere else. With a ``local`` folder, that folder is
    the only project."""

    def __init__(
        self, root: Path, *, local: ProjectFolderLocation | None = None,
        recorded: Callable[[], Iterable[ProjectFolderLocation]] = tuple,
    ) -> None:
        self.root = root.resolve()
        self._local = local
        self._recorded = recorded
        self._known: dict[str, ProjectFolderLocation] = {}
        self._lock = Lock()

    def folder(self, folder: Path, expected_inode: int | None = None) -> ProjectFolderLocation:
        """The project folder at ``folder``, an absolute path chosen by the owner, if it is still the one whose inode
        is ``expected_inode``."""
        if not folder.is_absolute() or ".." in folder.parts:
            raise ProjectFolderInvalid("Choose an absolute Studio project folder.")
        try:
            path = folder.parent.resolve(strict=True) / folder.name
        except FileNotFoundError as error:
            raise Refused(ProjectMissing(project=folder.name)) from error
        except (OSError, RuntimeError, ValueError) as error:
            raise ProjectFolderInvalid(str(error)) from error
        location = ProjectFolderLocation.selected(path)
        if location.path == self.root:
            raise ProjectFolderInvalid("Choose an individual Studio project folder.")
        if expected_inode is not None and location.inode != expected_inode:
            raise Refused(ProjectFolderReplaced())
        if not os.access(location.path, os.R_OK | os.W_OK | os.X_OK):
            raise ProjectFolderInvalid("The selected project folder must be readable and writable.")
        return location

    def document(self, file: Path, expected_inode: int | None = None) -> ProjectFolderLocation:
        """The project folder of the declaration ``file``."""
        if not file.is_absolute() or ".." in file.parts or not file.name.endswith(PROJECT_DECLARATION_SUFFIX):
            raise ProjectFolderInvalid("Choose a .feedbax project declaration.")
        return self.folder(file.parent, expected_inode)

    def named(self, project_id: str) -> ProjectFolderLocation:
        """The folder of ``project_id``: a canonical id, or the name of a folder under ``root``."""
        if self._local is not None:
            if project_id not in (self._local.path.name, self._local.project_id):
                raise Refused(ProjectMissing(project=project_id))
            return self._local
        with self._lock:
            location = self._known.get(project_id)
        if location is not None:
            return location
        if CANONICAL_PROJECT_ID.fullmatch(project_id):
            location = self._under_root(project_id) or next(
                (found for found in self._recorded() if found.project_id == project_id), None,
            )
            if location is None:
                raise Refused(ProjectMissing(project=project_id))
            self.remember(location)
            return location
        try:
            _FOLDER_ID.validate_python(project_id)
        except ValidationError as error:
            raise ProjectFolderInvalid("Invalid project name") from error
        return ProjectFolderLocation.selected(self.root / project_id)

    def opened(self, project_id: str) -> ProjectFolderLocation | None:
        """The folder of the project ``project_id``, if this process has already located it."""
        if self._local is not None:
            return self._local if project_id == self._local.project_id else None
        with self._lock:
            return self._known.get(project_id)

    def _under_root(self, project_id: str) -> ProjectFolderLocation | None:
        if not self.root.is_dir():
            return None
        for child in self.root.iterdir():
            if child.is_symlink() or not child.is_dir():
                continue
            try:
                location = ProjectFolderLocation.selected(child)
            except (ProjectFolderInvalid, Refused):
                continue
            if location.project_id == project_id:
                return location
        return None

    def remember(self, location: ProjectFolderLocation) -> None:
        with self._lock:
            self._known[location.project_id] = location

    def forget(self, project_id: str) -> None:
        with self._lock:
            self._known.pop(project_id, None)

    def represented_declaration(self, project_id: str, inode: int) -> Path:
        """The declaration of the project a window represents, if its folder is still the one whose inode is
        ``inode``."""
        location = self.named(project_id)
        if location.inode != inode:
            raise Refused(ProjectFolderReplaced())
        with project_directory_chain(location.path) as chain:
            _, directory, info = chain[-1]
            if info.st_ino != inode:
                raise Refused(ProjectFolderReplaced())
            try:
                declaration = read_text_project_declaration(location.path, directory)
            except ProjectReadError as error:
                raise ProjectFolderInvalid(str(error)) from error
            recheck_directory_chain(chain, error_factory=ProjectFolderInvalid, context="Project folder")
            return declaration
