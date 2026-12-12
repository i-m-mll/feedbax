"""The Store's trash: what a removal takes out of a Store waits in ``trash/<record>/`` under the path it had there.

``<record>`` is the digest of the removal's retirement record. A removal moves each file into its record's folder by
rename, or unlinks it when the project keeps nothing removed (Keep Removed is none). Nothing reads from the trash: a
read that misses an object the trash holds raises `InTrash`, which names the record, `feedbax store restore`
moves a record's files back, and a collection or `feedbax store gc --empty` deletes them.
"""

from __future__ import annotations

from collections.abc import Iterator
import os
from pathlib import Path
import shutil

from feedbax._atomic import sync_directory
from feedbax.contracts.refusal import ObjectInTrash, StoreUnreadable

TRASH = "trash"


class InTrash(FileNotFoundError):
    """A read of a Store file that a removal moved to the trash. It is a missing file to every reader, and its refusal
    names the removal."""

    def __init__(self, record: str, path: Path) -> None:
        super().__init__(f"removed to the trash by {record}: {path}")
        self.record = record
        self.filename = str(path)

    def refusal(self) -> ObjectInTrash:
        return ObjectInTrash(record=self.record)


def unreadable(error: Exception) -> ObjectInTrash | StoreUnreadable:
    """The refusal of a Store read that failed: the removal holding the object it missed, else the failure."""
    return error.refusal() if isinstance(error, InTrash) else StoreUnreadable(detail=str(error))


def folder(root: Path, record: str) -> Path:
    return root / TRASH / record


def records(root: Path) -> list[str]:
    """The records the trash of the Store at ``root`` holds files of."""
    try:
        return sorted(name for name in os.listdir(root / TRASH) if not name.startswith("."))
    except FileNotFoundError:
        return []


def trashed(root: Path, relative: Path) -> str | None:
    """The record whose folder holds the Store file at ``relative``, if one does. Made only on a read that missed."""
    for record in records(root):
        if os.path.lexists(folder(root, record) / relative):
            return record
    return None


class Remover:
    """Takes files out of the Store at ``root`` for the removal ``record``: into its trash folder when ``keep``, else
    unlinked. Repeating a removal is safe."""

    def __init__(self, root: Path, record: str, *, keep: bool) -> None:
        self.root = root
        self.folder = folder(root, record) if keep else None
        self._parents: set[Path] = set()

    @classmethod
    def resumed(cls, root: Path, record: str) -> Remover:
        """The remover of an interrupted removal: it keeps what it removes if it had made its folder."""
        return cls(root, record, keep=folder(root, record).is_dir())

    def open(self) -> None:
        """Make the record's folder, before anything that names the removal is written."""
        if self.folder is not None:
            self.folder.mkdir(parents=True, exist_ok=True)
            sync_directory(self.folder.parent)

    def remove(self, relative: str) -> None:
        source = self.root / relative
        if self.folder is None:
            try:
                source.unlink()
            except FileNotFoundError:
                return
        else:
            target = self.folder / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.rename(source, target)
            except FileNotFoundError:
                return
            self._parents.add(target.parent)
        self._parents.add(source.parent)

    def close(self) -> None:
        """Sync every folder a file left or entered."""
        for parent in sorted(self._parents, key=lambda path: len(path.parts), reverse=True):
            if parent.exists():
                sync_directory(parent)
        self._parents.clear()


def files(root: Path, record: str) -> Iterator[str]:
    """Every file the record's folder holds, by its path in the Store."""
    base = folder(root, record)
    for directory, _, names in os.walk(base):
        for name in names:
            yield (Path(directory) / name).relative_to(base).as_posix()


def put_back(root: Path, record: str) -> list[str]:
    """Move every file of the record's folder back to its path in the Store, and delete the folder; the paths moved.
    A path the Store has again (an object written again since) keeps what is there."""
    moved = []
    parents: set[Path] = set()
    for relative in sorted(files(root, record)):
        source, target = folder(root, record) / relative, root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if os.path.lexists(target):
            source.unlink()
        else:
            os.rename(source, target)
            moved.append(relative)
        parents.add(target.parent)
    for parent in sorted(parents, key=lambda path: len(path.parts), reverse=True):
        sync_directory(parent)
    empty(root, record)
    return moved


def empty(root: Path, record: str) -> None:
    """Delete the record's folder and what it holds."""
    base = folder(root, record)
    if not base.exists():
        return
    shutil.rmtree(base)
    sync_directory(base.parent)
