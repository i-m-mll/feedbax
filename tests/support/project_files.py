"""Have the process's file feed find a file a test changes, as its watcher would, and wait until compile sessions
hear of it: an in-process test does not wait for the operating system's watcher. Only a file the feed watches is
found changed, so a file a compile read but did not name to the feed stays unchanged here too."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from feedbax.file_feed import process_files
from feedbax.project_files import process_digests
from tests.support.host import wait_until


@contextmanager
def changing(*paths: Path) -> Iterator[None]:
    """The block changes ``paths``; on leaving it, compile sessions have heard of the change."""
    digests = process_digests()
    position = digests.position
    yield
    names = list({name for path in paths for name in (str(path), str(path.parent.resolve() / path.name))})
    process_files()[0].read(names)
    wait_until(lambda: digests.changed_since(position, names))
