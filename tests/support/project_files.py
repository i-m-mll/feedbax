"""Tell the process's file feed of a file a test changed, as a save by the backend does, and wait until compile
sessions hear of it: an in-process test does not wait for the operating system's watcher."""

from pathlib import Path

from feedbax.file_feed import process_files
from feedbax.project_files import process_digests
from tests.support.host import wait_until


def changed(*paths: Path) -> None:
    digests = process_digests()
    position = digests.position
    names = list({name for path in paths for name in (str(path), str(path.parent.resolve() / path.name))})
    process_files()[0].wrote(names)
    wait_until(lambda: digests.changed_since(position, names))
