"""Have the process's file feed find files a test changes, as its watcher would, and wait until every follower of the
feed (compile sessions, folder states) has heard of them: an in-process test does not wait for the operating system's
watcher. Only a file the feed watches, or a new file in a folder it follows, is found changed."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from feedbax.file_feed import process_files
from tests.support.hang import HANG_SECONDS


@contextmanager
def changing(*paths: Path) -> Iterator[None]:
    """The block changes ``paths``, a folder standing for every file under it: the feed holds their stamps before it,
    and on leaving it, the feed's followers have heard of what changed."""
    files, follower = process_files()

    def names() -> list[str]:
        each = [file for path in paths for file in (path.rglob("*") if path.is_dir() else (path,)) if not file.is_dir()]
        return list({name for path in each for name in (str(path), str(path.parent.resolve() / path.name))})

    before = names()
    with files.handle() as handle:
        handle.read(before)
        yield
        _, cursor = handle.read(set(before) | set(names()))
    assert follower.delivered(cursor, HANG_SECONDS)
