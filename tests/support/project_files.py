"""Tell the process's file feed of a file a test changed, as a save by the backend does, and wait until every follower
of the feed (compile sessions, folder states) has heard of it: an in-process test does not wait for the operating
system's watcher."""

from pathlib import Path

from feedbax.file_feed import process_files
from tests.support.hang import HANG_SECONDS


def changed(*paths: Path) -> None:
    """Tell of each of ``paths``; a folder stands for every file under it, as a whole saved project."""
    files, follower = process_files()
    each = [file for path in paths for file in (path.rglob("*") if path.is_dir() else (path,)) if not file.is_dir()]
    names = list({name for path in each for name in (str(path), str(path.parent.resolve() / path.name))})
    assert follower.delivered(files.wrote(names), HANG_SECONDS)
