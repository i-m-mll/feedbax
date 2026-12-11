"""A file source whose watcher reports nothing, so that an in-process test learns of a changed file only by reading
it, and never waits on the operating system."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import sys
from threading import Event
from typing import Literal

import pytest

from feedbax.feeds import Follower
from feedbax import file_feed
from feedbax.file_feed import FileFeed

from feedbax.project_files import process_digests

# A reader of the process's file source, imported so that its name for it is replaced.
import feedbax.validity.kept  # noqa: F401, E402


class _Silent:
    def watch(self, debounce_ms: int, step_ms: int, timeout_ms: int, stop_event) -> Literal["stop"]:
        pause = Event()
        while not stop_event.is_set():
            pause.wait(step_ms / 1000)
        return "stop"

    def close(self) -> None:
        pass


_process_files = file_feed.process_files
_silent: list[tuple[FileFeed, Follower]] = []


def _silent_process_files() -> tuple[FileFeed, Follower]:
    return _silent[-1]


def silent_feed() -> FileFeed:
    return FileFeed(watcher=lambda directories: _Silent())


@contextmanager
def silent_backend_files(monkeypatch: pytest.MonkeyPatch) -> Iterator[FileFeed]:
    """For the block, the process's file source is a silent one: a backend made in it hears of a changed file only
    when something reads the file or says it wrote it."""
    feed = silent_feed()
    # A follower's close waits for its call to the source to return, so a short wait ends the block promptly.
    with feed, Follower(feed.changes, feed.journal.cursor, wait=0.05, name="process-files") as follower:
        for module in list(sys.modules.values()):
            if getattr(module, "process_files", None) is _process_files:
                monkeypatch.setattr(module, "process_files", _silent_process_files)
        _silent.append((feed, follower))
        # The process's digests follow the source they were made over, so those made in the block are not kept.
        process_digests.cache_clear()
        try:
            yield feed
        finally:
            _silent.pop()
            process_digests.cache_clear()
