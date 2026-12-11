"""A file source whose watcher reports nothing, so that an in-process test learns of a changed file only by reading
it, and never waits on the operating system."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from threading import Event
from typing import Literal

import pytest

from feedbax.feeds import Follower
from feedbax.file_feed import FileFeed
from feedbax.validity import kept


class _Silent:
    def watch(self, debounce_ms: int, step_ms: int, timeout_ms: int, stop_event) -> Literal["stop"]:
        pause = Event()
        while not stop_event.is_set():
            pause.wait(step_ms / 1000)
        return "stop"

    def close(self) -> None:
        pass


def silent_feed() -> FileFeed:
    return FileFeed(watcher=lambda directories: _Silent())


@contextmanager
def silent_backend_files(monkeypatch: pytest.MonkeyPatch) -> Iterator[FileFeed]:
    """For the block, the process's file source is a silent one: a backend made in it hears of a changed file only
    when something reads the file."""
    feed = silent_feed()
    # A follower's close waits for its call to the source to return, so a short wait ends the block promptly.
    with feed, Follower(feed.changes, feed.journal.cursor, wait=0.05, name="kept-validity-files") as follower:
        monkeypatch.setattr(kept, "_backend_files", lambda: (feed, follower))
        yield feed
