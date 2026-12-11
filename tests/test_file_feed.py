"""The file source tells its followers of a changed file without polling, once per change, and reads again after a loss."""

from __future__ import annotations

import os
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from threading import Event
from typing import Literal

import pytest

from feedbax.feeds import Changed, Follower
from feedbax.file_feed import FileFeed, Watcher, notify_watcher
from tests.support.hang import HANG_SECONDS
from tests.support.host import wait_until


class _Started:
    """A watcher factory that tells when the last watcher it made is waiting with no restart asked of it.

    A watcher waits only after its scan, so once that holds after the feed's last ``read`` or ``follow``, nothing
    stats a file until the operating system reports one."""

    def __init__(self, make: Callable[[list[str]], Watcher] = notify_watcher):
        self.make = make
        self.interrupts: list[list] = []

    def __call__(self, directories: list[str]) -> Watcher:
        watcher = self.make(directories)
        interrupt: list = []
        self.interrupts.append(interrupt)
        inner = watcher.watch

        class Signalling:
            def watch(self, debounce_ms: int, step_ms: int, timeout_ms: int, stop_event):
                interrupt.append(stop_event)
                return inner(debounce_ms, step_ms, timeout_ms, stop_event)

            def close(self):
                watcher.close()

        return Signalling()

    def started(self, count: int = 1) -> bool:
        """Wait until at least ``count`` watchers were made and the last is waiting with no restart asked of it."""
        return wait_until(
            lambda: len(self.interrupts) >= count and bool(last := self.interrupts[-1]) and not last[0].is_set()
        )


def _drained(feed: FileFeed, folder: Path) -> None:
    """Write a file in a followed ``folder`` and wait until the feed tells it: the operating system reports events in
    order, so every event of the files written before it has then been handled."""
    marker = folder / "marker"
    cursor = feed.journal.cursor
    marker.write_text("marker")
    for _ in range(int(HANG_SECONDS / 0.5)):
        answer = feed.changes(cursor, 0.5)
        assert isinstance(answer, Changed)
        if str(marker) in answer.names:
            return
    raise AssertionError("the feed did not tell the marker file")


def _project(root: Path) -> tuple[Path, list[str]]:
    steps = root / "steps"
    steps.mkdir(parents=True)
    for name in ("a.json", "b.json", "c.json"):
        (steps / name).write_text(name)
    (root / "data.npy").write_bytes(b"data")
    (root / "project.feedbax").write_text("store = 'results'")
    return steps, [str(root / "data.npy"), str(root / "project.feedbax")]


def _stats(monkeypatch) -> Counter[str]:
    counted: Counter[str] = Counter()
    for name in ("stat", "lstat"):
        original = getattr(os, name)

        def counting(path, *arguments, _original=original, **keywords):
            counted[os.fspath(path)] += 1
            return _original(path, *arguments, **keywords)

        monkeypatch.setattr(os, name, counting)
    return counted


def test_followers_of_unchanged_files_make_no_stat(tmp_path, monkeypatch):
    """Caught: a file source that finds changes by polling, so its idle cost grows with the files read."""
    steps, names = _project(tmp_path)
    started = _Started()
    asked = Counter()
    asked_enough = Event()

    def asking(feed, label):
        def changes(after, wait):
            asked[label] += 1
            if len(asked) == 2 and min(asked.values()) > 3:
                asked_enough.set()
            return feed.changes(after, wait)
        return changes

    with FileFeed(watcher=started) as feed:
        feed.follow([str(steps)])
        feed.read(names)
        assert started.started()
        _drained(feed, steps)
        counted = _stats(monkeypatch)
        with Follower(asking(feed, "one"), None, wait=0.02), Follower(asking(feed, "two"), None, wait=0.02):
            asked_enough.wait(HANG_SECONDS)
        monkeypatch.undo()
    assert min(asked.values()) > 3 and len(asked) == 2
    assert [path for path in counted if Path(path).is_relative_to(tmp_path)] == []


@pytest.mark.real_process("The operating system must really deliver a file event to the backend's watcher thread.")
def test_a_replaced_file_reaches_every_follower_once(tmp_path):
    """Caught: an atomic replace that is missed, or told twice (its temporary file and its rename arrive as separate
    events), and a follower that is not told."""
    _, (data, settings) = _project(tmp_path)
    started = _Started()
    told: dict[str, list[str]] = {"one": [], "two": []}
    seen = {(label, name): Event() for label in told for name in (data, settings)}

    def tell(label):
        def callback(answer):
            assert isinstance(answer, Changed)
            told[label].extend(sorted(answer.names))
            for name in answer.names:
                seen[label, name].set()
        return callback

    with FileFeed(watcher=started) as feed:
        cursor = feed.read([data, settings])[1]
        assert started.started()
        one, two = Follower(feed.changes, cursor, wait=1.0), Follower(feed.changes, cursor, wait=1.0)
        with one.subscribed(tell("one")), two.subscribed(tell("two")), one, two:
            replacement = tmp_path / ".data.npy.partial"
            replacement.write_bytes(b"new data")
            os.replace(replacement, data)
            assert all(seen[label, data].wait(HANG_SECONDS) for label in told)
            Path(settings).write_text("store = 'elsewhere'")
            assert all(seen[label, settings].wait(HANG_SECONDS) for label in told)
    assert told == {"one": [data, settings], "two": [data, settings]}


class _Losing:
    """A watcher that reports nothing until ``lose`` is set, then fails as `watchfiles` does when events are lost."""

    def __init__(self, lose: Event):
        self.lose = lose

    def watch(self, debounce_ms: int, step_ms: int, timeout_ms: int, stop_event) -> Literal["stop"]:
        while not stop_event.is_set():
            if self.lose.is_set():
                self.lose.clear()
                raise RuntimeError("error in underlying watcher: events were dropped")
            Event().wait(step_ms / 1000)
        return "stop"

    def close(self):
        pass


def test_lost_events_lead_to_one_scan_that_finds_the_change(tmp_path, monkeypatch):
    """Caught: a loss that is ignored, so a change made meanwhile is never told, or a scan that reads a file twice."""
    steps, names = _project(tmp_path)
    lose = Event()
    started = _Started(lambda directories: _Losing(lose))
    with FileFeed(watcher=started, retry_delay=0.01) as feed:
        feed.follow([str(steps)])
        cursor = feed.read(names)[1]
        assert started.started()
        (steps / "b.json").write_text("changed while lost")
        (steps / "d.json").write_text("added while lost")
        counted = _stats(monkeypatch)
        made = len(started.interrupts)
        lose.set()
        assert started.started(made + 1)
        monkeypatch.undo()
        answer = feed.changes(cursor, 0)
    watched = {*names, *(str(steps / name) for name in ("a.json", "b.json", "c.json", "d.json"))}
    assert Counter({path: count for path, count in counted.items() if path in watched}) == Counter(dict.fromkeys(watched, 1))
    assert answer == Changed(frozenset({str(steps / "b.json"), str(steps / "d.json")}), answer.cursor)
