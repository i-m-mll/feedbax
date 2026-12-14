"""The file source tells its followers of a changed file without polling, once per change, reads again after a loss,
and costs what its readers watch now: a read's work does not grow with what else is watched or was read before."""

from __future__ import annotations

import gc
import os
from collections import Counter
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Event, Lock, Thread

import pytest

from feedbax.feeds import Changed, Follower
from feedbax.file_feed import FileChange, FileFeed, Watcher, notify_watcher
from tests.support.hang import HANG_SECONDS
from tests.support.host import wait_until


class _Watchers:
    """A watcher factory that records each watcher it makes, in order with the stats ``log`` records, and lets a test
    report events or a failure through it. ``make`` gives the operating system's watcher; by default, a stand-in."""

    def __init__(self, make=None):
        self.make = make
        self.made: list[_Made] = []
        self.log: list[str] = []
        self._lock = Lock()

    def __call__(self, directory: str, recursive: bool) -> Watcher:
        made = _Made(directory, recursive, self.make(directory, recursive) if self.make else None)
        with self._lock:
            self.made.append(made)
            self.log.append(f"watch {directory}")
        return made

    def live(self) -> list[_Made]:
        return [made for made in self.made if not made.closed.is_set()]

    def waiting(self) -> bool:
        """Wait until every live watcher waits for events: none is being made again or scanning."""
        return wait_until(lambda: all(made.waiting.is_set() for made in self.live()))

    def on(self, path: Path) -> _Made:
        [made] = [made for made in self.live() if made.directory == os.path.realpath(path)]
        return made


class _Made:
    def __init__(self, directory: str, recursive: bool, inner: Watcher | None):
        self.directory, self.recursive, self.inner = directory, recursive, inner
        self.events: SimpleQueue[set[FileChange] | Exception] = SimpleQueue()
        self.waiting = Event()
        self.closed = Event()

    def watch(self, debounce_ms: int, step_ms: int, timeout_ms: int, stop_event):
        self.waiting.set()
        if self.inner is not None:
            return self.inner.watch(debounce_ms, step_ms, timeout_ms, stop_event)
        while not stop_event.is_set():
            try:
                found = self.events.get(timeout=step_ms / 1000)
            except Empty:
                continue
            self.waiting.clear()
            if isinstance(found, Exception):
                raise found
            return found
        return "stop"

    def report(self, *paths: Path) -> None:
        self.events.put({(2, os.path.realpath(path)) for path in paths})

    def close(self):
        if self.inner is not None:
            self.inner.close()
        self.closed.set()


def _stats(monkeypatch, under: Path, log: list[str] | None = None, kinds=("stat", "lstat")) -> Counter[str]:
    """Count each stat of a path under ``under``, appending it to ``log``."""
    counted: Counter[str] = Counter()
    for name in kinds:
        original = getattr(os, name)

        def counting(path, *arguments, _original=original, _name=name, **keywords):
            if (path := os.fspath(path)).startswith(str(under)):
                counted[path] += 1
                if log is not None and _name == "stat":
                    log.append(f"stat {path}")
            return _original(path, *arguments, **keywords)

        monkeypatch.setattr(os, name, counting)
    return counted


def _files(directory: Path, count: int) -> list[str]:
    directory.mkdir(parents=True, exist_ok=True)
    names = [directory / f"{number}.json" for number in range(count)]
    for name in names:
        name.write_text(name.name)
    return [str(name) for name in names]


def _project(root: Path) -> tuple[Path, list[str]]:
    steps = root / "steps"
    _files(steps, 3)
    (root / "data.npy").write_bytes(b"data")
    (root / "project.feedbax").write_text("store = 'results'")
    return steps, [str(root / "data.npy"), str(root / "project.feedbax")]


@pytest.mark.parametrize("asked", [1, 4])
def test_a_read_costs_what_it_asks_whatever_else_is_watched_or_was_read(asked, tmp_path, monkeypatch):
    """Caught: a read under a live root that makes a watcher again, stats files other readers watch, or whose cost grows
    with the roots and names the process read before; a thread or watcher left by a closed reader."""

    def measure(case: str, rest: int, history: int) -> tuple[int, Counter[str], int]:
        base = tmp_path / case
        root = base / "root"
        watchers = _Watchers()
        with FileFeed(watcher=watchers) as feed:
            for number in range(history):
                with feed.handle(str(base / f"earlier-{number}")) as earlier:
                    earlier.read(_files(base / f"earlier-{number}" / "steps", 3))
                earlier_names = _files(base / "elsewhere" / str(number), 2)
                with feed.handle() as other:
                    other.read(earlier_names)
            others = feed.handle(str(root))
            for number in range(rest):
                others.read(_files(root / "rest" / str(number), 4))
            reader = feed.handle(str(root))
            names = _files(root / "asked", asked)
            assert wait_until(lambda: len(watchers.live()) == 1) and watchers.waiting()
            made, cursor = len(watchers.made), feed.journal.cursor
            counted = _stats(monkeypatch, tmp_path)
            reader.read(names)
            Path(names[-1]).write_text("changed")
            reader.read(names)
            monkeypatch.undo()
            appends = feed.journal.cursor.position - cursor.position
            reader.close()
            others.close()
        assert wait_until(lambda: not watchers.live())
        stats = Counter({path.removeprefix(str(base)): count for path, count in counted.items()})
        return len(watchers.made) - made, stats, appends

    first = measure("alone", rest=0, history=0)
    assert first[0] == 0 and first[2] == 1
    assert {path for path in first[1] if path.endswith(".json")} == {f"/root/asked/{number}.json" for number in range(asked)}
    assert measure("watched-under-root", rest=40, history=0) == first
    assert measure("after-history", rest=0, history=30) == first
    assert measure("both", rest=40, history=30) == first


def test_what_a_reader_watched_leaves_with_it(tmp_path):
    """Caught: a closed or collected reader whose names, folders or root stay watched, so the source grows with every
    reader the process had; a name another reader holds that leaves with the first."""
    root, elsewhere = tmp_path / "project", tmp_path / "elsewhere"
    [shared, own] = _files(root / "steps", 2)
    [outside] = _files(elsewhere, 1)
    watchers = _Watchers()
    with FileFeed(watcher=watchers) as feed:
        first, second = feed.handle(str(root)), feed.handle()
        first.read([shared, own])
        first.follow([str(root / "steps")])
        second.read([shared, outside])
        assert {(made.directory, made.recursive) for made in watchers.live()} == {
            (os.path.realpath(root), True), (os.path.realpath(elsewhere), False),
        }
        assert watchers.waiting()
        first.close()
        assert watchers.waiting()
        cursor = feed.journal.cursor
        Path(shared).write_text("changed")
        Path(own).write_text("changed")
        watchers.on(root / "steps").report(Path(shared), Path(own))
        answer = feed.changes(cursor, HANG_SECONDS)
        assert isinstance(answer, Changed) and answer.names == {shared}
        assert feed.watches() == {os.path.realpath(root / "steps"), os.path.realpath(elsewhere)}

        del second
        gc.collect()
        assert feed.watches() == frozenset()
        assert wait_until(lambda: not watchers.live())
        with feed.handle() as again:
            Path(shared).write_text("changed again")
            cursor = feed.journal.cursor
            again.read([shared])
            assert feed.journal.cursor == cursor, "a name read after it left is a new name, not a change"


def test_a_reader_released_while_the_source_is_changing_leaves_after_the_change(tmp_path):
    """The garbage collector runs a reader's finalizer at any allocation, also on a thread inside the source's lock
    (a journey row hung there, [issue:5f999b6]); here the watcher factory, which the source calls inside its lock,
    closes the other reader. Caught: the thread waits on the lock it holds, or the released reader stays watched."""
    [held] = _files(tmp_path / "held", 1)
    (tmp_path / "followed").mkdir()
    watchers = _Watchers()
    feed = FileFeed(watcher=watchers)
    released = feed.handle()
    released.read([held])
    reader = feed.handle()

    def closing(directory: str, recursive: bool) -> Watcher:
        released.close()
        return _Made(directory, recursive, None)

    watchers.make = closing
    followed = Thread(target=reader.follow, args=([str(tmp_path / "followed")],), daemon=True)
    followed.start()
    followed.join(HANG_SECONDS)
    assert not followed.is_alive(), "the thread inside the source's lock waits on it"
    with feed, reader:
        assert feed.watches() == {os.path.realpath(tmp_path / "followed")}


def test_a_watcher_starts_before_the_first_stat_it_covers(tmp_path, monkeypatch):
    """Caught: a file replaced between its read and its watch, whose change no follower hears of."""
    root, elsewhere = tmp_path / "project", tmp_path / "elsewhere"
    [inside] = _files(root, 1)
    [outside] = _files(elsewhere, 1)
    watchers = _Watchers()
    _stats(monkeypatch, tmp_path, watchers.log)
    with FileFeed(watcher=watchers) as feed:
        with feed.handle(str(root)) as reader:
            reader.read([inside, outside])
        monkeypatch.undo()
    log = watchers.log
    assert log.index(f"watch {os.path.realpath(root)}") < log.index(f"stat {inside}")
    assert log.index(f"watch {os.path.realpath(elsewhere)}") < log.index(f"stat {outside}")


def test_a_failed_watcher_reads_its_own_files_once(tmp_path, monkeypatch):
    """Caught: a loss that is ignored, so a change made meanwhile is never told; a scan that reads a file twice, or
    reads the files of roots whose watchers did not fail."""
    failing, other = tmp_path / "failing", tmp_path / "other"
    steps = failing / "steps"
    failing_names = [*_files(steps, 3), *_files(failing, 1)]
    other_names = _files(other, 3)
    watchers = _Watchers()
    with FileFeed(watcher=watchers, retry_delay=0.01) as feed:
        lost, kept = feed.handle(str(failing)), feed.handle(str(other))
        lost.follow([str(steps)])
        cursor = lost.read(failing_names)[1]
        kept.read(other_names)
        assert watchers.waiting()
        Path(failing_names[1]).write_text("changed while lost")
        (steps / "added.json").write_text("added while lost")
        counted = _stats(monkeypatch, tmp_path, kinds=("stat",))
        made = len(watchers.made)
        watchers.on(failing).events.put(RuntimeError("error in underlying watcher: events were dropped"))
        assert wait_until(lambda: len(watchers.made) > made) and watchers.waiting()
        monkeypatch.undo()
        answer = feed.changes(cursor, 0)
        lost.close()
        kept.close()
    added = str(steps / "added.json")
    assert Counter({path: count for path, count in counted.items() if path.endswith(".json")}) == Counter(
        dict.fromkeys([*failing_names, added], 1)
    ), "each of the failed root's files is statted once, and none of the other root's"
    assert answer == Changed(frozenset({failing_names[1], added}), answer.cursor)


def test_followers_of_unchanged_files_make_no_stat(tmp_path, monkeypatch):
    """Caught: a file source that finds changes by polling, so its idle cost grows with the files read."""
    steps, names = _project(tmp_path)
    watchers = _Watchers(notify_watcher)
    asked = Counter()
    asked_enough = Event()

    def asking(feed, label):
        def changes(after, wait):
            asked[label] += 1
            if len(asked) == 2 and min(asked.values()) > 3:
                asked_enough.set()
            return feed.changes(after, wait)
        return changes

    with FileFeed(watcher=watchers) as feed, feed.handle(str(tmp_path)) as reader:
        reader.follow([str(steps)])
        reader.read(names)
        assert watchers.waiting()
        cursor = feed.journal.cursor
        (steps / "marker").write_text("marker")
        assert isinstance(answer := feed.changes(cursor, HANG_SECONDS), Changed) and str(steps / "marker") in answer.names
        counted = _stats(monkeypatch, tmp_path)
        with Follower(asking(feed, "one"), None, wait=0.02), Follower(asking(feed, "two"), None, wait=0.02):
            asked_enough.wait(HANG_SECONDS)
        monkeypatch.undo()
    assert min(asked.values()) > 3 and len(asked) == 2
    assert list(counted) == []


@pytest.mark.real_process("The operating system must really deliver a file event to the backend's watcher thread.")
def test_a_replaced_file_reaches_every_follower_once(tmp_path):
    """Caught: an atomic replace that is missed, or told twice (its temporary file and its rename arrive as separate
    events), and a follower that is not told."""
    _, (data, settings) = _project(tmp_path)
    watchers = _Watchers(notify_watcher)
    told: dict[str, list[str]] = {"one": [], "two": []}
    seen = {(label, name): Event() for label in told for name in (data, settings)}

    def tell(label):
        def callback(answer):
            assert isinstance(answer, Changed)
            told[label].extend(sorted(answer.names))
            for name in answer.names:
                seen[label, name].set()
        return callback

    with FileFeed(watcher=watchers) as feed, feed.handle(str(tmp_path)) as reader:
        cursor = reader.read([data, settings])[1]
        assert watchers.waiting()
        one, two = Follower(feed.changes, cursor, wait=1.0), Follower(feed.changes, cursor, wait=1.0)
        with one.subscribed(tell("one")), two.subscribed(tell("two")), one, two:
            replacement = tmp_path / ".data.npy.partial"
            replacement.write_bytes(b"new data")
            os.replace(replacement, data)
            assert all(seen[label, data].wait(HANG_SECONDS) for label in told)
            Path(settings).write_text("store = 'elsewhere'")
            assert all(seen[label, settings].wait(HANG_SECONDS) for label in told)
    assert told == {"one": [data, settings], "two": [data, settings]}
