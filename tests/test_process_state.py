"""`reach` over scripted readings of a process kind: what a client does for each sequence of states."""

from __future__ import annotations

import fcntl

import pytest

from feedbax import process_state
from feedbax.process_state import Absent, Answer, Failed, Kind, Launched, Mismatch, Ready, reach

LONG = 200
"""More readings of a held lock with no answer than any wait on a start could be mistaken for a failure after."""

_ = None


def _ready(name: str) -> Answer[str]:
    return Answer(name)


def _stopping() -> Answer[str]:
    return Answer("old", stopping=True)


# Each reading: what the process answers, whether its lock is held, and the started process's exit status then.
CASES = {
    "starting for long, then ready": ([(_, True, _)] * LONG + [(_ready("a"), True, _)], True, Ready("a"), 0),
    "absent, may not start": ([(_, False, _)], False, Absent(), 0),
    "absent, started, starting, ready": (
        [(_, False, _)] + [(_, True, _)] * LONG + [(_ready("a"), True, _)], True, Ready("a"), 1,
    ),
    "started, exited unanswered": ([(_, False, _)] + [(_, True, _)] * 5 + [(_, False, 3)], True, Failed(3, None), 1),
    "started, lock freed before the exit is reaped": (
        [(_, False, _), (_, True, _), (_, False, _), (_, False, _), (_, False, 0)], True, Failed(0, None), 1,
    ),
    "mismatch": ([(_ready("other"), True, _)], True, Mismatch("other"), 0),
    "stopping, then absent, started, ready": (
        [(_stopping(), True, _)] * 3 + [(_, False, _), (_, True, _), (_ready("a"), True, _)], True, Ready("a"), 1,
    ),
}


@pytest.mark.parametrize("readings, may_start, outcome, starts", CASES.values(), ids=CASES.keys())
def test_reach_waits_on_a_held_lock_and_fails_only_when_its_own_start_exits(
    tmp_path, monkeypatch, readings, may_start, outcome, starts,
):
    monkeypatch.setattr(process_state, "POLL_SECONDS", 0)
    script = iter(readings)
    current: list = []
    started: list[int] = []

    def answer(on_wait) -> Answer[str] | None:
        current[:] = [next(script)]
        return current[0][0]

    monkeypatch.setattr(process_state, "held", lambda lock: current[0][1])

    def start(lock: int) -> Launched:
        started.append(lock)
        return Launched(lambda: current[0][2])

    kind = Kind("scripted", tmp_path / "scripted.lock", answer, lambda identity: identity == "a")
    assert reach(kind, start=start if may_start else None) == outcome
    assert len(started) == starts
    assert next(script, None) is None


def test_a_starter_that_does_not_get_the_lock_reads_again_and_starts_once_it_is_free(tmp_path, monkeypatch):
    monkeypatch.setattr(process_state, "POLL_SECONDS", 0)
    lock = tmp_path / "scripted.lock"
    other = lock.open("a")
    fcntl.flock(other, fcntl.LOCK_EX)
    readings = 0
    started: list[int] = []

    def answer(on_wait) -> Answer[str] | None:
        nonlocal readings
        readings += 1
        if readings == 5:
            other.close()
        return _ready("a") if started and readings > 6 else None

    # The other starter's process reads as gone the moment it took the lock: the lock probe says free throughout.
    monkeypatch.setattr(process_state, "held", lambda path: bool(started))

    def start(descriptor: int) -> Launched:
        started.append(descriptor)
        return Launched(lambda: None)

    assert reach(Kind("scripted", lock, answer, lambda identity: True), start=start) == Ready("a")
    assert len(started) == 1 and readings > 5


def test_a_start_is_handed_the_lock_held_exclusively(tmp_path):
    lock = tmp_path / "scripted.lock"
    seen: list[bool] = []

    def start(descriptor: int) -> Launched:
        seen.append(process_state.held(lock))
        return Launched(lambda: 1)

    kind = Kind("scripted", lock, lambda on_wait: None, lambda identity: True)
    assert reach(kind, start=start) == Failed(1, None)
    assert seen == [True] and not process_state.held(lock)
