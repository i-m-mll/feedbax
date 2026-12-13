"""The owner's operations, each applied in a state the owner reaches, on a project shaped like the owner's, followed
by the five checks of `tests.support.journey.check`: what is listed opens, and every value is what one run of the
project with everything kept makes. A row that fails on develop is an expected failure naming its issue; the lane
that fixes the issue turns the row on."""

from __future__ import annotations


from pathlib import Path
from typing import Any, cast

import pytest

from feedbax.persistence.effective_success import SuccessView
from tests.support.host import wait_until
from tests.support.inline_host import InlineExecutor, deliveries_held, inline_host_at
from tests.support.journey import FORCE, STEPS, Journey, authored, check, copy_folder, project_id
from tests.support.journey_rows import FRESH, OPERATIONS, PEEK, PEEK_AGAIN, READER, ROW, _unpeek

pytest_plugins = ["tests.support.journey_rows"]
pytestmark = pytest.mark.workers

ROWS: list[tuple[tuple[str, ...], str]] = [
    ((), "run"),
    ((), "again row"),
    ((), "again train"),
    ((), "again resp"),
    ((), "edit figure"),
    ((), "add reader"),
    ((), "stop keeping and keep"),
    ((), "keep field"),
    ((), "release"),
    ((), "release kept field"),
    ((), "collect"),
    ((), "retire"),
    ((), "restart Host"),
    ((), "new Host home"),
    ((), "format 1 Store"),
    (("again row",), "collect"),
    (("again train",), "collect"),
    (("again row",), "new Host home"),
    (("again row",), "release kept field"),
    (("release",), "again resp"),
    (("release",), "new Host home"),
    (("release kept field",), "again row"),
    (("release kept field",), "new Host home"),
    (("release kept field",), "collect"),
    (("release kept field",), "open figure"),
    (("release kept field",), "add reader"),
    (("new Host home",), "again row"),
    (("new Host home",), "again train"),
    (("new Host home",), "edit figure"),
    (("new Host home",), "release kept field"),
    (("new Host home",), "retire"),
    (("collect",), "new Host home"),
    (("retire",), "new Host home"),
    (("format 1 Store",), "again row"),
    (("format 1 Store",), "collect"),
    (("format 1 Store",), "new Host home"),
    ((FRESH,), "run"),
    ((FRESH, "run until"), "resume"),
    ((FRESH, "run until", "restart Host"), "resume"),
    ((FRESH, "run until", "new Host home"), "resume"),
    ((FRESH, "run until"), "collect"),
    ((), "again until"),
]

_NEW_READER = "2d88dd2: a new reader of a not-kept field makes the other readers run again"
_STALE_READER = "60d2fcc: Run after Run Again of a not-kept Evaluate row fails its reader"
EXPECTED_FAILURES: dict[tuple[tuple[str, ...], str], str] = {
    ((), "again row"): _STALE_READER,
    (("again row",), "collect"): _STALE_READER,
    (("again row",), "new Host home"): _STALE_READER,
    (("release kept field",), "again row"): _STALE_READER,
    (("new Host home",), "again row"): _STALE_READER,
    (("format 1 Store",), "again row"): _STALE_READER,
    ((FRESH, "run until", "new Host home"), "resume"): "ce1aca2: a Train stopped by Run Until is not resumed from a new home",
    ((), "add reader"): _NEW_READER,
    (("release kept field",), "add reader"): _NEW_READER,
}
"""Each row that fails on develop, with its issue."""


def _row(state: tuple[str, ...], operation: str):
    marks = []
    if (state, operation) in EXPECTED_FAILURES:
        marks.append(pytest.mark.xfail(strict=True, reason=EXPECTED_FAILURES[state, operation]))
    return pytest.param(state, operation, marks=marks, id=" > ".join((*state, operation)))


@pytest.mark.parametrize(("state", "operation"), [_row(*row) for row in ROWS])
def test_an_operation_in_a_state_leaves_every_result_readable_and_equal_to_the_reference(
    workspace, reference, state, operation,
):
    fresh = state[:1] == (FRESH,)
    journey = workspace(fresh)
    for step in (*state[fresh:], operation):
        OPERATIONS[step](journey)
    check(journey, reference)


def _attempts(journey: Journey, request: str) -> dict[str, tuple[int, bool]]:
    """Each attempt of ``request`` in the Store: when it was accepted, in order, and whether it made the force."""
    view = SuccessView(journey.store)
    found = {}
    for attempt, ref in view.attempt_refs().items():
        receipt = view.read_receipt(ref)
        if receipt.request.id == request:
            found[attempt] = any(item.name == FORCE for item in receipt.products.get("states", ()))
    return found


def _bound(journey: Journey, reader: str, producer: str) -> set[str]:
    """The attempts of ``producer`` whose receipts the result of ``reader`` names as holding what it read."""
    view = SuccessView(journey.store)
    receipt = view.read_receipt(authored(view, reader))
    return {
        view.read_receipt(member.selection.receipt).attempt
        for members in receipt.inputs.values() for member in members
        if member.selection is not None and view.read_receipt(member.selection.receipt).request.id == producer
    }


def _keep_force(definition: dict) -> None:
    definition["steps"]["conditions"].setdefault("keep_outputs", {})[FORCE] = True


@pytest.mark.parametrize("kept", [False, True])
def test_a_reader_added_after_a_run_again_binds_the_newest_attempt(journey, reference, kept):
    """71d83ec0's Run Again candidate: an Evaluate row makes a field, not kept unless ``kept``, for a reader; with no
    reader of that field, the row runs again (with the reader of its other fields), and the new attempt does not make
    the field unless it is kept; a new reader of the field then binds an attempt. Caught: the new reader binds an
    attempt earlier than the one made for it, such as the one the Run Again replaced."""
    if kept:
        journey.edit(_keep_force)
    journey.edit(PEEK)
    journey.run()
    listed = journey.succeeds("result", "outputs", "conditions")
    (producer,) = {result["request_id"] for result in listed["results"] if result["address"] == ROW}
    first = _attempts(journey, producer)
    journey.edit(_unpeek)
    journey.run(ROW, READER, again=True)
    again = _attempts(journey, producer)
    journey.edit(PEEK_AGAIN)
    journey.run()
    (reader,) = {
        result["request_id"] for result in journey.succeeds("result", "outputs", "peek")["results"]
        if result["address"].endswith("network=mass=nominal--model=default")
    }
    latest = _attempts(journey, producer)
    (replacing,) = again.keys() - first.keys()
    assert any(first.values()) and again[replacing] is kept, (first, again)
    (made_for_it,) = latest.keys() - again.keys()
    assert _bound(journey, reader, producer) == {made_for_it}, (first, again, latest)
    check(journey, reference)


def _activity(journey: Journey) -> tuple[set[tuple[str, str]], dict, set[str]]:
    """What the original project shows of the Host and its Store: its job list with the live jobs of its Store, the
    plan of a collection that keeps no past result, and the jobs that hold anything in its Store."""
    key = journey.store.store_id
    snapshot = journey.host.jobs_snapshot(project=project_id(journey.folder), live_store_id=key, held_store=key)
    plan = journey.succeeds("store", "gc", ".", "--keep", "none")
    return (
        {(str(job["id"]), str(job["state"])) for job in cast(list[dict[str, Any]], snapshot["jobs"])},
        {name: plan[name] for name in ("due", "waiting", "frees")},
        {binding.job for binding in journey.host.bindings(key)},
    )


def test_a_copy_of_the_project_run_at_the_same_home_shares_nothing_with_it(journey, reference):
    """[issue:a98bd38]: the owner copies the project folder with its Store beside the original and runs in the copy, on
    the same Host. Caught: the copy's jobs show in the original's job list, its stopped Train holds results in the
    original's Store, or the original's collection plan changes."""
    before = _activity(journey)
    copy = journey.copy("copy")
    assert project_id(copy.folder) != project_id(journey.folder)
    assert copy.store.store_id != journey.store.store_id
    copy.run("train_c", again=True, until=1)
    stopped = [job for job in copy.host.jobs(project=project_id(copy.folder)) if job["state"] == "stopped"]
    assert stopped and all(job["checkpoint"] for job in stopped), stopped
    assert _activity(journey) == before
    check(copy, reference)
    check(journey, reference)


class _Watched(InlineExecutor):
    """An inline executor that records each worker it is asked to start and each signal it is asked to send."""

    def __init__(self) -> None:
        super().__init__()
        self.asked: list[str] = []

    def start(self, profile: dict, directory: Path, token: str, control) -> int:
        self.asked.append("start")
        return super().start(profile, directory, token, control)

    def signal(self, worker: int, token: str, *, escalate: bool) -> tuple[bool, str | None]:
        self.asked.append("signal")
        return super().signal(worker, token, escalate=escalate)


def _live(journey: Journey) -> tuple[dict[str, str]] | None:
    """The live jobs of the journey's Host by state, once one has a worker and one waits in the queue."""
    states = {job["id"]: job["state"] for job in journey.host.jobs() if job["outcome"] is None}
    working = {state for state in states.values() if state in ("assigned", "running")}
    return (states,) if working and "queued" in states.values() else None


def test_a_copy_of_the_home_runs_nothing(journey, reference, tmp_path):
    """[issue:e7a6742]: the owner copies a home whose Host has a job with a worker and a queued job to another path,
    and starts the copy's Host while the original's runs. Caught: the copy starts or signals a worker, leaves a job
    that might run (into the original's Store, which its record names), or answers a cursor of the original's Host;
    or the original's jobs do not run to their end."""
    project = project_id(journey.folder)
    copy_root = tmp_path / "copied-home"
    watched = _Watched()
    with deliveries_held():
        journey.succeeds("run", ".", *STEPS, "--again", "--start-long")
        (live,) = wait_until(lambda: _live(journey))
        copy_folder(journey.host.root, copy_root)
        cursor = journey.host.events(None)["cursor"]
        with inline_host_at(copy_root, executor=lambda: watched) as copy:
            copied = {job["id"]: job for job in copy.jobs()}
            ended = {job: (copied[job]["state"], (copied[job]["outcome"] or {}).get("error")) for job in live}
            assert all(
                state == "failed" and error["code"] == "admitted_elsewhere" for state, error in ended.values()
            ), ended
            assert copy.events(cursor).get("read_again")
        assert watched.asked == [], watched.asked
    jobs = {job["id"]: job for job in journey.settle(project)}
    assert all(jobs[job]["state"] == "succeeded" for job in live), {job: jobs[job]["state"] for job in live}
    check(journey, reference)
