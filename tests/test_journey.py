"""The owner's operations, each applied in a state the owner reaches, on a project shaped like the owner's, followed
by the five checks of `tests.support.journey.check`: what is listed opens, and every value is what one run of the
project with everything kept makes. A row that fails on develop is an expected failure naming its issue; the lane
that fixes the issue turns the row on."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import ExitStack
import json
from pathlib import Path

import pytest

from feedbax.persistence import artifact_custody
from feedbax.persistence.effective_success import SuccessView
from tests.support.journey import FORCE, Journey, Reference, check, project_id, relocate
from tests.support.store_format import format_one

ROW = "conditions@mass=nominal--model=default"
"""One row of the not-kept Evaluate."""
READER = "resp:network=mass=nominal--model=default"
"""The row of the swept Analyze that reads `ROW`."""
FRESH = "nothing run"
"""The state of a project before its first Run, which begins a row's state."""


def _figure(definition: dict) -> None:
    definition["documents"]["velocity-figure"]["payload"]["theme"] = "plotly_dark"


def _peek(ddof: int) -> Callable[[dict], None]:
    """Add `peek`, an Analyze of each row of the not-kept Evaluate that reads its force, which no other step reads."""

    def edit(definition: dict) -> None:
        documents = definition["documents"]
        documents["peek-analysis"] = {"label": "Peek", "schema": documents["resp-analysis"]["schema"], "payload": {
            "inputs": {"states": {"kind": "dataset"}},
            "operations": {"force": {
                "label": "Force", "operation": "feedbax.summarize",
                "params": {"variable": FORCE, "over": ["trial"], "ddof": ddof},
                "inputs": {"dataset": {"input": "states"}},
            }},
        }}
        definition["steps"]["peek"] = {
            "label": "Peek", "kind": "analyze", "base": {"document": "peek-analysis"},
            "inputs": {"states": {"step": "conditions"}},
            "sweep": {"axes": {"network": {"label": "Network", "input": "states"}}},
        }

    edit.__name__ = f"peek_{ddof}"
    return edit


PEEK, PEEK_AGAIN = _peek(1), _peek(0)


def _unpeek(definition: dict) -> None:
    del definition["steps"]["peek"], definition["documents"]["peek-analysis"]


def _apply(journey: Journey, plan_command: tuple[str, ...], *options: str) -> None:
    plan = journey.succeeds(*plan_command)
    assert not plan.get("refusals"), plan
    journey.succeeds(*plan_command, "--apply", plan["plan"] if "plan" in plan else plan["id"], *options)


def edit_figure(journey: Journey) -> None:
    """Edit the figure: Run makes the figure and the Report again, and nothing else."""
    journey.edit(_figure)
    submission = journey.run()
    admitted = {
        json.JSONDecoder().raw_decode(item["run_key"])[0][1]
        for item in submission["items"] if item["disposition"] == "admitted"
    }
    assert admitted <= {"analyze", "report"}, admitted


def add_reader(journey: Journey) -> None:
    """Add a reader of a field of the not-kept Evaluate that nothing read: Run makes the Evaluate's rows again for it,
    and nothing else that read them before."""
    journey.edit(PEEK)
    submission = journey.run()
    admitted = {
        json.JSONDecoder().raw_decode(item["run_key"])[0][1]
        for item in submission["items"] if item["disposition"] == "admitted"
    }
    assert admitted <= {"conditions", "peek"}, admitted


def stop_keeping_and_keep(journey: Journey) -> None:
    journey.succeeds("result", "stop-keeping", "resp/align")
    journey.succeeds("result", "keep", "resp/align")


def keep_field(journey: Journey) -> None:
    """Keep a field of the not-kept Evaluate that its readers read, then Run."""
    journey.succeeds("result", "keep", "conditions", "--output", "/v1/model/state/plant/effector~1velocity")
    journey.run()


def release(journey: Journey) -> None:
    """Stop keeping an Analyze's output and remove it from the Store, as Remove Kept Result does."""
    journey.succeeds("result", "stop-keeping", "resp/align", "--remove-kept")


def release_target(journey: Journey) -> None:
    """Stop keeping the field the not-kept Evaluate keeps, and release it with `store retire --not-kept`."""
    journey.succeeds("result", "stop-keeping", "conditions", "--output", "/v1/task/output/target_pos")
    _apply(journey, ("store", "retire", ".", "--not-kept"), "--reason", "journey")


def open_figure(journey: Journey) -> None:
    """Open the trial replay of the not-kept Evaluate's row, which draws its Task outputs where it can read them: one
    the Store does not keep and the Host does not hold is never opened as kept. When what it must draw is not kept,
    it is refused as not kept; Recompute Result makes it again, and the replay then draws."""
    step, row = ROW.split("@")
    key = {"variant": "default", "step": step, "row": row}
    (request,) = {
        result["request_id"] for result in journey.succeeds("result", "outputs", step)["results"] if result["address"] == ROW
    }
    with journey.api() as client:
        api = f"/api/projects/{project_id(journey.folder)}"
        revision = client.get(api).json()["revision"]

        def replay():
            view = SuccessView(journey.store)
            job = view.read_receipt(view.authored_ref(request)).attempt
            return client.post(f"{api}/evaluate-replay", json={
                "revision": revision, "key": key, "job_id": job, "show": {"kind": "trials"},
            })

        shown = replay()
        if shown.status_code == 422:
            assert [refusal["code"] for refusal in shown.json()["refusals"]] == ["output_not_kept"], shown.text
            recomputed = client.post(f"{api}/result-keeping/recompute", json={
                "revision": revision, "token": "journey", "key": key, "request_ids": [request],
            })
            assert recomputed.status_code == 202, recomputed.text
            journey.settle(project_id(journey.folder))
            shown = replay()
        assert shown.status_code == 200, shown.text


def collect(journey: Journey) -> None:
    """Apply a collection that keeps no past result, and empty the trash."""
    _apply(journey, ("store", "gc", ".", "--keep", "none"))
    journey.succeeds("store", "gc", ".", "--empty")


def retire(journey: Journey) -> None:
    """Retire the Report's result, which nothing reads, then Run, which makes it again."""
    listed = journey.succeeds("result", "outputs", "report")
    (request,) = {result["request_id"] for result in listed["results"]}
    _apply(journey, ("store", "retire", ".", "--request", request), "--reason", "journey")
    journey.run()


def format_one_store(journey: Journey) -> None:
    """Rewrite the Store as its first format wrote it, as a Store an earlier release made is."""
    journey.stop()
    format_one(journey.store)
    artifact_custody._opened.discard(journey.store.root.resolve())
    journey.serve("host")


def run_until(journey: Journey) -> None:
    """Run everything, stopping the continued Train at its first update with a checkpoint."""
    journey.run(until=1)
    (train,) = [job for job in journey.host.jobs() if job["data"]["label"] == "Continued"]
    assert train["state"] == "stopped" and train["checkpoint"]["completed_updates"] == 1, train


def again_until(journey: Journey) -> None:
    """Run the finished continued Train again to its first update, stopping it there with a checkpoint."""
    journey.run("train_c", again=True, until=1)
    train = max(
        (job for job in journey.host.jobs() if job["data"]["label"] == "Continued"), key=lambda job: job["submitted_at_ms"],
    )
    assert train["state"] == "stopped" and train["checkpoint"]["completed_updates"] == 1, (
        train["state"], train["checkpoint"] and train["checkpoint"]["completed_updates"],
    )


def resume(journey: Journey) -> None:
    journey.succeeds("resume", ".", "train_c")
    journey.settle(journey.host.jobs()[-1]["project"])


OPERATIONS: dict[str, Callable[[Journey], None]] = {
    "run": lambda journey: journey.run(),
    "again row": lambda journey: journey.run(ROW, again=True),
    "again train": lambda journey: journey.run("train", again=True),
    "again resp": lambda journey: journey.run("resp", again=True),
    "edit figure": edit_figure,
    "add reader": add_reader,
    "stop keeping and keep": stop_keeping_and_keep,
    "keep field": keep_field,
    "release": release,
    "release kept field": release_target,
    "open figure": open_figure,
    "collect": collect,
    "retire": retire,
    "restart Host": Journey.restart,
    "new Host home": Journey.new_home,
    "format 1 Store": format_one_store,
    "run until": run_until,
    "again until": again_until,
    "resume": resume,
}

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

_STALE_READER = "60d2fcc: Run after Run Again of a not-kept Evaluate row fails its reader"
_NEW_READER = "2d88dd2: a new reader of a not-kept field makes the other readers run again"
EXPECTED_FAILURES: dict[tuple[tuple[str, ...], str], str] = {
    ((FRESH, "run until", "new Host home"), "resume"): "ce1aca2: a Train stopped by Run Until is not resumed from a new home",
    ((), "add reader"): _NEW_READER,
    ((), "again row"): _STALE_READER,
    (("again row",), "collect"): _STALE_READER,
    (("again row",), "new Host home"): _STALE_READER,
    (("release kept field",), "again row"): _STALE_READER,
    (("new Host home",), "again row"): _STALE_READER,
    (("format 1 Store",), "again row"): _STALE_READER,
    (("release kept field",), "add reader"): _NEW_READER,
}
"""Each row that fails on develop, with its issue."""


SHARDS = 4
"""How many workers share the rows: each computes the reference and the first Run once, so more cost more than they
save."""


def _row(index: int, state: tuple[str, ...], operation: str):
    marks = [pytest.mark.xdist_group(f"journey-{index % SHARDS}")]
    if (state, operation) in EXPECTED_FAILURES:
        marks.append(pytest.mark.xfail(strict=True, reason=EXPECTED_FAILURES[state, operation]))
    return pytest.param(state, operation, marks=marks, id=" > ".join((*state, operation)))


@pytest.fixture(scope="module")
def reference(tmp_path_factory) -> Iterator[Reference]:
    with pytest.MonkeyPatch.context() as patch, ExitStack() as stack:
        patch.setenv("JAX_PLATFORMS", "cpu")
        patch.setenv("JAX_ENABLE_X64", "0")
        yield Reference(tmp_path_factory.mktemp("reference"), stack)


@pytest.fixture(scope="module")
def first_run(tmp_path_factory, reference) -> tuple[Path, str]:
    """The project after its first Run on its first Host, and the project's id there; each row works on a copy."""
    root = tmp_path_factory.mktemp("journey") / "first-run"
    with pytest.MonkeyPatch.context() as patch, ExitStack() as stack:
        patch.setenv("JAX_PLATFORMS", "cpu")
        patch.setenv("JAX_ENABLE_X64", "0")
        journey = Journey(root, kept=False, stack=stack)
        journey.save()
        journey.serve("host")
        journey.run()
        journey.stop()
    return root, project_id(journey.folder)


@pytest.fixture
def workspace(first_run, tmp_path, monkeypatch) -> Iterator[Callable[[bool], Journey]]:
    """Begin a row: the project after its first Run, served by the Host that ran it; or, ``fresh``, the project before
    any Run, on a Host of its own."""
    snapshot, project = first_run
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_ENABLE_X64", "0")
    work = tmp_path / "work"
    with ExitStack() as stack:

        def begin(fresh: bool) -> Journey:
            journey = Journey(work, kept=False, stack=stack)
            if fresh:
                journey.save()
            else:
                relocate(snapshot, work, project)
            journey.serve("host")
            assert fresh or journey.host.jobs(project=project_id(journey.folder)), "the Host knows the copy's jobs"
            return journey

        yield begin


@pytest.fixture
def journey(workspace) -> Journey:
    return workspace(False)


@pytest.mark.parametrize(("state", "operation"), [_row(index, *row) for index, row in enumerate(ROWS)])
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
    receipt = view.read_receipt(view.authored_ref(reader))
    return {
        view.read_receipt(member.selection.receipt).attempt
        for members in receipt.inputs.values() for member in members
        if member.selection is not None and view.read_receipt(member.selection.receipt).request.id == producer
    }


def _keep_force(definition: dict) -> None:
    definition["steps"]["conditions"].setdefault("keep_outputs", {})[FORCE] = True


@pytest.mark.parametrize("kept", [
    pytest.param(kept, marks=pytest.mark.xdist_group(f"journey-{(len(ROWS) + kept) % SHARDS}")) for kept in (False, True)
])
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
