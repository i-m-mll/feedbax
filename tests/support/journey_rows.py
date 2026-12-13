"""The journey's operations, the edits they make and the fixtures every journey test begins from."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import ExitStack
from copy import deepcopy
import fcntl
import json
from pathlib import Path

import pytest

from feedbax.persistence import artifact_custody
from feedbax.persistence.effective_success import SuccessView
from tests.support.host import wait_until
from tests.support.journey import FORCE, Journey, Reference, authored, project_id, relocate, run_reference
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


def _selected(definition: dict) -> None:
    """Add `selected`, an Analyze that reads the heavy runs of the not-kept Evaluate by a `where` rule, restricts them
    to their first condition with a select, and draws a field of the select's output that the select opens."""
    documents = definition["documents"]
    documents["selected-analysis"] = {"label": "Selected", "schema": documents["resp-analysis"]["schema"], "payload": {
        "inputs": {"states": {"kind": "dataset"}},
        "operations": {"first": {
            "label": "First condition", "operation": "feedbax.select", "inputs": {"dataset": {"input": "states"}},
            "params": {"dimension": "condition", "selection": {"kind": "position", "to": 1}},
        }},
        "views": {"totals": {"label": "Totals", "inputs": {"states": {"element": "first", "product": "dataset"}}, "figure": {
            "data": ["states"], "layout": {"panel": {"row": 1, "col": 1}}, "layers": {"total": {
                "role": "states", "panel": "panel", "mark": "points", "group": ["member", "checkpoint"],
                "encode": {"x": "condition", "y": "objective/total"},
            }},
        }}},
    }}
    definition["steps"]["selected"] = {
        "label": "Selected", "kind": "analyze", "base": {"document": "selected-analysis"},
        "inputs": {"states": [{"step": "conditions", "where": {"rule": "mass=heavy"}}]},
    }


def add_select_figure(journey: Journey) -> None:
    """Add a figure over a select of the not-kept Evaluate's runs chosen by a `where` rule, naming a field the select
    opens: Run makes the select and the figure, and each job succeeds."""
    journey.edit(_selected)
    submission = journey.run()
    admitted = {
        json.JSONDecoder().raw_decode(item["run_key"])[0][1]
        for item in submission["items"] if item["disposition"] == "admitted"
    }
    assert "selected" in admitted, admitted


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
            job = view.read_receipt(authored(view, request)).attempt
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
    (train,) = [job for job in journey.jobs() if job["data"]["label"] == "Continued"]
    assert train["state"] == "stopped" and train["checkpoint"]["completed_updates"] == 1, train


def again_until(journey: Journey) -> None:
    """Run the finished continued Train again to its first update, stopping it there with a checkpoint."""
    journey.run("train_c", again=True, until=1)
    train = max(
        (job for job in journey.jobs() if job["data"]["label"] == "Continued"), key=lambda job: job["submitted_at_ms"],
    )
    assert train["state"] == "stopped" and train["checkpoint"]["completed_updates"] == 1, (
        train["state"], train["checkpoint"] and train["checkpoint"]["completed_updates"],
    )


def again_row_fails(journey: Journey) -> None:
    """Run the not-kept Evaluate's row again with its rollout failing: the row's earlier result stays its result."""
    from feedbax.host import evaluate_worker

    def failing(*args, **kwargs):
        raise RuntimeError("Failing on purpose.")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(evaluate_worker, "rollout_dataset", failing)
        submission = journey.succeeds("run", ".", ROW, "--start-long", "--again")
        assert "admitted" in {item["disposition"] for item in submission["items"]}, submission["items"]
        jobs = wait_until(lambda: journey._settled(submission["project_id"]))[0]
    failed = {job["id"] for job in jobs if job["state"] == "failed"}
    assert failed and all(job["request"].startswith("evaluate:") for job in jobs if job["id"] in failed)
    journey.failed |= failed


def status(journey: Journey) -> None:
    """Read the saved status: a succeeded row's reason is its own result's, and no other attempt's."""
    code, out, err = journey.command("status", ".")
    assert code == 0, (out, err)
    header, *rows = out.splitlines()
    assert header.split("\t") == ["ADDRESS", "ROW", "STATE", "REASON"]
    reasons = {address: reason for address, _, state, reason in (row.split("\t", 3) for row in rows) if state == "succeeded"}
    assert ROW.split("@")[0] in " ".join(reasons) and not {key: value for key, value in reasons.items() if value}, reasons




def _held_evaluate(definition: dict) -> None:
    """Add `held`, an Evaluate of the continued Train's checkpoint at update 0, which it saved before Run Until stopped
    it, and which keeps what the not-kept Evaluate keeps."""
    steps = definition["steps"]
    if "held" not in steps:
        held = deepcopy(steps["conditions"])
        held["label"] = "Held"
        held["inputs"]["subject"] = {"step": "train_c", "checkpoint": {"at": 0}}
        del held["sweep"]["axes"]["model"]
        held.pop("keep_outputs", None)
        steps["held"] = held


def _held_reader(definition: dict) -> None:
    """Add a reader of `held`; the first edit adds `held` too."""
    _held_evaluate(definition)
    steps = definition["steps"]
    name = "held_read_b" if "held_read" in steps else "held_read"
    steps[name] = deepcopy(steps["resp"]) | {"label": name, "inputs": {"states": {"step": "held"}}}


def add_held_reader(journey: Journey) -> None:
    """Add a reader of a not-kept Evaluate of a Train's held checkpoint, then Run. Added a second time, the Evaluate
    is reserved for its new reader, which pins the held checkpoints, and runs again for it."""
    journey.edit(_held_reader)
    journey.run()


def add_held_evaluate_waiting(journey: Journey) -> None:
    """Add the Evaluate of the stopped Train's held checkpoint and submit it alone, its jobs waiting to start: they pin
    the held checkpoints, since the Train is not run."""
    journey.edit(_held_evaluate)
    journey.submit_waiting("held")


def retire_train(journey: Journey) -> None:
    """Retire the continued Train's result, which a waiting Evaluate of its held checkpoint reads: refused, or applied
    with the checkpoints that job reads still held."""
    (request,) = {result["request_id"] for result in journey.succeeds("result", "outputs", "train_c")["results"]}
    code, plan, err = journey.json("store", "retire", ".", "--request", request)
    assert code in (0, 2) and (code == 0) == (not plan.get("refusals")), (code, plan, err)
    if not plan.get("refusals"):
        journey.succeeds("store", "retire", ".", "--request", request, "--apply", plan["plan"] if "plan" in plan else plan["id"], "--reason", "journey")


def resume(journey: Journey) -> None:
    journey.succeeds("resume", ".", "train_c")
    journey.settle(journey.jobs()[-1]["project"])


OPERATIONS: dict[str, Callable[[Journey], object]] = {
    "run": lambda journey: journey.run(),
    "again row": lambda journey: journey.run(ROW, again=True),
    "again train": lambda journey: journey.run("train", again=True),
    "again resp": lambda journey: journey.run("resp", again=True),
    "edit figure": edit_figure,
    "add reader": add_reader,
    "add select figure": add_select_figure,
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
    "again row fails": again_row_fails,
    "status": status,
    "resume": resume,
    "add reader of the held checkpoint": add_held_reader,
    "add Evaluate of the held checkpoint, waiting": add_held_evaluate_waiting,
    "again resp, waiting": lambda journey: journey.submit_waiting("resp", again=True),
    "retire train": retire_train,
}

@pytest.fixture(scope="session")
def snapshots(tmp_path_factory, worker_id) -> dict[str, tuple[Path, str]]:
    """The reference after its first run, and the project after its first Run on its first Host, each with its
    project's id there. The first worker of the session to ask makes them; every row works on a copy."""
    base = tmp_path_factory.getbasetemp()
    root = (base.parent if worker_id != "master" else base) / "journey-snapshots"
    root.mkdir(exist_ok=True)
    with (root / "lock").open("w") as lock, pytest.MonkeyPatch.context() as patch:
        fcntl.flock(lock, fcntl.LOCK_EX)
        made = root / "made.json"
        if not made.exists():
            patch.setenv("JAX_PLATFORMS", "cpu")
            patch.setenv("JAX_ENABLE_X64", "0")
            run_reference(root / "reference")
            with ExitStack() as stack:
                journey = Journey(root / "first-run", kept=False, stack=stack)
                journey.save()
                journey.serve("host")
                journey.run()
            made.write_text(json.dumps({
                name: project_id(root / name / "projects" / "journey") for name in ("reference", "first-run")
            }))
        ids = json.loads(made.read_text())
    return {name: (root / name, project) for name, project in ids.items()}


@pytest.fixture(scope="session")
def reference(snapshots, tmp_path_factory) -> Iterator[Reference]:
    with pytest.MonkeyPatch.context() as patch, ExitStack() as stack:
        patch.setenv("JAX_PLATFORMS", "cpu")
        patch.setenv("JAX_ENABLE_X64", "0")
        root = tmp_path_factory.mktemp("reference") / "copy"
        source, project = snapshots["reference"]
        relocate(source, root, project)
        yield Reference(root, stack)


@pytest.fixture
def first_run(snapshots) -> tuple[Path, str]:
    return snapshots["first-run"]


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
            assert fresh or journey.jobs(project_id(journey.folder)), "the Host knows the copy's jobs"
            return journey

        yield begin


@pytest.fixture
def journey(workspace) -> Journey:
    return workspace(False)
