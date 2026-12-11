"""A revision's statuses with every step checked, for tests that assert on them.

`train-runs` answers at once with the steps checked so far; the others arrive as `plan_step_checked` events, or as a
`plan_check_failed` event that names the steps its check failed for, which the reply then lists as `failed`. A test
in the backend's process reads the whole check in process with `whole_train_runs`, or, when it tests the request
itself, its reply and events with `requested_train_runs`; a test of a backend in another process reads the reply and
its events with `checked_train_runs`.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager
import json
from typing import IO, Any
from urllib.parse import quote, urlencode

_HEADER_ONLY = frozenset({"variants", "regroup_refused"})


def whole_train_runs(client: Any, project: str, revision: str | None) -> dict:
    """The reply `train-runs` gives once every step is checked, read in the process of ``client``'s app: what Run
    and admission read. ``revision`` None reads the latest."""
    service = client.app.state.project_plan
    from feedbax.contracts.base import sent_json

    view = service.read(project, revision=revision, maintain_validity=True)
    return json.loads(sent_json(service.response(view, include_window_map=True)))


def with_run_details(client: Any, project: str, runs: dict) -> dict:
    """``runs``, a `train-runs` reply, with the detail of every Evaluate run's results merged into its row, as a window
    that shows every run reads it from `run-details`."""
    rows = runs["window_map"]["evaluations"]
    if not rows:
        return runs
    response = client.post(f"/api/projects/{quote(project)}/run-details", json={
        "revision": runs["revision"], "keys": [row["key"] for row in rows],
    })
    assert response.status_code == 200, response.text
    details = {json.dumps(detail["key"], sort_keys=True): detail for detail in response.json()["runs"]}
    for row in rows:
        if (detail := details.get(json.dumps(row["key"], sort_keys=True))) is None:
            continue
        for name in ("result", "previous"):
            if row.get(name) and detail.get(name):
                row[name] |= detail[name]
        if detail.get("bound_subject") is not None:
            row["bound_subject"] = detail["bound_subject"]
    return runs


def whole_plan_structure(client: Any, project: str, revision: str | None) -> dict:
    """The structure the window holds once every step has compiled, as `plan-structure` and its `plan_step` events
    together give it, read in the process of ``client``'s app."""
    from feedbax.contracts.base import sent_json
    from feedbax.web.services.project_plan import plan_structure

    plan = client.app.state.project_folders.read_plan(project, revision=revision)
    return json.loads(sent_json(plan_structure(plan, evaluation_tasks=client.app.state.job_service.registries.python_tasks)))


def sent_event(event: Any) -> dict:
    """The data of ``event`` as the event connection sends it."""
    from feedbax.feeds import Cursor
    from feedbax.web.api.jobs import plan_step_event

    (data,) = (line for line in plan_step_event(event, Cursor("sent", 1)).splitlines() if line.startswith("data: "))
    return json.loads(data.removeprefix("data: "))


def requested_train_runs(client: Any, project: str, revision: str, timeout: float = 120) -> dict:
    """The reply of ``client``'s `train-runs` with each step's `plan_step_checked` or `plan_check_failed` event merged
    in, once every step holds the outcome of the check the request started (`unchecked`). ``project`` is the
    project's id, which its events name."""
    from threading import Event

    from feedbax.contracts.jobs import StudioPlanCheckFailed, StudioPlanStepChecked
    from tests.support.plan_steps import subscribed_steps

    arrived = Event()
    with subscribed_steps(client.app.state.project_folders.step_events, [project], arrived.set) as events:
        response = client.get(f"/api/projects/{quote(project)}/train-runs", params={"revision": revision})
        assert response.status_code == 200, response.text
        runs = response.json()
        while unchecked(runs):
            if not arrived.wait(timeout):
                raise TimeoutError(f"No step of {project} was checked in {timeout} s.")
            arrived.clear()
            for event in events():
                if isinstance(event, StudioPlanStepChecked | StudioPlanCheckFailed):
                    runs = with_step_event(runs, sent_event(event))
    return runs


def _within(item: dict, name: str, step: tuple[str, str]) -> bool:
    if name == "steps":
        return (item["variant"], item["step_id"]) == step
    if name == "edges":
        return (item["to_key"]["variant"], item["to_key"]["step"]) == step
    if name == "problems":
        at = item.get("at", {})
        return (at.get("variant"), at.get("step")) == step
    return (item["key"]["variant"], item["key"]["step"]) == step


def _address(item: dict) -> tuple[str, str]:
    return item["variant"], item["step_id"]


def _held(runs: dict, step: tuple[str, str]) -> int:
    """The number of the latest check ``runs`` holds of ``step``, a share or a failure; 0 for none."""
    return max((item["check"] for item in (*runs.get("step_checks", []), *runs.get("failed", [])) if _address(item) == step), default=0)


def _outcomes(runs: dict) -> tuple[dict, ...]:
    return (*runs.get("step_checks", []), *runs.get("failed", []))


def unchecked(runs: dict) -> bool:
    """Whether a step of ``runs`` is pending or holds an outcome, a share or a failure, read before the request: of a
    check numbered below the one the request started."""
    return bool(runs.get("pending")) or any(item["check"] < runs["started_check"] for item in _outcomes(runs))


def _settled(runs: dict) -> dict:
    for name in ("pending", "failed"):
        if name in runs and not runs[name]:
            del runs[name]
    return runs


def with_step_event(runs: dict, event: dict) -> dict:
    """``runs`` with a `plan_step_checked` or `plan_check_failed` event merged in."""
    return with_check_failed(runs, event) if "steps" in event else with_step_checked(runs, event)


def with_check_failed(runs: dict, event: dict) -> dict:
    """``runs`` with each step of ``event`` listed as failed, unless ``runs`` holds the step from a later check.

    The step's share leaves the reply; the page keeps what it drew of it, unchecked.
    """
    if event["revision"] != runs["revision"]:
        return runs
    for address in event["steps"]:
        step = _address(address)
        if _held(runs, step) >= event["check"]:
            continue
        runs = _without(runs, step)
        cause = {name: event[name] for name in ("refusals", "defect") if name in event}
        runs["failed"] = [*runs.get("failed", []), {**address, "check": event["check"], **cause}]
    return _settled(runs)


def _without(runs: dict, step: tuple[str, str]) -> dict:
    """``runs`` with nothing of ``step``: its share, and its place in `pending`, `step_checks` and `failed`."""
    merged = dict(runs)
    merged["rows"] = [row for row in runs["rows"] if not _within(row, "rows", step)]
    merged["window_map"] = {
        name: value if name in _HEADER_ONLY else [item for item in value if not _within(item, name, step)]
        for name, value in runs["window_map"].items()
    }
    for name in ("pending", "step_checks", "failed"):
        if name in runs:
            merged[name] = [item for item in runs[name] if _address(item) != step]
    return merged


def with_step_checked(runs: dict, event: dict) -> dict:
    """``runs`` with ``event``'s share in place of the step's, unless ``runs`` holds the step from a later check.

    The rule the page applies; an event of another revision changes nothing.
    """
    step = event["step"]["variant"], event["step"]["step_id"]
    if event["revision"] != runs["revision"] or _held(runs, step) >= event["check"]:
        return runs
    share = event["runs"]
    merged = dict(runs)
    merged["rows"] = [row for row in runs["rows"] if not _within(row, "rows", step)] + share["rows"]
    held_map, shared = runs["window_map"], share["window_map"]
    merged["window_map"] = {
        name: held_map[name] if name in _HEADER_ONLY else [
            item for item in held_map.get(name, []) if not _within(item, name, step)
        ] + shared.get(name, [])
        for name in dict.fromkeys((*held_map, *shared))
    }
    merged["host_answered"] = runs["host_answered"] and share["host_answered"]
    for name in ("pending", "failed"):
        merged[name] = [item for item in runs.get(name, []) if _address(item) != step]
    merged["step_checks"] = [
        item for item in runs.get("step_checks", []) if _address(item) != step
    ] + [{**event["step"], "check": event["check"]}]
    return _settled(merged)


def checked_train_runs(
    open: Callable[[str], AbstractContextManager[IO[bytes]]], project: str, revision: str,
) -> dict:
    """The revision's `train-runs` reply with each step's `plan_step_checked` or `plan_check_failed` event merged in,
    once every step holds the outcome of the check the request started (`unchecked`).

    ``open`` opens a path under `/api` with a GET and its response. Opens the event connection at the cursor of a
    project read made before asking, so that no step's event can be missed.
    """
    with open(f"/projects/{quote(project)}/open") as response:
        cursor = json.load(response)["cursor"]
    with open(f"/projects/{quote(project)}/train-runs?{urlencode({'revision': revision})}") as response:
        runs = json.load(response)
    with open(f"/events?{urlencode({'folder': project, 'after': f'{cursor['instance']}:{cursor['position']}'})}") as events:
        lines = iter(events.readline, b"")
        while unchecked(runs):
            _, event = _until(lines, lambda kind, data: kind in {"plan_step_checked", "plan_check_failed"} and (
                data["project_id"] == project
            ))
            runs = with_step_event(runs, event)
    return runs


def _until(lines, wanted: Callable[[str, dict], bool]) -> tuple[str, dict]:
    """The next server-sent event that ``wanted`` accepts, by its kind and data."""
    kind, data = "message", []
    for raw in lines:
        line = raw.decode().rstrip("\r\n")
        if line.startswith("event:"):
            kind = line[6:].strip()
        elif line.startswith("data:"):
            data.append(line[5:].strip())
        elif not line:
            if data:
                parsed = json.loads("\n".join(data))
                if wanted(kind, parsed):
                    return kind, parsed
            kind, data = "message", []
    raise EOFError("The event connection closed before the event a test waits for.")
