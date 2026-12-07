"""A revision's statuses with every step checked, for tests that assert on them.

`train-runs` answers at once with the steps checked so far; the others arrive as `plan_step_checked` events. A test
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
    view = service.read(project, revision=revision, maintain_validity=True)
    return json.loads(service.response(view, include_window_map=True).model_dump_json(exclude_unset=True))


def requested_train_runs(client: Any, project: str, revision: str, timeout: float = 120) -> dict:
    """The reply of ``client``'s `train-runs` with each step's `plan_step_checked` event merged in, once none is
    pending. ``project`` is the project's id, which its events name."""
    from threading import Event

    from feedbax.contracts.jobs import StudioPlanStepChecked

    arrived = Event()
    with client.app.state.project_folders.step_events.subscribed([project], arrived.set) as events:
        response = client.get(f"/api/projects/{quote(project)}/train-runs", params={"revision": revision})
        assert response.status_code == 200, response.text
        runs = response.json()
        while runs.get("pending"):
            if not arrived.wait(timeout):
                raise TimeoutError(f"No step of {project} was checked in {timeout} s.")
            arrived.clear()
            for event in events():
                if isinstance(event, StudioPlanStepChecked):
                    runs = with_step_checked(runs, event.model_dump(mode="json", exclude_unset=True))
    return runs


def _within(item: dict, name: str, step: tuple[str, str]) -> bool:
    if name == "steps":
        return (item["variant"], item["step_id"]) == step
    if name == "edges":
        return (item["to_key"]["variant"], item["to_key"]["step"]) == step
    if name == "problems":
        return (item.get("variant"), item.get("step")) == step
    return (item["key"]["variant"], item["key"]["step"]) == step


def with_step_checked(runs: dict, event: dict) -> dict:
    """``runs`` with ``event``'s share in place of the step's, unless ``runs`` holds a share from a later check.

    The rule the page applies; an event of another revision changes nothing.
    """
    step = event["step"]["variant"], event["step"]["step_id"]
    held = {(item["variant"], item["step_id"]): item["check"] for item in runs.get("step_checks", [])}
    if event["revision"] != runs["revision"] or held.get(step, 0) >= event["check"]:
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
    merged["pending"] = [item for item in runs.get("pending", []) if (item["variant"], item["step_id"]) != step]
    merged["step_checks"] = [
        item for item in runs.get("step_checks", []) if (item["variant"], item["step_id"]) != step
    ] + [{**event["step"], "check": event["check"]}]
    if not merged["pending"]:
        del merged["pending"]
    return merged


def checked_train_runs(
    open: Callable[[str], AbstractContextManager[IO[bytes]]], project: str, revision: str,
) -> dict:
    """The revision's `train-runs` reply with each step's `plan_step_checked` event merged in, once none is pending.

    ``open`` opens a path under `/api` with a GET and its response. Listens on the event connection before asking,
    so that no step's event can be missed.
    """
    with open(f"/events?{urlencode({'folder': project})}") as events:
        lines = iter(events.readline, b"")
        _until(lines, lambda kind, _: kind == "replay_complete")
        with open(f"/projects/{quote(project)}/train-runs?{urlencode({'revision': revision})}") as response:
            runs = json.load(response)
        while runs.get("pending"):
            _, event = _until(lines, lambda kind, data: kind == "plan_step_checked" and data["project_id"] == project)
            runs = with_step_checked(runs, event)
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
