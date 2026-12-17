"""What a running Train's reports change in the statuses a window receives, seen before the Train ends."""

import asyncio
from collections.abc import Sequence
import threading
from time import monotonic
from urllib.parse import urlencode

from fastapi.testclient import TestClient
import pytest

from feedbax.contracts.project import Project
from feedbax.desktop.release import AppPaths
from feedbax.home import WEB_DATA_VARIABLE
from feedbax.host import HostClient, progress, training_worker
from feedbax.web.app import create_app
from tests.support.checked_runs import with_step_event
from tests.support.event_stream import Frame, frames_until
from tests.support.hang import HANG_SECONDS
from tests.support.inline_host import inline_host_at
from tests.support.managed_train_fixture import managed_evaluation_step
from tests.support.python_task import PLUGINS
from tests.support.document_train_pair import authored_documents, document_project
from tests.support.saved_project import save_project

_NAME = "running"
_HELD = (2, 4)
"""The updates at whose checkpoint the Train waits for the test."""


def _project() -> Project:
    """A Train whose method reports a metric it does not declare, and an Evaluate of its checkpoint at update 2."""
    raw = document_project(authored_documents())
    train = raw["steps"]["train"]["base"]["inline"]
    train["method"] = "sequence_method.priced"
    train["settings"] = {"prices": {"knots": [0.5, 1]}}
    train["training_config"].update(n_batches=6, checkpoints=[{"at": update} for update in _HELD])
    raw["steps"]["evaluate"] = managed_evaluation_step("train") | {
        "inputs": {"subject": {"step": "train", "checkpoint": {"at": _HELD[0]}}},
    }
    return Project.model_validate(raw)


class _Shown:
    """What a window has seen of the Train: the statuses it read, completed by each `plan_step_checked` event."""

    def __init__(self, runs: dict) -> None:
        self.read_frames = 0
        self.runs = runs
        self.progress: list[int] = []
        self.observed: set[str] = set()

    def read(self, frames: Sequence[Frame]) -> None:
        for frame in frames[self.read_frames:]:
            if frame.event == "plan_step_checked":
                self.runs = with_step_event(self.runs, frame.data)
                self._observe()
        self.read_frames = len(frames)

    def _observe(self) -> None:
        shown = self.runs["window_map"]
        for row in shown["rows"]:
            if row["key"]["step"] != "train":
                continue
            if row["status"] == "running":
                self.observed.add("running")
            if (progress := row.get("progress")) is not None:
                self.progress.append(progress["completed"])
                if max(self.progress) > min(self.progress):
                    self.observed.add("advanced")
        if any(problem["code"] == "undeclared_metric" for problem in shown["problems"]):
            self.observed.add("undeclared")
        if any(edge.get("settled") for edge in shown["edges"] if edge["from_key"]["step"] == "train"):
            self.observed.add("held")


_ALL = {"running", "advanced", "undeclared", "held"}


@pytest.mark.real_process(
    "A real Train's phase, progress and checkpoint publications reach a window as statuses while it runs."
)
def test_a_running_trains_reports_reach_the_window_before_it_ends(tmp_path, monkeypatch):
    """Caught: while a Train runs, its row stays Starting, its progress stays at its first value, the metric its
    method does not declare is not a Problem, or an Evaluate of a checkpoint it has published still waits for it,
    until the Train ends."""
    monkeypatch.syspath_prepend(str(PLUGINS))
    monkeypatch.setenv(WEB_DATA_VARIABLE, str(tmp_path / "home"))
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    # Every update is reported, so that what the test waits for does not depend on the reporter's interval.
    monkeypatch.setattr(progress, "INTERVAL", 0.0)
    (tmp_path / "home").mkdir()
    projects = tmp_path / "projects"
    save_project(projects / _NAME, _project())

    released = {update: threading.Event() for update in _HELD}
    reached = {update: threading.Event() for update in _HELD}
    append = training_worker._Events.append

    def published(events, kind, data, *, sync=False):
        append(events, kind, data, sync=sync)
        if kind == "publication":
            update = data["checkpoint_product"]["checkpoint"]["completed_updates"]
            if update in reached:
                reached[update].set()
                assert released[update].wait(HANG_SECONDS)

    monkeypatch.setattr(training_worker._Events, "append", published)
    deadline = monotonic() + HANG_SECONDS / 2

    def until(frames: Sequence[Frame]) -> bool:
        shown.read(frames)
        if reached[_HELD[0]].is_set() and {"running", "held"} <= shown.observed and shown.progress:
            released[_HELD[0]].set()
        return (reached[_HELD[1]].is_set() and shown.observed == _ALL) or monotonic() > deadline  # real clock: the read must end within the hang limit when a state never arrives

    url = f"/api/projects/{_NAME}"
    with inline_host_at(AppPaths.resolve(instance_root=tmp_path / "instance").host) as host:
        try:
            with TestClient(create_app(
                projects_dir=projects, host=HostClient(host.root, interpreter=None), automatic_run="off",
            )) as client:
                opened = client.post(url + "/op/readProject", json={}).json()
                project, revision = opened["project_id"], opened["revision"]
                # The cursor is read first, so that every event after the statuses completes a part they hold.
                read = client.get("/api/jobs", params={"project": project}).json()["cursor"]
                statuses = client.get(f"{url}/train-runs", params={"revision": revision})
                assert statuses.status_code == 200, statuses.text
                shown = _Shown(statuses.json())
                submitted = client.post(f"{url}/train-runs", json={
                    "revision": revision, "token": "running-train",
                    "run_keys": [{"variant": "default", "step": "train", "row": "default"}],
                })
                assert submitted.status_code == 202, submitted.text
                query = urlencode([("machine", "true"), ("after", f"{read['instance']}:{read['position']}"), ("project", project), ("folder", project)])
                asyncio.run(frames_until(client.app, query, until))
                (job,) = host.jobs()
                assert job["outcome"] is None and _ALL - shown.observed == set()
        finally:
            for event in released.values():
                event.set()
