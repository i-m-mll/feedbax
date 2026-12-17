"""Builders shared by the tests of studio costs."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from fastapi.testclient import TestClient

from feedbax.home import WEB_DATA_VARIABLE
from feedbax.web.app import create_app
from feedbax.web.services.remote_runs import RemoteRunsOwner
from tests.support.checked_runs import whole_train_runs
from tests.support.populated_project import NAME, saved_project

URL = f"/api/projects/{NAME}"


@contextmanager
def studio(root: Path, steps: int, remote_runs: RemoteRunsOwner | None = None) -> Iterator[tuple[TestClient, Path, str]]:
    """A Studio with a new home, and a new copy of the project, with the copy's Store and revision; with ``remote_runs``
    as its owner of machines."""
    saved_project(steps, root / NAME)
    with pytest.MonkeyPatch.context() as patch, TemporaryDirectory(dir=root.parent) as home:
        patch.setenv(WEB_DATA_VARIABLE, str(Path(home)))
        with TestClient(create_app(projects_dir=root, automatic_run="off", remote_runs=remote_runs)) as client:
            opened = client.post(URL + "/op/readProject", json={})
            assert opened.status_code == 200, opened.text
            yield client, root / NAME / "results", opened.json()["revision"]


@pytest.fixture(autouse=True)
def absent_host(tmp_path, monkeypatch):
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(tmp_path / "host"))
    monkeypatch.setenv("FEEDBAX_ORCHESTRATION_ROOT", str(tmp_path / "orchestration"))
    monkeypatch.setenv("FEEDBAX_CONTROLLER_EVENT_LOG", str(tmp_path / "controller.jsonl"))


def _plan(client: TestClient, revision: str) -> dict:
    return whole_train_runs(client, client.post(URL + "/op/readProject", json={}).json()["project_id"], revision)["window_map"]
