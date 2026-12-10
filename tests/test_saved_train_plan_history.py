"""A Train row's previous result, read from the attempts admitted at the row."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
import shutil

from fastapi.testclient import TestClient

from feedbax.application.project_writer import dump_text_project
from feedbax.contracts.base import DEFAULT_MANIFEST_ROOT_ENV
from feedbax.contracts.jobs import JobStatus
from feedbax.contracts.project import Project
from feedbax.contracts.project_io import ProjectConfiguration
from feedbax.planner.project_plan import RunKey
from feedbax.web.app import create_app
from tests.support.host import token, wait_until
from tests.support.managed_train_fixture import managed_stored_train_payload

ROWS = ("first", "second")


def _write(root: Path, seed: int, rows=ROWS) -> None:
    payload = managed_stored_train_payload(batches=2) | {"seed": seed}
    project = Project.model_validate({
        "steps": {"fit": {"label": "Fit", "kind": "train", "base": {"inline": payload}}},
        "sweep": {"rows": {row: {} for row in rows}},
    })
    for path in root.iterdir() if root.exists() else ():
        if path.name != "results":
            shutil.rmtree(path) if path.is_dir() else path.unlink()
    for relative, data in dump_text_project(project, ProjectConfiguration(project="reach", store="results")).items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


@contextmanager
def _trained(host, tmp_path, monkeypatch) -> Iterator[tuple[object, Path, str, str]]:
    """A project whose rows run one Train request, saved once at the first row; its service, root, request and job."""
    projects = tmp_path / "projects"
    root = projects / "reach"
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(host.root))
    monkeypatch.setenv(DEFAULT_MANIFEST_ROOT_ENV, str(root / "results"))
    monkeypatch.setenv("FEEDBAX_ORCHESTRATION_ROOT", str(tmp_path / "orchestration"))
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    _write(root, 0)
    with TestClient(create_app(projects_dir=projects, automatic_run="off")) as client:
        service = client.app.state.project_plan
        settled = service.read("reach", revision=None).settled
        first = RunKey("first", "fit", "default")
        (item,) = service.jobs.admit_plan(service.folders, settled, run_keys=(first,), token=token("first")).items
        assert item.disposition == "admitted"
        wait_until(lambda: service.read("reach", revision=None).history[first].status is JobStatus.SUCCEEDED)
        request = next(run.request_id for run in settled.plan.runs if run.key == first)
        yield service, root, request, item.job_id


def _previous(service, key: RunKey) -> tuple[str, str] | None:
    history = service.read("reach", revision=None).history[key]
    return (history.previous.request_id, history.previous.job_id) if history.previous is not None else None


def test_an_edited_row_shows_its_earlier_requests_result_as_previous(inline_host, tmp_path, monkeypatch):
    """Caught: a row edited from one request to another loses the earlier request's saved result."""
    with _trained(inline_host, tmp_path, monkeypatch) as (service, root, request, job):
        _write(root, 1)
        assert _previous(service, RunKey("first", "fit", "default")) == (request, job)


def test_a_result_reused_from_another_row_is_previous_at_this_row(inline_host, tmp_path, monkeypatch):
    """Caught: a row given another row's result of the same request does not find it once its definition changes."""
    with _trained(inline_host, tmp_path, monkeypatch) as (service, root, request, job):
        second = RunKey("second", "fit", "default")
        settled = service.read("reach", revision=None).settled
        (item,) = service.jobs.admit_plan(
            service.folders, settled, run_keys=(second,), token=token("second"), reuse_completed=True,
        ).items
        assert item.disposition == "reused", item
        _write(root, 1)
        assert _previous(service, second) == (request, job)


def test_a_row_removed_and_restored_shows_its_previous_result(inline_host, tmp_path, monkeypatch):
    """Caught: a row that leaves the plan and returns with a new definition loses its saved result."""
    with _trained(inline_host, tmp_path, monkeypatch) as (service, root, request, job):
        _write(root, 0, rows=("second",))
        assert RunKey("first", "fit", "default") not in service.read("reach", revision=None).history
        _write(root, 1)
        assert _previous(service, RunKey("first", "fit", "default")) == (request, job)
