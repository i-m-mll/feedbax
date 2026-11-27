"""A Job submitted by `feedbax run` runs in its project's environment, not in the submitter's interpreter."""

from pathlib import Path
import sys

import feedbax
from feedbax import project_environment
from feedbax.application.project_writer import dump_text_project
from feedbax.cli import main
from feedbax.contracts.jobs import StudioJobSubmission
from feedbax.contracts.project_io import ProjectConfiguration
from tests.support.host import job_row, wait_until
from tests.support.managed_train_fixture import managed_train_project

REPO = Path(__file__).resolve().parents[1]


def test_a_run_submitted_from_a_temporary_interpreter_runs_after_it_is_gone(host, tmp_path, monkeypatch, capsys):
    """Caught: the Job naming the submitter's `uv run --with` interpreter, which uv deletes when the submitter exits,
    so the Job fails with "No such file or directory" when it starts."""
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(host.root))
    folder = tmp_path / "managed"
    for relative, data in dump_text_project(
        managed_train_project(), ProjectConfiguration(project="managed", store="results"),
    ).items():
        (folder / relative).parent.mkdir(parents=True, exist_ok=True)
        (folder / relative).write_bytes(data)
    environment = project_environment.UvProject(REPO, Path(sys.executable), Path(feedbax.__file__).parent)
    monkeypatch.setattr(project_environment, "project_environment", lambda _folder: environment)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "deleted-environment" / "bin" / "python"))

    assert main(["run", str(folder / "managed.feedbax"), "train", "--json"]) == 0
    submission = StudioJobSubmission.model_validate_json(capsys.readouterr().out)
    (item,) = submission.items
    assert item.job_id is not None
    settled = wait_until(lambda: (row := job_row(host, item.job_id)) and row["state"] in {"succeeded", "failed"} and row)
    assert settled["state"] == "succeeded", settled
