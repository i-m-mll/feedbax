"""`feedbax accept` accepts code-changed results as a client of the running Studio, as a window's Accept does."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from feedbax.application.project_writer import dump_text_project
from feedbax.cli import main
from feedbax.contracts.jobs import StudioSavedTrainResult
from feedbax.contracts.project_io import ProjectConfiguration
from feedbax.contracts.code_validity import SourceDifference, SourcePath
from feedbax.contracts.receipt_validity import (
    CodeReason, EnvironmentDifference, EnvironmentReason, FileDifference, ReceiptValidity,
)
from feedbax.desktop.release import AppPaths
from feedbax.jobs import PlanJobAttempts
from feedbax.web.app import create_app
from tests.support.desktop_service import desktop_service
from tests.support.managed_train_fixture import managed_train_project

DIGEST = "a" * 64
DIFFERENCE = {"kind": "source", "path": {"scope": "feedbax", "path": "runtime/model.py"},
              "before": DIGEST, "after": "b" * 64, "status": "changed"}


def _stale(request_id: str, reasons: list[dict]) -> StudioSavedTrainResult:
    return StudioSavedTrainResult(
        request_id=request_id, job_id="job-1", receipt={"manifest_id": "m", "manifest_sha256": DIGEST}, progress=None,
        validity=ReceiptValidity(receipt=(DIGEST, 10), state="stale", reasons=tuple(reasons)),
    )


def _call(*args: str) -> tuple[int, str, str]:
    out, err = StringIO(), StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = main(["accept", *args])
    return code, out.getvalue(), err.getvalue()


def test_accept_sends_the_judgement_a_window_sends_through_the_services_ticket(tmp_path, monkeypatch):
    """Mistakes: the command cannot reach the backend without a credential from disk; it accepts a result whose
    difference is not code, or one the selector does not name; or its judgement names other differences or author."""
    monkeypatch.setenv("FEEDBAX_ORCHESTRATION_ROOT", str(tmp_path / "orchestration"))
    monkeypatch.setenv("FEEDBAX_CONTROLLER_EVENT_LOG", str(tmp_path / "controller.jsonl"))
    checkout = tmp_path / "checkout"
    for name, content in dump_text_project(
        managed_train_project(), ProjectConfiguration(project="managed", store="results"),
    ).items():
        (checkout / name).parent.mkdir(parents=True, exist_ok=True)
        (checkout / name).write_bytes(content)
    app = create_app(projects_dir=tmp_path / "projects")
    # Built with their kinds unset, which the wire then leaves out, as the backend's own reasons are.
    reasons = [
        CodeReason(basis="source", differences=(SourceDifference.model_validate(
            {key: value for key, value in DIFFERENCE.items() if key != "kind"},
        ),)),
        FileDifference(path=SourcePath(scope="project", path="data.npz"), before=DIGEST, after=None),
    ]
    judged = []

    def serve_stale_results():
        """Once the app has started, give its one Train row a saved result with ``reasons``, and record Accepts."""
        monkeypatch.setattr(
            app.state.job_service, "read_plan_attempts", lambda **_scope: PlanJobAttempts(0, {}, host_answered=False),
        )
        step_runs = app.state.project_plan.step_runs

        def stale_runs(*args, **kwargs):
            runs = step_runs(*args, **kwargs)
            (row,) = runs.rows
            result = _stale(row.request_id, reasons)
            return runs.model_copy(update={"rows": [row.model_copy(update={"result": result})]})

        def result_validity_action(plan, request_id, receipt, *, judgement=None):
            judged.append((request_id, receipt, judgement))
            return ReceiptValidity(receipt=receipt, state="current")

        monkeypatch.setattr(app.state.project_plan, "step_runs", stale_runs)
        monkeypatch.setattr(app.state.job_service, "result_validity_action", result_validity_action)

    with TemporaryDirectory(prefix="fbx-", dir="/tmp") as short:
        code, _, err = _call(str(checkout), "train", "--reason", "why", "--home", short)
        assert code == 2 and "Studio is not running" in err, err
        paths = AppPaths.resolve(instance_root=Path(short))
        paths.control.mkdir(mode=0o700, parents=True)
        with desktop_service(app, paths.control / "service.sock"):
            serve_stale_results()
            code, out, err = _call(str(checkout), "nothing", "--reason", "why", "--home", short)
            assert code == 2 and "nothing" in err, err

            code, out, err = _call(str(checkout), "train", "--dry-run", "--json", "--home", short)
            assert code == 0, err
            (listed,) = json.loads(out)["items"]
            assert listed["disposition"] == "acceptable" and listed["differences"] == [DIFFERENCE]
            assert judged == []

            code, out, err = _call(str(checkout), "train", "--reason", "dev: commit abc", "--json", "--home", short)
            assert code == 0, err
            (accepted,) = json.loads(out)["items"]
            assert (accepted["disposition"], accepted["state"]) == ("accepted", "current")
            ((request_id, receipt, (differences, who, why)),) = judged
            assert request_id == accepted["request_id"] and receipt.root == (DIGEST, 10)
            assert [difference.model_dump(mode="json") for difference in differences] == [
                DIFFERENCE | {"statements": [], "functions": []},
            ]
            assert (who, why) == ("cli", "dev: commit abc")

            reasons[:] = [EnvironmentReason(differences=(EnvironmentDifference(distribution="jax", before="0.1", after="0.2"),))]
            code, out, err = _call(str(checkout), "train@default", "--reason", "why", "--json", "--home", short)
            assert code == 0, err
            (skipped,) = json.loads(out)["items"]
            assert skipped["disposition"] == "skipped" and len(judged) == 1
