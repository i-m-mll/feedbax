"""A job answers each of its requests: its result states an outcome for each, which the Host records apart."""

from dataclasses import replace
import os
from pathlib import Path

import pytest

from feedbax.contracts.project import Project
from feedbax.host.protocol import LIGHT_ENTRYPOINT
from feedbax.host.store import Store
from feedbax.jobs import JobService
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.effective_success import SuccessView
from feedbax.web.services.project_folder import ProjectFolderService
from tests.support.application_registry import application_registries, new_application_registry_bundle
from tests.support.host import job_row, run_rows, token, wait_until
from tests.support.saved_project import save_project
from tests.support.saved_update_series import definition

ANSWERED, REFUSED = "analyze:" + "a" * 64, "analyze:" + "b" * 64
REFUSAL = {"code": "cannot_run", "at": {"path": "/steps/b/source"}, "detail": "No such source."}


def test_a_job_of_two_requests_records_the_answer_of_one_when_the_other_fails(tmp_path):
    """Caught: a job whose one request fails drops the receipt its other request published, or reads as succeeded."""
    store = ImmutableArtifactBlobProvider(tmp_path / "store")
    receipt = store.store_object(b"the receipt of the answered request")
    host = Store(tmp_path / "host.sqlite")
    with host.db:
        host.insert_queued({
            "id": "job", "project": "p", "store_id": store.read_store_id(), "slot": "light", "data": {},
            "requests": {ANSWERED: "kept", REFUSED: "kept"},
            "launch": {"warm_entrypoint": LIGHT_ENTRYPOINT, "payload": {"manifest_root": str(store.root)}},
        })
        host.db.execute("UPDATE jobs SET state='running', delivery=1, bound_inputs_sha256='bound' WHERE id='job'")
        host.ingest(host.get("job"), "terminal", {
            "outcome": "failed", "error": REFUSAL, "bound_inputs_sha256": "bound",
            "requests": {ANSWERED: {"receipt": receipt.model_dump(mode="json")}, REFUSED: {"error": REFUSAL}},
        })
    answers = {
        row["request"]: (row["state"], row["answer"])
        for row in host.jobs(project="p", request=None, job_id=None, include_launch=False)
    }
    assert answers == {
        ANSWERED: ("failed", {"receipt": receipt.model_dump(mode="json")}),
        REFUSED: ("failed", {"error": REFUSAL}),
    }
    assert store.object_path(receipt).read_bytes() == b"the receipt of the answered request"


KILL_AT_RESULT = """
import os
import signal

from feedbax.host.training_worker import _Events

result = _Events.result


def killed(self, outcome):
    if outcome.outcome == "succeeded" and outcome.published is not None:
        os.killpg(os.getpgid(0), signal.SIGKILL)
    return result(self, outcome)


_Events.result = killed
"""


@pytest.mark.real_process(
    "An Evaluate's worker group must die by SIGKILL after its receipt is in the Store and before it reports, and the"
    " Host must see the group gone with no report."
)
def test_an_evaluate_killed_after_publishing_ends_lost_and_the_next_run_reuses_its_receipt(host, tmp_path, monkeypatch):
    """Caught: a result in the Store whose worker died before reporting is computed again by the next Run, or the
    job that made it reads as anything but lost."""
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_ENABLE_X64", "0")
    raw = definition("last")
    del raw["steps"]["train"]["base"]["inline"]["training_config"]["checkpoints"]
    jobs = JobService(host, new_application_registry_bundle())
    folders = ProjectFolderService(tmp_path / "projects", application_registries())
    save_project(folders.root / "killed", Project.model_validate(raw))
    plan = folders.read_plan("killed", revision=None)
    runs = {run.kind: run for run in plan.plan.runs}
    run_rows(jobs, folders, plan, (runs["train"].key,))
    (tmp_path / "kill_at_result.py").write_text(KILL_AT_RESULT)
    jobs._evaluation_worker = replace(
        jobs._evaluation_worker,
        env=jobs._evaluation_worker.env | {"PYTHONPATH": os.pathsep.join((str(tmp_path), str(Path.cwd())))},
        preload=(*jobs._evaluation_worker.preload, "kill_at_result"),
    )
    (evaluate,) = jobs.admit_plan(folders, plan, run_keys=(runs["evaluate"].key,), token=token("killed")).items
    assert evaluate.disposition == "admitted"
    lost = wait_until(lambda: job_row(host, evaluate.job_id, "interrupted"))
    assert lost["outcome"]["error"]["code"] == "worker_lost"
    published = SuccessView(ImmutableArtifactBlobProvider(plan.store_path)).read_attempt(evaluate.job_id)
    assert published is not None
    (again,) = jobs.admit_plan(folders, plan, run_keys=(runs["evaluate"].key,), token=token("again")).items
    assert again.disposition == "reused", again
    assert SuccessView(ImmutableArtifactBlobProvider(plan.store_path)).authored(runs["evaluate"].request_id) == published
