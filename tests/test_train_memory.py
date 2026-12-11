"""A Train claims the predicted bytes of the largest program it runs, and reports them beside the rise in peak memory
over its whole running phase."""

import pytest

from feedbax.contracts.project import Project
from feedbax.host import memory
from feedbax.jobs import JobService
from feedbax.web.services.project_folder import ProjectFolderService
from tests.support.host import job_row, token, wait_until, stream_start
from tests.support.saved_project import save_project
from tests.support.saved_update_series import definition
from tests.support.application_registry import application_registries, new_application_registry_bundle

pytestmark = pytest.mark.real_process(
    "A Train's measured peak and its claim are the resident memory of a real worker process."
)


def _train(host, tmp_path, monkeypatch, *, batch_size: int):
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_ENABLE_X64", "0")
    raw = definition("last")
    raw["steps"]["train"]["base"]["inline"]["training_config"].update(
        n_batches=2, batch_size=batch_size,
    )
    folders = ProjectFolderService(tmp_path / "projects", application_registries())
    save_project(folders.root / "memory", Project.model_validate(raw))
    plan = folders.read_plan("memory", revision=None)
    (run,) = (run for run in plan.plan.runs if run.kind == "train")
    jobs = JobService(host, new_application_registry_bundle())
    (train,) = jobs.admit_plan(folders, plan, run_keys=(run.key,), token=token("train")).items
    return train.job_id


def _events(host, job_id, kind):
    return [event["data"] for event in host.events(stream_start(host))["events"] if event["job_id"] == job_id and event["kind"] == kind]


def test_a_trains_prediction_is_within_a_tenth_of_its_measured_peak(local_host, tmp_path, monkeypatch):
    job_id = _train(local_host, tmp_path, monkeypatch, batch_size=4096)
    wait_until(lambda: job_row(local_host, job_id, "succeeded"))
    (use,) = _events(local_host, job_id, "memory_use")
    assert abs(use["measured"] - use["predicted"]) <= 0.1 * use["predicted"], use


def test_a_train_whose_claim_exceeds_the_pool_fails_with_the_problem(local_host, tmp_path, monkeypatch):
    local_host.memory(limit=2**20)
    job_id = _train(local_host, tmp_path, monkeypatch, batch_size=8)
    failed = wait_until(lambda: job_row(local_host, job_id, "failed"))
    assert failed["outcome"]["error"]["code"] == memory.REFUSED_CODE
    assert not _events(local_host, job_id, "memory_use")
