"""A read of a Train's checkpoints resolves to the same Model whichever machine made it and however many attempts it
took ([issue:567d2ec], [issue:8f821c4])."""

import pytest

from feedbax.contracts.refusal import UpdateNotSaved
from feedbax.jobs import JobService, take_custody
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.effective_success import SuccessView
from feedbax.persistence.outputs import Bound, HostFacts, HostJob, Last, Pending, Read, Updates, resolve
from feedbax.web.services.project_folder import ProjectFolderService
from tests.support.application_registry import application_registries, new_application_registry_bundle
from tests.support.finite_train import install_inline_finite_gate
from tests.support.host import job_row, no_guards, token, wait_until
from tests.support.inline_host import inline_host_at
from tests.support.collected_chain import chain_project, save_chain, settled_row


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_ENABLE_X64", "0")


def _train(jobs, folders, plan):
    (train,) = (run for run in plan.plan.runs if run.kind == "train")
    (item,) = jobs.admit_plan(folders, plan, run_keys=(train.key,), token=token(str(plan.store_path))).items
    assert item.disposition == "admitted", item.reason
    return train.request_id, item.job_id


def _resolve(store, request, items, host=None):
    return resolve(Read(request, "checkpoint", items), SuccessView(ImmutableArtifactBlobProvider(store)), host)


def _value(result):
    """What a reader receives: the item, its content and where it is, not which attempt's evidence names it."""
    assert isinstance(result, Bound), result
    return result.name, result.content, result.descriptor, result.where, result.update


# Catches a reader that finds a Train's updates only where one machine put them: an update published by a continuation
# here of an attempt collected from another machine is refused as not held (8f821c4), and a running Train's later
# update is refused rather than awaited.
def test_a_train_checkpoint_resolves_the_same_from_every_origin(inline_host, tmp_path, monkeypatch):
    folders = ProjectFolderService(tmp_path / "projects", application_registries())
    jobs = JobService(inline_host, new_application_registry_bundle())
    updates = Updates((2, 4))
    stores = {}

    finished = save_chain(folders, chain_project("last"), tmp_path / "finished")
    request, job = _train(jobs, folders, finished)
    settled_row(inline_host, job, "succeeded")
    stores["finished here"] = finished.store_path

    with inline_host_at(tmp_path / "venue-host") as venue_client:
        venue = save_chain(folders, chain_project("last"), tmp_path / "venue")
        _, job = _train(JobService(venue_client, new_application_registry_bundle()), folders, venue)
        attempt = settled_row(venue_client, job, "succeeded")
    collected = save_chain(folders, chain_project("last"), tmp_path / "collected")
    take_custody(
        ImmutableArtifactBlobProvider(venue.store_path), attempt, project=collected.project_id, store=collected.store_path,
    )
    stores["collected"] = collected.store_path

    install_inline_finite_gate(monkeypatch, tmp_path, stop_at=3, resume_at=4)
    (tmp_path / "finish-train").touch()
    with inline_host_at(tmp_path / "stopped-host") as venue_client:
        venue = save_chain(folders, chain_project("last"), tmp_path / "stopped")
        venue_jobs = JobService(venue_client, new_application_registry_bundle())
        _, job = _train(venue_jobs, folders, venue)
        wait_until(lambda: (tmp_path / "before-stop").exists())
        venue_jobs.stop([job], "checkpoint")
        attempt = settled_row(venue_client, job, "stopped")
    resumed = save_chain(folders, chain_project("last"), tmp_path / "resumed")
    take_custody(
        ImmutableArtifactBlobProvider(venue.store_path), attempt, project=resumed.project_id, store=resumed.store_path,
    )
    jobs.mirror_session_attempt(attempt, project=resumed.project_id, store=resumed.store_path, project_root=resumed.project_root)
    settled_row(inline_host, jobs.resume(job, token("resume"), guards=no_guards).job_id, "succeeded")
    stores["collected then resumed here"] = resumed.store_path

    expected = {origin: _resolve(store, request, updates) for origin, store in stores.items()}
    values = {origin: tuple(map(_value, results)) for origin, results in expected.items()}
    assert all(value == values["finished here"] for value in values.values()), values
    assert [result.update for result in expected["finished here"]] == [2, 4]
    assert all(
        _value(_resolve(store, request, Last())[0])[:4] == values["finished here"][1][:4] for store in stores.values()
    )

    (tmp_path / "before-stop").unlink()
    running = save_chain(folders, chain_project("last"), tmp_path / "running")
    _, job = _train(jobs, folders, running)
    wait_until(lambda: (tmp_path / "before-stop").exists())
    host = HostFacts(jobs={request: HostJob(job, (2, 4))}, attempts={request: job})
    wait_until(lambda: isinstance(_resolve(running.store_path, request, updates, host)[0], Bound))
    early, late = _resolve(running.store_path, request, updates, host)
    assert _value(early) == values["finished here"][0] and late == Pending(job)
    jobs.stop([job], "checkpoint")
    wait_until(lambda: job_row(inline_host, job, "stopped"))
    stopped = HostFacts(attempts={request: job})
    assert isinstance(_resolve(running.store_path, request, updates, stopped)[1], UpdateNotSaved)
