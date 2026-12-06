"""Evaluate and Analyze on This Mac read a Train checkpoint that only the project's Store holds."""

from contextlib import ExitStack
from copy import deepcopy
import os
from pathlib import Path
import signal
import sys

import numpy as np
import pytest

from feedbax.application.bundle import new_application_registry_bundle
from feedbax.application.project_writer import dump_text_project
from feedbax.contracts.project import Project
from feedbax.contracts.project_io import read_text_project_snapshot
from feedbax.host import HostClient
from feedbax.host.current_checkpoints import CurrentCheckpoints
from feedbax.host.store import Store
from feedbax.jobs import JobService, take_custody
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.effective_success import SuccessView
from feedbax.web.services.project_folder import ProjectFolderService
from feedbax.web.services.project_plan import ProjectPlanService
from tests.support.finite_train import install_finite_gate
from tests.support.host import private_host as host_fixture, token, wait_until
from tests.test_canonical_evaluate_admission import _save_project
from tests.test_document_train_pair import authored_documents, document_project
from tests.test_exact_operation_checkpoint import probe  # noqa: F401 -- pytest fixture

host = host_fixture


def _project() -> Project:
    definition = document_project(authored_documents(), evaluation=True)
    train = deepcopy(definition["steps"]["train"])
    train["base"]["inline"]["training_config"].update(n_batches=6, checkpoints=[{"every": 2}])
    baseline = definition["steps"]["baseline"]
    steps = {
        "train": train,
        "held": baseline | {"inputs": {"subject": {"step": "train", "checkpoint": {"at": 2}}}},
        "unheld": baseline | {"inputs": {"subject": {"step": "train", "checkpoint": {"at": 4}}}},
    }
    return Project.model_validate(definition | {"steps": steps})


@pytest.mark.round("A collected Train's held checkpoint is evaluated on another Host and stays current after Resume.")
def test_evaluate_reads_a_held_checkpoint_of_a_collected_train(host, tmp_path, monkeypatch):
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_ENABLE_X64", "0")
    registries = new_application_registry_bundle()
    venue = HostClient(tmp_path / "venue-host", interpreter=Path(sys.executable))
    folders = ProjectFolderService(tmp_path / "projects")
    project = "held"
    _save_project(folders, project, _project())
    reviewed = folders.read_plan(project, revision=None)
    by_step = {run.key.step: run for run in reviewed.plan.runs}
    source = ImmutableArtifactBlobProvider(reviewed.store_path)
    venue_jobs = JobService(venue, registries)
    local_jobs = JobService(host, registries)

    def terminal(client, job, expected):
        def read():
            (found,) = client.jobs(job_id=job, include_launch=True)
            return found if found["outcome"] is not None else None

        row = wait_until(read)
        assert row["state"] == expected, row["outcome"]
        return row

    def launch(jobs, plan, step, name):
        (item,) = jobs.admit_plan(folders, plan, run_keys=(by_step[step].key,), token=token(name)).items
        return item

    def close_venue():
        if venue.address.exists():
            os.kill(venue.ping()["pid"], signal.SIGTERM)
            wait_until(lambda: not venue.address.exists())
        venue.prohibit_start()

    def subject(store, job):
        (bound,) = SuccessView(ImmutableArtifactBlobProvider(store)).read_attempt(job).receipt.inputs["subject"]
        return bound.evaluation_subject

    def states(store, job):
        with local_jobs.read_evaluation_result(store=store, job_id=job).open_states() as dataset:
            return dataset.data("checkpoint").tolist(), np.asarray(dataset.data("objective/total"))

    with ExitStack() as cleanup:
        venue.policy(compute=1)
        cleanup.callback(close_venue)
        gated = JobService(venue, registries)
        install_finite_gate(gated, tmp_path, stop_at=3, resume_at=4)
        train = launch(gated, reviewed, "train", "venue-train")
        assert train.disposition == "admitted", train.reason
        wait_until(lambda: (tmp_path / "before-stop").exists())
        gated.stop((train.job_id,), "checkpoint")
        stopped = terminal(venue, train.job_id, "stopped")
        control = launch(venue_jobs, reviewed, "held", "venue-control")
        assert control.disposition == "admitted", control.reason
        terminal(venue, control.job_id, "succeeded")
        close_venue()

        destination = tmp_path / "collected-results"
        _, location = folders.open_native_id(reviewed.project_id)
        saved = read_text_project_snapshot(location.path)
        configuration = saved.configuration.model_copy(update={"store": str(destination)})
        (location.path / saved.declaration).write_bytes(dump_text_project(saved.project, configuration)[saved.declaration])
        local = folders.read_plan(reviewed.project_id, revision=None)
        take_custody(source, stopped, project=local.project_id, store=local.store_path)
        local_jobs.mirror_session_attempt(
            stopped, project=local.project_id, store=local.store_path, project_root=local.project_root,
        )

        service = ProjectPlanService(folders, local_jobs)
        settled = service.read(project, revision=local.revision)
        assert settled.evaluations[by_step["held"].key].can_run
        unheld = launch(local_jobs, local, "unheld", "local-unheld")
        assert unheld.disposition == "rejected"

        train_request = by_step["train"].request_id
        view = SuccessView(ImmutableArtifactBlobProvider(local.store_path))
        database = Store(host.root / "host.sqlite")
        cleanup.callback(database.db.close)

        def producer_reads():
            reads = []
            with monkeypatch.context() as counting:
                for name in ("get_object", "get_tree", "read_ref"):
                    def count(store, *args, _read=getattr(ImmutableArtifactBlobProvider, name), **kwargs):
                        reads.append(args)
                        return _read(store, *args, **kwargs)

                    counting.setattr(ImmutableArtifactBlobProvider, name, count)
                database.db.set_trace_callback(reads.append)
                try:
                    assert CurrentCheckpoints(database, view, local.project_id).held(train_request) is not None
                finally:
                    database.db.set_trace_callback(None)
            return len(reads)

        before = producer_reads()
        evaluated = launch(local_jobs, local, "held", "local-held")
        assert evaluated.disposition == "admitted", evaluated.reason
        terminal(host, evaluated.job_id, "succeeded")
        assert producer_reads() == before, "the producer lookup grows with the project's results and attempts"

        assert subject(local.store_path, evaluated.job_id) == subject(source.root, control.job_id)
        (held_update,), held_total = states(local.store_path, evaluated.job_id)
        (control_update,), control_total = states(source.root, control.job_id)
        assert held_update == control_update == 2
        np.testing.assert_allclose(held_total, control_total, rtol=1e-6)
        assert settled_state(service, project, local, by_step["held"]) == "current"

        resumed = local_jobs.resume(train.job_id, token("local-resume"))
        terminal(host, resumed.job_id, "succeeded")
        assert settled_state(service, project, local, by_step["held"]) == "current"


def settled_state(service, project, plan, run):
    return service.read(project, revision=plan.revision).evaluations[run.key].result.validity.state


@pytest.mark.round("A collected Train's held checkpoint is the model an Analyze reads on another Host.")
def test_analyze_reads_a_held_checkpoint_of_a_collected_train(probe, tmp_path):
    from feedbax.application.composition import load_application
    from feedbax.contracts.artifact_custody import ContentObjectRef
    from feedbax.contracts.project_io import ProjectConfiguration
    from feedbax.host.light_jobs import dataset_member
    from feedbax.persistence.dataset import open_stored_dataset
    from feedbax.web.services.project_plan import read_settled_project_plan

    registries = load_application().bundle
    venue = HostClient(tmp_path / "venue-host", interpreter=Path(sys.executable))
    probe.raw["steps"]["train"]["base"]["inline"]["training_config"]["n_batches"] = 6
    probe.document("read-model", "read_weight")
    probe.analyze("held", "read-model", {"at": 2})
    probe.analyze("unheld", "read-model", {"at": 4})
    reviewed = probe.save()
    by_step = {row.key.step: row for row in reviewed.plan.rows}
    source = ImmutableArtifactBlobProvider(reviewed.store_path)

    def terminal(client, job, expected):
        def read():
            (found,) = client.jobs(job_id=job, include_launch=True)
            return found if found["outcome"] is not None else None

        row = wait_until(read)
        assert row["state"] == expected, row["outcome"]
        return row

    def launch(jobs, plan, step, name):
        (item,) = jobs.admit_plan(probe.folders, plan, run_keys=(by_step[step].key,), token=token(name)).items
        return item

    def close_venue():
        if venue.address.exists():
            os.kill(venue.ping()["pid"], signal.SIGTERM)
            wait_until(lambda: not venue.address.exists())
        venue.prohibit_start()

    with ExitStack() as cleanup:
        venue.policy(compute=1)
        cleanup.callback(close_venue)
        gated = JobService(venue, registries)
        install_finite_gate(gated, tmp_path, stop_at=3, resume_at=4)
        train = launch(gated, reviewed, "train", "venue-train")
        assert train.disposition == "admitted", train.reason
        wait_until(lambda: (tmp_path / "before-stop").exists())
        gated.stop((train.job_id,), "checkpoint")
        stopped = terminal(venue, train.job_id, "stopped")
        close_venue()

        destination = tmp_path / "collected-results"
        for name, data in dump_text_project(
            Project.model_validate(probe.raw), ProjectConfiguration(project="probe", store=str(destination)),
        ).items():
            (probe.folders.root / "probe" / name).write_bytes(data)
        local = probe.folders.read_plan("probe", revision=None)
        take_custody(source, stopped, project=local.project_id, store=local.store_path)
        probe.jobs.mirror_session_attempt(
            stopped, project=local.project_id, store=local.store_path, project_root=local.project_root,
        )

        assert launch(probe.jobs, local, "unheld", "local-unheld").disposition == "rejected"
        analyzed = launch(probe.jobs, local, "held", "local-held")
        assert analyzed.disposition == "admitted", analyzed.reason
        row = terminal(probe.host, analyzed.job_id, "succeeded")
        store = ImmutableArtifactBlobProvider(local.store_path)
        receipt = SuccessView(store).read_success(ContentObjectRef.model_validate(row["outcome"]["store_success"])).receipt
        (product,) = receipt.products["weight"]
        with open_stored_dataset(store, dataset_member(product)) as data:
            assert data.data("weight").item() == pytest.approx(3.0)  # one, plus one per update through update 2
        (bound,) = receipt.inputs["model"]
        assert bound.checkpoint_model.publication.pointer.run_id == train.job_id

        def held_state():
            light = read_settled_project_plan(local, probe.jobs).light
            (history,) = (history for key, history in light.items() if getattr(key, "run", key) == by_step["held"].key)
            return history.result.validity.state

        assert held_state() == "current"
        resumed = probe.jobs.resume(train.job_id, token("local-resume"))
        terminal(probe.host, resumed.job_id, "succeeded")
        assert held_state() == "current"
