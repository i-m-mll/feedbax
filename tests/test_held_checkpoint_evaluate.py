"""Evaluate and Analyze on This Mac read a Train checkpoint that only the project's Store holds."""

import json
import os
import signal
import sys
import time
from contextlib import ExitStack
from copy import deepcopy
from functools import partial
from pathlib import Path
from uuid import uuid4

import numpy as np
import pytest

from feedbax.contracts.refusal import UpdateNotSaved
from feedbax.contracts.execution_target import SessionTargetProfile
from feedbax.contracts.project import Project
from feedbax.contracts.project_io import dump_text_project
from feedbax.contracts.project_io import read_text_project_snapshot
from feedbax.host import HostClient
from feedbax.host.current_checkpoints import CurrentCheckpoints
from feedbax.host.plan_history import plan_run_key
from feedbax.host.store import Store
from feedbax.jobs import JobService, take_custody
from feedbax.orchestration.session import KeepOpen, SessionAuthorization, SessionDriver
from feedbax.orchestration.session_jobs import SessionJobs
from feedbax.orchestration.targets import TargetRegistry
from feedbax.orchestration.venue_jobs import VenueJobs
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.effective_success import SuccessView
from feedbax.web.services.project_folder import ProjectFolderService
from feedbax.web.services.project_plan import ProjectPlanService
from feedbax.web.services.remote_runs import (
    ProjectRemoteRuns,
    StudioRemoteRuns,
    StudioVenue,
    StudioVenueQuote,
)
from tests.support.application_registry import application_registries, new_application_registry_bundle
from tests.support.finite_train import install_finite_gate
from tests.support.host import token, wait_until
from tests.support.publication_gate import publication_gate
from tests.support.project_files import changing
from tests.support.session_venue import (
    ENVIRONMENT,
    LocalVenueProvider,
    evidence,
    open_approved,
    verify_authorization,
)
from tests.support.store_transport import loopback_store
from tests.support.saved_project import save_project
from tests.support.document_train_pair import authored_documents, document_project
from tests.support.host import no_guards, resume
from tests.support.held import custody_states, held_attempts

pytest_plugins = ["tests.support.exact_operation_checkpoint"]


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


@pytest.mark.real_process("A collected Train's held checkpoint is evaluated on another Host and stays current after Resume.")
def test_evaluate_reads_a_held_checkpoint_of_a_collected_train(private_host, tmp_path, monkeypatch):
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_ENABLE_X64", "0")
    registries = new_application_registry_bundle()
    venue = HostClient(tmp_path / "venue-host", interpreter=Path(sys.executable))
    folders = ProjectFolderService(tmp_path / "projects", application_registries())
    project = "held"
    save_project(folders.root / project, _project())
    reviewed = folders.read_plan(project, revision=None)
    by_step = {run.key.step: run for run in reviewed.plan.runs}
    source = ImmutableArtifactBlobProvider(reviewed.store_path)
    venue_jobs = JobService(venue, registries)
    local_jobs = JobService(private_host, registries)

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
        with local_jobs.read_evaluation_result(store=store, job_id=job).open() as dataset:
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
        with changing(location.path / saved.declaration):
            (location.path / saved.declaration).write_bytes(
                dump_text_project(saved.project, configuration, registries=folders.regions)[saved.declaration],
            )
        local = folders.read_plan(reviewed.project_id, revision=None)
        take_custody(source, stopped, project=local.project_id, store=local.store_path)

        service = ProjectPlanService(folders, local_jobs)
        settled = service.read(project, revision=local.revision)
        assert settled.evaluations[by_step["held"].key].can_run
        # Update 4 is still to come, but from a Train with no job here to wait on: refused as update_not_saved.
        unheld = launch(local_jobs, local, "unheld", "local-unheld")
        assert unheld.disposition == "rejected" and unheld.reason is not None
        assert unheld.reason.endswith(UpdateNotSaved.template.format(updates=4, nearest=3)), unheld.reason

        train_request = by_step["train"].request_id
        database = Store(private_host.root / "host.sqlite")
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
                    view = SuccessView(ImmutableArtifactBlobProvider(local.store_path))
                    assert CurrentCheckpoints(database, view, local.project_id).publications(train_request).lineage
                finally:
                    database.db.set_trace_callback(None)
            return len(reads)

        before = producer_reads()
        evaluated = launch(local_jobs, local, "held", "local-held")
        assert evaluated.disposition == "admitted", evaluated.reason
        terminal(private_host, evaluated.job_id, "succeeded")
        assert producer_reads() == before, "the producer lookup grows with the project's results and attempts"

        assert subject(local.store_path, evaluated.job_id) == subject(source.root, control.job_id)
        (held_update,), held_total = states(local.store_path, evaluated.job_id)
        (control_update,), control_total = states(source.root, control.job_id)
        assert held_update == control_update == 2
        np.testing.assert_allclose(held_total, control_total, rtol=1e-6)
        assert settled_state(service, project, local, by_step["held"]) == "current"

        resumed = resume(local_jobs, local, train.job_id, token("local-resume"), guards=no_guards)
        terminal(private_host, resumed.job_id, "succeeded")
        assert settled_state(service, project, local, by_step["held"]) == "current"
        unheld = launch(local_jobs, local, "unheld", "local-unheld-resumed")
        assert unheld.disposition == "admitted", unheld.reason
        terminal(private_host, unheld.job_id, "succeeded")


def settled_state(service, project, plan, run):
    return service.read(project, revision=plan.revision).evaluations[run.key].result.validity.state


@pytest.mark.real_process("A collected Train's held checkpoint is the model an Analyze reads on another Host.")
def test_analyze_reads_a_held_checkpoint_of_a_collected_train(probe, tmp_path):
    from feedbax.contracts.artifact_custody import ContentObjectRef
    from feedbax.persistence.dataset import dataset_member
    from feedbax.persistence.dataset import open_stored_dataset
    from feedbax.web.services.project_plan import read_settled_project_plan

    registries = application_registries()
    venue = HostClient(tmp_path / "venue-host", interpreter=Path(sys.executable))
    probe.raw["steps"]["train"]["base"]["inline"]["training_config"]["n_batches"] = 6
    probe.document("read-model", "read_weight")
    probe.analyze("held", "read-model", {"at": 2})
    probe.analyze("unheld", "read-model", {"at": 4})
    probe.analyze("series", "read-model", [{"at": 2}, {"at": 4}])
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
        save_project(probe.folders.root / "probe", Project.model_validate(probe.raw), store=str(destination))
        local = probe.folders.read_plan("probe", revision=None)
        take_custody(source, stopped, project=local.project_id, store=local.store_path)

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
        resumed = resume(probe.jobs, local, train.job_id, token("local-resume"), guards=no_guards)
        terminal(probe.host, resumed.job_id, "succeeded")
        assert held_state() == "current"

        # 8f821c4: update 4, which only the continuation here published, is read through the collected attempt it
        # resumed, alone and in a series with update 2.
        for step, weights in (("unheld", [5.0]), ("series", [3.0, 5.0])):
            item = launch(probe.jobs, local, step, f"local-{step}-after-resume")
            assert item.disposition == "admitted", item.reason
            row = terminal(probe.host, item.job_id, "succeeded")
            receipt = SuccessView(store).read_success(ContentObjectRef.model_validate(row["outcome"]["store_success"])).receipt
            (product,) = receipt.products["weight"]
            with open_stored_dataset(store, dataset_member(product)) as data:
                assert np.asarray(data.data("weight")).ravel().tolist() == pytest.approx(weights)


@pytest.mark.real_process("Analyze steps read a collected Train that was resumed to success on another Host.")
@pytest.mark.parametrize("with_train", [True, False], ids=["with its Train", "alone"])
def test_readers_of_a_collected_train_resumed_here_succeed_or_state_a_problem(probe, tmp_path, with_train):
    """A reader of a Train stopped on a machine, collected and resumed to success here, ends: it succeeds, or it is
    refused or blocked with a reason. None waits on an edge nothing will bind."""
    registries = application_registries()
    venue = HostClient(tmp_path / "venue-host", interpreter=Path(sys.executable))
    probe.raw["steps"]["train"]["base"]["inline"]["training_config"]["n_batches"] = 6
    probe.document("read-model", "read_weight")
    probe.analyze("early", "read-model", {"at": 2})
    probe.analyze("late", "read-model", {"at": 4})
    probe.analyze("series", "read-model", [{"at": 2}, {"at": 4}])
    reviewed = probe.save()
    by_step = {row.key.step: row for row in reviewed.plan.rows}

    def ended(client, job):
        def read():
            (found,) = client.jobs(job_id=job, include_launch=True)
            return found if found["outcome"] is not None else None

        return wait_until(read)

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
        (train,) = gated.admit_plan(
            probe.folders, reviewed, run_keys=(by_step["train"].key,), token=token("venue-train"),
        ).items
        wait_until(lambda: (tmp_path / "before-stop").exists())
        gated.stop((train.job_id,), "checkpoint")
        stopped = ended(venue, train.job_id)
        assert stopped["state"] == "stopped", stopped["outcome"]
        close_venue()

        save_project(probe.folders.root / "probe", Project.model_validate(probe.raw), store=str(tmp_path / "collected-results"))
        local = probe.folders.read_plan("probe", revision=None)
        take_custody(ImmutableArtifactBlobProvider(reviewed.store_path), stopped, project=local.project_id, store=local.store_path)
        resumed = resume(probe.jobs, local, train.job_id, token("local-resume"), guards=no_guards)
        assert not probe.host.jobs(job_id=train.job_id), "the collected attempt has no row here"
        assert resumed.continues == train.job_id, "the continuation names the collected attempt it resumes"
        assert ended(probe.host, resumed.job_id)["state"] == "succeeded"

        readers = ("early", "late", "series")
        steps = ("train", *readers) if with_train else readers
        items = probe.jobs.admit_plan(
            probe.folders, local, run_keys=tuple(by_step[step].key for step in steps), token=token("local"),
        ).items
        assert len(items) == len(steps)
        for item in items:
            step = json.loads(item.run_key.split("/")[0])[1]
            if step == "train" or item.disposition == "rejected":
                assert item.disposition != "rejected" or item.reason, step
                continue
            row = ended(probe.host, item.job_id)
            assert row["state"] == "succeeded" or row["outcome"].get("error", {}).get("message"), (step, row["outcome"])


ISSUER_KEY = b"fixture issuing key for held checkpoint reads"


class _Machines:
    """Loopback machines whose Train workers stop at the publications ``gate`` names."""

    def __init__(self, tmp_path, gate):
        self.provider = LocalVenueProvider(tmp_path / "provider", host_environment=publication_gate(gate))
        self.driver = SessionDriver(
            tmp_path / "controller", self.provider, verify_authorization=partial(verify_authorization, key=ISSUER_KEY),
        )
        self.transport = loopback_store(tmp_path / "transfer", tmp_path / "ssh").endpoint.connection
        self.profile = SessionTargetProfile(
            kind="session", id="cpu-rehearsal", label="CPU rehearsal", driver=self.provider.target,
            resources={"compute": 1}, lifecycle=KeepOpen(kind="keep-open"), maximum_microusd=720_000,
        )
        self.owner = StudioRemoteRuns(
            (self.profile,),
            (StudioVenue(self.driver, ENVIRONMENT, self.venue_jobs, 600, lambda _: StudioVenueQuote(self.provider.rate)),),
            attest=lambda quote, request: _authorization(request, expires_at_ms=quote.expires_at_ms),
        )
        self.remote = ProjectRemoteRuns(self.owner)

    def venue_jobs(self, driver, session_id):
        directory = self.provider.directory(driver.record(session_id).venue)
        return SessionJobs(driver, session_id, VenueJobs(
            self.transport, python=sys.executable, cwd=Path.cwd(), host_root=directory / "host",
            projects_root=directory / "projects", stores_root=directory / "stores",
        ))

    def request(self):
        request = TargetRegistry((self.profile,), (self.provider,)).session_request(
            self.profile.id, session_id=uuid4(), environment=ENVIRONMENT,
        )
        return request, _authorization(request, expires_at_ms=time.time_ns() // 1_000_000 + 600_000)

    def open(self, folders, plan, run_keys):
        """Open a machine for ``run_keys`` of ``plan`` and deliver them; its record and the delivered items."""
        request, authorization = self.request()
        _, submission = open_approved(
            self.driver, self.venue_jobs, folders, plan, run_keys, request=request, authorization=authorization,
        )
        return self.driver.record(request.id), submission.items

def _authorization(request, *, expires_at_ms):
    fields = {
        "operator": "local-operator", "method": "test-issuer", "request_digest": request.digest,
        "expires_at_ms": expires_at_ms, "ceiling_microusd": request.maximum_microusd,
    }
    return SessionAuthorization(**fields, evidence=evidence(fields, ISSUER_KEY))


@pytest.mark.real_process(
    "An Evaluate here reads a checkpoint of a Train still running on a machine, and stays current after the Train "
    "succeeds there, or is lost and resumed here."
)
def test_evaluate_reads_a_held_checkpoint_of_a_train_running_on_a_machine(private_host, tmp_path, monkeypatch):

    from feedbax.contracts.execution_target import LOCAL_TARGET_ID
    from feedbax.orchestration.session import LIVE_ATTEMPT_STATES
    from feedbax.persistence.train_job import held_train_job_ref, read_train_job
    from feedbax.web.services.project_plan import run_refusals, run_selection

    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_ENABLE_X64", "0")
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(private_host.root))
    registries = new_application_registry_bundle()
    folders = ProjectFolderService(tmp_path / "projects", application_registries())
    local_jobs = JobService(private_host, registries)
    plans = {}
    for name in ("control", "finish", "lost"):
        save_project(folders.root / name, _project())
        plans[name] = folders.read_plan(name, revision=None)
    by_step = {run.key.step: run for run in plans["control"].plan.runs}

    gate = tmp_path / "gate"
    machines = _Machines(tmp_path, gate)
    provider, owner, remote = machines.provider, machines.owner, machines.remote
    service = ProjectPlanService(folders, local_jobs, remote)

    def observe():
        owner.observe(local_jobs)

    def ended(job):
        """How a collected attempt ended, as its machine last reported it; None while it is reported live."""
        state = custody_states(owner.controllers).get(job)
        return None if state in LIVE_ATTEMPT_STATES else state

    def held_at(name, job, update):
        store = ImmutableArtifactBlobProvider(plans[name].store_path)
        ref = held_train_job_ref(store, job)
        return ref is not None and read_train_job(store, job, expected=ref).recovery.pointer.completed_updates == update

    def local_terminal(job):
        return wait_until(lambda: (rows := private_host.jobs(job_id=job)) and rows[0]["outcome"] and rows[0])

    def evaluate_here(name, step):
        (item,) = local_jobs.admit_plan(folders, plans[name], run_keys=(by_step[step].key,), token=token(f"{name}-{step}")).items
        assert item.disposition == "admitted", item.reason
        row = local_terminal(item.job_id)
        assert row["state"] == "succeeded", row["outcome"]
        return item.job_id

    def validity(name):
        return service.read(name, revision=plans[name].revision).evaluations[by_step["held"].key].result.validity.state

    def states(name, job):
        with local_jobs.read_evaluation_result(store=plans[name].store_path, job_id=job).open() as dataset:
            return dataset.data("checkpoint").tolist(), np.asarray(dataset.data("objective/total"))

    private_host.policy(compute=1)
    (control_train,) = local_jobs.admit_plan(folders, plans["control"], run_keys=(by_step["train"].key,), token=token("control")).items
    assert local_terminal(control_train.job_id)["state"] == "succeeded"
    control = evaluate_here("control", "held")

    with ExitStack() as cleanup:
        cleanup.callback(service.close)
        cleanup.callback(owner.stop_collection)
        cleanup.callback(lambda: [provider.remove(resource) for resource in provider.inventory()])
        # A Train held after update 2 on the machine: its update 2 is evaluated here while it runs, then it succeeds.
        (gate / "hold-2").touch()
        _, (finishing,) = machines.open(folders, plans["finish"], (by_step["train"].key,))
        wait_until(lambda: (gate / "at-2").exists())
        wait_until(lambda: observe() or held_at("finish", finishing.job_id, 2))
        evaluate_here("finish", "held")
        assert validity("finish") == "current"
        (gate / "hold-2").unlink()
        wait_until(lambda: observe() or ended(finishing.job_id) == "succeeded")
        assert validity("finish") == "current"

        # A Train held at update 4 after update 2 reached this Mac: 2 runs here, 4 waits on the machine.
        for update in (2, 4):
            (gate / f"hold-{update}").touch()
        state, (cut,) = machines.open(folders, plans["lost"], (by_step["train"].key,))
        wait_until(lambda: (gate / "at-2").exists())
        wait_until(lambda: observe() or held_at("lost", cut.job_id, 2))
        (gate / "hold-2").unlink()
        wait_until(lambda: (gate / "at-4").exists())
        assert not held_at("lost", cut.job_id, 4)
        read = service.read("lost", revision=plans["lost"].revision)
        refused = run_refusals(run_selection(read, (by_step["held"].key, by_step["unheld"].key)), LOCAL_TARGET_ID)
        assert by_step["held"].key not in refused and by_step["unheld"].key in refused
        (unheld,) = local_jobs.admit_plan(folders, plans["lost"], run_keys=(by_step["unheld"].key,), token=token("unheld")).items
        assert unheld.disposition == "rejected"
        evaluated = evaluate_here("lost", "held")
        (update,), total = states("lost", evaluated)
        (control_update,), control_total = states("control", control)
        assert update == control_update == 2
        np.testing.assert_allclose(total, control_total, rtol=1e-6)

        machines.provider.lose(state.venue)
        (gate / "hold-4").unlink()
        assert wait_until(lambda: observe() or ended(cut.job_id)) == "interrupted"
        assert validity("lost") == "current"
        resumed = resume(local_jobs, plans["lost"], cut.job_id, "local-resume", guards=no_guards, remote=remote)
        assert local_terminal(resumed.job_id)["state"] == "succeeded"
        assert validity("lost") == "current"


@pytest.mark.real_process(
    "While a Train resumed on a second machine runs, an Evaluate here of an update before the loss reads the lost "
    "attempt's checkpoint, and the lost attempt's entry, collected late, does not displace its continuation."
)
def test_evaluate_reads_the_lost_attempt_while_its_continuation_runs_on_a_machine(private_host, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from feedbax.contracts.execution_target import LOCAL_TARGET_ID
    from feedbax.persistence.train_job import (
        held_train_job_ref,
        hold_train_job,
        held_train_tip,
        read_publication,
        read_train_job,
    )
    from feedbax.web.app import create_app
    from feedbax.web.services.project_plan import run_refusals, run_selection

    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_ENABLE_X64", "0")
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(private_host.root))
    local_jobs = JobService(private_host, new_application_registry_bundle())
    gate = tmp_path / "gate"
    machines = _Machines(tmp_path, gate)

    with ExitStack() as cleanup, TestClient(create_app(projects_dir=tmp_path / "projects")) as client:
        cleanup.callback(machines.owner.stop_collection)
        cleanup.callback(lambda: [machines.provider.remove(resource) for resource in machines.provider.inventory()])
        client.app.state.remote_runs = machines.remote
        folders = client.app.state.project_folders
        save_project(folders.root / "continued", _project())
        plan = folders.read_plan("continued", revision=None)
        by_step = {run.key.step: run for run in plan.plan.runs}
        store = ImmutableArtifactBlobProvider(plan.store_path)
        service = ProjectPlanService(folders, local_jobs, machines.remote)
        cleanup.callback(service.close)

        def observe():
            machines.owner.observe(local_jobs)

        def held_at(job, update):
            ref = held_train_job_ref(store, job)
            return ref is not None and read_train_job(store, job, expected=ref).recovery.pointer.completed_updates == update

        def runnable(step):
            read = service.read("continued", revision=plan.revision)
            return by_step[step].key not in run_refusals(run_selection(read, (by_step[step].key,)), LOCAL_TARGET_ID)

        (gate / "hold-2").touch()
        state, (lost,) = machines.open(folders, plan, (by_step["train"].key,))
        wait_until(lambda: observe() or held_at(lost.job_id, 2))
        machines.provider.lose(state.venue)
        (gate / "hold-4").touch()
        (gate / "hold-2").unlink()
        wait_until(lambda: observe() or [
            held.attempt["state"] for held in held_attempts(machines.owner.controllers) if held.attempt["id"] == lost.job_id
        ] == ["interrupted"])

        key = {"variant": by_step["train"].key.variant, "step": "train", "row": by_step["train"].key.row}
        quoted = client.post("/api/projects/continued/train-runs/quote", json={
            "revision": plan.revision, "run_keys": [key], "target": machines.profile.id, "continues": lost.job_id,
        })
        assert quoted.status_code == 200, quoted.text
        approved = client.post("/api/projects/continued/train-runs/approve", json={"quote": quoted.json()["id"]})
        assert approved.status_code == 202, approved.text

        def continuation():
            machines.owner.advance_openings()
            observe()
            jobs = [job.job_id for machine in machines.owner.state().machines for job in machine.jobs
                    if job.continues == lost.job_id]
            return jobs and held_at(jobs[0], 4) and jobs[0]

        resumed = wait_until(continuation)
        assert runnable("held") and runnable("unheld"), "update 2 is held by the lost attempt, update 4 by its continuation"
        (item,) = local_jobs.admit_plan(folders, plan, run_keys=(by_step["held"].key,), token=token("held")).items
        assert item.disposition == "admitted", item.reason
        (row,) = wait_until(lambda: (rows := private_host.jobs(job_id=item.job_id, include_launch=True)) and rows[0]["outcome"] and rows)
        assert row["state"] == "succeeded", row["outcome"]
        (checkpoint,) = row["launch"]["payload"]["canonical_request"]["held"]["checkpoints"]
        assert checkpoint["pointer"]["run_id"] == lost.job_id, "update 2 is the lost attempt's checkpoint"

        hold_train_job(store, read_train_job(store, lost.job_id))
        tip = held_train_tip(store, by_step["train"].request_id)
        assert tip is not None
        newest = read_publication(store, tip)
        before = newest.header.resumed
        assert before is not None
        assert (newest.attempt, read_publication(store, before).attempt) == (resumed, lost.job_id), (
            "the late entry does not displace its continuation"
        )

        validity = service.read("continued", revision=plan.revision).evaluations[by_step["held"].key].result.validity
        assert validity.state == "current"


@pytest.mark.real_process("A Train that succeeded on another Host is collected here and evaluated by a Run that includes it.")
def test_run_with_a_collected_succeeded_train_evaluates_its_last_checkpoint(private_host, tmp_path, monkeypatch):
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_ENABLE_X64", "0")
    registries = new_application_registry_bundle()
    venue = HostClient(tmp_path / "venue-host", interpreter=Path(sys.executable))
    folders = ProjectFolderService(tmp_path / "projects", application_registries())
    project = "collected"
    save_project(folders.root / project, Project.model_validate(document_project(authored_documents(), evaluation=True)))
    reviewed = folders.read_plan(project, revision=None)
    keys = {run.key.step: run.key for run in reviewed.plan.runs}
    local_jobs = JobService(private_host, registries)

    def settled(client, job):
        def read():
            (found,) = client.jobs(job_id=job, include_launch=True)
            return found if found["outcome"] is not None else None

        return wait_until(read)

    with ExitStack() as cleanup:
        venue.policy(compute=1)
        cleanup.callback(lambda: venue.address.exists() and os.kill(venue.ping()["pid"], signal.SIGTERM))
        (train,) = JobService(venue, registries).admit_plan(
            folders, reviewed, run_keys=(keys["train"],), token=token("venue-train"),
        ).items
        trained = settled(venue, train.job_id)
        assert trained["state"] == "succeeded", trained["outcome"]

        _, location = folders.open_native_id(reviewed.project_id)
        saved = read_text_project_snapshot(location.path)
        configuration = saved.configuration.model_copy(update={"store": str(tmp_path / "collected-results")})
        with changing(location.path / saved.declaration):
            (location.path / saved.declaration).write_bytes(
                dump_text_project(saved.project, configuration, registries=folders.regions)[saved.declaration],
            )
        local = folders.read_plan(reviewed.project_id, revision=None)
        take_custody(ImmutableArtifactBlobProvider(reviewed.store_path), trained, project=local.project_id, store=local.store_path)

        def evaluate(name):
            items = local_jobs.admit_plan(
                folders, local, run_keys=(keys["train"], keys["baseline"]), token=token(name),
            ).items
            by_key = {item.run_key: item for item in items}
            train_name = plan_run_key(keys["train"].variant, keys["train"].step, keys["train"].row)
            assert by_key.pop(train_name).disposition == "reused"
            (item,) = by_key.values()
            return item

        evaluated = evaluate("evaluate")
        assert evaluated.disposition == "admitted", evaluated.reason
        assert settled(private_host, evaluated.job_id)["state"] == "succeeded"
        assert evaluate("again").disposition == "reused"


@pytest.mark.real_process(
    "A Train that succeeded on another Host is collected here, and a Run that reuses it reads its saved updates."
)
def test_run_that_reuses_a_collected_train_reads_its_held_updates(probe, tmp_path):
    from feedbax.contracts.artifact_custody import ContentObjectRef
    from feedbax.persistence.dataset import dataset_member
    from feedbax.persistence.dataset import open_stored_dataset
    from tests.support.managed_train_fixture import managed_evaluation_step

    registries = application_registries()
    venue = HostClient(tmp_path / "venue-host", interpreter=Path(sys.executable))
    probe.raw["steps"]["train"]["base"]["inline"]["training_config"]["n_batches"] = 6
    probe.document("read-model", "read_weight")
    probe.analyze("held", "read-model", {"at": 2})
    probe.analyze("series", "read-model", [{"at": 2}, {"at": 4}])
    evaluate = managed_evaluation_step("train")
    evaluate["inputs"]["subject"]["checkpoint"] = {"at": 2}
    probe.raw["steps"]["evaluate"] = evaluate
    reviewed = probe.save()
    keys = {row.key.step: row.key for row in reviewed.plan.rows}

    def settled(client, job):
        def read():
            (found,) = client.jobs(job_id=job, include_launch=True)
            return found if found["outcome"] is not None else None

        return wait_until(read)

    def close_venue():
        if venue.address.exists():
            os.kill(venue.ping()["pid"], signal.SIGTERM)
            wait_until(lambda: not venue.address.exists())
        venue.prohibit_start()

    with ExitStack() as cleanup:
        venue.policy(compute=1)
        cleanup.callback(close_venue)
        (train,) = JobService(venue, registries).admit_plan(
            probe.folders, reviewed, run_keys=(keys["train"],), token=token("venue-train"),
        ).items
        trained = settled(venue, train.job_id)
        assert trained["state"] == "succeeded", trained["outcome"]
        close_venue()

        probe.analyze("unsaved", "read-model", {"at": 5})  # added after the Train ran, so the Train did not save it
        save_project(probe.folders.root / "probe", Project.model_validate(probe.raw), store=str(tmp_path / "collected-results"))
        local = probe.folders.read_plan("probe", revision=None)
        keys = {row.key.step: row.key for row in local.plan.rows}
        take_custody(ImmutableArtifactBlobProvider(reviewed.store_path), trained, project=local.project_id, store=local.store_path)

        def run(name, *steps):
            items = probe.jobs.admit_plan(
                probe.folders, local, run_keys=tuple(keys[step] for step in steps), token=token(name),
               
            ).items
            return {json.loads(item.run_key.split("/")[0])[1]: item for item in items}

        consumers = ("held", "series", "evaluate")
        first = run("first", "train", *consumers, "unsaved")
        assert first["train"].disposition == "reused", first["train"].reason
        rows = {}
        for step in consumers:
            assert first[step].disposition == "admitted", (step, first[step].reason)
            rows[step] = settled(probe.host, first[step].job_id)
            assert rows[step]["state"] == "succeeded", (step, rows[step]["outcome"])
        assert first["unsaved"].disposition == "rejected"
        assert run("outside", "unsaved")["unsaved"].reason == first["unsaved"].reason

        store = ImmutableArtifactBlobProvider(local.store_path)
        receipt = SuccessView(store).read_success(ContentObjectRef.model_validate(rows["series"]["outcome"]["store_success"])).receipt
        (product,) = receipt.products["weight"]
        with open_stored_dataset(store, dataset_member(product)) as data:
            assert data.data("update").tolist() == [2, 4]
            assert np.ravel(data.data("weight")).tolist() == pytest.approx([3.0, 5.0])  # one, plus one per update
        (bound,) = receipt.inputs["model"]
        assert bound.checkpoint_series is not None
        assert [source.pointer.run_id for source in bound.checkpoint_series.checkpoints] == [train.job_id] * 2

        again = run("again", "train", *consumers)
        assert {step: again[step].disposition for step in consumers} == dict.fromkeys(consumers, "reused")
