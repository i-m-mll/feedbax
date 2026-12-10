"""An Evaluate of a reused Train reads a collected chain through the Store, and a Host-run chain through its root."""


import pytest

from feedbax.application.bundle import new_application_registry_bundle
from feedbax.application.project_writer import dump_text_project
from feedbax.contracts.project import Project
from feedbax.contracts.project_io import ProjectConfiguration
from feedbax.jobs import JobService, take_custody
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.web.services.project_folder import ProjectFolderService
from tests.support.finite_train import install_inline_finite_gate
from tests.support.host import job_row, no_guards, token, wait_until
from tests.support.inline_host import inline_host_at
from tests.test_document_train_pair import authored_documents, document_project


@pytest.fixture
def host(inline_host):
    return inline_host


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_ENABLE_X64", "0")


def _save(folders, raw, store):
    for name, data in dump_text_project(
        Project.model_validate(raw), ProjectConfiguration(project="chain", store=str(store)),
    ).items():
        path = folders.root / "chain" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return folders.read_plan("chain", revision=None)


def _raw(checkpoint):
    raw = document_project(authored_documents(), evaluation=True)
    raw["steps"]["train"]["base"]["inline"]["training_config"].update(n_batches=4, checkpoints=[{"every": 2}])
    raw["steps"]["baseline"]["inputs"]["subject"]["checkpoint"] = checkpoint
    return raw


def _row(client, job, state):
    wait_until(lambda: job_row(client, job, state))
    return client.jobs(job_id=job, include_launch=True)[0]


def _first(client, jobs, folders, plan, tmp_path, monkeypatch, *, stop):
    """The Train's first attempt on ``client``: succeeded, or stopped at update 3."""
    keys = {run.kind: run.key for run in plan.plan.runs}
    if stop:
        install_inline_finite_gate(monkeypatch, tmp_path, stop_at=3, resume_at=4)
        (tmp_path / "finish-train").touch()
    (train,) = jobs.admit_plan(folders, plan, run_keys=(keys["train"],), token=token("train")).items
    assert train.disposition == "admitted", train.reason
    if not stop:
        return _row(client, train.job_id, "succeeded")
    wait_until(lambda: (tmp_path / "before-stop").exists())
    jobs.stop([train.job_id], "checkpoint")
    return _row(client, train.job_id, "stopped")


def _collect(jobs, source, attempt, plan):
    take_custody(ImmutableArtifactBlobProvider(source), attempt, project=plan.project_id, store=plan.store_path)
    jobs.mirror_session_attempt(attempt, project=plan.project_id, store=plan.store_path, project_root=plan.project_root)


def _collected(host, tmp_path, monkeypatch, checkpoint, *, resumed):
    """This Host's plan of a project whose Train attempts all ran on other machines and were collected here.

    Resumed, the first attempt stops at update 3 and a second machine, holding it collected, runs its Resume.
    """
    registries = new_application_registry_bundle()
    folders = ProjectFolderService(tmp_path / "projects")
    venue = _save(folders, _raw(checkpoint), tmp_path / "venue-results")
    with inline_host_at(tmp_path / "venue-host") as client:
        attempts = [_first(client, JobService(client, registries), folders, venue, tmp_path, monkeypatch, stop=resumed)]
    sources = [venue.store_path]
    if resumed:
        second = _save(folders, _raw(checkpoint), tmp_path / "second-results")
        with inline_host_at(tmp_path / "second-host") as client:
            jobs = JobService(client, registries)
            _collect(jobs, venue.store_path, attempts[0], second)
            continuation = jobs.resume(attempts[0]["id"], token("resume"), guards=no_guards).job_id
            attempts.append(_row(client, continuation, "succeeded"))
        sources.append(second.store_path)
    local = _save(folders, _raw(checkpoint), tmp_path / "local-results")
    jobs = JobService(host, registries)
    for source, attempt in zip(sources, attempts, strict=True):
        _collect(jobs, source, attempt, local)
    return jobs, folders, local, attempts


def _evaluate(jobs, folders, plan):
    keys = {run.kind: run.key for run in plan.plan.runs}
    items = jobs.admit_plan(
        folders, plan, run_keys=(keys["train"], keys["evaluate"]), token=token("evaluate"),
    ).items
    train, evaluate = sorted(items, key=lambda item: '"train"' not in item.run_key)
    assert train.disposition == "reused", train.reason
    assert evaluate.disposition == "admitted", evaluate.reason
    (row,) = jobs.host.jobs(job_id=evaluate.job_id, include_launch=True)
    return row


# Catches an Evaluate that waits forever on a collected chain's stopped root (b4aff90).
def test_a_resumed_collected_chain_is_read_at_its_last_update_from_the_store(host, tmp_path, monkeypatch):
    jobs, folders, plan, attempts = _collected(host, tmp_path, monkeypatch, "last", resumed=True)
    row = _evaluate(jobs, folders, plan)
    assert row["edges"] == []
    terminal = row["launch"]["payload"]["canonical_request"]["terminal"]
    assert terminal["receipt"] == list(attempts[-1]["outcome"]["store_success"])
    wait_until(lambda: job_row(host, row["id"], "succeeded"))


# Catches an Evaluate of exact updates of a collected chain that is refused or waits (7e9cb83, b4aff90).
@pytest.mark.parametrize("resumed", [False, True], ids=["once", "resumed"])
def test_a_collected_chain_is_read_at_exact_updates_from_the_store(host, tmp_path, monkeypatch, resumed):
    jobs, folders, plan, attempts = _collected(host, tmp_path, monkeypatch, [{"at": 2}, {"at": 4}], resumed=resumed)
    train = next(run for run in plan.plan.runs if run.kind == "train")
    assert jobs._checkpoint_producer(plan.project_id, plan.store_path, train.request_id) is None
    row = _evaluate(jobs, folders, plan)
    assert row["edges"] == []
    held = row["launch"]["payload"]["canonical_request"]["held"]
    assert [checkpoint["pointer"]["completed_updates"] for checkpoint in held["checkpoints"]] == [2, 4]
    assert {checkpoint["pointer"]["run_id"] for checkpoint in held["checkpoints"]} <= {attempt["id"] for attempt in attempts}
    wait_until(lambda: job_row(host, row["id"], "succeeded"))


# Catches a Host-run resumed chain that loses its authenticated edge on the root.
def test_a_host_run_resumed_chain_keeps_its_edge_on_the_root(host, tmp_path, monkeypatch):
    folders = ProjectFolderService(tmp_path / "projects")
    plan = _save(folders, _raw("last"), tmp_path / "results")
    jobs = JobService(host, new_application_registry_bundle())
    root = _first(host, jobs, folders, plan, tmp_path, monkeypatch, stop=True)
    _row(host, jobs.resume(root["id"], token("resume"), guards=no_guards).job_id, "succeeded")
    row = _evaluate(jobs, folders, plan)
    assert [(edge["job_id"], edge["authenticated_completion"]) for edge in row["edges"]] == [(root["id"], True)]
    wait_until(lambda: job_row(host, row["id"], "succeeded"))


# Catches a standing Host read that leaves out a resumed chain's root, so a new backend cannot read the chain's terminal
# receipt and starts its Evaluate again (2839b77).
def test_a_new_backend_reuses_the_evaluate_of_a_resumed_chain(host, tmp_path, monkeypatch):
    folders = ProjectFolderService(tmp_path / "projects")
    plan = _save(folders, _raw("last"), tmp_path / "results")
    jobs = JobService(host, new_application_registry_bundle())
    root = _first(host, jobs, folders, plan, tmp_path, monkeypatch, stop=True)
    _row(host, jobs.resume(root["id"], token("resume"), guards=no_guards).job_id, "succeeded")
    wait_until(lambda: job_row(host, _evaluate(jobs, folders, plan)["id"], "succeeded"))
    keys = tuple(run.key for run in plan.plan.runs)
    items = JobService(host, new_application_registry_bundle()).admit_plan(
        folders, plan, run_keys=keys, token=token("new backend"),
    ).items
    assert {(item.disposition, item.reason) for item in items} == {("reused", None)}, items


# Catches a defect in the Host's admission that reaches a client as raw exception text, naming no run (7e9cb83).
def test_a_defect_in_admission_names_the_run_and_not_the_exception(host, tmp_path, monkeypatch):
    from feedbax.host import HostError
    from feedbax.host.store import Store

    def defect(self, job):
        raise TypeError("'Defect' object is not subscriptable")

    folders = ProjectFolderService(tmp_path / "projects")
    plan = _save(folders, _raw("last"), tmp_path / "results")
    train = next(run for run in plan.plan.runs if run.kind == "train")
    monkeypatch.setattr(Store, "_validate_job", defect)
    with pytest.raises(HostError) as raised:
        JobService(host, new_application_registry_bundle()).admit_plan(
            folders, plan, run_keys=(train.key,), token=token("defect"),
        )
    assert raised.value.code == "admission_failed"
    assert "Defect" not in str(raised.value)
    assert plan.plan.steps[train.key.variant, train.key.step].name in str(raised.value)
