"""An Evaluate of a reused Train reads a collected chain through the Store, and a Host-run chain through its root."""


import pytest

from tests.support.application_registry import application_registries, new_application_registry_bundle
from feedbax.jobs import JobService, _retained_standing, take_custody
from feedbax.result_accounts import ResultView
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.web.services.project_folder import ProjectFolderService
from tests.support.finite_train import install_inline_finite_gate
from tests.support.host import job_row, no_guards, resume, token, wait_until
from tests.support.inline_host import inline_host_at
from tests.support.collected_chain import chain_project, save_chain, settled_row


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_ENABLE_X64", "0")


def _first(client, jobs, folders, plan, tmp_path, monkeypatch, *, stop):
    """The Train's first attempt on ``client``: succeeded, or stopped at update 3."""
    keys = {run.kind: run.key for run in plan.plan.runs}
    if stop:
        install_inline_finite_gate(monkeypatch, tmp_path, stop_at=3, resume_at=4)
        (tmp_path / "finish-train").touch()
    (train,) = jobs.admit_plan(folders, plan, run_keys=(keys["train"],), token=token("train")).items
    assert train.disposition == "admitted", train.reason
    if not stop:
        return settled_row(client, train.job_id, "succeeded")
    wait_until(lambda: (tmp_path / "before-stop").exists())
    jobs.stop([train.job_id], "checkpoint")
    return settled_row(client, train.job_id, "stopped")


def _collect(source, attempt, plan):
    take_custody(ImmutableArtifactBlobProvider(source), attempt, project=plan.project_id, store=plan.store_path)


def _collected(inline_host, tmp_path, monkeypatch, checkpoint, *, resumed):
    """This Host's plan of a project whose Train attempts all ran on other machines and were collected here.

    Resumed, the first attempt stops at update 3 and a second machine, holding it collected, runs its Resume.
    """
    registries = new_application_registry_bundle()
    folders = ProjectFolderService(tmp_path / "projects", application_registries())
    venue = save_chain(folders, chain_project(checkpoint), tmp_path / "venue-results")
    with inline_host_at(tmp_path / "venue-host") as client:
        attempts = [_first(client, JobService(client, registries), folders, venue, tmp_path, monkeypatch, stop=resumed)]
    sources = [venue.store_path]
    if resumed:
        second = save_chain(folders, chain_project(checkpoint), tmp_path / "second-results")
        with inline_host_at(tmp_path / "second-host") as client:
            jobs = JobService(client, registries)
            _collect(venue.store_path, attempts[0], second)
            continuation = resume(jobs, second, attempts[0]["id"], token("resume"), guards=no_guards).job_id
            attempts.append(settled_row(client, continuation, "succeeded"))
        sources.append(second.store_path)
    local = save_chain(folders, chain_project(checkpoint), tmp_path / "local-results")
    jobs = JobService(inline_host, registries)
    for source, attempt in zip(sources, attempts, strict=True):
        _collect(source, attempt, local)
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
def test_a_resumed_collected_chain_is_read_at_its_last_update_from_the_store(inline_host, tmp_path, monkeypatch):
    jobs, folders, plan, attempts = _collected(inline_host, tmp_path, monkeypatch, "last", resumed=True)
    # A reused row whose attempt has no row here (the Host deleted the row an earlier release made for it) shows the
    # Store's success of that attempt.
    standing = _retained_standing(ResultView(plan.store_path), attempts[-1]["request"], attempts[-1]["id"])
    assert standing is not None and standing.success.attempt == attempts[-1]["id"]
    assert _retained_standing(ResultView(plan.store_path), attempts[-1]["request"], attempts[0]["id"]) is None
    row = _evaluate(jobs, folders, plan)
    assert row["edges"] == []
    terminal = row["launch"]["payload"]["canonical_request"]["terminal"]
    assert terminal["receipt"] == list(attempts[-1]["outcome"]["store_success"])
    wait_until(lambda: job_row(inline_host, row["id"], "succeeded"))


# Catches an Evaluate of exact updates of a collected chain that is refused or waits (7e9cb83, b4aff90).
@pytest.mark.parametrize("resumed", [False, True], ids=["once", "resumed"])
def test_a_collected_chain_is_read_at_exact_updates_from_the_store(inline_host, tmp_path, monkeypatch, resumed):
    jobs, folders, plan, attempts = _collected(inline_host, tmp_path, monkeypatch, [{"at": 2}, {"at": 4}], resumed=resumed)
    row = _evaluate(jobs, folders, plan)
    assert row["edges"] == []
    held = row["launch"]["payload"]["canonical_request"]["held"]
    assert [checkpoint["pointer"]["completed_updates"] for checkpoint in held["checkpoints"]] == [2, 4]
    assert {checkpoint["pointer"]["run_id"] for checkpoint in held["checkpoints"]} <= {attempt["id"] for attempt in attempts}
    wait_until(lambda: job_row(inline_host, row["id"], "succeeded"))


# Catches an Evaluate of a Host-run resumed chain that reads the stopped attempt's checkpoint, or waits, instead of the
# terminal Model of the chain's receipt.
def test_an_evaluate_of_a_host_run_resumed_chain_reads_its_terminal_model(inline_host, tmp_path, monkeypatch):
    folders = ProjectFolderService(tmp_path / "projects", application_registries())
    plan = save_chain(folders, chain_project("last"), tmp_path / "results")
    jobs = JobService(inline_host, new_application_registry_bundle())
    root = _first(inline_host, jobs, folders, plan, tmp_path, monkeypatch, stop=True)
    resumed = settled_row(inline_host, resume(jobs, plan, root["id"], token("resume"), guards=no_guards).job_id, "succeeded")
    row = _evaluate(jobs, folders, plan)
    assert row["edges"] == []
    terminal = row["launch"]["payload"]["canonical_request"]["terminal"]
    assert terminal["receipt"] == resumed["outcome"]["store_success"]
    wait_until(lambda: job_row(inline_host, row["id"], "succeeded"))


# Catches a standing Host read that leaves out a resumed chain's root, so a new backend cannot read the chain's terminal
# receipt and starts its Evaluate again (2839b77).
def test_a_new_backend_reuses_the_evaluate_of_a_resumed_chain(inline_host, tmp_path, monkeypatch):
    folders = ProjectFolderService(tmp_path / "projects", application_registries())
    plan = save_chain(folders, chain_project("last"), tmp_path / "results")
    jobs = JobService(inline_host, new_application_registry_bundle())
    root = _first(inline_host, jobs, folders, plan, tmp_path, monkeypatch, stop=True)
    settled_row(inline_host, resume(jobs, plan, root["id"], token("resume"), guards=no_guards).job_id, "succeeded")
    wait_until(lambda: job_row(inline_host, _evaluate(jobs, folders, plan)["id"], "succeeded"))
    keys = tuple(run.key for run in plan.plan.runs)
    items = JobService(inline_host, new_application_registry_bundle()).admit_plan(
        folders, plan, run_keys=keys, token=token("new backend"),
    ).items
    assert {(item.disposition, item.reason) for item in items} == {("reused", None)}, items


# Catches a Train started from a collected predecessor whose attempt shows no source, so Studio draws no lineage.
def test_a_train_started_from_a_collected_train_reports_its_source(inline_host, tmp_path, monkeypatch):
    from feedbax.web.services.project_plan import ProjectPlanService

    jobs, folders, _, (collected,) = _collected(inline_host, tmp_path, monkeypatch, "last", resumed=False)
    raw = chain_project("last")
    raw["steps"]["successor"] = {
        "kind": "train", "label": "Successor", "base": {"step": "train"},
        "inputs": {"checkpoint": {"step": "train", "checkpoint": "last"}},
        "deltas": [{"layer_id": "initialize", "patches": [
            {"path": "checkpoint_initialization", "op": "add", "value": "initialize_from"},
        ]}],
    }
    plan = save_chain(folders, raw, tmp_path / "local-results")
    successor = next(run for run in plan.plan.runs if run.key.step == "successor")
    (item,) = jobs.admit_plan(folders, plan, run_keys=(successor.key,), token=token("successor")).items
    assert item.disposition == "admitted", item.reason
    wait_until(lambda: job_row(inline_host, item.job_id, "succeeded"))
    read = ProjectPlanService(folders, jobs).read(plan.project_id, revision=plan.revision)
    (attempt,) = read.attempts_by_run[successor.key]
    assert attempt.checkpoint_source is not None
    assert (attempt.checkpoint_source.job_id, attempt.checkpoint_source.request_id) == (
        collected["id"], collected["request"],
    )
    assert attempt.checkpoint_source.completed_updates == 4


# Catches a defect in the Host's admission that reaches a client as raw exception text, or is logged naming no run (7e9cb83).
def test_a_defect_in_admission_reaches_the_client_as_a_ref_and_the_log_names_the_run(
    inline_host, tmp_path, monkeypatch, caplog,
):
    from feedbax.host import HostDefect
    from feedbax.host.store import Store

    def defect(self, job):
        raise TypeError("'Defect' object is not subscriptable")

    folders = ProjectFolderService(tmp_path / "projects", application_registries())
    plan = save_chain(folders, chain_project("last"), tmp_path / "results")
    train = next(run for run in plan.plan.runs if run.kind == "train")
    monkeypatch.setattr(Store, "_validate_job", defect)
    with pytest.raises(HostDefect) as raised:
        JobService(inline_host, new_application_registry_bundle()).admit_plan(
            folders, plan, run_keys=(train.key,), token=token("defect"),
        )
    assert "Defect" not in str(raised.value)
    (logged,) = [record for record in caplog.records if raised.value.ref in record.getMessage()]
    assert plan.plan.steps[train.key.variant, train.key.step].name in " ".join(logged.exc_info[1].__notes__)


# Catches a read of a reader that leaves out the steps its producer inherits inputs from, so the selection reaches a
# producer outside the read and raises KeyError (90f39a8).
def test_a_reader_of_a_train_that_inherits_its_start_selects_the_train_it_starts_from(inline_host, tmp_path):
    from feedbax.web.services.project_plan import ProjectPlanService, run_selection

    raw = chain_project("last")
    raw["steps"]["successor"] = {
        "kind": "train", "label": "Successor", "base": {"step": "train"},
        "inputs": {"checkpoint": {"step": "train", "checkpoint": "last"}},
        "deltas": [{"layer_id": "initialize", "patches": [
            {"path": "checkpoint_initialization", "op": "add", "value": "initialize_from"},
        ]}],
    }
    raw["steps"]["inherits"] = {"kind": "train", "label": "Inherits", "base": {"step": "successor"}}
    raw["steps"]["reader"] = raw["steps"]["baseline"] | {
        "inputs": raw["steps"]["baseline"]["inputs"] | {"subject": {"step": "inherits", "checkpoint": "last"}},
    }
    folders = ProjectFolderService(tmp_path / "projects", application_registries())
    plan = save_chain(folders, raw, tmp_path / "results")
    jobs = JobService(inline_host, new_application_registry_bundle())
    read = ProjectPlanService(folders, jobs).read(plan.project_id, revision=plan.revision, steps={("default", "reader")})
    (reader,) = (row.key for row in read.settled.plan.rows if row.key.step == "reader")
    selected = run_selection(read, (reader,))
    assert [(row.key.step, row.action) for row in selected] == [
        ("train", "submit"), ("inherits", "submit"), ("reader", "submit"),
    ]
