"""A Train delegated to a rented machine reads the checkpoint and dataset its upstream steps made on This Mac."""

import shutil
import sys

import pytest

from tests.support.commands import command_on
from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.contracts.project import Project
from feedbax.contracts.refusal import Refused
from feedbax.examples import load_shipped_projects
from feedbax.orchestration.session_jobs import SessionJobs
from feedbax.orchestration.venue_jobs import VenueJobs
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.effective_success import SuccessView
from feedbax.web.services.project_folder import ProjectFolderService
from tests.support.host import wait_until
from tests.support.session_venue import LocalVenueProvider, open_approved
from tests.support.store_transport import loopback_store
from tests.support.saved_project import save_project
from tests.support.session_rehearsal import _authorization, _driver, _request
from tests.support.train_dataset_inputs import budget_project


def _project() -> dict:
    """A calibration and a prefix Train, and a Train that starts from the prefix and reads the calibration."""
    raw = budget_project(arms={"a-low": "low"})
    shipped = load_shipped_projects()["point-mass-reaching"].model_dump(mode="json", by_alias=True, exclude_unset=True)
    raw["steps"]["prefix"] = shipped["steps"]["simple-reaches"] | {"label": "Prefix"}
    campaign = raw["steps"]["campaign"]
    del campaign["sweep"]
    (budget,) = campaign["inputs"]["budget"]
    campaign["inputs"] = {"budget": budget, "checkpoint": {"step": "prefix", "checkpoint": "last"}}
    campaign["base"]["inline"]["checkpoint_initialization"] = "initialize_from"
    return raw


@pytest.mark.real_process(
    "A real venue Host trains a delegated Train from a checkpoint and a dataset made by this Mac's Host."
)
def test_a_delegated_train_reads_the_inputs_made_on_this_mac(request, budget_bundle, tmp_path, monkeypatch):
    """Mistake: the machine refuses a Train whose predecessor's last checkpoint this Mac's Store holds only in the
    predecessor's entry, because that checkpoint is not sent."""
    host = request.getfixturevalue("private_host")
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    host.policy(compute=1, light=1)
    projects = tmp_path / "projects"
    folders = ProjectFolderService(projects, budget_bundle)
    save_project(folders.root / "budgets", Project.model_validate(_project()))
    reviewed = folders.read_plan("budgets", revision=None)
    assert not reviewed.plan.diagnostics, reviewed.plan.diagnostics
    (campaign,) = [run for run in reviewed.plan.runs if run.key.step == "campaign"]

    assert command_on(host, projects, "run", projects / "budgets", "--start-long")[0] == 0
    local = wait_until(lambda: (
        jobs if (jobs := host.jobs(project=reviewed.project_id)) and all(job["outcome"] for job in jobs) else None
    ))
    assert all(job["state"] == "succeeded" for job in local), [job["outcome"] for job in local]
    (control,) = [job for job in local if job["request"] == campaign.request_id]
    (prefix,) = [job["id"] for job in local if job["request"].startswith("train:") and job["request"] != campaign.request_id]
    # The Store keeps the prefix's checkpoint in its entry alone, as it keeps a Train collected from a machine.
    shutil.rmtree(reviewed.store_path / "checkpoints" / prefix)
    store = SuccessView(ImmutableArtifactBlobProvider(reviewed.store_path))
    expected = store.read_receipt(ContentObjectRef.model_validate(control["outcome"]["store_success"])).inputs

    provider = LocalVenueProvider(tmp_path / "venues", host_environment={"PYTHONPATH": str(tmp_path / "plugins")})
    driver = _driver(tmp_path / "controller", provider)
    opening = _request(provider)
    transport = loopback_store(tmp_path / "transfer", tmp_path / "ssh").endpoint.connection
    unlocked = tmp_path / "venue-cwd"  # The plugin is installed beside the lock, so no lock holds the venue to it.
    unlocked.mkdir()

    def attach(driver, session_id):
        venue = provider.directory(driver.record(session_id).venue)
        return SessionJobs(driver, session_id, VenueJobs(
            transport, python=sys.executable, cwd=unlocked, host_root=venue / "host",
            projects_root=venue / "projects", stores_root=venue / "stores",
        ))

    try:
        session, submission = open_approved(
            driver, attach, folders, reviewed, (campaign.key,), request=opening, authorization=_authorization(opening),
        )
        state = driver.record(opening.id)
        venue = provider.directory(state.venue)
        (item,) = submission.items
        assert item.disposition == "admitted", item.reason
        ran = wait_until(lambda: (
            rows if (rows := session.host.jobs()) and all(row["outcome"] for row in rows) else None
        ))
        assert [(row["id"], row["state"]) for row in ran] == [(item.job_id, "succeeded")], [row["outcome"] for row in ran]
        delegated = SuccessView(ImmutableArtifactBlobProvider(venue / "stores" / reviewed.project_id))
        receipt = delegated.read_receipt(ContentObjectRef.model_validate(ran[0]["outcome"]["store_success"]))
        assert receipt.target == state.placement
        assert receipt.inputs == expected
    finally:
        for resource in provider.inventory():
            provider.remove(resource)


def test_a_delegation_whose_inputs_this_mac_lacks_is_refused_before_a_machine_opens(budget_bundle, tmp_path):
    """Mistake: a machine is rented for a Train whose predecessor and calibration have no result here, and the
    delegation fails on the machine, or ships nothing and runs there on whatever it finds."""
    folders = ProjectFolderService(tmp_path / "projects", budget_bundle)
    save_project(folders.root / "budgets", Project.model_validate(_project()))
    reviewed = folders.read_plan("budgets", revision=None)
    (campaign,) = [run for run in reviewed.plan.runs if run.key.step == "campaign"]
    read = {
        binding.member.reference.request_id for bindings in campaign.input_groups.values() for binding in bindings
    }
    provider = LocalVenueProvider(tmp_path / "venues")
    driver = _driver(tmp_path / "controller", provider)
    opening = _request(provider)

    with pytest.raises(Refused) as refused:
        open_approved(
            driver, lambda *_: pytest.fail("no session is attached"), folders, reviewed, (campaign.key,),
            request=opening, authorization=_authorization(opening),
        )
    assert {(refusal.code, refusal.producer) for refusal in refused.value.refusals} == {
        ("producer_has_no_result", request) for request in read
    }
    assert provider.inventory() == []
    assert driver.find_record(opening.id) is None
