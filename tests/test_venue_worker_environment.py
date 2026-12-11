"""A machine's worker environment reaches the launch its Host stores for an admitted Train."""

import sys
from pathlib import Path

import pytest

from feedbax.orchestration.runpod_session import RunPodEnvironment
from feedbax.orchestration.session_jobs import SessionJobs
from feedbax.orchestration.venue_jobs import VenueJobs
from feedbax.web.services.project_folder import ProjectFolderService
from tests.support.runpod_session import runpod_platform
from tests.support.session_venue import LocalVenueProvider, open_approved
from tests.support.store_transport import loopback_store
from tests.support.canonical_train_admission import saved_chain
from tests.support.session_rehearsal import _authorization, _driver, _request
from tests.support.application_registry import application_registries


def _environment(backend):
    """The machine's worker environment, placed on This Mac's CPU, which has no CUDA."""
    declared = RunPodEnvironment.model_construct(platform=runpod_platform(), backend=backend, enable_x64=False)
    return declared.worker_environment | {"JAX_PLATFORMS": "cpu"}


@pytest.mark.real_process("A venue Host admits a delegated Train through the real admission process.")
@pytest.mark.parametrize(("backend", "preallocate"), [("gpu", "false"), ("cpu", None)])
def test_a_gpu_machine_launches_trains_that_allocate_memory_on_demand(tmp_path, backend, preallocate):
    folders = ProjectFolderService(tmp_path / "projects", application_registries())
    reviewed, prefix, _ = saved_chain(folders, updates=4, every=2)
    provider = LocalVenueProvider(tmp_path / "venues")
    driver = _driver(tmp_path / "controller", provider)
    opening = _request(provider)
    transport = loopback_store(tmp_path / "transfer", tmp_path / "ssh").endpoint.connection

    def attach(driver, session_id):
        venue = provider.directory(driver.record(session_id).venue)
        return SessionJobs(driver, session_id, VenueJobs(
            transport, python=sys.executable, cwd=Path.cwd(), host_root=venue / "host",
            projects_root=venue / "projects", stores_root=venue / "stores",
            worker_environment=_environment(backend),
        ))

    try:
        session, submission = open_approved(
            driver, attach, folders, reviewed, (prefix,), request=opening, authorization=_authorization(opening),
        )
        (item,) = submission.items
        assert item.disposition == "admitted", item.reason
        (row,) = session.host.jobs(job_id=item.job_id, include_launch=True)
        assert row["launch"]["env"].get("XLA_PYTHON_CLIENT_PREALLOCATE") == preallocate
    finally:
        for resource in provider.inventory():
            provider.remove(resource)
