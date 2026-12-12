"""A worker's files end with their owner: a job's with the job, a worker's with its process."""

from dataclasses import replace
import os
import signal

import pytest

from feedbax.jobs import JobService
from feedbax.web.services.project_folder import ProjectFolderService
from tests.support.application_registry import application_registries, new_application_registry_bundle
from tests.support.canonical_train_admission import saved_chain
from tests.support.host import ended, job_row, restart, token, wait_until
from tests.support.publication_gate import publication_gate

_TEMPORARY_AT_PUBLICATION = """
import tempfile

_gated = _Events.append


def _holding_a_temporary_file(self, kind, data, *, sync=False):
    if kind == "publication":
        tempfile.mkstemp()
    _gated(self, kind, data, sync=sync)


_Events.append = _holding_a_temporary_file
"""


@pytest.mark.real_process(
    "A Train worker and its Host are killed with signal 9 mid-run, and a new Host must start where they left files."
)
def test_a_killed_train_leaves_only_its_log(private_host, tmp_path, monkeypatch):
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    folders = ProjectFolderService(tmp_path / "projects", application_registries())
    reviewed, train, _ = saved_chain(folders, updates=64, every=16)
    jobs = JobService(private_host, new_application_registry_bundle())
    gate = tmp_path / "gate"
    # The temporary directory the Service gives the Host, which its workers would inherit.
    inherited = tmp_path / "cache-tmp"
    inherited.mkdir()
    environment = publication_gate(gate) | {"TMPDIR": str(inherited)}
    # The worker holds a temporary file when it is killed, as a Train holds the checkpoint content it resumes from.
    with (gate / "publication_gate_worker.py").open("a") as gated:
        gated.write(_TEMPORARY_AT_PUBLICATION)
    worker = jobs._training_worker
    jobs._training_worker = replace(worker, env=worker.env | environment)
    (gate / "hold-16").touch()
    (item,) = jobs.admit_plan(folders, reviewed, run_keys=(train,), token=token("killed-train")).items
    assert item.job_id is not None, item.reason
    wait_until(lambda: (gate / "at-16").exists())
    running = job_row(private_host, item.job_id)
    workers = private_host.root / "workers"
    started = set(os.listdir(workers))
    assert started

    restart(private_host)
    os.killpg(running["worker_pid"], signal.SIGKILL)
    row = ended(private_host, item.job_id)

    assert row["state"] == "interrupted", row["outcome"]
    deliveries = private_host.root / "deliveries" / item.job_id
    assert [path.relative_to(deliveries).as_posix() for path in deliveries.rglob("*") if not path.is_dir()] == [
        f"{row['delivery']}/log",
    ]
    assert not started & set(os.listdir(workers))
    assert list(inherited.iterdir()) == []
