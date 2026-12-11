"""A running Train's frame is a file its Host reads back, and its notice carries no trajectory."""

from contextlib import closing
import json
import sqlite3

import pytest

from feedbax.contracts.jobs import StudioRunFrame
from feedbax.jobs import JobService
from feedbax.web.services.project_folder import ProjectFolderService
from tests.support.application_registry import application_registries, new_application_registry_bundle
from tests.support.canonical_train_admission import saved_chain
from tests.support.host import ended, token


@pytest.mark.real_process("A real Train worker writes its frames and its Host reads the latest back.")
def test_the_inspector_reads_a_trains_latest_frame_and_the_database_holds_no_trajectory(private_host, tmp_path, monkeypatch):
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    folders = ProjectFolderService(tmp_path / "projects", application_registries())
    reviewed, train, _ = saved_chain(folders, updates=8, every=4)
    jobs = JobService(private_host, new_application_registry_bundle())
    (item,) = jobs.admit_plan(folders, reviewed, run_keys=(train,), token=token("frame")).items
    assert item.disposition == "admitted", item.reason
    assert ended(private_host, item.job_id)["state"] == "succeeded"

    read = StudioRunFrame.model_validate({"frame": private_host.job_frame(item.job_id)})
    assert read.frame is not None
    assert (read.frame.job_id, read.frame.completed_updates) == (item.job_id, 8)
    assert read.frame.trajectory.outputs

    with closing(sqlite3.connect(f"file:{private_host.root / 'host.sqlite'}?mode=ro", uri=True)) as db:
        notices = [json.loads(data) for (data,) in db.execute(
            "SELECT data FROM events WHERE job=? AND kind='frame' ORDER BY cursor", (item.job_id,),
        )]
        assert notices == [{"completed_updates": 4}, {"completed_updates": 8}]
        assert not db.execute("SELECT 1 FROM events WHERE data LIKE '%trajectory%'").fetchall()
