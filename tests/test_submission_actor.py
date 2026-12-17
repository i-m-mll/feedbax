"""Saved CLI and Studio submissions retain their admitting clients."""

from dataclasses import asdict, replace

from fastapi.testclient import TestClient
import pytest

from feedbax.feeds import Cursor
from feedbax.contracts.studio_project import StudioProjectPatch
from feedbax.planner.project_plan import RunKey
from feedbax.contracts.jobs import StudioSubmissionActor
from feedbax.contracts.manifest import canonical_manifest_path
from feedbax.host import AdmissionItem
from feedbax.jobs import JobService, _project_submission, stream_events
from feedbax.web.app import create_app
from feedbax.web.services.project_folder import ProjectFolderService
from tests.support.managed_train_fixture import managed_train_project
from tests.support.commands import command_on
from tests.support.host import admit, held_until_released, inline_job, job_row, restart, token, wait_until
from tests.support.saved_project import save_project
from tests.support.application_registry import application_registries, new_application_registry_bundle


def stored(inline_host, submission_id):
    return _project_submission(inline_host.submissions(id=submission_id)[0])


# The Host restarts under a running inline worker, which then finds the files the restart deleted.
@pytest.mark.thread_raises(error=FileNotFoundError)
def test_saved_cli_actor_and_studio_activity_survive_restart(inline_host, tmp_path, monkeypatch, request):
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(inline_host.root))
    monkeypatch.setenv("FEEDBAX_ORCHESTRATION_ROOT", str(tmp_path / "orchestration"))
    monkeypatch.setenv("FEEDBAX_CONTROLLER_EVENT_LOG", str(tmp_path / "controller.jsonl"))
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    projects = tmp_path / "projects"
    project = "reaching"
    save_project(projects / project, managed_train_project())
    folders = ProjectFolderService(projects, application_registries())
    reviewed = folders.read_plan(project, revision=None)
    key = RunKey("default", "train", "default")
    (planned,) = reviewed.plan.runs
    assert planned.key == key

    release = tmp_path / "release"
    request.addfinalizer(release.touch)  # A failure before the release below must not leave the gate running.
    inline_host.policy(compute=1)
    gate = inline_job(
        "actor-gate",
        held_until_released(release),
    )
    admit(inline_host, token("gate"), gate)
    wait_until(lambda: job_row(inline_host, gate.id, "running"))

    def cli(*flags, env_label=None):
        with monkeypatch.context() as env:
            env.delenv("FEEDBAX_ACTOR_LABEL", raising=False)
            if env_label is not None:
                env.setenv("FEEDBAX_ACTOR_LABEL", env_label)
            code, out, _ = command_on(inline_host, projects, "run", projects / project, "train", *flags)
        assert code == 0
        return out.splitlines()[0].removeprefix("Submission ")

    labelled_id = cli("--label", "explicit actor", env_label="environment actor")
    env_id = cli(env_label="environment actor")
    unlabelled_id = cli()
    jobs = JobService(inline_host, new_application_registry_bundle())
    labelled = stored(inline_host, labelled_id)
    (origin,) = labelled.items
    assert origin.disposition == "admitted"
    assert labelled.actor == StudioSubmissionActor(client="cli", label="explicit actor")
    assert stored(inline_host, env_id).actor == StudioSubmissionActor(client="cli", label="environment actor")
    assert stored(inline_host, unlabelled_id).actor == StudioSubmissionActor(client="cli")
    assert all(
        item.job_id == origin.job_id and item.disposition == "attached"
        for submission_id in (env_id, unlabelled_id) for item in stored(inline_host, submission_id).items
    )
    assert jobs.admit_plan(folders, reviewed, run_keys=(key,), token=labelled.token) == labelled
    raw = inline_host.submissions(id=labelled_id)[0]["record"]
    assert "actor" not in raw["command"] and "actor" not in raw["runs"][origin.run_key]
    unlabelled = inline_host.submissions(id=unlabelled_id)[0]["record"]
    assert unlabelled["command"] == raw["command"]
    before = inline_host.jobs(job_id=origin.job_id, include_launch=True)[0]
    assert "actor" not in before["launch"]["payload"]
    assert before["request"] == planned.request_id

    legacy_project = token("legacy")
    legacy = inline_job("actor-legacy", "pass", project=legacy_project, request=planned.request_id)
    later = inline_job("actor-later", "pass", project=legacy_project, request=planned.request_id)
    legacy_record = {"project": legacy_project, "continues": None, "runs": {}}
    legacy_data = {
        "run_key": "old", "stage_id": "old", "scenario_id": "default",
        "label": "Old attempt", "coordinates": {}, "manifest_root": str(tmp_path / "legacy-store"),
    }
    old_submission = inline_host.admit(
        token("actor-legacy"), [AdmissionItem("old", replace(legacy, data=legacy_data))], record=legacy_record,
    )
    restart(inline_host)
    with TestClient(create_app(projects_dir=projects)) as client:
        assert stored(inline_host, old_submission["id"]).actor is None
        assert "actor" not in client.get("/api/jobs", params={"project": legacy_project}).json()["jobs"][0]
        assert stored(inline_host, labelled_id).actor == StudioSubmissionActor(client="cli", label="explicit actor")
        attached = client.post(f"/api/projects/{project}/train-runs", json={
            "revision": reviewed.revision, "run_keys": [asdict(key)], "token": token("studio-attached"),
        })
        assert attached.status_code == 202, attached.text
        assert attached.json()["actor"] == {"client": "studio"}
        assert attached.json()["items"][0]["disposition"] == "attached"
        activity = client.get("/api/jobs", params={"project": reviewed.project_id}).json()["jobs"]
        assert [(job["job_id"], job["actor"]) for job in activity] == [(origin.job_id, {"client": "cli", "label": "explicit actor"})]
        page = jobs.activity_page(after=Cursor(inline_host.ping()["stream_id"], 0), projects=(reviewed.project_id,), wait=0)
        events = stream_events(page.entries, projects=(reviewed.project_id,), machine=False)
        assert any(event.activity and event.activity.actor == labelled.actor for event in events)

        # A queued legacy attempt can receive an attachment from a current client.
        legacy_attachment = inline_host.admit(
            token("actor-legacy-attach"),
            [AdmissionItem("old", replace(later, data=legacy_data))],
            record=legacy_record | {"actor": {"client": "cli", "label": "Later actor"}},
        )
        assert legacy_attachment["items"][0]["disposition"] == "attached"
        assert stored(inline_host, legacy_attachment["id"]).actor.label == "Later actor"
        assert [row.actor for row in jobs.activity(None).rows if row.job_id == legacy.id] == [None]

        release.touch()
        finished = wait_until(lambda: job_row(inline_host, origin.job_id, "succeeded"))
        receipt = finished["outcome"]["completion"]["receipt"]
        manifest = canonical_manifest_path(
            "TrainingRunManifest", receipt["manifest_id"], root=reviewed.store_path,
        ).read_bytes()
        assert b'"actor"' not in manifest and b'explicit actor' not in manifest
        reused = client.post(f"/api/projects/{project}/train-runs", json={
            "revision": reviewed.revision, "run_keys": [asdict(key)], "token": token("studio-reused"),
        })
        assert reused.status_code == 202, reused.text
        assert reused.json()["actor"] == {"client": "studio"}
        assert reused.json()["items"][0]["disposition"] == "reused"
        assert [job["id"] for job in inline_host.jobs(project=reviewed.project_id)] == [origin.job_id]

        edited = folders.patch(project, StudioProjectPatch.model_validate({
            "revision": reviewed.revision, "address": {"kind": "step", "id": "train"},
            "patches": [{"op": "replace", "path": "/base/inline/training_config/n_batches", "value": 3}],
        }))
        (changed,) = folders.read_plan(project, revision=edited.revision).plan.runs
        assert changed.request_id != planned.request_id
        new = client.post(f"/api/projects/{project}/train-runs", json={
            "revision": edited.revision, "run_keys": [asdict(key)], "token": token("studio-new"),
        })
        assert new.status_code == 202, new.text
        studio = new.json()
        assert studio["actor"] == {"client": "studio"}
        assert studio["items"][0]["disposition"] == "admitted"
        activity = client.get("/api/jobs", params={"project": reviewed.project_id}).json()["jobs"]
        assert [(job["request_id"], job["actor"]) for job in activity] == [
            (planned.request_id, {"client": "cli", "label": "explicit actor"}), (changed.request_id, studio["actor"]),
        ]
        wait_until(lambda: job_row(inline_host, studio["items"][0]["job_id"], "succeeded"))
