"""One managed request uses its Store's identity across folder locations."""

from contextlib import closing
from dataclasses import replace
from pathlib import Path
import sqlite3
import sys

import pytest

from feedbax.contracts.refusal import Refused
from feedbax.host import AdmissionItem, Job, Launch
from feedbax.host.protocol import TRAINING_ENTRYPOINT
from feedbax.host import ladder
from feedbax.host.ladder import _BEFORE_LADDER
from feedbax.host.store import Store, dump
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider


REQUEST = "train:" + "a" * 64


def train(
    attempt: str, project: str, folder: Path, store: ImmutableArtifactBlobProvider,
    *, entrypoint: str | None = TRAINING_ENTRYPOINT,
) -> Job:
    return Job(
        id=attempt, project=project, requests={REQUEST: "kept"},
        launch=Launch(
            (sys.executable,), project_root=str(folder), warm_entrypoint=entrypoint,
            payload={
                "manifest_root": str(store.root), "project_id": project, "request_id": REQUEST,
                "canonical_request": {"request": "fixed-request"},
            },
        ),
        data={"manifest_root": str(store.root)},
    )


def admit(host: Store, job: Job) -> dict:
    result = host.admit(job.id, [AdmissionItem(job.id, job).to_payload()], {})
    (item,) = result["items"]
    return item


@pytest.mark.parametrize("entrypoint", [TRAINING_ENTRYPOINT, None], ids=["warm", "cold"])
def test_same_store_attaches_across_folders_and_another_store_admits(tmp_path, entrypoint):
    store = ImmutableArtifactBlobProvider(tmp_path / "shared")
    independent = ImmutableArtifactBlobProvider(tmp_path / "independent")
    store.store_object(b"Unpublished canonical inputs")
    assert store.read_store_id() is None
    independent_id = independent.store_id
    host = Store(tmp_path / "host.sqlite3")
    with closing(host.db):
        first = train("first", "folder-a", tmp_path / "a", store, entrypoint=entrypoint)
        second = train("second", "folder-b", tmp_path / "b", store, entrypoint=entrypoint)
        other_store = train("other-store", "folder-a", tmp_path / "a", independent, entrypoint=entrypoint)

        assert admit(host, first)["disposition"] == "admitted"
        store_id = store.read_store_id()
        assert store_id is not None
        attached = admit(host, second)
        assert (attached["job_id"], attached["disposition"]) == (first.id, "attached")
        assert admit(host, other_store)["disposition"] == "admitted"

        filters = {"project": second.project, "request": REQUEST, "job_id": None, "include_launch": False}
        assert host.jobs_snapshot(**filters)["jobs"] == []
        (shared,) = host.jobs_snapshot(**filters, live_store_id=store_id)["jobs"]
        assert (shared["id"], shared["store_id"]) == (first.id, store_id)
        (distinct,) = host.jobs_snapshot(**filters, live_store_id=independent_id)["jobs"]
        assert distinct["id"] == other_store.id


def test_upgrade_keeps_existing_activity_and_fences_preexisting_live_collisions(tmp_path):
    store = ImmutableArtifactBlobProvider(tmp_path / "shared")
    store_id = store.store_id
    db_path = tmp_path / "host.sqlite3"
    first = train("first", "folder-a", tmp_path / "a", store)
    second = train("second", "folder-b", tmp_path / "b", store)
    with closing(sqlite3.connect(db_path)) as before, before:
        before.executescript(_BEFORE_LADDER)
        before.execute("""
            CREATE UNIQUE INDEX one_live_job ON jobs(project, request)
            WHERE state IN ('queued','assigned','running','stopping')
        """)
        for job in (first, second):
            launch = AdmissionItem(job.id, job).to_payload()["job"]["launch"]
            before.execute(
                "INSERT INTO jobs(id, project, request, launch, slot, data) VALUES (?,?,?,?,?,?)",
                (job.id, job.project, next(iter(job.requests)), dump(launch), "compute", "{}"),
            )
            before.execute(
                "INSERT INTO events(job, project, kind, data, time) VALUES (?,?,'queued','{}',0)", (job.id, job.project),
            )

    host = Store(db_path)
    with closing(host.db):
        assert [event["job_id"] for event in host.events({"instance": host.instance, "position": 0}, [second.project], 10)["events"]] == [second.id]
        observed = host.jobs_snapshot(
            project="folder-c", request=REQUEST, job_id=None, include_launch=False, live_store_id=store_id,
        )
        assert {job["id"] for job in observed["jobs"]} == {first.id, second.id}
        third = train("third", "folder-c", tmp_path / "c", store)
        assert admit(host, third)["job_id"] == first.id
        host.stop([first.id], "force")
        assert admit(host, replace(third, id="fourth"))["job_id"] == second.id
        host.stop([second.id], "force")
        assert admit(host, replace(third, id="fifth"))["disposition"] == "admitted"


def test_checkpoint_export_refuses_replacement_store_at_the_same_path(tmp_path):
    root = tmp_path / "results"
    store = ImmutableArtifactBlobProvider(root)
    original_id = store.store_id
    host = Store(tmp_path / "host.sqlite3")
    with closing(host.db):
        job = train("train", "folder", tmp_path, store)
        assert admit(host, job)["disposition"] == "admitted"
        export = {"job_id": job.id, "project": job.project, "manifest_root": str(root), "update": 1}
        assert host.checkpoint_for_export(**export) is None

        root.rename(tmp_path / "original")
        assert ImmutableArtifactBlobProvider(root).store_id != original_id
        with pytest.raises(Refused, match="belongs to a different Store") as refused:
            host.checkpoint_for_export(**export)
        assert refused.value.refusals[0].code == "checkpoint_unreadable"


def test_a_job_admitted_before_the_store_key_authenticates_its_store_after_it(tmp_path):
    """A Host record from before Stores were keyed by path keyed its jobs by the stored id. Caught: after the ladder
    step, the job's Store no longer authenticates (its completion is refused as another Store's), a second folder no
    longer attaches to it, or a held output loses its producer's Store."""
    store = ImmutableArtifactBlobProvider(tmp_path / "results")
    stored = store.ensure_stored_id()
    database = tmp_path / "host.sqlite3"
    host = Store(database)
    job = train("train", "folder", tmp_path, store)
    with closing(host.db):
        assert admit(host, job)["disposition"] == "admitted"
    with closing(sqlite3.connect(database)) as db, db:
        db.execute("UPDATE jobs SET store_id=?", (stored,))
        db.execute("INSERT INTO held_outputs VALUES (?,?,'states','force',?,?,1)", (stored, REQUEST, job.id, "0" * 64))
        db.execute("INSERT INTO viewer_holds VALUES (?,?,0)", (stored, "evaluate:" + "b" * 64))
        db.execute("DROP TABLE conversions")
        db.execute("ALTER TABLE jobs DROP COLUMN before_conversion")
        db.execute("ALTER TABLE session_stream DROP COLUMN root")
        db.execute("DROP TABLE job_reads")
        db.execute("ALTER TABLE jobs DROP COLUMN resumable")
        db.execute("ALTER TABLE jobs ADD COLUMN request TEXT")
        db.execute("UPDATE jobs SET request=(SELECT request FROM job_requests WHERE job=jobs.id)")
        db.execute("DROP TABLE job_requests")
        db.execute("CREATE INDEX jobs_by_request ON jobs(project, request, seq)")
        db.execute("CREATE INDEX jobs_by_store ON jobs(store_id, request, seq)")
        db.execute(f"PRAGMA user_version={ladder.STEPS.index(ladder._step_13)}")

    host = Store(database)
    with closing(host.db):
        assert [tuple(row) for row in host.db.execute("SELECT store_id FROM jobs")] == [(store.store_id,)]
        assert [tuple(row) for row in host.db.execute("SELECT store_id FROM held_outputs")] == [(store.store_id,)]
        assert host.db.execute("SELECT count(*) FROM viewer_holds").fetchone()[0] == 0
        export = {"job_id": job.id, "project": job.project, "manifest_root": str(store.root), "update": 1}
        assert host.checkpoint_for_export(**export) is None
        other = train("other", "folder-b", tmp_path / "b", store)
        attached = admit(host, other)
        assert (attached["job_id"], attached["disposition"]) == (job.id, "attached")
