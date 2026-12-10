"""What the check's Host read costs, counted in SQLite steps on one saved project whose Host grows three ways.

The check asks the Host for the evidence of the requests it shows. Its work follows those requests and the jobs
they return, not the project's other jobs, however large their launches, nor the submissions recorded before.
"""

import json
import sqlite3

import pytest

from feedbax.desktop.release import AppPaths
from feedbax.host.store import Store
from feedbax.jobs import plan_attempt_key
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from tests.support.inline_host import inline_host_at
from tests.test_asking_makes_current import _saved_responses
from tests.test_train_dataset_inputs import _run_budgets

OUTSIDE = 300
"""Jobs added under requests and addresses the check does not ask for, each with a launch and data of
LAUNCH_BYTES."""
LAUNCH_BYTES = 200_000
SUBMISSIONS = 30
"""Earlier admissions of the same rows, recorded again."""


@pytest.fixture
def saved(budget_bundle, tmp_path):
    """A copy of the Host database of a project whose every row has run, and the check's arguments for it."""
    folders, review = _saved_responses(budget_bundle, tmp_path)
    paths = AppPaths.resolve(instance_root=tmp_path / "host")
    with inline_host_at(paths.host) as host:
        host.policy(compute=1, light=1)
        made = _run_budgets(host, folders, review)
        assert all(job["state"] == "succeeded" for job in made), [job["outcome"] for job in made]
        copy = sqlite3.connect(tmp_path / "copy.sqlite")
        with sqlite3.connect(paths.host / "host.sqlite") as live:
            live.backup(copy)
    copy.close()
    store = str(review.store_path)
    arguments = dict(
        project=review.project_id, request=None, job_id=None, include_launch=True,
        checkpoint_progress_root=store, live_store_id=ImmutableArtifactBlobProvider(review.store_path).read_store_id(),
        requests=sorted({run.request_id for run in review.plan.runs}
                        | {node.request_id for node in review.plan.light_requests.values()}),
        checkpoint_admission=(store, sorted({run.request_id for run in review.plan.runs})),
        attempt_addresses=(store, sorted({plan_attempt_key(run.key) for run in review.plan.runs}
                                         | {plan_attempt_key(key) for key in review.plan.light_requests})),
    )
    return tmp_path / "copy.sqlite", arguments


def _counted(database, arguments) -> tuple[int, dict]:
    """The SQLite virtual-machine steps of one check read, and what it returned."""
    reader = Store.reader(database)
    steps = 0

    def step() -> int:
        nonlocal steps
        steps += 1
        return 0

    with reader.reading():
        reader.db.set_progress_handler(step, 1)
        snapshot = reader.jobs_snapshot(**arguments)
        reader.db.set_progress_handler(None, 1)
    reader.db.close()
    return steps, snapshot


def _grow(database, project: str) -> None:
    """Add OUTSIDE jobs, with their events and edges, under requests nobody asks for, and record the project's
    admissions SUBMISSIONS more times."""
    writer = Store(database)
    columns = [row[1] for row in writer.db.execute("PRAGMA table_info(jobs)") if row[1] not in {"seq", "id", "request", "launch", "data"}]
    base = writer.db.execute("SELECT id FROM jobs WHERE project=? ORDER BY seq", (project,)).fetchall()
    padding = json.dumps("x" * LAUNCH_BYTES)
    with writer.db:
        for index in range(OUTSIDE):
            (job,) = base[index % len(base)]
            new = f"{job}-outside-{index}"
            writer.db.execute(
                f"""INSERT INTO jobs(id, request, launch, data, {", ".join(columns)})
                    SELECT ?, request||?, json_set(launch, '$.padding', json(?)),
                           json_set(json_remove(data, '$.run_key'), '$.padding', json(?)), {", ".join(columns)}
                    FROM jobs WHERE id=?""",
                (new, f"-outside-{index}", padding, padding, job),
            )
            writer.db.execute(
                "INSERT INTO events(job, project, kind, data, time) SELECT ?, project, kind, data, time FROM events WHERE job=?",
                (new, job),
            )
        responses = [json.loads(row[0]) for row in writer.db.execute("SELECT response FROM submissions")]
        for index in range(SUBMISSIONS):
            response = responses[index % len(responses)] | {"id": f"again-{index}", "token": f"again-{index}"}
            writer.db.execute("INSERT INTO submissions VALUES (?,?,?)", (response["id"], response["token"], json.dumps(response)))
            writer.db.execute("INSERT INTO submission_projects VALUES (?,?)", (response["id"], project))
            writer._record_attempt_addresses(response)
    writer.db.close()


def _shown(snapshot: dict) -> tuple:
    return (
        sorted(job["id"] for job in snapshot["jobs"]),
        {job: sorted(addresses) for job, addresses in snapshot["attempt_addresses"].items()},
        snapshot["checkpoint_differences"], snapshot["checkpoint_catalogs"],
    )


def test_the_check_read_does_not_grow_with_other_jobs_or_earlier_submissions(saved):
    """Caught: the check's Host read returns or scans the project's whole job history, or joins every earlier
    submission's runs to the project's jobs (31 s on 9 Dec, more with each `feedbax run`)."""
    database, arguments = saved
    before, shown = _counted(database, arguments)
    assert shown["attempt_addresses"] and shown["checkpoint_catalogs"], shown
    addresses = sqlite3.connect(database).execute("SELECT count(*) FROM attempt_addresses").fetchone()[0]
    _grow(database, arguments["project"])
    after, grown = _counted(database, arguments)
    assert _shown(grown) == _shown(shown)
    assert sqlite3.connect(database).execute("SELECT count(*) FROM attempt_addresses").fetchone()[0] == addresses
    # An index one level deeper may add a step; a step per added job is a scan.
    assert after - before < OUTSIDE // 10, (before, after)


def test_an_older_host_database_gains_the_addresses_its_submissions_recorded(saved):
    """Caught: a Host upgraded from before the address record shows no earlier attempt at its authored row."""
    database, arguments = saved
    _, shown = _counted(database, arguments)
    with sqlite3.connect(database) as db:
        db.execute("DROP TABLE attempt_addresses")
    Store(database).db.close()
    _, upgraded = _counted(database, arguments)
    assert upgraded["attempt_addresses"] == shown["attempt_addresses"] != {}
