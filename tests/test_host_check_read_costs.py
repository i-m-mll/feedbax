"""What the check's Host read costs, counted in SQLite steps on one saved project whose Host grows three ways.

The check asks the Host for the evidence of the requests it shows. Its work follows those requests and the jobs
they return, not the project's other jobs, however large their launches, nor the submissions recorded before.
"""

from collections import Counter
import json
import sqlite3

import pytest

from feedbax.desktop.release import AppPaths
from feedbax.host.store import Store
from feedbax.jobs import plan_attempt_key
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from tests.support.inline_host import inline_host_at
from tests.support.asking_makes_current import saved_responses
from tests.support.train_dataset_inputs import run_budgets

OUTSIDE = 300
"""Jobs added under requests and addresses the check does not ask for, each with a launch and data of
LAUNCH_BYTES."""
LAUNCH_BYTES = 200_000
SUBMISSIONS = 30
"""Earlier admissions of the same rows, recorded again."""


@pytest.fixture
def saved(budget_bundle, tmp_path):
    """A copy of the Host database of a project whose every row has run, and the check's arguments for it."""
    folders, review = saved_responses(budget_bundle, tmp_path)
    paths = AppPaths.resolve(instance_root=tmp_path / "host")
    with inline_host_at(paths.host) as host:
        host.policy(compute=1, light=1)
        made = run_budgets(host, folders, review)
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


class _CountedHost:
    """A backend's Host client over a copy of the database: each read in a read transaction of its own, counted by
    operation, by the job rows it returns and by the requests it reads in full."""

    def __init__(self, database) -> None:
        self.database = database
        self.ops: Counter[str] = Counter()
        self.rows = 0
        self.read: list[str] = []

    def _answer(self, op: str, **arguments):
        reader = Store.reader(self.database)
        try:
            with reader.reading():
                return getattr(reader, op)(**arguments)
        finally:
            reader.db.close()

    def jobs_snapshot(self, *, start_host: bool = True, request=None, job_id=None, job_ids=(), **arguments):
        snapshot = self._answer(
            "jobs_snapshot", request=request, job_id=job_id, job_ids=list(job_ids) or None, **arguments,
        )
        self.ops["jobs_snapshot"] += 1
        self.rows += len(snapshot["jobs"])
        self.read.extend(snapshot.get("requests", ()))
        return snapshot

    def touched_requests(self, *, start_host: bool = True, **arguments):
        self.ops["touched_requests"] += 1
        return self._answer("touched_requests", **arguments)

    def counted(self) -> tuple[Counter[str], int, list[str]]:
        counted = self.ops, self.rows, sorted(self.read)
        self.ops, self.rows, self.read = Counter(), 0, []
        return counted


def _earlier_attempts(database, requests, attempts: int) -> None:
    """Give each of ``requests`` ``attempts`` earlier failed jobs, with their events."""
    writer = Store(database)
    columns = [row[1] for row in writer.db.execute("PRAGMA table_info(jobs)") if row[1] not in {"seq", "id", "state", "outcome"}]
    with writer.db:
        for request in requests:
            (job,) = writer.db.execute("SELECT id FROM jobs WHERE request=? ORDER BY seq LIMIT 1", (request,)).fetchone()
            for index in range(attempts):
                writer.db.execute(
                    f"""INSERT INTO jobs(id, state, outcome, {", ".join(columns)})
                        SELECT ?, 'failed', json_object('outcome', 'failed'), {", ".join(columns)} FROM jobs WHERE id=?""",
                    (f"{job}-earlier-{index}", job),
                )
                writer.db.execute(
                    "INSERT INTO events(job, project, kind, data, time) SELECT ?, project, 'terminal', '{}', time FROM events WHERE job=? LIMIT 1",
                    (f"{job}-earlier-{index}", job),
                )
    writer.db.close()


def _check(reader, arguments, requests) -> object:
    from pathlib import Path

    store = arguments["checkpoint_progress_root"]
    return reader.read_plan_attempts(
        project=arguments["project"], store=Path(store), requests=requests,
        addresses=arguments["attempt_addresses"][1],
    )


def _copied(database, to):
    with sqlite3.connect(database) as source, sqlite3.connect(to) as copy:
        source.backup(copy)
    return to


def test_a_check_after_one_with_no_event_since_reads_no_job(saved, tmp_path):
    """Caught: every check of a backend reads the Host evidence of the requests it shows again, so a warm command
    costs a Host read per row and per earlier attempt of each; or a check after the project grew reads its other jobs.

    Varies what is asked, the project's other jobs and submissions, and the earlier attempts of the asked requests."""
    from feedbax.jobs import PlanJobReader

    database, arguments = saved
    every = arguments["requests"]
    variants = {
        "some asked": (every[: len(every) // 2], None),
        "all asked": (every, None),
        "other jobs": (every, lambda copy: _grow(copy, arguments["project"])),
        "earlier attempts": (every, lambda copy: _earlier_attempts(copy, every, 5)),
    }
    for name, (requests, grow) in variants.items():
        copy = _copied(database, tmp_path / f"{name}.sqlite")
        if grow is not None:
            grow(copy)
        host = _CountedHost(copy)
        reader = PlanJobReader(host)
        first = _check(reader, arguments, requests)
        ops, rows, _ = host.counted()
        assert rows and ops["jobs_snapshot"] == 1, (name, ops, rows)
        again = _check(reader, arguments, requests)
        assert host.counted() == (Counter(touched_requests=1), 0, []), name
        assert (again.by_request, again.by_address) == (first.by_request, first.by_address), name


def test_an_event_on_one_request_reads_that_request_again_and_no_other(saved):
    """Caught: a check after an event reads the whole project again, or keeps a request's evidence from before an
    event on it, so a run that ended since still shows as running."""
    from feedbax.jobs import PlanJobReader

    database, arguments = saved
    requests = arguments["requests"]
    host = _CountedHost(database)
    reader = PlanJobReader(host)
    _check(reader, arguments, requests)
    host.counted()
    with sqlite3.connect(database) as db:
        parents = {row[0] for row in db.execute("SELECT parent FROM edges")}
        job, request = next(
            (job, request) for job, request in db.execute(
                "SELECT id, request FROM jobs WHERE project=? ORDER BY seq", (arguments["project"],),
            ) if job not in parents and request in requests
        )
    writer = Store(database)
    with writer.db:
        writer.db.execute("UPDATE jobs SET progress=json_object('fraction', 1, 'completed', 7, 'total', 7) WHERE id=?", (job,))
        writer.append(writer.get(job), "progress", {})
    writer.db.close()
    checked = _check(reader, arguments, requests)
    ops, rows, read = host.counted()
    assert ops == Counter(touched_requests=1, jobs_snapshot=1) and read == [request], (ops, read)
    (attempt,) = [attempt for attempt in checked.by_request[request] if attempt.job_id == job]
    assert attempt.progress is not None and attempt.progress.completed == 7
