"""A read of one job, or of one request, costs the same however many jobs the Host holds, and a read of one job the
same however many events the job has."""

from contextlib import closing

import pytest

from feedbax.host.store import Store
from tests.support.host import vm_steps

PER_REQUEST = 5


def lookup_steps(host: Store, **filters) -> int:
    return vm_steps(
        host.db, lambda: host.jobs(include_launch=False, **{"project": None, "request": None, "job_id": None, **filters}),
    )[0]


def filled(path, jobs: int) -> Store:
    host = Store(path)
    with host.db:
        host.db.executemany(
            "INSERT INTO jobs(id, project, request, launch, slot, data, state) VALUES (?,?,?,?,?,?,?)",
            [(f"job-{n}", "p", f"request-{n // PER_REQUEST}", "{}", "compute", "{}", "succeeded") for n in range(jobs)],
        )
    return host


@pytest.mark.parametrize(
    "filters",
    [{"job_id": "job-7"}, {"job_ids": ["job-7"]}, {"project": "p", "request": "request-1"}],
    ids=["by job", "by job ids", "by project and request"],
)
def test_lookup_cost_does_not_grow_with_the_table(tmp_path, filters):
    small, large = filled(tmp_path / "small.sqlite3", 100), filled(tmp_path / "large.sqlite3", 2000)
    with closing(small.db), closing(large.db):
        assert lookup_steps(large, **filters) <= 2 * lookup_steps(small, **filters)


def with_events(path, *, events: int, others: int) -> Store:
    """A Host with one ended job, `job-x`, that has `events` events, and `others` more ended jobs of three notices each."""
    host = filled(path, others)
    with host.db:
        host.db.execute(
            "INSERT INTO jobs(id, project, request, launch, slot, data, state, submitted_at_ms, ended_at_ms)"
            " VALUES ('job-x', 'p', 'request-x', '{}', 'compute', '{}', 'succeeded', 1000, 2000)"
        )
        host.db.executemany(
            "INSERT INTO events(job, project, kind, data, time) VALUES (?, 'p', ?, '{}', 1.0)",
            [("job-x", "queued")] + [("job-x", "progress")] * (events - 1),
        )
        host.db.executemany(
            "INSERT INTO events(job, project, kind, data, time) VALUES (?, 'p', ?, '{}', 1.0)",
            [(f"job-{n}", kind) for n in range(others) for kind in ("queued", "progress", "terminal")],
        )
    return host


@pytest.mark.parametrize("include_launch", [False, True], ids=["fields", "launch too"])
def test_a_job_read_costs_the_same_however_many_events_it_and_the_other_jobs_have(tmp_path, include_launch):
    def steps(host: Store) -> int:
        counted, read = vm_steps(
            host.db, lambda: host.jobs(
                project=None, request=None, job_id=None, include_launch=include_launch, job_ids=["job-x"],
            ),
        )
        assert [(job["id"], job["submitted_at_ms"], job["ended_at_ms"]) for job in read] == [("job-x", 1000, 2000)]
        return counted

    sizes = {
        "1 event": {"events": 1, "others": 100},
        "100 events": {"events": 100, "others": 100},
        "10000 events": {"events": 10_000, "others": 100},
        "2000 other jobs": {"events": 1, "others": 2000},
    }
    hosts = {label: with_events(tmp_path / f"{label}.sqlite3", **size) for label, size in sizes.items()}
    try:
        counts = {label: steps(host) for label, host in hosts.items()}
    finally:
        for host in hosts.values():
            host.db.close()
    assert all(count <= 1.5 * counts["1 event"] for count in counts.values()), counts
