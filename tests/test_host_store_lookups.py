"""A read of one job, or of one request, costs the same however many jobs the Host holds."""

from contextlib import closing

import pytest

from feedbax.host.store import Store

PER_REQUEST = 5


def vm_steps(host: Store, **filters) -> int:
    steps = 0

    def count() -> int:
        nonlocal steps
        steps += 1
        return 0

    host.db.set_progress_handler(count, 1)
    try:
        host.jobs(include_launch=False, **{"project": None, "request": None, "job_id": None, **filters})
    finally:
        host.db.set_progress_handler(None, 0)
    return steps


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
        assert vm_steps(large, **filters) <= 2 * vm_steps(small, **filters)
