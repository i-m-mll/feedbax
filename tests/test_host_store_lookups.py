"""A read of one job, or of one request, costs the same however many jobs the Host holds, and a read of one job the
same however many events the job has."""

from contextlib import closing
import json

import pytest

from feedbax.host.store import Store
from tests.support.host import vm_steps
from tests.support.host_rows import insert_jobs

PER_REQUEST = 5


def lookup_steps(host: Store, **filters) -> int:
    return vm_steps(
        host.db, lambda: host.jobs(include_launch=False, **{"project": None, "request": None, "job_id": None, **filters}),
    )[0]


def filled(path, jobs: int) -> Store:
    host = Store(path)
    with host.db:
        insert_jobs(
            host.db, "id, project, request, launch, slot, data, state",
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
        insert_jobs(
            host.db, "id, project, request, launch, slot, data, state, submitted_at_ms, ended_at_ms",
            [("job-x", "p", "request-x", "{}", "compute", "{}", "succeeded", 1000, 2000)],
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


def _request(n: int) -> dict:
    return {"id": f"analyze:{n:064x}", "object": [f"{n:064x}", 10], "documents": []}


def with_bindings(path, *, may_run: int, terminal: int, ended: int, others: int) -> Store:
    """A Host whose Store `s` has `may_run` jobs that each pin a receipt and wait on `producer`'s job, half of them
    queued and half failed and not yet run again; beside `terminal` succeeded jobs, `ended` failed attempts that a later
    attempt replaced and `ended` blocked jobs of the same Store, `others` queued jobs of another Store, and one held
    output that no job reads. Admission records what each reads, and a job's reads end with it."""
    from feedbax.host.bindings import forget_superseded, record_reads

    host = Store(path)

    def job(n: int, store: str, state: str, request: int | None = None) -> tuple:
        answers = _request(n if request is None else request)["id"]
        launch = {
            "warm_entrypoint": "feedbax.host.unmanaged",
            "payload": {
                "operations": [{"request": _request(n) | {"id": answers}, "produces": {}}],
                "retained": {"analyze:pinned": [f"{n + 1:064x}", 5]},
            },
        }
        return (f"job-{n}", "p", answers, json.dumps(launch), "light", "{}", state, store)

    reading = (
        [job(n, "s", "queued" if n % 2 else "failed") for n in range(1, may_run + 1)]
        + [job(n, "s", "failed", request=n) for n in range(3 * 10**6, 3 * 10**6 + ended)]
        + [job(n, "s", "queued") for n in range(4 * 10**6, 4 * 10**6 + ended)]
        + [job(n, "other", "queued") for n in range(2 * 10**6, 2 * 10**6 + others)]
    )
    with host.db:
        insert_jobs(
            host.db, "id, project, request, launch, slot, data, state, store_id",
            [("producer", "p", "analyze:producer", "{}", "light", "{}", "succeeded", "s")],
        )
        host.db.execute(
            "UPDATE job_requests SET outcome=? WHERE job='producer'", (json.dumps({"receipt": [f"{0:064x}", 7]}),),
        )
        insert_jobs(
            host.db, "id, project, request, launch, slot, data, state, store_id",
            reading + [job(n, "s", "succeeded") for n in range(10**6, 10**6 + terminal)],
        )
        host.db.executemany(
            "INSERT INTO edges(job, parent, request, publication, satisfied) VALUES (?, 'producer', 'analyze:producer', '', 1)",
            [(row[0],) for row in reading],
        )
        for row in reading:
            record_reads(host.db, row[0], row[2], json.loads(row[3]))
        insert_jobs(
            host.db, "id, project, request, launch, slot, data, state, store_id",
            [(f"again-{n}", "p", _request(n)["id"], "{}", "light", "{}", "failed", "s") for n in range(3 * 10**6, 3 * 10**6 + ended)],
        )
        for n in range(3 * 10**6, 3 * 10**6 + ended):
            forget_superseded(host.db, "s", _request(n)["id"])
        for n in range(4 * 10**6, 4 * 10**6 + ended):
            host.finished(host.get(f"job-{n}"), {"outcome": "blocked"})
        host.db.execute("INSERT INTO held_outputs VALUES ('s', 'analyze:unread', 'out', 'out', 'producer', ?, 3)", (f"{9:064x}",))
    return host


def test_bindings_and_the_held_release_follow_the_jobs_that_may_run_not_the_rest_or_the_history(tmp_path):
    """Caught: what a retirement or a collection asks the Host for, or the release of a held output no job reads,
    reading a Store's finished, replaced or blocked jobs or another Store's jobs, so that the roots and their cost grow
    with the Host's history; or a failed job that may run again dropped from the roots."""
    from feedbax.host.bindings import bindings

    def counted(**size) -> tuple[int, int]:
        size = {"terminal": 0, "ended": 0, "others": 0} | size
        host = with_bindings(tmp_path / "-".join(f"{key}{value}" for key, value in size.items()), **size)
        with closing(host.db):
            steps, found = vm_steps(host.db, lambda: bindings(host.db, "s"))
            assert {binding.job for binding in found} == {f"job-{n}" for n in range(1, size["may_run"] + 1)}
            held, released = vm_steps(host.db, host.held.release)
            assert released == [("s", "analyze:unread", "out", "out")]
        return steps, held

    base = counted(may_run=4)
    assert counted(may_run=4, terminal=100) == base
    assert counted(may_run=4, terminal=10_000) == base
    assert counted(may_run=4, ended=1_000) == counted(may_run=4, ended=1)
    assert counted(may_run=4, others=1_000) == base
    assert counted(may_run=40)[0] > base[0]


def test_a_queued_evaluate_holds_its_pinned_synthesize_receipt(tmp_path):
    """Caught: an Evaluate that names its Synthesize by a pinned receipt, with no edge, leaves that receipt free to be
    retired or collected while it waits."""
    from feedbax.contracts.artifact_custody import ContentObjectRef
    from feedbax.contracts.model_origin import ModelProductKey
    from feedbax.contracts.request_refs import ProductRef
    from feedbax.host.bindings import bindings
    from feedbax.contracts.job_inputs import SynthesizedSubjectBinding
    from feedbax.persistence.canonical_evaluate import EvaluationRequestBinding

    receipt = ContentObjectRef.model_validate([f"{5:064x}", 9])
    bound = EvaluationRequestBinding(
        request=ContentObjectRef.model_validate([f"{6:064x}", 4]),
        model=ProductRef(request_id=f"synthesize:{7:064x}", role="model"),
        synthesized=SynthesizedSubjectBinding(
            receipt=receipt, key=ModelProductKey(variant="default", step="synthesize", row="default"),
        ),
    )
    host = Store(tmp_path / "host")
    with host.db:
        insert_jobs(
            host.db, "id, project, request, launch, slot, data, state, store_id",
            [("evaluate", "p", f"evaluate:{8:064x}", json.dumps({"payload": {"canonical_request": bound.model_dump(mode="json")}}),
              "compute", "{}", "queued", "s")],
        )
    (job,) = bindings(host.db, "s")
    assert receipt in job.receipts
