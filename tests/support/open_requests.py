"""A Host database with many open requests, its rows written directly, and a backend's client over such a database that
counts what each read costs."""

from collections import Counter
from collections.abc import Sequence
from hashlib import sha256
import json
from pathlib import Path
from typing import Any, NamedTuple

from feedbax.host.store import Store
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from tests.support.host import vm_steps
from tests.support.host_rows import job_rows

PROJECT = "probe"
PRODUCER = "evaluate:producer"


class OpenRequests(NamedTuple):
    """A Host database, the Store its jobs name and that Store's id."""

    database: Path
    store: str
    store_id: str


def launch(store: str, size: int = 10_000) -> str:
    """A launch of at least ``size`` bytes of a job that names ``store``."""
    return json.dumps({"warm_entrypoint": None, "payload": {"padding": "x" * size, "manifest_root": store}})


def open_requests(directory: Path, *, readers: int, ended: int, held: int = 20) -> OpenRequests:
    """A Host whose running job ``producer`` is read by ``readers`` queued Evaluates ``reader-<n>``, each also reading
    a held output and each read by a queued Analyze ``summary-<n>``; with ``ended`` succeeded jobs, each recorded by a
    submission of its own, and ``held`` outputs held for the Store, whatever the other sizes."""
    directory.mkdir(parents=True)
    root = str(directory / "results")
    store_id = ImmutableArtifactBlobProvider(root).store_id
    shared = launch(root)
    jobs: list[tuple[str, str, str]] = [("producer", PRODUCER, "running")]
    edges, reads = [], []
    for n in range(held):
        jobs.append((f"held-{n}", f"evaluate:held-{n}", "succeeded"))
    for n in range(readers):
        jobs += [(f"reader-{n}", f"evaluate:reader-{n}", "queued"), (f"summary-{n}", f"analyze:summary-{n}", "queued")]
        edges += [(f"reader-{n}", "producer"), (f"summary-{n}", f"reader-{n}")]
        reads += [
            (f"reader-{n}", PRODUCER), (f"reader-{n}", f"evaluate:held-{n % held}"),
            (f"summary-{n}", f"evaluate:reader-{n}"),
        ]
    jobs += [(f"ended-{n}", f"evaluate:ended-{n}", "succeeded") for n in range(ended)]
    store = Store(directory / "host.sqlite")
    with store.db as db:
        job_rows(db).executemany("""INSERT INTO job_rows(id, project, request, launch, slot, data, state, store_id, submitted_at_ms, ended_at_ms, outcome)
               VALUES (?, ?, ?, ?, 'compute', ?, ?, ?, 1, ?, ?)""",
            [
                (
                    job, PROJECT, request, shared,
                    json.dumps({"run_key": f"row-{job}", "manifest_root": root, "label": job}), state, store_id,
                    *((2, '{"outcome": "succeeded"}') if state == "succeeded" else (None, None)),
                )
                for job, request, state in jobs
            ],
        )
        db.executemany(
            "INSERT INTO edges(job, parent, request, publication) SELECT ?1, ?2, request, '' FROM job_requests WHERE job=?2", edges,
        )
        db.executemany("INSERT INTO job_reads(job, request, store_id) VALUES (?, ?, ?)", [(*read, store_id) for read in reads])
        db.executemany("INSERT INTO held_outputs VALUES (?, ?, 'out', 'out', ?, ?, 100)", [
            (store_id, f"evaluate:held-{n}", f"held-{n}", sha256(str(n).encode()).hexdigest()) for n in range(held)
        ])
        db.executemany("INSERT INTO events(job, project, kind, data, time) VALUES (?, ?, 'queued', '{}', 0)", [
            (job, PROJECT) for job, *_ in jobs
        ])
        db.executemany("INSERT INTO submissions VALUES (?, ?, ?, 1)", [
            (f"submission-{n}", f"token-{n}", json.dumps({
                "id": f"submission-{n}", "token": f"token-{n}",
                "record": {"project": PROJECT, "command": {"store": root}, "runs": {
                    f"row-ended-{n}": {"request_id": f"evaluate:ended-{n}"},
                }},
                "items": [{"run_key": f"row-ended-{n}", "job_id": f"ended-{n}", "disposition": "admitted", "reason": None}],
            })) for n in range(ended)
        ])
    store.db.close()
    return OpenRequests(directory / "host.sqlite", root, store_id)


def values(reply: Any) -> int:
    """The JSON values in ``reply``, which its size follows."""
    if isinstance(reply, dict):
        return 1 + sum(values(item) for item in reply.values())
    if isinstance(reply, list):
        return 1 + sum(values(item) for item in reply)
    return 1


class Cost(NamedTuple):
    ops: Counter[str]
    rows: int
    """The job rows returned."""
    read: list[str]
    """The requests read in full."""
    steps: int
    """SQLite steps."""
    values: int
    """The JSON values returned."""


class CountedHost:
    """A backend's Host client over the database at ``database``: each read in a read transaction of its own, counted
    until the next `counted`."""

    def __init__(self, database: Path) -> None:
        self.database = database
        self._clear()

    def _clear(self) -> None:
        self._ops: Counter[str] = Counter()
        self._rows = self._steps = self._values = 0
        self._read: list[str] = []

    def _answer(self, op: str, **arguments):
        reader = Store.reader(self.database)
        try:
            with reader.reading():
                steps, reply = vm_steps(reader.db, lambda: getattr(reader, op)(**arguments))
        finally:
            reader.db.close()
        self._ops[op] += 1
        self._steps += steps
        self._values += values(reply)
        return reply

    def jobs_snapshot(
        self, *, start_host: bool = True, project=None, request=None, job_id=None, job_ids=(), include_launch=False,
        **arguments,
    ):
        snapshot = self._answer(
            "jobs_snapshot", project=project, request=request, job_id=job_id, job_ids=list(job_ids) or None,
            include_launch=include_launch, **arguments,
        )
        self._rows += len(snapshot["jobs"])
        self._read.extend(snapshot.get("requests", ()))
        return snapshot

    def touched_requests(self, *, start_host: bool = True, **arguments):
        return self._answer("touched_requests", **arguments)

    def events(self, after, *, projects: Sequence[str] = (), limit: int = 256, wait: float = 0):
        return self._answer("events", after=after, projects=list(projects), limit=limit)

    def activity(self, *, project, after=None, limit: int):
        read = self._answer("activity", project=project, after=list(after) if after is not None else None, limit=limit)
        self._rows += len(read["jobs"])
        return read

    def record_get_many(self, keys: Sequence[str]):
        return self._answer("record_get_many", keys=list(keys))

    def address_requests(self, addresses: Sequence[tuple[str, str, str]]):
        rows = self._answer("address_requests", addresses=[list(address) for address in addresses])
        return {(project, root, address): request for project, root, address, request in rows}

    def counted(self) -> Cost:
        cost = Cost(self._ops, self._rows, sorted(self._read), self._steps, self._values)
        self._clear()
        return cost
