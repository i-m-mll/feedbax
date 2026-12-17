"""Count what ladder step 19 will meet in a Host's record, or what it left, and change nothing.

Run `uv run python -m scripts.host_census [host.sqlite]` from a Feedbax checkout. The record is the one Studio's
Host keeps at `~/.feedbax/host/host.sqlite`, or a copy of it, before the step or after it: each question is asked in
the form the record has. The database is opened read-only; a record that has no
write-ahead log is opened as immutable, which creates no file beside it, so the Host should not be running on it.
The output is plain text, one section for each question the step asks of the record:

- what is there: size, tables, rows, the bytes each table and the columns of a job take;
- the jobs: by project, state and kind; those not ended; those that may be resumed; those marked before a conversion
  (before the step only);
- the ended jobs: seen or not, by age; Dismiss's records of those no job has;
- the errors a job holds: by code, whether the code is declared, and the keys of its record, with the sizes of the
  texts the conversion keeps as detail; the other places a failure is stored;
- `launch` documents: bytes, by kind and in the largest;
- events: by kind, bytes, and the number a job has;
- attempts: per request and per address;
- held outputs, reads of jobs, deferred reuses.
"""

from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
import argparse
import sqlite3
import sys

import feedbax.contracts.jobs  # noqa: F401 -- declares the refusals a job's failure records
from feedbax.contracts.refusal import declared_refusals

DEFAULT = Path.home() / ".feedbax" / "host" / "host.sqlite"
LIVE = ("queued", "assigned", "running", "stopping")
KIND = """CASE json_extract(launch, '$.warm_entrypoint')
    WHEN 'feedbax.host.training_worker:main' THEN 'train'
    WHEN 'feedbax.host.evaluate_worker:main' THEN 'evaluate'
    WHEN 'feedbax.host.light_worker:main' THEN 'light'
    ELSE coalesce(json_extract(launch, '$.warm_entrypoint'), 'command') END"""
NOW_MS = "(SELECT max(coalesce(ended_at_ms, submitted_at_ms)) FROM jobs)"
"""The newest time the record holds, so that ages are the record's own and the same on every day it is read."""
AGES = (("a day", 86_400_000), ("a week", 7 * 86_400_000), ("a month", 30 * 86_400_000), ("three months", 90 * 86_400_000))


def opened(path: Path) -> sqlite3.Connection:
    """A connection that cannot write. With a write-ahead log beside the database it reads through the log; without
    one it reads the file as it is, since a read-only connection to a WAL database would create the log's files."""
    wal = Path(f"{path}-wal")
    mode = "mode=ro" if wal.exists() else "immutable=1"
    db = sqlite3.connect(f"{path.resolve().as_uri()}?{mode}", uri=True)
    db.execute("PRAGMA query_only=ON")
    return db


def show(title: str, header: tuple[str, ...], rows: list[tuple]) -> None:
    print(f"\n== {title}")
    if not rows:
        print("  (none)")
        return
    cells = [header, *[tuple("" if value is None else f"{value:,}" if isinstance(value, int) else str(value) for value in row) for row in rows]]
    widths = [max(len(row[column]) for row in cells) for column in range(len(header))]
    for number, row in enumerate(cells):
        print("  " + "  ".join(cell.rjust(width) if number and cell.replace(",", "").isdigit() else cell.ljust(width) for cell, width in zip(row, widths)))


@dataclass(frozen=True, slots=True)
class Form:
    """The SQL by which a record, before step 19 or after it, states what the census asks of a job."""

    jobs: str
    """The jobs, each with its ``request``."""
    seen: str
    """Whether a job was seen."""
    before_conversion: str
    """Whether a job is marked as from before a conversion of a Store; always false after the step."""
    columns: frozenset[str]
    """The columns of a job."""
    tables: frozenset[str]


def form_of(db: sqlite3.Connection) -> Form:
    columns = frozenset(name for _, name, *_ in db.execute("PRAGMA table_info(jobs)"))
    tables = frozenset(name for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type='table'"))
    return Form(
        jobs="jobs" if "request" in columns else "(SELECT jobs.*, (SELECT min(request) FROM job_requests WHERE job = jobs.id) AS request FROM jobs) jobs",
        seen="jobs.seen_at_ms IS NOT NULL" if "seen_at_ms" in columns else "EXISTS (SELECT 1 FROM records WHERE records.key = 'activity/seen/' || jobs.id)",
        before_conversion="jobs.before_conversion" if "before_conversion" in columns else "0",
        columns=columns, tables=tables,
    )


def census(db: sqlite3.Connection) -> None:
    form = form_of(db)
    SEEN, MARKED = form.seen, form.before_conversion

    def rows(sql: str, *params) -> list[tuple]:
        return db.execute(sql, params).fetchall()

    def one(sql: str, *params):
        return db.execute(sql, params).fetchone()[0]

    tables = [name for (name,) in rows("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name")]
    page_size, pages, free = one("PRAGMA page_size"), one("PRAGMA page_count"), one("PRAGMA freelist_count")
    print(f"user_version {one('PRAGMA user_version')}; {pages * page_size:,} bytes in {pages:,} pages of {page_size:,}; {free:,} pages free")
    show("rows per table", ("table", "rows"), [(table, one(f'SELECT count(*) FROM "{table}"')) for table in tables])
    try:
        show("bytes per table", ("table", "bytes"), rows("SELECT name, sum(pgsize) FROM dbstat WHERE aggregate=TRUE GROUP BY name ORDER BY 2 DESC LIMIT 12"))
    except sqlite3.OperationalError:
        print("\n== bytes per table\n  (this SQLite has no dbstat)")
    show("bytes of a job's columns", ("column", "total", "largest"), [
        (column, one(f"SELECT coalesce(sum(length({column})), 0) FROM jobs"), one(f"SELECT coalesce(max(length({column})), 0) FROM jobs"))
        for column in ("launch", "data", "outcome", "progress", "checkpoint", "phase", "event_error", "train_entry", "train_entry_error")
        if column in form.columns
    ])

    show("jobs by project and state", ("project", "state", "jobs"), rows("SELECT project, state, count(*) FROM jobs GROUP BY 1, 2 ORDER BY 1, 3 DESC"))
    show("jobs by kind and state", ("kind", "state", "jobs"), rows(f"SELECT {KIND}, state, count(*) FROM jobs GROUP BY 1, 2 ORDER BY 1, 3 DESC"))
    show("jobs the step ends (not ended), and those that may be resumed", ("what", "jobs"), [
        ("not ended", one(f"SELECT count(*) FROM jobs WHERE state IN {LIVE}")),
        ("not ended, before a conversion", one(f"SELECT count(*) FROM jobs WHERE state IN {LIVE} AND {MARKED}")),
        ("resumable", one("SELECT count(*) FROM jobs WHERE resumable")),
        ("marked before a conversion (deleted by the step)", one(f"SELECT count(*) FROM jobs WHERE {MARKED}")),
        ("continuing another attempt", one("SELECT count(*) FROM jobs WHERE continues IS NOT NULL")),
        ("continuing an attempt collected from another Host", one("SELECT count(*) FROM jobs WHERE json_extract(launch, '$.payload.collected_resume') IS NOT NULL")),
        ("without a Store id", one("SELECT count(*) FROM jobs WHERE store_id IS NULL")),
        ("of a Studio run (named by a run key)", one("SELECT count(*) FROM jobs WHERE json_type(data, '$.run_key') IS NOT NULL")),
    ])

    ended = f"state NOT IN {LIVE}"
    show("ended jobs, seen or not, by project", ("project", "seen", "unseen"), rows(
        f"SELECT project, sum({SEEN}), sum(NOT {SEEN}) FROM jobs WHERE {ended} AND NOT {MARKED} GROUP BY 1 ORDER BY 1"
    ))
    show("ended jobs by how long before the newest they ended", ("ended within", "seen", "unseen"), age_rows(db, form, ended))
    show("records", ("kind", "rows"), rows(
        """SELECT CASE WHEN key LIKE 'activity/seen/%' THEN 'seen' ELSE substr(key, 1, instr(key || '/', '/') - 1) END, count(*)
           FROM records GROUP BY 1 ORDER BY 2 DESC"""
    ) + [("seen, naming no job", one("SELECT count(*) FROM records WHERE key LIKE 'activity/seen/%' AND substr(key, 15) NOT IN (SELECT id FROM jobs)"))])

    declared = declared_refusals()
    errors = rows(
        """SELECT json_extract(outcome, '$.error.code'), state,
                   (SELECT group_concat(key) FROM (SELECT key FROM json_each(json_extract(outcome, '$.error')) ORDER BY key)),
                   count(*), sum(length(json_extract(outcome, '$.error'))), max(length(json_extract(outcome, '$.error.message')))
            FROM jobs WHERE json_type(outcome, '$.error') IS NOT NULL GROUP BY 1, 2, 3 ORDER BY 4 DESC"""
    )
    show("errors in a job's outcome, by code, state and keys", ("code", "declared", "state", "keys", "jobs", "bytes", "longest message"), [
        (code, "yes" if code in declared else "no", state, keys, count, size, longest) for code, state, keys, count, size, longest in errors
    ])
    show("outcomes without an error that did not succeed", ("state", "jobs"), rows(
        "SELECT state, count(*) FROM jobs WHERE state IN ('failed', 'interrupted', 'blocked') AND json_type(outcome, '$.error') IS NULL GROUP BY 1"
    ))
    show("other places a failure is stored", ("where", "rows", "bytes"), [
        ("jobs.event_error", one("SELECT count(*) FROM jobs WHERE event_error IS NOT NULL"), one("SELECT coalesce(sum(length(event_error)), 0) FROM jobs")),
        *(
            [("jobs.train_entry_error", one("SELECT count(*) FROM jobs WHERE train_entry_error IS NOT NULL"), one("SELECT coalesce(sum(length(train_entry_error)), 0) FROM jobs"))]
            if "train_entry_error" in form.columns else []
        ),
        *(
            [("completion_rejections", one("SELECT count(*) FROM completion_rejections"), one("SELECT coalesce(sum(length(error)), 0) FROM completion_rejections"))]
            if "completion_rejections" in form.tables else []
        ),
        ("events of kind 'terminal' with an error", one("SELECT count(*) FROM events WHERE kind='terminal' AND json_type(data, '$.error') IS NOT NULL"), one("SELECT coalesce(sum(length(data)), 0) FROM events WHERE kind='terminal' AND json_type(data, '$.error') IS NOT NULL")),
    ])

    show("launch documents by kind", ("kind", "jobs", "total bytes", "mean", "largest"), rows(
        f"SELECT {KIND}, count(*), sum(length(launch)), sum(length(launch)) / count(*), max(length(launch)) FROM jobs GROUP BY 1 ORDER BY 3 DESC"
    ))
    show("the largest launch documents", ("job", "kind", "state", "bytes"), rows(
        f"SELECT id, {KIND}, state, length(launch) FROM jobs ORDER BY length(launch) DESC LIMIT 5"
    ))

    show("events by kind", ("kind", "events", "bytes", "largest"), rows("SELECT kind, count(*), sum(length(data)), max(length(data)) FROM events GROUP BY 1 ORDER BY 3 DESC"))
    per_job = sorted(count for (count,) in rows("SELECT count(*) FROM events GROUP BY job"))
    show("events per job", ("quantile", "events"), [(label, per_job[min(len(per_job) - 1, int(len(per_job) * q))]) for label, q in (("median", 0.5), ("90th", 0.9), ("99th", 0.99), ("largest", 1.0))] if per_job else [])
    show("jobs with no events", ("jobs",), [(one("SELECT count(*) FROM jobs WHERE NOT EXISTS (SELECT 1 FROM events WHERE events.job = jobs.id)"),)])

    show("attempts per request (jobs sharing a Store and a request)", ("attempts", "requests"), rows(
        f"SELECT n, count(*) FROM (SELECT count(*) AS n FROM {form.jobs} GROUP BY coalesce(store_id, project), request) GROUP BY 1 ORDER BY 1"
    ))
    show("attempts per address (jobs recorded for a project, Store and run key)", ("attempts", "addresses"), rows(
        "SELECT n, count(*) FROM (SELECT count(*) AS n FROM attempt_addresses GROUP BY project, root, address) GROUP BY 1 ORDER BY 1"
    ))
    show("addresses whose current request names no attempt", ("addresses",), [(one(
        f"""SELECT count(*) FROM address_requests a WHERE NOT EXISTS (
               SELECT 1 FROM attempt_addresses t JOIN {form.jobs} ON jobs.id = t.job
               WHERE t.project = a.project AND t.root = a.root AND t.address = a.address AND jobs.request = a.request)"""
    ),)])

    show("held outputs by project's Store", ("store", "outputs", "bytes", "jobs", "of a job that has gone"), rows(
        """SELECT store_id, count(*), sum(size), count(DISTINCT job), sum(job NOT IN (SELECT id FROM jobs)) FROM held_outputs GROUP BY 1"""
    ))
    show("job reads", ("what", "rows", "jobs", "of an ended job"), [(
        "job_reads", one("SELECT count(*) FROM job_reads"), one("SELECT count(DISTINCT job) FROM job_reads"),
        one(f"SELECT count(*) FROM job_reads WHERE job IN (SELECT id FROM jobs WHERE {ended})"),
    )])
    show("deferred reuses", ("policy", "confirmed", "rows"), rows("SELECT policy, confirmed, count(*) FROM deferred_reuses GROUP BY 1, 2"))
    show("other tables that grow with use", ("table", "rows"), [
        (table, one(f'SELECT count(*) FROM "{table}"')) for table in ("submissions", "publications", "evaluation_points", "live_evaluations", "memory_claims", "viewer_holds", "conversions")
        if table in form.tables
    ])


def age_rows(db: sqlite3.Connection, form: Form, ended: str) -> list[tuple]:
    cases = " ".join(f"WHEN {NOW_MS} - ended_at_ms <= {span} THEN {number}" for number, (_, span) in enumerate(AGES))
    labels = [label for label, _ in AGES] + ["older"]
    found = {
        bucket: (seen, unseen) for bucket, seen, unseen in db.execute(
            f"""SELECT CASE {cases} ELSE {len(AGES)} END, sum({form.seen}), sum(NOT {form.seen}) FROM jobs
                WHERE {ended} AND NOT {form.before_conversion} AND ended_at_ms IS NOT NULL GROUP BY 1"""
        )
    }
    return [(label, *found.get(number, (0, 0))) for number, label in enumerate(labels)]


def read(path: Path) -> int:
    if not path.is_file():
        print(f"No Host record at {path}.", file=sys.stderr)
        return 1
    with closing(opened(path)) as db:
        census(db)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("database", nargs="?", type=Path, default=DEFAULT, help=f"the Host's record, by default {DEFAULT}")
    return read(parser.parse_args().database)


if __name__ == "__main__":
    raise SystemExit(main())
