"""Host job rows a fixture writes into a Host database directly, as it wrote them when a job answered one request."""

from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
import sqlite3


def job_rows(db: sqlite3.Connection) -> sqlite3.Connection:
    """``db``, with the temporary view `job_rows`: the columns of `jobs` and a ``request`` the job answers. A row
    inserted into it is a job, with its request in `job_requests` and its outputs kept; a column it does not name takes
    its default."""
    if db.execute("SELECT 1 FROM sqlite_temp_master WHERE name='job_rows'").fetchone() is None:
        columns = [(name, default) for _, name, _, _, default, _ in db.execute("PRAGMA main.table_info(jobs)")]
        values = ", ".join(f"coalesce(NEW.{name}, {default})" if default is not None else f"NEW.{name}" for name, default in columns)
        db.executescript(f"""
            CREATE TEMP VIEW job_rows AS SELECT jobs.*, r.request FROM main.jobs JOIN main.job_requests r ON r.job = jobs.id;
            CREATE TEMP TRIGGER job_rows_insert INSTEAD OF INSERT ON job_rows BEGIN
                INSERT INTO jobs({", ".join(name for name, _ in columns)}) VALUES ({values});
                INSERT INTO job_requests(job, request, custody, attempt) VALUES (NEW.id, NEW.request, 'kept', NEW.id);
            END;
        """)
    return db


def insert_jobs(db: sqlite3.Connection, columns: str, rows: Iterable[Sequence]) -> None:
    """Insert ``rows`` of the named ``columns`` of `job_rows`."""
    job_rows(db).executemany(
        f"INSERT INTO job_rows({columns}) VALUES ({','.join('?' * len(columns.split(',')))})", [tuple(row) for row in rows],
    )


@contextmanager
def request_column(db: sqlite3.Connection) -> Iterator[None]:
    """Within, `jobs` has the ``request`` column an earlier ladder step reads, holding each job's request; after, it
    has none again, nor the indexes made on it."""
    db.execute("ALTER TABLE jobs ADD COLUMN request TEXT")
    db.execute("UPDATE jobs SET request=(SELECT min(request) FROM job_requests WHERE job=jobs.id)")
    yield
    for (index,) in db.execute(
        "SELECT name FROM sqlite_master WHERE type='index' AND tbl_name='jobs' AND sql LIKE '%request%'"
    ).fetchall():
        db.execute(f"DROP INDEX {index}")
    db.execute("ALTER TABLE jobs DROP COLUMN request")
