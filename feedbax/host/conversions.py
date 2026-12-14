"""The Host's rows from before a conversion of a Store's request ids.

A conversion of a Store's format may change the rule for request ids (`feedbax.persistence.request_restatement`); its
record lists each request it restated, with its old and new id, and each it left, and states when it was written. A row
of that Store is from before the conversion when it was submitted before the record was written and its request is not
listed as unchanged (its old id equal to its new): nothing reads its request, which the current code may not decode, or
the checkpoint refs it names, which the conversion may have moved. Its reads in `job_reads` are deleted, so it holds
nothing and is no job that may still run (`feedbax.host.bindings`). One that is finished, stopped or failed is history:
a rerun is admitted anew from the plan, and a Train resumes from its entry. One that is not finished ends as admitted by
an earlier release, and so does every queued job that waited on it. The record is written only by a completed
conversion, and admission settles before it reads the Store, so no row admitted under the new rule was submitted before
it; both times are stamped on the Host's machine.

The Host settles a Store's conversion when it starts, for each Store a job that is not finished names; before each pass
of its scheduler, for each Store a queued job names; and before each call that names a Store. So no read or write of a
converted Store, and none of the scheduler's reads of a queued job's request, meets a row from before it unsettled. The record
the Host last settled for each Store is kept, so settling a Store again whose record is unchanged reads one ref. Settling
is idempotent, so emptying what the Host kept settles each converted Store again.

Only a call that names a Store is its own project asking, and only it converts the Store. A Store reached through a job
row is opened ``recorded`` and never converted (`settle_reached`): one below the code's format was written by an
earlier release, which alone could have admitted its unfinished rows, so they end as admitted by it.
"""

import json
from dataclasses import dataclass
from pathlib import Path
import sqlite3

from feedbax.contracts.refusal import AdmittedByEarlierRelease
from feedbax.host.ladder import end_jobs


UNFINISHED = ("queued", "assigned", "blocked", "interrupted")
"""The states of a row from before a conversion that its settling ends."""


def recorded_conversion(root: str | Path, *, recorded: bool = False) -> tuple[str, str] | None:
    """The key of the Store at ``root`` and the value of its conversion's record ref, as the Host keeps it; nothing for
    a Store never converted. The Store is opened for its own project, which converts one below the code's format,
    unless ``recorded``."""
    from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
    from feedbax.persistence.request_restatement import RECORD_REF

    store = ImmutableArtifactBlobProvider(root, recorded=recorded)
    key = store.read_store_id()
    value = store.read_ref(RECORD_REF)
    if key is None or value is None:
        return None
    return key, json.dumps(value, sort_keys=True)


def settled(db: sqlite3.Connection) -> dict[str, str]:
    """The record the Host settled for each Store, by its key."""
    return dict(db.execute("SELECT store_id, record FROM conversions").fetchall())


def settle_conversion(db: sqlite3.Connection, root: str | Path, *, recorded: bool = False) -> int | None:
    """Mark each row of the Store at ``root`` from before its conversion, delete their reads, and end those not
    finished; the number ended. A Store not converted, or whose record the Host has settled, changes nothing, and
    gives None."""
    from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
    from feedbax.persistence.request_restatement import read_conversion

    found = recorded_conversion(root, recorded=recorded)
    if found is None:
        return None
    key, record = found
    if db.execute("SELECT 1 FROM conversions WHERE store_id=? AND record=?", (key, record)).fetchone() is not None:
        return None
    conversion = read_conversion(ImmutableArtifactBlobProvider(root, recorded=recorded))
    assert conversion.at is not None
    at_ms = int(conversion.at.timestamp() * 1000)
    unchanged = sorted(old for old, new in conversion.ids.items() if old == new)
    with db:
        db.execute("BEGIN IMMEDIATE")
        db.execute(
            """UPDATE jobs SET before_conversion=1 WHERE store_id=? AND NOT before_conversion
                AND (submitted_at_ms IS NULL OR submitted_at_ms < ?)
                AND request NOT IN (SELECT value FROM json_each(?))""",
            (key, at_ms, json.dumps(unchanged)),
        )
        db.execute(
            "DELETE FROM job_reads WHERE job IN (SELECT id FROM jobs WHERE store_id=? AND before_conversion)", (key,),
        )
        ended = db.execute(
            f"""SELECT id, project FROM jobs WHERE store_id=? AND before_conversion
                AND state IN ({",".join("?" * len(UNFINISHED))})""",
            (key, *UNFINISHED),
        ).fetchall()
        end_jobs(db, [(job, project) for job, project in ended], AdmittedByEarlierRelease())
        db.execute("INSERT OR REPLACE INTO conversions(store_id, record) VALUES (?, ?)", (key, record))
    return len(ended)


@dataclass(frozen=True, slots=True)
class StoreUnreadable:
    """A Store reached through a job row that this release cannot read: its ``store.json`` is damaged, or a later
    release wrote it. Its rows are left for a call that names it."""

    reason: str


def settle_reached(db: sqlite3.Connection, root: str) -> int | None | StoreUnreadable:
    """Settle the Store at ``root``, reached through a job row, without changing it: one at the code's format settles
    from its record; the unfinished rows of one below it end as admitted by an earlier release. The number ended; None
    for an absent Store or one with nothing to settle."""
    from feedbax.contracts.artifact_custody import ArtifactBlobCustodyError
    from feedbax.persistence.artifact_custody import _read_store_document
    from feedbax.persistence.store_format import STORE_FORMAT, StoreFormatError, store_format

    try:
        document = _read_store_document(Path(root) / "store.json")
        if document is None:
            return None
        found = store_format(document[1])
        if found > STORE_FORMAT:
            return StoreUnreadable(f"format {found}, which a later release wrote; this release reads {STORE_FORMAT}")
        if found == STORE_FORMAT:
            return settle_conversion(db, root, recorded=True)
    except (ArtifactBlobCustodyError, StoreFormatError, OSError) as error:
        return StoreUnreadable(str(error))
    with db:
        db.execute("BEGIN IMMEDIATE")
        ended = db.execute(
            f"""SELECT id, project FROM jobs WHERE json_extract(launch, '$.payload.manifest_root')=?
                AND state IN ({",".join("?" * len(UNFINISHED))})""",
            (root, *UNFINISHED),
        ).fetchall()
        db.executemany("UPDATE jobs SET before_conversion=1 WHERE id=?", [(job,) for job, _ in ended])
        end_jobs(db, [(job, project) for job, project in ended], AdmittedByEarlierRelease())
    return len(ended)


def unfinished_roots(db: sqlite3.Connection, states: tuple[str, ...] = UNFINISHED) -> list[str]:
    """The Stores the Host's jobs in ``states`` name: those not finished, which the Host settles when it starts, or
    those queued, which it settles before each pass of its scheduler reads them."""
    return [root for (root,) in db.execute(
        f"""SELECT DISTINCT json_extract(launch, '$.payload.manifest_root') FROM jobs
            WHERE state IN ({",".join("?" * len(states))}) AND NOT before_conversion
            AND json_extract(launch, '$.payload.manifest_root') IS NOT NULL""",
        states,
    )]
