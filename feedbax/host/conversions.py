"""The Host's rows from before a conversion of a Store's request ids.

A conversion of a Store's format may change the rule for request ids (`feedbax.persistence.request_restatement`); its
record lists each request it restated under another id and each it left, by the id the Host's rows state. A row of that
Store whose request the record lists under such an old id is from before the conversion: nothing reads its request,
which the current code cannot decode. One that is finished is history. One that is not finished ends as admitted by an
earlier release, and so does every queued job that waited on it.

The Host settles a Store's conversion when it starts, for each Store a job that is not finished names; before each pass
of its scheduler, for each Store a queued job names; and before each call that names a Store. So no read or write of a
converted Store, and none of the scheduler's reads of a queued job's request, meets a row from before it unsettled. The record
the Host last settled for each Store is kept, so settling a Store again whose record is unchanged reads one ref.
"""

import json
from pathlib import Path
import sqlite3

from feedbax.contracts.refusal import AdmittedByEarlierRelease
from feedbax.host.ladder import end_jobs


UNFINISHED = ("queued", "assigned", "blocked", "interrupted")
"""The states of a row from before a conversion that its settling ends."""


def recorded_conversion(root: str | Path) -> tuple[str, str] | None:
    """The key of the Store at ``root`` and the value of its conversion's record ref, as the Host keeps it; nothing for
    a Store never converted. The Store is opened as the Host opens a job's Store, which converts one below the code's
    format."""
    from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
    from feedbax.persistence.request_restatement import RECORD_REF

    store = ImmutableArtifactBlobProvider(root)
    key = store.read_store_id()
    value = store.read_ref(RECORD_REF)
    if key is None or value is None:
        return None
    return key, json.dumps(value, sort_keys=True)


def settled(db: sqlite3.Connection) -> dict[str, str]:
    """The record the Host settled for each Store, by its key."""
    return dict(db.execute("SELECT store_id, record FROM conversions").fetchall())


def settle_conversion(db: sqlite3.Connection, root: str | Path) -> int | None:
    """Mark each row of the Store at ``root`` that its conversion's record lists under an old id, and end those not
    finished; the number ended. A Store not converted, or whose record the Host has settled, changes nothing, and
    gives None."""
    from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
    from feedbax.persistence.request_restatement import read_conversion

    found = recorded_conversion(root)
    if found is None:
        return None
    key, record = found
    if db.execute("SELECT 1 FROM conversions WHERE store_id=? AND record=?", (key, record)).fetchone() is not None:
        return None
    conversion = read_conversion(ImmutableArtifactBlobProvider(root))
    earlier = sorted({old for old, new in conversion.ids.items() if old != new} | conversion.left.keys())
    with db:
        db.execute("BEGIN IMMEDIATE")
        db.execute(
            "UPDATE jobs SET before_conversion=1 WHERE store_id=? AND request IN (SELECT value FROM json_each(?))",
            (key, json.dumps(earlier)),
        )
        ended = db.execute(
            f"""SELECT id, project FROM jobs WHERE store_id=? AND before_conversion
                AND state IN ({",".join("?" * len(UNFINISHED))})""",
            (key, *UNFINISHED),
        ).fetchall()
        end_jobs(db, [(job, project) for job, project in ended], AdmittedByEarlierRelease())
        db.execute("INSERT OR REPLACE INTO conversions(store_id, record) VALUES (?, ?)", (key, record))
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
