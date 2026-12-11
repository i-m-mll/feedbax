"""Time the Host database's conversion ladder on a synthetic database written before the ladder.

The database is the fixture of `tests/test_host_ladder.py` grown to `--events` events over `--jobs` Train jobs, of
which `--frames` are frames of `--frame-bytes` each, the rest progress, log and publication events in the proportions
of a Train. Run with `uv run python -m scripts.host_ladder_time <directory>`; it prints the build and conversion times.
"""

import argparse
import json
from pathlib import Path
import shutil
import sqlite3
import time

from feedbax.host.store import Store

FIXTURE = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "host_ladder"


def build(database: Path, *, jobs: int, events: int, frames: int, frame_bytes: int) -> None:
    with sqlite3.connect(database) as db:
        db.executescript((FIXTURE / "host.sql").read_text().replace("@ROOT@", str(database.parent)))
        template = db.execute("SELECT * FROM jobs WHERE request LIKE 'train:%' AND state='succeeded'").fetchone()
        columns = [row[1] for row in db.execute("PRAGMA table_info(jobs)") if row[1] != "seq"]
        index = {name: position for position, name in enumerate(row[1] for row in db.execute("PRAGMA table_info(jobs)"))}
        ids = [f"synthetic-{n}" for n in range(jobs)]
        db.executemany(
            f"INSERT INTO jobs({', '.join(columns)}) VALUES ({', '.join('?' for _ in columns)})",
            [
                tuple(job if name == "id" else f"train:{n:064x}" if name == "request" else None if name == "continues"
                      else template[index[name]] for name in columns)
                for n, job in enumerate(ids)
            ],
        )
        frame = json.dumps({"completed_updates": 0, "trajectory": "x" * frame_bytes})
        rest = events - frames
        kinds = ["progress"] * 6 + ["log"] * 3 + ["publication"]
        now = time.time()

        def rows():
            for n in range(frames):
                yield ids[n % jobs], "p", "frame", frame, now
            for n in range(rest):
                kind = kinds[n % len(kinds)]
                data = {"progress": {"fraction": 0.5, "completed": n}, "log": {"stream": "stdout", "line": "out"},
                        "publication": {"key": f"checkpoint:{n}"}}[kind]
                yield ids[n % jobs], "p", kind, json.dumps(data), now

        db.executemany("INSERT INTO events(job, project, kind, data, time) VALUES (?,?,?,?,?)", rows())
        assert db.execute("PRAGMA user_version").fetchone()[0] == 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--jobs", type=int, default=40)
    parser.add_argument("--events", type=int, default=100_000)
    parser.add_argument("--frames", type=int, default=4_000)
    parser.add_argument("--frame-bytes", type=int, default=110_000)
    args = parser.parse_args()
    shutil.rmtree(args.directory, ignore_errors=True)
    args.directory.mkdir(parents=True)
    database = args.directory / "host.sqlite"
    started = time.perf_counter()
    build(database, jobs=args.jobs, events=args.events, frames=args.frames, frame_bytes=args.frame_bytes)
    built = time.perf_counter()
    Store(database).db.close()
    converted = time.perf_counter()
    print(json.dumps({
        "database_bytes": database.stat().st_size, "build_seconds": round(built - started, 2),
        "conversion_seconds": round(converted - built, 3),
    }))


if __name__ == "__main__":
    main()
