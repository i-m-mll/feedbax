"""The Host's database as the code at ladder version 18 wrote it (`tests/fixtures/host_v18`), restored for a test."""

from contextlib import closing
from pathlib import Path
import sqlite3

FIXTURE = Path(__file__).parents[1] / "fixtures" / "host_v18" / "host.sql"


def restored(directory: Path) -> Path:
    """The fixture's database, as `directory/host.sqlite` at `user_version` 18, which no Store has opened."""
    database = directory / "host.sqlite"
    with closing(sqlite3.connect(database)) as db:
        db.executescript(FIXTURE.read_text())
    return database
