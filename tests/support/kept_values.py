"""What a `feedbax.kept_values` file holds, read from outside the store."""

from collections import Counter
from pathlib import Path
import sqlite3


def kept_groups(folder: Path) -> dict[str, frozenset[str]]:
    """The keys of each group of entries in the one kept file below ``folder``, whose values must each be there, be
    named, and count what names them."""
    (file,) = folder.rglob("kept.sqlite")
    db = sqlite3.connect(f"file:{file}?mode=ro", uri=True)
    try:
        entries = db.execute("SELECT family, key, named FROM entries").fetchall()
        shared = db.execute("SELECT name, named, uses FROM shared").fetchall()
    finally:
        db.close()
    uses = Counter(
        named[at:at + 32] for named in (*(row[2] for row in entries), *(row[1] for row in shared))
        for at in range(0, len(named), 32)
    )
    assert uses == {name: count for name, _, count in shared}, "each value is named, and counted once for each"
    groups: dict[str, set[str]] = {}
    for family, key, _ in entries:
        groups.setdefault(family, set()).add(key)
    return {family: frozenset(keys) for family, keys in groups.items()}
