"""Feedbax's SQL runs on the oldest SQLite a venue has: 3.37.2, Ubuntu 22.04's system library, which RunPod images use.

SQLite cannot be told to refuse syntax newer than a given version, and the Mac's is newer, so this scans the package's
SQL literals for syntax that 3.37 lacks. The `->>` JSON operator (3.38) passed every local test and failed every
remote admit with `near ">>": syntax error`; write `json_extract` instead.
"""

import ast
import re
from pathlib import Path

import feedbax

NEWER_THAN_FLOOR = {
    "JSON operator -> or ->> (3.38)": re.compile(r"\w\s*->>?\s*['\"\d$?(]"),
    "unixepoch() (3.38)": re.compile(r"\bunixepoch\s*\(", re.IGNORECASE),
    "RIGHT or FULL JOIN (3.39)": re.compile(r"\b(?:RIGHT|FULL)\s+(?:OUTER\s+)?JOIN\b"),
    "IS [NOT] DISTINCT FROM (3.39)": re.compile(r"\bIS\s+(?:NOT\s+)?DISTINCT\s+FROM\b"),
    "jsonb functions (3.45)": re.compile(r"\bjsonb\w*\s*\(", re.IGNORECASE),
}
SQL = re.compile(r"\b(?:SELECT|INSERT|UPDATE|DELETE|CREATE)\b")


def test_sql_needs_no_sqlite_newer_than_the_venue_floor():
    root = Path(feedbax.__file__).parent
    found = []
    for path in sorted(root.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(), str(path))):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and SQL.search(node.value):
                found.extend(
                    f"{path.relative_to(root.parent)}:{node.lineno}: {feature}"
                    for feature, pattern in NEWER_THAN_FLOOR.items()
                    if pattern.search(node.value)
                )
    assert not found, "\n".join(found)
