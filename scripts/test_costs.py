"""What each in-process test cost when the develop run last ran the group whole, and the quick tier read from it.

The develop run writes the record from the profile of a whole in-process run (`from_profile`). A test's cost is the
processor seconds of its setup, call and teardown, its own and those of the processes it started. `make test` leaves
out the tests whose recorded cost exceeds `QUICK_SECONDS` (`left_out`), except count tests and the tests it is told to
keep; a test absent from the record is quick.

The record, `RECORD`, is JSON:

- `schema`, `head` (the commit the costs were measured on), `recorded_at`, `load` (the 1-minute load average at
  the start and end of the run), `quick_seconds` (the limit the totals were computed with);
- `tests`: each test id and its cost;
- `count`: the ids of the tests marked `count`;
- `totals`: for each tier (`quick`, `count`, `rest`) its `tests`, `cpu_seconds` and `seconds`, the sum of its tests'
  wall times in that run;
- `crossed`: `since`, the head of the record this one replaced, `merges`, the subjects of the merges between the two
  heads, and the tests whose cost crossed the limit between them, `out` of the quick tier and `in` to it.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
import json
import os
from pathlib import Path
from typing import Any, Literal

QUICK_SECONDS = 0.7
"""The most processor seconds a quick test cost in the last record; chosen from the whole in-process profile of develop c1dd55bf77 on 16 December 2026."""
ORDER_SECONDS = 2.0
"""The most processor seconds a test, or an `xdist_group` of tests, costs and still keeps its collection order; chosen from the whole in-process profile of develop c1dd55bf77 on 16 December 2026: with it, `loadgroup` over 7 or 12 workers modelled on that profile leaves under 1% of the tests' seconds idle."""
SCHEMA = "feedbax.test-costs/1"
COUNT_MARK = "count"
RECORD = Path.home() / ".cache" / "feedbax-develop-run" / "test-costs.json"
"""In the develop run's state folder, which `scripts.develop_run.STATE` names."""

Tier = Literal["quick", "count", "rest"]
TIERS: tuple[Tier, ...] = ("quick", "count", "rest")


def tier(cost: float, *, count: bool) -> Tier:
    return "count" if count else "quick" if cost <= QUICK_SECONDS else "rest"


def from_profile(
    profile: dict[str, Any], *, head: str, previous: dict[str, Any] | None, merges: Sequence[str]
) -> dict[str, Any]:
    """The record of a whole in-process run's profile (`scripts.pytest_suite_profile`), measured on `head`, which
    replaces `previous`, with `merges` the merges between their heads."""
    rows = {
        name: row for name, row in profile["tests"].items()
        if name != "external" and not row.get("real_process") and "cpu_seconds" in row
    }
    tests = {name: round(row["cpu_seconds"], 3) for name, row in rows.items()}
    count = sorted(name for name, row in rows.items() if row.get("count"))
    counted = set(count)
    totals = {name: {"tests": 0, "cpu_seconds": 0.0, "seconds": 0.0} for name in TIERS}
    for name, row in rows.items():
        total = totals[tier(row["cpu_seconds"], count=name in counted)]
        total["tests"] += 1
        total["cpu_seconds"] += row["cpu_seconds"]
        total["seconds"] += row["seconds"]
    for total in totals.values():
        total["cpu_seconds"], total["seconds"] = round(total["cpu_seconds"], 1), round(total["seconds"], 1)
    crossed = None
    if previous is not None:
        before = previous["tests"]
        common = sorted(name for name in tests.keys() & before.keys() if name not in counted)
        crossed = {
            "since": previous["head"],
            "merges": list(merges),
            "out": [name for name in common if before[name] <= QUICK_SECONDS < tests[name]],
            "in": [name for name in common if tests[name] <= QUICK_SECONDS < before[name]],
        }
    return {
        "schema": SCHEMA,
        "head": head,
        "recorded_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "load": [profile["host_load_started"][0], profile["host_load_finished"][0]],
        "quick_seconds": QUICK_SECONDS,
        "tests": dict(sorted(tests.items())),
        "count": count,
        "totals": totals,
        "crossed": crossed,
    }


def read(path: Path) -> dict[str, Any] | None:
    """The record at `path`, or None when there is none. A file of another schema is refused."""
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    if record.get("schema") != SCHEMA:
        raise ValueError(f"{path} is not a {SCHEMA} record")
    return record


def write(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    temporary.replace(path)


def kept(test: str, keep: Sequence[str]) -> bool:
    """Whether `test` is one of `keep`, a list of test files and test ids, or a parametrization of one."""
    return any(test == name or test.startswith((f"{name}::", f"{name}[")) for name in keep)


def left_out(record: dict[str, Any], keep: Sequence[str]) -> list[str]:
    """The tests the quick tier leaves out: those that cost more than `QUICK_SECONDS`, other than count tests and
    those in `keep`."""
    count = set(record["count"])
    return sorted(
        test for test, cost in record["tests"].items()
        if cost > QUICK_SECONDS and test not in count and not kept(test, keep)
    )
