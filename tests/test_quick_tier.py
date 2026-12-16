"""The quick tier `make test` runs, read from the develop run's cost record, and the tests `make test FAILED=1` reruns."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

from scripts import full_suite, test_costs
from tests.support.git_fixtures import git_repository
from tests.support.hang import HANG_SECONDS

LIMIT = test_costs.QUICK_SECONDS
TESTS = """import pytest

def test_cheap(): pass
def test_costly(): pass
@pytest.mark.count
def test_costly_count(): pass
def test_new(): pass
def test_changed(): pass
def test_changed_param_costly(): pass
@pytest.mark.parametrize("value", [1, 2])
def test_param(value): pass
"""


def profile(costs: dict[str, float], count: set[str] = frozenset()) -> dict:
    return {
        "host_load_started": [1.0, 1.0, 1.0],
        "host_load_finished": [2.0, 2.0, 2.0],
        "tests": {
            name: {"cpu_seconds": cost, "seconds": cost, **({"count": True} if name in count else {})}
            for name, cost in costs.items()
        },
    }


def pytest_in(folder: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:xdist", *args],
        cwd=folder,
        env={**os.environ, "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1", "PYTEST_ADDOPTS": ""},
        capture_output=True,
        text=True,
        timeout=HANG_SECONDS,
        check=False,
    )


def test_the_quick_tier_leaves_out_a_costly_test_unless_it_counts_is_new_or_changed(tmp_path: Path) -> None:
    """Caught: a costly count test, a test absent from the record, or a test the branch changed, left out of
    `make test`; or a costly test run in it."""
    (tmp_path / "pytest.ini").write_text("[pytest]\naddopts = --strict-markers\nmarkers =\n    count\n")
    (tmp_path / "test_tier.py").write_text(TESTS)
    base = git_repository(tmp_path)
    costly = 10 * LIMIT
    record = test_costs.from_profile(
        profile({
            "test_tier.py::test_cheap": LIMIT,
            "test_tier.py::test_costly": costly,
            "test_tier.py::test_costly_count": costly,
            "test_tier.py::test_changed": costly,
            "test_tier.py::test_changed_param_costly": costly,
            "test_tier.py::test_param[1]": costly,
            "test_tier.py::test_param[2]": costly,
        }),
        head="abc", previous=None, merges=[],
    )
    path = tmp_path / "costs.json"
    test_costs.write(path, record)
    selection = {"python": {"scope": "all", "tests": [], "reason": "", "changed": [
        "test_tier.py::test_changed", "test_tier.py::test_param",
    ]}}
    leave_out = tmp_path / "lease" / "leave-out.json"
    leave_out.parent.mkdir()
    leave_out.write_text(json.dumps(full_suite.quick_tier(selection, path, tmp_path, base)))

    result = pytest_in(tmp_path, "-p", "tests.support.quick_tier", f"--leave-out={leave_out}", "--collect-only", "-q")

    assert result.returncode == 0, result.stdout + result.stderr
    selected = {line.split("::", 1)[1] for line in result.stdout.splitlines() if line.startswith("test_tier.py::")}
    assert selected == {
        "test_cheap", "test_costly_count", "test_new", "test_changed", "test_param[1]", "test_param[2]",
    }


def test_without_a_record_or_beyond_the_whole_group_nothing_is_left_out(tmp_path: Path) -> None:
    """Caught: `make test` with no cost record, or a run of named or changed test files, leaving out costly tests."""
    path = tmp_path / "costs.json"
    base = git_repository(tmp_path, {"README": ""})
    every = {"python": {"scope": "all", "tests": [], "reason": "", "changed": []}}
    named = {"python": {"scope": "selected", "tests": ["tests/test_x.py"], "reason": "", "changed": ["tests/test_x.py"]}}
    assert full_suite.quick_tier(every, path, tmp_path, base) is None

    test_costs.write(path, test_costs.from_profile(profile({"tests/test_x.py::test_x": 10 * LIMIT}), head="abc", previous=None, merges=[]))
    assert full_suite.quick_tier(every, path, tmp_path, base) == ["tests/test_x.py::test_x"]
    assert full_suite.quick_tier(named, path, tmp_path, base) is None
    assert full_suite.quick_tier(None, path, tmp_path, base) is None


def test_a_record_names_the_tests_that_crossed_the_limit_and_the_merges_between() -> None:
    """Caught: a crossing reported in the wrong direction, a count test reported as crossing, or wrong totals."""
    cheap, costly = LIMIT / 2, 2 * LIMIT
    before = test_costs.from_profile(
        profile({"a": cheap, "b": costly, "c": cheap, "d": cheap}, count={"d"}), head="one", previous=None, merges=[]
    )
    after = test_costs.from_profile(
        profile({"a": costly, "b": cheap, "c": cheap, "d": costly, "e": costly}, count={"d"}),
        head="two", previous=before, merges=["Merge feature/x: X"],
    )
    assert after["crossed"] == {"since": "one", "merges": ["Merge feature/x: X"], "out": ["a"], "in": ["b"]}
    assert {tier: total["tests"] for tier, total in after["totals"].items()} == {"quick": 2, "count": 1, "rest": 2}
    assert after["totals"]["rest"]["cpu_seconds"] == round(2 * costly, 1)


def test_failed_reruns_the_tests_pytest_last_saw_fail_whose_files_remain(tmp_path: Path) -> None:
    """Caught: `make test FAILED=1` reading another cache than pytest writes, or naming a test of a deleted file."""
    (tmp_path / "pytest.ini").write_text("[pytest]\n")
    (tmp_path / "test_a.py").write_text("def test_pass(): pass\ndef test_fail(): assert False\n")
    (tmp_path / "test_gone.py").write_text("def test_fail(): assert False\n")
    assert pytest_in(tmp_path).returncode == 1
    (tmp_path / "test_gone.py").unlink()

    assert full_suite.last_failed(tmp_path) == ["test_a.py::test_fail"]
