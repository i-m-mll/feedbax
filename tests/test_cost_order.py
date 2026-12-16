"""The in-process tests run costliest first: an `xdist_group` as one unit, the cheap tests in collection order."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

from scripts.test_costs import ORDER_SECONDS
from tests.support.cost_order import costliest_first
from tests.support.hang import HANG_SECONDS

COSTLY = 10 * ORDER_SECONDS


def test_costly_units_come_first_costliest_first_and_the_rest_keep_their_order() -> None:
    """Caught: a group split by the order, a costly test left to the end, or cheap tests of one module scattered."""
    tests = [
        ("a::cheap_1", None),
        ("a::costly", None),
        ("a::cheap_2", None),
        ("b::in_group_1", "shared"),
        ("a::costlier", None),
        ("b::in_group_2", "shared"),
        ("b::cheap_in_group", "light"),
    ]
    costs = {
        "a::cheap_1": 0.1, "a::costly": COSTLY, "a::costlier": 2 * COSTLY,
        "b::in_group_1": 0.6 * COSTLY, "b::in_group_2": 0.6 * COSTLY, "b::cheap_in_group": 0.1,
    }
    ordered = [tests[index][0] for index in costliest_first(tests, costs)]
    assert ordered == [
        "a::costlier", "b::in_group_1", "b::in_group_2", "a::costly", "a::cheap_1", "a::cheap_2", "b::cheap_in_group",
    ]


def test_the_plugin_orders_a_sessions_collection_by_the_costs_it_is_given(tmp_path: Path) -> None:
    """Caught: the options of `scripts.full_suite.cost_order_arguments` not reaching the collection."""
    (tmp_path / "pytest.ini").write_text("[pytest]\naddopts = --strict-markers\nmarkers =\n    xdist_group(name)\n")
    (tmp_path / "test_order.py").write_text(
        "import pytest\n\ndef test_cheap(): pass\n"
        "@pytest.mark.xdist_group('g')\ndef test_in_group_1(): pass\n"
        "@pytest.mark.xdist_group('g')\ndef test_in_group_2(): pass\n"
        "def test_costly(): pass\n"
    )
    costs = tmp_path / "costs.json"
    costs.write_text(
        f'{{"test_order.py::test_costly": {3 * COSTLY}, "test_order.py::test_in_group_1": {COSTLY},'
        f' "test_order.py::test_in_group_2": {COSTLY}}}'
    )
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:xdist", "-p", "tests.support.cost_order", f"--cost-order={costs}",
         "--collect-only", "-q"],
        cwd=tmp_path, env={**os.environ, "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1", "PYTEST_ADDOPTS": ""},
        capture_output=True, text=True, timeout=HANG_SECONDS, check=False,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert done.stdout.split()[:4] == [
        "test_order.py::test_costly", "test_order.py::test_in_group_1", "test_order.py::test_in_group_2",
        "test_order.py::test_cheap",
    ]
