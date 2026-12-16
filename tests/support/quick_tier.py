"""Leave out of a session the tests listed in `--leave-out`, a JSON list of test ids, except count tests.

`scripts.full_suite` loads it with `-p` for `make test`, with the list `scripts.test_costs.left_out` gives.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.test_costs import COUNT_MARK


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--leave-out", type=Path, help="A JSON list of the test ids to leave out, except count tests.")


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    names = set(json.loads(config.getoption("leave_out").read_text(encoding="utf-8")))
    out = [item for item in items if item.nodeid in names and item.get_closest_marker(COUNT_MARK) is None]
    if out:
        config.hook.pytest_deselected(items=out)
        left = set(out)
        items[:] = [item for item in items if item not in left]
