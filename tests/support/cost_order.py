"""Run a session's costliest tests first, as `--cost-order` says, so that no worker is left holding long tests at the end.

`scripts.full_suite` and the develop run load it with `-p` for the in-process group, with a JSON object of each test
id and its processor seconds from the cost record (`scripts.test_costs`). xdist's `loadgroup` hands each worker the next
unit of the collection when its queue runs short, a unit being a test, or all the tests of an `xdist_group`. Units
costing more than `ORDER_SECONDS` come first, costliest first; the rest keep their collection order, so a module's
cheap tests stay together. A test absent from the record costs nothing.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
from pathlib import Path

import pytest

from scripts.test_costs import ORDER_SECONDS


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--cost-order", type=Path, help="A JSON object of each test id and its cost, to run the costliest first.")


def costliest_first(tests: Sequence[tuple[str, str | None]], costs: Mapping[str, float]) -> list[int]:
    """The indices of `tests`, each a test id and its group (None for a test in no group), in the order to run them."""
    units: dict[str, list[int]] = {}
    for index, (nodeid, group) in enumerate(tests):
        units.setdefault(nodeid if group is None else group, []).append(index)
    cost = {name: sum(costs.get(tests[index][0], 0.0) for index in indices) for name, indices in units.items()}
    costly = sorted((name for name in units if cost[name] > ORDER_SECONDS), key=lambda name: -cost[name])
    rest = (name for name in units if cost[name] <= ORDER_SECONDS)
    return [index for name in (*costly, *rest) for index in units[name]]


def group_of(item: pytest.Item) -> str | None:
    """The group xdist's `loadgroup` puts `item` in: the names of its `xdist_group` marks, sorted and joined."""
    names = {
        str(mark.args[0] if mark.args else mark.kwargs.get("name", "default")) for mark in item.iter_markers("xdist_group")
    }
    return "_".join(sorted(names)) or None


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    costs = json.loads(config.getoption("cost_order").read_text(encoding="utf-8"))
    groups = [group_of(item) for item in items]
    plain = [item.nodeid.removesuffix(f"@{group}") if group else item.nodeid for item, group in zip(items, groups)]
    items[:] = [items[index] for index in costliest_first(list(zip(plain, groups)), costs)]
