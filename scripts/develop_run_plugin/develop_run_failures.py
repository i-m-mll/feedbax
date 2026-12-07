"""Pytest plugin the develop run loads into a checkout of any commit, so it imports nothing from Feedbax.

`FEEDBAX_DEVELOP_RUN_REPORT` names the JSON file that receives the node IDs of failed tests and of files that
failed to collect. `FEEDBAX_DEVELOP_RUN_WANTED`, when set, names a JSON list of node IDs; every other collected
test is deselected, so a test that no longer exists is simply absent.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

_failed: set[str] = set()


def _is_worker(config: pytest.Config) -> bool:
    return hasattr(config, "workerinput")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    wanted_path = os.environ.get("FEEDBAX_DEVELOP_RUN_WANTED")
    if not wanted_path:
        return
    wanted = set(json.loads(Path(wanted_path).read_text(encoding="utf-8")))
    deselected = [item for item in items if item.nodeid not in wanted]
    if deselected:
        config.hook.pytest_deselected(items=deselected)
        items[:] = [item for item in items if item.nodeid in wanted]


def pytest_collectreport(report: pytest.CollectReport) -> None:
    if report.failed:
        _failed.add(report.nodeid)


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    if report.failed:
        _failed.add(report.nodeid)


def pytest_sessionfinish(session: pytest.Session) -> None:
    if _is_worker(session.config):
        return
    Path(os.environ["FEEDBAX_DEVELOP_RUN_REPORT"]).write_text(
        json.dumps(sorted(_failed)), encoding="utf-8"
    )
