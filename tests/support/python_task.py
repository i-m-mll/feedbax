"""The Python task of `tests/support/plugins`, installed as a plugin for one test."""

from collections.abc import Iterator
import os
from pathlib import Path
import sys

import pytest

from feedbax.tasks.registry import PythonTaskRegistry
from tests.support.plugins.reaching_task import REACHING_TASK as REACHING_TASK
from tests.support.application_registry import application_registries

PLUGINS = Path(__file__).parent / "plugins"
"""A folder of installed distributions: the reaching task's package beside its metadata. The e2e Python processes
put it on their path too."""


@pytest.fixture
def reaching_python_task(monkeypatch) -> Iterator[PythonTaskRegistry]:
    """The Python tasks of this process and of the Hosts it starts, the reaching task among them, until the test ends.

    The shared Host was started before; a test that runs the task at a Host starts its own.
    """
    monkeypatch.syspath_prepend(str(PLUGINS))
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(filter(None, (str(PLUGINS), os.environ.get("PYTHONPATH")))))
    yield application_registries().python_tasks
    for name in [name for name in sys.modules if name == "reaching_task" or name.startswith("reaching_task.")]:
        del sys.modules[name]
