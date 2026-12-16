"""Run project commands in a backend of the test's own, in this process, as the command route runs them."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from io import StringIO
from pathlib import Path

from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from starlette.datastructures import State

    from feedbax.host import HostClient
    from feedbax.web.services.remote_runs import RemoteRunsOwner


@contextmanager
def backend(
    projects: Path, *, host: HostClient | None = None, settings: Path | None = None,
    remote_runs: RemoteRunsOwner | None = None,
) -> Iterator[State]:
    """The state of a backend whose projects folder is ``projects``; without ``host``, a Host that never answers. It
    reads its home's settings from the file ``settings``, or has none, and reaches machines through ``remote_runs``, or
    none."""
    from fastapi.testclient import TestClient

    from feedbax.desktop.preferences import register_preferences
    from feedbax.host import HostClient
    from feedbax.web.app import create_app

    host = host if host is not None else HostClient(projects / ".absent-host", interpreter=None)
    app = create_app(projects_dir=projects, automatic_run="off", host=host, remote_runs=remote_runs)
    if settings is not None:
        register_preferences(app, settings)
    with TestClient(app) as client:
        yield client.app.state


@pytest.fixture
def backend_at() -> Iterator[Callable[..., State]]:
    """Open `backend`s that stay open until the test ends."""
    with ExitStack() as stack:
        yield lambda projects, **options: stack.enter_context(backend(projects, **options))


def command(state: State, *argv: str | Path, cwd: Path | None = None) -> tuple[int, str, str]:
    """The exit code, stdout and stderr of ``feedbax <argv>`` run in the backend ``state`` from ``cwd``."""
    from feedbax.bin.project_commands import client_environment, run_project_command

    stdout, stderr = StringIO(), StringIO()
    code = run_project_command(
        state, [str(each) for each in argv], cwd=cwd if cwd is not None else Path.cwd(),
        environment=client_environment(), stdout=stdout, stderr=stderr,
    )
    return code, stdout.getvalue(), stderr.getvalue()


def command_on(host: HostClient, projects: Path, *argv: str | Path, cwd: Path | None = None) -> tuple[int, str, str]:
    """`command` in a backend of its own whose projects folder is ``projects``, on its own client of ``host``'s Host,
    which the backend closes when it ends."""
    from feedbax.host import HostClient

    with backend(projects, host=HostClient(host.root, interpreter=None)) as state:
        return command(state, *argv, cwd=cwd)
