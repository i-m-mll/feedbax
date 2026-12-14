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


@contextmanager
def backend(projects: Path, *, host: HostClient | None = None) -> Iterator[State]:
    """The state of a backend whose projects folder is ``projects``; without ``host``, a Host that never answers."""
    from fastapi.testclient import TestClient

    from feedbax.host import HostClient
    from feedbax.web.app import create_app

    host = host if host is not None else HostClient(projects / ".absent-host", interpreter=None)
    with TestClient(create_app(projects_dir=projects, automatic_run="off", host=host)) as client:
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


def local_command(*argv: str | Path) -> tuple[int, str, str]:
    """The exit code, stdout and stderr of ``feedbax <argv>`` for a command a client runs in its own process."""
    from feedbax.bin.project_commands import PROJECT_COMMANDS, CommandOutput, _module, _parse, answered

    name, *rest = (str(each) for each in argv)
    command = PROJECT_COMMANDS[name]
    assert not command.backend, f"feedbax {name} runs in the project's backend; use `command`"
    stdout, stderr = StringIO(), StringIO()
    args = _parse(name, rest, stdout=stdout, stderr=stderr)
    if isinstance(args, int):
        return args, stdout.getvalue(), stderr.getvalue()
    output = CommandOutput(name, json=args.json, stdout=stdout, stderr=stderr)
    code = answered(output, lambda: getattr(_module(command), command.execute)(args, output))
    return code, stdout.getvalue(), stderr.getvalue()
