"""The bytecode compile of installed packages starts once for the tests that share the session's store."""

from pathlib import Path
import shutil
import subprocess

import pytest

from feedbax.host.source import host_source
from feedbax.project_environment import StudioFeedbax, UvProject, project_environment
from tests.support.environment_project import REPO, environment_project

ENVIRONMENTS = 3


@pytest.mark.real_process(
    "A real uv sync of each new environment must find its installed packages' bytecode already compiled in the"
    " session's store, so that no sync of these environments starts a compile."
)
def test_environments_that_share_the_sessions_store_start_no_bytecode_compile(tmp_path, shared_bytecode_store, monkeypatch):
    """Caught: a test's environment compiling the installed packages again, which costs about 30 processor seconds
    for each test that opens one."""
    starts = []
    run = subprocess.run

    def counting(argv, *arguments, **options):
        if "--compile-bytecode" in argv:
            starts.append(argv)
        return run(argv, *arguments, **options)

    monkeypatch.setattr("feedbax.project_environment.subprocess.run", counting)
    uv = shutil.which("uv")
    for index in range(ENVIRONMENTS):
        folder = environment_project(tmp_path / f"repository-{index}")
        environment = project_environment(
            folder, uv=uv, feedbax=StudioFeedbax(host_source(), REPO), store=shared_bytecode_store,
        )
        assert isinstance(environment, UvProject), environment
    assert starts == []
    assert len(list((Path(shared_bytecode_store) / "installed").iterdir())) == 1
