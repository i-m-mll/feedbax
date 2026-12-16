import os
from pathlib import Path
import subprocess
import sys

import pytest

from tests.support.hang import HANG_SECONDS

_CONFTEST = r"""
import atexit
import os
from pathlib import Path

_MARKS = Path(os.environ["EXIT_MARKS"])
_PROCESS = os.environ.get("PYTEST_XDIST_WORKER", "controller")
atexit.register(lambda: (_MARKS / f"atexit-{_PROCESS}").touch())


def pytest_unconfigure(config):
    (_MARKS / f"unconfigure-{_PROCESS}").touch()
"""

_TESTS = r"""
import os

def test_fails_on_one_worker(tmp_path):
    (tmp_path / "kept").touch()
    assert os.environ["PYTEST_XDIST_WORKER"] != "gw1"
"""


@pytest.mark.real_process("A real nested pytest worker must end once it has reported.")
def test_a_worker_ends_once_it_has_reported(tmp_path):
    """Workers run no teardown after their session, and only a worker with a failure keeps its temporary tree."""
    repo = Path(__file__).resolve().parents[1]
    corpus, marks, basetemp = tmp_path / "corpus", tmp_path / "marks", tmp_path / "basetemp"
    corpus.mkdir()
    marks.mkdir()
    (corpus / "conftest.py").write_text(_CONFTEST)
    (corpus / "test_one.py").write_text(_TESTS)
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("PYTEST_", "FEEDBAX_"))
    }
    env.update(PYTHONPATH=str(repo), EXIT_MARKS=str(marks), PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-p",
            "xdist.plugin",
            "-p",
            "tests.support.worker_exit",
            "-n",
            "2",
            "--dist=each",
            "-q",
            "-o",
            "addopts=",
            "-p",
            "no:cacheprovider",
            "--basetemp",
            str(basetemp),
        ],
        cwd=corpus,
        env=env,
        capture_output=True,
        text=True,
        timeout=HANG_SECONDS,
        check=False,
    )

    assert result.returncode == 1, result.stdout + result.stderr
    assert "1 failed, 1 passed" in result.stdout, result.stdout + result.stderr
    assert {path.name for path in marks.iterdir()} == {
        "unconfigure-controller",
        "atexit-controller",
    }
    assert not (basetemp / "popen-gw0").exists()
    assert [path.name for path in (basetemp / "popen-gw1").rglob("kept")] == ["kept"]
