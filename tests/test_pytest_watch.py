"""The watcher ends a pytest that has stopped, names what was running, and leaves one that works alone."""

from __future__ import annotations

import os
from pathlib import Path
import sys

import pytest

from scripts.pytest_watch import Limits, Result, run

pytestmark = pytest.mark.real_process("A pytest that has stopped must really be ended, and its threads' stacks taken.")

SHORT = Limits(exit=1, no_workers=1, idle=4, idle_cpu=0.5, poll=0.2)


def watch(folder: Path, files: dict[str, str], *args: str, limits: Limits = SHORT) -> tuple[Result, str]:
    folder.mkdir()
    for name, text in ({"pytest.ini": "[pytest]\n"} | files).items():
        (folder / name).write_text(text, encoding="utf-8")
    log = folder / "log"
    with log.open("a", encoding="utf-8") as output:
        result = run(
            [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", *args], cwd=folder,
            env={**os.environ, "TMPDIR": str(folder)}, output=output, limits=limits,
        )
    return result, log.read_text(encoding="utf-8")


def test_a_run_whose_tests_left_a_thread_keeps_its_results_and_is_said_not_to_exit(tmp_path: Path) -> None:
    result, log = watch(tmp_path / "run", {"test_thread.py": """import threading


def left_behind():
    threading.Event().wait()


def test_leaves_a_thread():
    threading.Thread(target=left_behind).start()


def test_fails():
    assert False
"""}, "-n", "0")
    assert (result.returncode, result.failed, result.did_not_finish) == (1, {"test_thread.py::test_fails"}, {})
    assert result.stuck_exit is not None and "left_behind" in result.stuck_exit.stacks
    assert "did not exit" in log


def test_a_controller_left_without_workers_is_ended_and_its_running_tests_are_named(tmp_path: Path) -> None:
    result, _ = watch(tmp_path / "run", {
        "conftest.py": """import threading


def pytest_testnodedown(node, error):
    threading.Event().wait()
""",
        "test_kill.py": """import os
import signal


def test_kills_its_worker():
    os.kill(os.getpid(), signal.SIGKILL)
""",
    }, "-n", "1")
    assert result.returncode == 1 and set(result.did_not_finish) == {"test_kill.py::test_kills_its_worker"}
    assert "no worker process" in result.endings[0].reason


def test_a_deadlocked_test_is_named_with_its_stack_and_the_tests_after_it_still_run(tmp_path: Path) -> None:
    result, log = watch(tmp_path / "run", {"test_lock.py": """import pathlib
import threading


def wait_for_nobody():
    threading.Lock().acquire() and threading.Event().wait()


def test_before():
    assert True


def test_stuck():
    wait_for_nobody()


def test_after():
    pathlib.Path("after").touch()
    assert False
"""}, "-n", "2", "--dist=loadfile")
    assert result.returncode == 1 and result.failed == {"test_lock.py::test_after"}
    assert set(result.did_not_finish) == {"test_lock.py::test_stuck"}
    assert "wait_for_nobody" in result.did_not_finish["test_lock.py::test_stuck"]
    assert (tmp_path / "run" / "after").exists() and result.stuck_exit is None
    assert "did not finish" in log and "had not started: 1, running them now" in log


@pytest.mark.parametrize("where", ["itself", "child"])
def test_a_test_that_computes_past_the_idle_window_is_not_ended(tmp_path: Path, where: str) -> None:
    compute = "import time\nend = time.monotonic() + 6\nwhile time.monotonic() < end: pass\n"
    body = f"exec({compute!r})" if where == "itself" else f"subprocess.run([sys.executable, '-c', {compute!r}], check=True)"
    result, _ = watch(
        tmp_path / "run", {"test_slow.py": f"import subprocess\nimport sys\n\n\ndef test_slow():\n    {body}\n"}, "-n", "0",
    )
    assert (result.returncode, result.endings) == (0, [])


def test_tests_left_after_the_last_round_leave_the_run_unfinished(tmp_path: Path) -> None:
    stuck = "".join(f"def test_{n}():\n    threading.Event().wait()\n\n\n" for n in range(3))
    result, _ = watch(
        tmp_path / "run", {"test_stuck.py": f"import threading\n\n\n{stuck}"}, "-n", "0",
        limits=Limits(idle=2, idle_cpu=0.5, poll=0.2, rounds=2),
    )
    assert not result.finished and len(result.did_not_finish) == 2
