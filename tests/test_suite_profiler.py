"""Exercise diagnostic aggregation against real, tiny serial and xdist sessions."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
from tests.support.hang import HANG_SECONDS


@pytest.mark.real_process("The profiler must report a real nested pytest session's phases, fixtures and workers.")
@pytest.mark.parametrize("workers", ["0", "2"])
def test_profiler_reports_phases_fixtures_and_group_occupancy(tmp_path, workers):
    root = Path(__file__).resolve().parents[1]
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "test_sample.py").write_text("""import pytest
pytestmark = pytest.mark.xdist_group("shared_fixture")
@pytest.fixture(scope="module")
def shared():
    return object()
def test_pass(shared):
    assert shared is not None
def test_fail(shared):
    assert False
@pytest.mark.real_process("starts nothing")
def test_skip():
    pytest.skip("intentional")
""")
    config = tmp_path / "pytest.ini"
    config.write_text("[pytest]\nmarkers =\n    xdist_group(name)\n    real_process(sentence)\n")
    output = tmp_path / "profile.json"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            str(tests),
            "-c",
            str(config),
            "-n",
            workers,
            "--dist=loadgroup",
            "-p",
            "scripts.pytest_suite_profile",
            "-q",
        ],
        cwd=root,
        env={**os.environ, "FEEDBAX_SUITE_PROFILE_RAW": str(output)},
        capture_output=True,
        text=True,
        timeout=HANG_SECONDS,
        check=False,
    )
    assert result.returncode == 1, result.stdout + result.stderr
    text = output.read_text()
    assert str(tmp_path) not in text
    data = json.loads(text)
    assert data["exitstatus"] == 1
    assert data["collected"] == 3
    assert data["worker_count"] == int(workers)
    assert data["active_worker_count"] == 1
    assert data["fixtures"]["module:shared"]["count"] == 1
    (row,) = data["files"].values()
    assert row["outcomes"] == {"passed": 1, "failed": 1, "skipped": 1}
    assert set(row["phases"]) == {"setup", "call", "teardown"}
    assert len(row["workers"]) == 1
    assert [name.split("@", 1)[0] for name, test in data["tests"].items() if test.get("real_process")] == [
        "tests/test_sample.py::test_skip"
    ]


@pytest.mark.real_process("The profiler must keep a crash of a real nested pytest worker.")
def test_profiler_retains_worker_crash_without_worker_output(tmp_path):
    root = Path(__file__).resolve().parents[1]
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "test_crash.py").write_text("def test_crash():\n    import os\n    os._exit(3)\n")
    config = tmp_path / "pytest.ini"
    config.write_text("[pytest]\n")
    output = tmp_path / "profile.json"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            str(tests),
            "-c",
            str(config),
            "-n",
            "1",
            "--max-worker-restart=0",
            "-p",
            "scripts.pytest_suite_profile",
            "-q",
        ],
        cwd=root,
        env={**os.environ, "FEEDBAX_SUITE_PROFILE_RAW": str(output)},
        capture_output=True,
        text=True,
        timeout=HANG_SECONDS,
        check=False,
    )
    assert result.returncode == 1, result.stdout + result.stderr
    data = json.loads(output.read_text())
    assert data["exitstatus"] == 1
    assert data["worker_errors"] == 1
    assert data["worker_count"] == 1
    assert "AttributeError" not in result.stdout + result.stderr


@pytest.mark.real_process("The profiler must count the CPU of real processes started by a nested pytest session.")
@pytest.mark.parametrize("workers", ["0", "1"])
def test_profiler_counts_cpu_of_processes_that_leave_the_pytest_tree_or_drop_its_tag(tmp_path, workers):
    root = Path(__file__).resolve().parents[1]
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "test_detached.py").write_text("""import os, subprocess, sys
BURN = "import time, sys\\nwhile time.process_time() < 1.0: pass\\nopen(sys.argv[1], 'w').close()\\nsys.stdin.read()"
LAUNCH = "import subprocess, sys\\nsubprocess.Popen([sys.executable, '-c', sys.argv[1], sys.argv[2]], start_new_session=True)"
RELEASE = []
def test_detached(tmp_path):
    # The burner lives until this process exits and closes its stdin,
    # so all of its CPU is in the profiler's sample at the test's end.
    done = tmp_path / "done"
    os.mkfifo(done)
    read, write = os.pipe()
    subprocess.run([sys.executable, "-c", LAUNCH, BURN, str(done)], stdin=read, check=True)
    os.close(read)
    RELEASE.append(write)
    done.read_bytes()
def test_untagged(tmp_path):
    env = {key: value for key, value in os.environ.items() if not key.startswith("FEEDBAX_")}
    done = tmp_path / "done"
    os.mkfifo(done)
    read, write = os.pipe()
    subprocess.Popen([sys.executable, "-c", BURN, str(done)], env=env, stdin=read)
    os.close(read)
    RELEASE.append(write)
    done.read_bytes()
def test_idle():
    pass
""")
    config = tmp_path / "pytest.ini"
    config.write_text("[pytest]\n")
    output = tmp_path / "profile.json"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            str(tests),
            "-c",
            str(config),
            "-n",
            workers,
            "-p",
            "scripts.pytest_suite_profile",
            "-q",
        ],
        cwd=root,
        env={**os.environ, "FEEDBAX_SUITE_PROFILE_RAW": str(output)},
        capture_output=True,
        text=True,
        timeout=HANG_SECONDS,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    data = json.loads(output.read_text())
    detached = data["tests"]["tests/test_detached.py::test_detached"]
    idle = data["tests"]["tests/test_detached.py::test_idle"]
    untagged = data["tests"]["tests/test_detached.py::test_untagged"]
    assert 0.9 < detached["spawned_cpu_seconds"] < 2.0
    assert 0.9 < untagged["spawned_cpu_seconds"] < 2.0
    for test in (detached, untagged):
        roles = test["spawned_by_role"]
        burner = roles[f"{Path(sys.executable).name} -c"]
        assert burner["cpu_seconds"] > 0.9 and burner["processes"] >= 1 and burner["runtime"]
        assert sum(row["cpu_seconds"] for row in roles.values()) == pytest.approx(test["spawned_cpu_seconds"])
    assert idle["cpu_seconds"] < 0.5
    assert data["cpu"]["cpu_seconds"] > detached["cpu_seconds"]


@pytest.mark.real_process("The profiler must count a real spawned process's memory against its nested pytest worker.")
@pytest.mark.parametrize(("workers", "worker"), [("0", "main"), ("1", "gw0")])
def test_profiler_counts_memory_of_a_spawned_process_against_its_worker(tmp_path, workers, worker):
    root = Path(__file__).resolve().parents[1]
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "test_resident.py").write_text("""import os, subprocess, sys
HOLD = "import os, sys\\nheld = os.urandom(200 * 2**20)\\nopen(sys.argv[1], 'w').close()\\nsys.stdin.read()"
LAUNCH = "import subprocess, sys\\nsubprocess.Popen([sys.executable, '-c', sys.argv[1], sys.argv[2]], start_new_session=True)"
RELEASE = []
def test_resident(tmp_path):
    # The holder keeps its memory until this process exits and closes its stdin,
    # so it is alive when the profiler samples at the test's end.
    ready = tmp_path / "ready"
    os.mkfifo(ready)
    read, write = os.pipe()
    subprocess.run([sys.executable, "-c", LAUNCH, HOLD, str(ready)], stdin=read, check=True)
    os.close(read)
    RELEASE.append(write)
    ready.read_bytes()
""")
    config = tmp_path / "pytest.ini"
    config.write_text("[pytest]\n")
    output = tmp_path / "profile.json"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            str(tests),
            "-c",
            str(config),
            "-n",
            workers,
            "-p",
            "scripts.pytest_suite_profile",
            "-q",
        ],
        cwd=root,
        env={**os.environ, "FEEDBAX_SUITE_PROFILE_RAW": str(output)},
        capture_output=True,
        text=True,
        timeout=HANG_SECONDS,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    memory = json.loads(output.read_text())["memory"]
    assert set(memory["worker_peak_memory_bytes"]) == {worker}
    assert memory["worker_peak_memory_bytes"][worker] > 200 * 2**20
    assert memory["session_peak_memory_bytes"] >= memory["worker_peak_memory_bytes"][worker]


def test_waiting_ratio_counts_in_process_tests_only():
    from scripts.suite_record import MAX_WAITING_RATIO, waiting_ratio

    profile = {
        "tests": {
            "a": {"seconds": 3.0, "cpu_seconds": 1.0},
            "b": {"seconds": 1.0, "cpu_seconds": 1.0},
            "host": {"seconds": 50.0, "cpu_seconds": 1.0, "real_process": True},
        }
    }
    assert waiting_ratio(profile) == 2.0
    assert waiting_ratio(profile) > MAX_WAITING_RATIO
    assert waiting_ratio({"tests": {"host": {"seconds": 5.0, "cpu_seconds": 1.0, "real_process": True}}}) is None


@pytest.mark.parametrize(("argv", "role"), [
    (["/usr/bin/git", "commit", "-q", "-m", "fixture"], "git"),
    (["/bin/sh", "-c", "python -m pytest"], "sh"),
    ([sys.executable, "-m", "pytest", "-q"], "pytest"),
    ([sys.executable, "-c", "pass"], f"{Path(sys.executable).name} -c"),
    ([sys.executable, "scripts/full_suite.py"], "full_suite.py"),
])
def test_a_process_role_reads_module_and_code_only_of_a_python_interpreter(argv, role):
    """Caught: `git commit -m <message>` counted as a Python module named by its message."""
    from scripts.pytest_suite_profile import process_role

    assert process_role(argv) == role
