from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tomllib

import pytest

from tests.support.git_fixtures import git_repository, isolate_git, run_fixture_git
from tests.support.hang import HANG_SECONDS


def load_full_suite_module():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "full_suite.py"
    spec = importlib.util.spec_from_file_location("feedbax_full_suite", script_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_affected_run_omits_unselected_tests_in_both_groups(tmp_path: Path) -> None:
    root = make_full_suite_repo(tmp_path / "repo")
    (root / "tests" / "test_placeholder.py").write_text(
        "import pytest\n\n"
        "def test_placeholder():\n    pass\n\n"
        "@pytest.mark.real_process\ndef test_named():\n    pass\n\n"
        "@pytest.mark.real_process\ndef test_unnamed():\n    assert False\n",
        encoding="utf-8",
    )
    (root / "tests" / "test_affected_sentinel.py").write_text(
        "def test_unrelated_failure():\n    assert False\n",
        encoding="utf-8",
    )
    scripts = root / "scripts"
    scripts.mkdir()
    (scripts / "affected_tests.py").write_text(
        'print(\'{"python": {"scope": "selected", "tests": ["tests/test_placeholder.py"], "reason": "", '
        '"changed": ["tests/test_placeholder.py::test_named"]}}\')\n',
        encoding="utf-8",
    )
    command = [
        sys.executable,
        str(Path(__file__).resolve().parents[1] / "scripts" / "full_suite.py"),
    ]
    environment = {
        **os.environ,
        "FEEDBAX_FULL_SUITE_DISABLE_XDIST": "1",
    }
    affected = subprocess.run(
        [*command, "--affected-base", "HEAD"],
        cwd=root,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
        timeout=HANG_SECONDS,
    )
    reference = subprocess.run(
        command,
        cwd=root,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
        timeout=HANG_SECONDS,
    )

    assert affected.returncode == 0, affected.stdout + affected.stderr
    assert affected.stdout.count("1 passed") == 2
    assert affected.stdout.count("Running:") == 2, "the timed group selects nothing and starts no pytest run"
    assert reference.returncode == 1
    assert "1 failed, 1 passed" in reference.stdout
    assert "1 failed, 1 passed" in reference.stdout.split("1 failed, 1 passed", 1)[1]


def make_full_suite_repo(repo: Path) -> Path:
    git_repository(repo, {
        "feedbax/__init__.py": "",
        "tests/test_placeholder.py": "def test_placeholder():\n    pass\n",
        "pyproject.toml": "[project]\nname = 'feedbax-test'\n",
        "uv.lock": "lock\n",
    })
    return repo


def test_profiles_and_affected_groups_select_their_categories(tmp_path: Path) -> None:
    """Exercise pytest's actual default/CLI marker precedence on a tiny corpus."""
    full_suite = load_full_suite_module()
    repo_root = Path(__file__).resolve().parents[1]
    options = tomllib.loads((repo_root / "pyproject.toml").read_text())["tool"]["pytest"][
        "ini_options"
    ]
    (tmp_path / "pytest.ini").write_text(
        "[pytest]\naddopts = "
        + options["addopts"]
        + "\nmarkers =\n"
        + "\n".join("    " + marker for marker in options["markers"])
        + "\n"
    )
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "test_categories.py").write_text("""import pytest

def test_core(): pass
@pytest.mark.real_process("A process starts.")
def test_real_process(): pass
@pytest.mark.distribution("A wheel is built.")
def test_distribution(): pass
@pytest.mark.optional_mjx
def test_mjx(): pass
@pytest.mark.optional_mjx
@pytest.mark.real_process("A process starts.")
def test_mjx_real_process(): pass
@pytest.mark.timed("A budget holds.")
def test_timed(): pass
""")
    core = {"test_core", "test_real_process", "test_distribution"}
    mjx = {"test_mjx", "test_mjx_real_process"}
    cases = {
        (None, None, False): {"test_core"},
        (False, None, True): core,
        (True, None, True): core | mjx,
        (False, "in-process", True): {"test_core", "test_distribution"},
        (True, "real-process", True): {"test_real_process", "test_mjx_real_process"},
        (False, "in-process", False): {"test_core"},
        (False, "real-process", False): {"test_real_process"},
        (False, "timed", False): {"test_timed"},
    }
    collection = ["--collect-only", "-q", "-p", "xdist.plugin"]
    for (optional, group, distribution), expected in cases.items():
        command = (
            [sys.executable, "-m", "pytest", "tests", "-n", "0", *collection]
            if optional is None
            else full_suite.pytest_command(
                collection, optional=optional, runner_args=["-n", "0"], group=group, distribution=distribution
            )
        )
        result = subprocess.run(
            command,
            cwd=tmp_path,
            env={**os.environ, "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1", "PYTEST_ADDOPTS": ""},
            capture_output=True,
            text=True,
            timeout=HANG_SECONDS,
            check=False,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        selected = {
            line.rsplit("::", 1)[-1]
            for line in result.stdout.splitlines()
            if line.startswith("tests/test_categories.py::")
        }
        assert selected == expected, (optional, group, distribution)


def test_shared_cache_root_is_common_across_worktrees(tmp_path: Path) -> None:
    full_suite = load_full_suite_module()
    repo = make_full_suite_repo(tmp_path / "repo")
    worktree = tmp_path / "other-worktree"
    run_fixture_git(repo, "worktree", "add", "-b", "test-other-worktree", str(worktree))

    assert full_suite.shared_cache_root(repo) == full_suite.shared_cache_root(worktree)


# Catches: the develop run skipping a tree whose green run had another lock, or certifying a checkout whose uncommitted
# changes it would test.
def test_a_green_memo_certifies_only_a_clean_tree_with_the_same_lock(tmp_path: Path, monkeypatch) -> None:
    full_suite = load_full_suite_module()
    isolate_git(monkeypatch, tmp_path / "home")
    monkeypatch.delenv("PYTEST_ADDOPTS", raising=False)
    repo = make_full_suite_repo(tmp_path / "repo")
    memos = tmp_path / "green"
    certified = full_suite.build_fingerprint(repo)
    assert certified.memo_allowed, certified.refusal_reasons
    full_suite.write_green_memo(memos, certified, [])
    (repo / "notes.md").write_text("notes\n", encoding="utf-8")
    assert full_suite.has_green_memo(memos, full_suite.build_fingerprint(repo))

    (repo / "uv.lock").write_text("two\n", encoding="utf-8")
    assert not full_suite.build_fingerprint(repo).memo_allowed
    run_fixture_git(repo, "commit", "-q", "-am", "Relock")
    relocked = full_suite.build_fingerprint(repo)
    assert relocked.memo_allowed and not full_suite.has_green_memo(memos, relocked)

    (repo / "tests" / "test_new.py").write_text("def test_new():\n    pass\n", encoding="utf-8")
    assert not full_suite.build_fingerprint(repo).memo_allowed
    (repo / "tests" / "test_new.py").unlink()
    monkeypatch.setenv("PYTEST_ADDOPTS", "-k subset")
    assert not full_suite.build_fingerprint(repo).memo_allowed


@pytest.mark.parametrize("returncode", [0, 7])
def test_main_removes_sealed_temporary_tree_after_pytest_exit(
    monkeypatch, tmp_path: Path, returncode: int
) -> None:
    full_suite = load_full_suite_module()
    repo_root = Path(__file__).resolve().parents[1]
    caller_root = tmp_path / "caller temporary root with spaces"
    caller_root.mkdir()
    caller_sentinel = caller_root / "keep-me"
    caller_sentinel.write_text("caller-owned", encoding="utf-8")
    caller_sentinel.chmod(0o444)
    external_directory = caller_root / "external sealed directory"
    external_directory.mkdir()
    external_directory.chmod(0o555)
    observed_root = None

    monkeypatch.setenv("TMPDIR", str(caller_root))
    monkeypatch.setenv("FEEDBAX_FULL_SUITE_DISABLE_XDIST", "1")
    monkeypatch.setattr(full_suite, "repo_root_from", lambda start: repo_root)

    def run_pytest(command, *, cwd, env, check):
        nonlocal observed_root
        observed_root = Path(env["TMPDIR"])
        assert cwd == repo_root
        assert check is False
        assert observed_root.parent == caller_root
        assert observed_root != caller_root
        assert (observed_root / full_suite.TEMP_ROOT_MARKER).is_file()
        sealed_snapshot = observed_root / "sealed repo snapshot"
        if not sealed_snapshot.exists():
            sealed_snapshot.mkdir()
            sealed_file = sealed_snapshot / "large-fixture.bin"
            sealed_file.write_bytes(b"fixture")
            sealed_file.chmod(0o444)
            os.link(caller_sentinel, sealed_snapshot / "hardlinked-cache-entry")
            (sealed_snapshot / "external-link").symlink_to(external_directory, target_is_directory=True)
            sealed_snapshot.chmod(0o555)
        return subprocess.CompletedProcess(command, returncode)

    monkeypatch.setattr(full_suite.subprocess, "run", run_pytest)

    assert full_suite.main([]) == returncode
    assert observed_root is not None
    assert not observed_root.exists()
    assert caller_sentinel.read_text(encoding="utf-8") == "caller-owned"
    if os.name != "nt":
        assert stat.S_IMODE(caller_sentinel.stat().st_mode) == 0o444
    assert stat.S_IMODE(external_directory.stat().st_mode) == 0o555
    external_directory.chmod(0o755)


def test_main_removes_sealed_temporary_tree_after_interruption(monkeypatch, tmp_path: Path) -> None:
    full_suite = load_full_suite_module()
    repo_root = Path(__file__).resolve().parents[1]
    caller_root = tmp_path / "caller root"
    caller_root.mkdir()
    observed_root = None

    monkeypatch.setenv("TMPDIR", str(caller_root))
    monkeypatch.setenv("FEEDBAX_FULL_SUITE_DISABLE_XDIST", "1")
    monkeypatch.setattr(full_suite, "repo_root_from", lambda start: repo_root)

    def interrupt_pytest(command, *, cwd, env, check):
        nonlocal observed_root
        observed_root = Path(env["TMPDIR"])
        sealed_snapshot = observed_root / "sealed-repo-snapshot"
        sealed_snapshot.mkdir()
        sealed_file = sealed_snapshot / "partial-fixture.bin"
        sealed_file.write_bytes(b"partial")
        sealed_file.chmod(0o444)
        sealed_snapshot.chmod(0o555)
        raise KeyboardInterrupt

    monkeypatch.setattr(full_suite.subprocess, "run", interrupt_pytest)

    with pytest.raises(KeyboardInterrupt):
        full_suite.main([])

    assert observed_root is not None
    assert not observed_root.exists()
    assert caller_root.exists()


def test_temporary_root_cleanup_refuses_missing_ownership_marker(tmp_path: Path) -> None:
    full_suite = load_full_suite_module()
    caller_root = tmp_path / "caller-root"
    caller_root.mkdir()
    with pytest.raises(
        full_suite.TemporaryRootOwnershipError,
        match="refusing to remove unverified suite temporary root",
    ):
        with full_suite.owned_suite_temporary_root({"TMPDIR": str(caller_root)}) as owned_root:
            sealed_directory = owned_root / "sealed"
            sealed_directory.mkdir()
            sealed_file = sealed_directory / "read-only"
            sealed_file.write_text("caller-like", encoding="utf-8")
            sealed_file.chmod(0o444)
            sealed_directory.chmod(0o555)
            (owned_root / full_suite.TEMP_ROOT_MARKER).unlink()

    assert owned_root.is_dir()
    assert owned_root.parent == caller_root
    assert stat.S_IMODE(sealed_directory.stat().st_mode) == 0o555
    assert stat.S_IMODE(sealed_file.stat().st_mode) == 0o444
    sealed_directory.chmod(0o755)
    shutil.rmtree(owned_root)


def test_auto_workers_and_native_threads_have_explicit_budgets(monkeypatch, tmp_path) -> None:
    full_suite = load_full_suite_module()
    monkeypatch.setattr(full_suite.os, "cpu_count", lambda: 14)
    monkeypatch.delenv("FEEDBAX_TEST_AUTO_WORKERS", raising=False)
    admitted = tomllib.loads((Path(__file__).resolve().parents[1] / "admit.toml").read_text())["want"]
    assert full_suite.auto_worker_count() == min(admitted, 14)
    few, many = tmp_path / "test_few.py", tmp_path / "test_many.py"
    few.write_text("def test_one():\n    pass\n")
    many.write_text("import pytest\n\npytestmark = pytest.mark.workers\n")
    assert full_suite.auto_worker_count([few]) == 0
    assert full_suite.auto_worker_count([few, many]) == min(admitted, 14)
    monkeypatch.setenv("FEEDBAX_TEST_AUTO_WORKERS", "2")
    assert full_suite.auto_worker_count() == 2
    monkeypatch.setenv("FEEDBAX_TEST_AUTO_WORKERS", "99")
    assert full_suite.auto_worker_count() == 14
    monkeypatch.setenv("FEEDBAX_TEST_AUTO_WORKERS", "0")
    with pytest.raises(ValueError, match="positive integer"):
        full_suite.auto_worker_count()

    monkeypatch.setenv("FEEDBAX_TEST_NATIVE_THREADS", "1")
    for name in full_suite.NATIVE_THREAD_ENV_VARS:
        monkeypatch.setenv(name, "32")
    full_suite.configure_native_threads()
    assert all(os.environ[name] == "1" for name in full_suite.NATIVE_THREAD_ENV_VARS)


REPORT_WORKERS = """def pytest_cmdline_main(config):
    print("WORKERS", len(config.option.tx or []))
    print("COST", config.hook.pytest_admit_cost(config=config))
    return 0
"""
TARGETED = "[{'min': 1}]"
REAL_PROCESS = "[{'mem_per_worker': '4.5GiB', 'min': 1}]"


@pytest.mark.parametrize(
    ("selection", "workers", "cost"),
    [
        (lambda files: [], 6, "[]"),
        (lambda files: ["tests"], 6, "[]"),
        (lambda files: [files[0]], 0, TARGETED),
        (lambda files: [f"{files[0]}::test_x", files[1]], 0, TARGETED),
        (lambda files: files[:3], 6, TARGETED),
        (lambda files: ["--collect-only"], 0, "[]"),
        (lambda files: ["--collect-only", "tests"], 0, "[]"),
        (lambda files: ["-m", "real_process"], 4, REAL_PROCESS),
        (lambda files: ["-m", "(not optional_mjx and not distribution) and real_process"], 4, REAL_PROCESS),
        (lambda files: ["-m", "real_process", files[0]], 0, REAL_PROCESS),
        (lambda files: ["-m", "(not optional_mjx and not distribution) and timed", "-n", "0"], 0, REAL_PROCESS),
        (lambda files: ["-m", "not real_process"], 6, "[]"),
        (lambda files: ["-m", "optional_mjx or not optional_mjx"], 6, "[]"),
    ],
    ids=[
        "suite", "directory", "one-file", "two-files", "three-files", "collect-only", "collect-only-directory",
        "real-process", "real-process-group", "real-process-one-file", "timed-group", "in-process", "both",
    ],
)
def test_session_worker_count_and_booking_follow_what_it_runs(tmp_path, selection, workers, cost) -> None:
    root = Path(__file__).resolve().parents[1]
    files = [str(path.relative_to(root)) for path in sorted((root / "tests").glob("test_*.py"))]
    (tmp_path / "report_workers.py").write_text(REPORT_WORKERS, encoding="utf-8")
    # The conftest's own answers: a plugin the shell names in PYTEST_PLUGINS may wrap the hooks.
    environment = {name: value for name, value in os.environ.items() if name != "PYTEST_PLUGINS"}
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "report_workers", *selection(files)],
        cwd=root,
        env={**environment, "PYTHONPATH": str(tmp_path), "FEEDBAX_TEST_AUTO_WORKERS": "6"},
        capture_output=True,
        text=True,
        timeout=HANG_SECONDS,
        check=False,
    )
    assert f"WORKERS {workers}\nCOST {cost}\n" in result.stdout, result.stdout + result.stderr


@pytest.mark.parametrize(
    ("returncode", "raw_written", "cleanup_interrupted"),
    [(0, True, False), (7, True, False), (7, False, False), (7, True, True)],
)
def test_profile_records_its_execution_and_redacts_argument_values(
    monkeypatch, tmp_path: Path, returncode: int, raw_written: bool, cleanup_interrupted: bool
) -> None:
    full_suite = load_full_suite_module()
    repo = tmp_path / "private checkout"
    repo.mkdir()
    monkeypatch.setattr(full_suite, "repo_root_from", lambda start: repo)
    clock = [10.0]
    monkeypatch.setattr(full_suite.time, "perf_counter", lambda: clock[0])

    def run_pytest(command, *, cwd, env, check):
        if "scripts.pytest_suite_profile" not in command:
            assert any(argument.endswith(" and timed") for argument in command)
            return subprocess.CompletedProcess(command, 0)
        clock[0] += 2.0
        assert command[-2:] == ["-p", "scripts.pytest_suite_profile"]
        raw = Path(env["FEEDBAX_SUITE_PROFILE_RAW"])
        assert raw.parent == Path(env["TMPDIR"])
        if raw_written:
            raw.write_text(
                json.dumps(
                    {
                        "schema_id": "feedbax.test-suite-profile",
                        "schema_version": 1,
                        "diagnostic_only": True,
                        "complete": True,
                        "fixtures": {"module:expensive": {"count": 1, "seconds": 12.0}},
                    }
                )
            )
        return subprocess.CompletedProcess(command, returncode)

    monkeypatch.setattr(full_suite.subprocess, "run", run_pytest)
    output = tmp_path / "diagnostics.json"
    remove_tree = full_suite.shutil.rmtree

    def finish_cleanup(path):
        pending = json.loads(output.read_text())
        assert pending["execution"] == {
            "elapsed_seconds": 2.0,
            "returncode": returncode,
            "cleanup_complete": False,
        }
        remove_tree(path)
        clock[0] += 3.0
        if cleanup_interrupted:
            raise KeyboardInterrupt

    monkeypatch.setattr(full_suite.shutil, "rmtree", finish_cleanup)
    if cleanup_interrupted:
        with pytest.raises(KeyboardInterrupt):
            full_suite.main(["--profile-json", str(output), str(repo)])
    else:
        assert full_suite.main(["--profile-json", str(output), str(repo)]) == returncode
    text = output.read_text()
    assert str(repo) not in text
    data = json.loads(text)
    assert data["execution"]["returncode"] == returncode
    assert data["execution"]["elapsed_seconds"] == (2.0 if cleanup_interrupted else 5.0)
    assert data["execution"]["cleanup_complete"] is not cleanup_interrupted
    assert data["complete"] == (raw_written and not cleanup_interrupted)
    if cleanup_interrupted:
        assert data["incomplete_reason"] == "suite temporary-root cleanup has not completed"
    elif not raw_written:
        assert data["incomplete_reason"] == "pytest exited without session diagnostics"
    if raw_written:
        assert data["fixtures"]["module:expensive"]["seconds"] == 12.0
    assert len(data["context"]["selection_sha256"]) == 64


def test_profile_rejects_unknown_diagnostic_schema(tmp_path) -> None:
    full_suite = load_full_suite_module()
    raw = tmp_path / "raw.json"
    raw.write_text('{"schema_id": "feedbax.test-suite-profile", "schema_version": 2}')
    with pytest.raises(ValueError, match="unsupported pytest diagnostic profile schema"):
        full_suite.write_suite_profile(
            tmp_path / "out.json",
            full_suite.read_suite_profile(raw),
            {},
            elapsed_seconds=1,
            returncode=0,
        )


