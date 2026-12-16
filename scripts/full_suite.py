from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import UTC, datetime
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import tomllib
from typing import Any, Literal, Sequence

from scripts import changed_names, test_costs


PROFILE_SCHEMA_ID = "feedbax.test-suite-profile"
PROFILE_SCHEMA_VERSION = 1
NATIVE_THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
AUTO_WORKER_ENV = "FEEDBAX_TEST_AUTO_WORKERS"
ADMIT_TOML = Path(__file__).resolve().parents[1] / "admit.toml"
SERIAL_FILE_LIMIT = 2
WORKERS_MARK = "pytest.mark.workers"
DEFAULT_NATIVE_THREADS = 1
# A command-line `-m` overrides the deselection in `addopts`, so each expression states whether `distribution` runs:
# only a whole run of `make test-release` runs it. Every run runs each group as its own invocation, in the order of
# `GROUPS`, except that a profiled run profiles the in-process and real-process tests as one; tests/conftest.py caps
# and books the real-process invocation. The timed tests compare a measured time with a budget, so they run last,
# one at a time, with the machine's cores to themselves.
Group = Literal["in-process", "real-process", "timed"]
GROUPS: tuple[Group, ...] = ("in-process", "real-process", "timed")
PROCESS_MARKS = ("real_process", "timed")
"""The marks of the tests that may start real processes and read the real clock, each with one sentence."""
NO_TESTS_COLLECTED = 5
ADMIT_REFUSED = 75
"""The exit code of `admit acquire`, and of a pytest the `admit_pytest` plugin started, when `admit` waited its bound
and did not grant the lease."""


def lease_root() -> Path:
    """The temp root of this process's `admit` lease, taking a one-worker lease if it holds none.

    The root is deleted when the lease ends, even if this process is killed, so nothing here removes it. The
    pytest processes it starts take their own leases and roots for their test files, so the controller's root
    holds only its own small files. A refusal (`ADMIT_REFUSED`) is a wait that `admit` bounded, so it asks again.
    """
    command = [
        "admit", "acquire", "--pid", str(os.getpid()), "--want", "1", "--min", "1", "--mem", "256MiB",
        "--disk", "64MiB", "--json",
    ]
    while (result := subprocess.run(command, stdout=subprocess.PIPE, text=True, check=False)).returncode == ADMIT_REFUSED:
        pass
    if result.returncode != 0:
        raise subprocess.CalledProcessError(result.returncode, command, result.stdout)
    return Path(json.loads(result.stdout)["root"])


def lease_environment(root: Path, scratch: Path) -> dict[str, str]:
    """`os.environ` for a process that writes under `scratch`, a directory of the lease whose root is `root`."""
    return {**os.environ, "ADMIT_ROOT": str(root), "TMPDIR": str(scratch)}


def run_command(args: Sequence[str], *, cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(args, cwd=cwd, capture_output=True, text=True, check=False)


def distribution_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def repo_root_from(start: Path) -> Path:
    result = run_command(
        ["git", "rev-parse", "--show-toplevel"],
        cwd=start,
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or "not inside a Git checkout")
    return Path(result.stdout.strip()).resolve()


def shared_cache_root(repo_root: Path) -> Path:
    result = run_command(
        ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
        cwd=repo_root,
    )
    if result.returncode != 0:
        return repo_root / ".git" / "feedbax_test_cache"

    common_dir = Path(result.stdout.strip()).resolve()
    return common_dir / "feedbax_test_cache"


def admit_cost() -> dict[str, Any]:
    """admit.toml: the workers the in-process tests want and least accept, and what `admit` books for each."""
    return tomllib.loads(ADMIT_TOML.read_text(encoding="utf-8"))


def names_only_files(selection: Sequence[Path]) -> bool:
    """Whether a session's paths are all files: a targeted run, not the suite or a directory of it."""
    return bool(selection) and all(path.is_file() for path in selection)


def auto_worker_count(selection: Sequence[Path] | None = ()) -> int:
    """Workers Feedbax wants on an idle machine for a session, bounded independently of the core count.

    `selection` is the paths the session names (empty for the whole suite), or None for a session
    that runs no tests. A session of one or two test files runs in the pytest process, as workers
    would each import the suite's dependencies for a few tests, unless one of them is marked
    `workers`: many slow tests that need workers whichever way they are selected.
    """
    if selection is None:
        return 0
    if (
        names_only_files(selection) and len(set(selection)) <= SERIAL_FILE_LIMIT
        and not any(WORKERS_MARK in path.read_text(encoding="utf-8") for path in selection)
    ):
        return 0
    requested = int(os.environ.get(AUTO_WORKER_ENV) or admit_cost()["want"])
    if requested < 1:
        raise ValueError(f"{AUTO_WORKER_ENV} must be a positive integer")
    return min(requested, os.cpu_count() or 1)


def native_threads() -> int:
    threads = int(os.environ.get("FEEDBAX_TEST_NATIVE_THREADS", str(DEFAULT_NATIVE_THREADS)))
    if threads < 1:
        raise ValueError("FEEDBAX_TEST_NATIVE_THREADS must be a positive integer")
    return threads


def configure_native_threads() -> None:
    """Keep each worker's BLAS/OpenMP pool within the explicit test budget."""
    for name in NATIVE_THREAD_ENV_VARS:
        os.environ[name] = str(native_threads())


def environment() -> dict[str, Any]:
    """What a run depends on besides its tree and lock: the interpreter, the test dependencies, the worker and thread
    budgets, and the JAX and XLA settings (as a digest, so no value is reported)."""
    jax_settings = {key: value for key, value in os.environ.items() if key.startswith(("JAX_", "XLA_"))}
    return {
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        **{
            f"{name.replace('-', '_')}_version": distribution_version(name)
            for name in ("jax", "jaxlib", "pytest", "pytest-xdist")
        },
        "execution_environment_sha256": hashlib.sha256(json.dumps(jax_settings, sort_keys=True).encode()).hexdigest(),
        "auto_workers": auto_worker_count(),
        "native_threads": native_threads(),
    }


def read_suite_profile(raw_path: Path) -> dict[str, Any]:
    """Retain a failed child exit even when pytest could not finish diagnostics."""
    try:
        return json.loads(raw_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        reason = "pytest exited without session diagnostics"
    except json.JSONDecodeError:
        reason = "pytest exited with incomplete session diagnostics"
    return {
        "schema_id": PROFILE_SCHEMA_ID,
        "schema_version": PROFILE_SCHEMA_VERSION,
        "diagnostic_only": True,
        "complete": False,
        "incomplete_reason": reason,
    }


def write_suite_profile(
    destination: Path,
    data: dict[str, Any],
    context: dict[str, Any],
    *,
    elapsed_seconds: float,
    returncode: int,
) -> None:
    """Write local diagnostics without exposing invocation paths or argument values."""
    if (data.get("schema_id"), data.get("schema_version")) != (
        PROFILE_SCHEMA_ID,
        PROFILE_SCHEMA_VERSION,
    ):
        raise ValueError("unsupported pytest diagnostic profile schema")
    data = dict(data)
    data["execution"] = {
        "elapsed_seconds": elapsed_seconds,
        "returncode": returncode,
    }
    data["context"] = context
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(destination)


def xdist_args() -> list[str]:
    """`-n auto`, or `-n 0` when FEEDBAX_FULL_SUITE_DISABLE_XDIST is 1: the pyproject addopts enable `-n auto`, so only
    an explicit `-n 0` runs serially."""
    if os.environ.get("FEEDBAX_FULL_SUITE_DISABLE_XDIST") == "1":
        return ["-n", "0"]
    return ["-n", "auto", "--dist=loadgroup"]


SIZE_UNITS = {"KiB": 1 << 10, "MiB": 1 << 20, "GiB": 1 << 30, "TiB": 1 << 40}


def parse_size(text: str) -> int:
    """Bytes in a size written as `admit` reads it, such as `4.5GiB`."""
    unit = next((unit for unit in SIZE_UNITS if text.endswith(unit)), None)
    return int(float(text.removesuffix(unit or "").removesuffix("B")) * SIZE_UNITS.get(unit, 1))


def booked_worker_memory(group: Group) -> int:
    """Bytes `admit` books for each worker of `group`: admit.toml's `mem_per_worker` for the in-process tests,
    tests/conftest.py's answer to `pytest_admit_cost` for the real-process and timed tests."""
    if group != "in-process":
        from tests.conftest import REAL_PROCESS_COST

        return parse_size(REAL_PROCESS_COST["mem_per_worker"])
    return parse_size(admit_cost()["mem_per_worker"])


def marker_expression(group: Group | None, *, optional: bool = False, distribution: bool = False) -> str:
    """The `-m` expression of a group, or of all but the timed tests, with or without `optional_mjx` and
    `distribution`."""
    terms = [] if optional else ["not optional_mjx"]
    if not distribution:
        terms.append("not distribution")
    terms.append(
        {None: "not timed", "in-process": "not real_process and not timed", "real-process": "real_process", "timed": "timed"}[group]
    )
    return " and ".join(terms)


def pytest_command(
    pytest_args: Sequence[str],
    *,
    optional: bool = False,
    runner_args: Sequence[str] | None = None,
    collection_roots: Sequence[str] = ("tests",),
    group: Group | None = None,
    distribution: bool = False,
) -> list[str]:
    """The pytest command of all the groups, or of one; see `marker_expression`. The timed group runs in
    the pytest process, one test at a time."""
    resolved_runner_args = (["-n", "0"] if group == "timed" else xdist_args()) if runner_args is None else runner_args
    return [
        sys.executable,
        "-m",
        "pytest",
        *collection_roots,
        *resolved_runner_args,
        "-m",
        marker_expression(group, optional=optional, distribution=distribution),
        *pytest_args,
    ]


MEMO_SCHEMA_VERSION = 3
MEMO_BLOCKING_UNTRACKED = ("conftest.py", "feedbax/", "pyproject.toml", "pytest.ini", "scripts/", "setup.cfg", "tests/", "tox.ini", "uv.lock")
"""Untracked paths that can change what a run tests, so a checkout holding one gets no green memo."""


@dataclass(frozen=True)
class SuiteFingerprint:
    """What a green memo certifies, and why a run cannot be certified when it cannot."""

    payload: dict[str, Any]
    refusal_reasons: tuple[str, ...] = ()

    @property
    def memo_allowed(self) -> bool:
        return not self.refusal_reasons

    @property
    def key(self) -> str:
        return hashlib.sha256(json.dumps(self.payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def clean_tree_hash(repo_root: Path) -> tuple[str | None, tuple[str, ...]]:
    """The checkout's tree, or the reason it has none: a change that a run would test."""
    status = run_command(["git", "status", "--porcelain=v1", "-z", "--untracked-files=all"], cwd=repo_root)
    if status.returncode != 0:
        return None, ("git status failed",)
    for record in filter(None, status.stdout.split("\0")):
        if record[:2] != "??" or any(
            record[3:] == path.rstrip("/") or record[3:].startswith(path) for path in MEMO_BLOCKING_UNTRACKED
        ):
            return None, ("git working tree is dirty",)
    tree = run_command(["git", "rev-parse", "HEAD^{tree}"], cwd=repo_root)
    if tree.returncode != 0:
        return None, ("git tree hash is unavailable",)
    return tree.stdout.strip(), ()


def build_fingerprint(
    repo_root: Path,
    *,
    suite_profile: str = "core",
    pytest_args: Sequence[str] = (),
    runner_args: Sequence[str] = (),
) -> SuiteFingerprint:
    """The fingerprint of a whole run of every group: its tree, its lock, the environment, and each group's pytest
    arguments, whose marker expressions say whether `optional_mjx` and `distribution` tests ran."""
    tree, refusals = clean_tree_hash(repo_root)
    lock = repo_root / "uv.lock"
    payload: dict[str, Any] = {
        "schema_version": MEMO_SCHEMA_VERSION,
        "git_tree": tree,
        "uv_lock_sha256": hashlib.sha256(lock.read_bytes()).hexdigest() if lock.is_file() else None,
        **environment(),
        "suite_profile": suite_profile,
        "pytest_args": list(pytest_args),
        "runner_args": list(runner_args),
        "groups": {
            group: pytest_command(pytest_args, optional=suite_profile != "core", group=group)[1:] for group in GROUPS
        },
    }
    reasons = list(refusals)
    if os.environ.get("PYTEST_ADDOPTS"):
        reasons.append("PYTEST_ADDOPTS is nonempty")
    reasons.extend(
        f"{key} is unavailable"
        for key in ("git_tree", "uv_lock_sha256", "python_version", "jax_version", "jaxlib_version")
        if not payload[key]
    )
    return SuiteFingerprint(payload, tuple(reasons))


def memo_file(memo_dir: Path, fingerprint: SuiteFingerprint) -> Path:
    return memo_dir / f"{fingerprint.key}.json"


def has_green_memo(memo_dir: Path, fingerprint: SuiteFingerprint) -> bool:
    if not fingerprint.memo_allowed:
        return False
    try:
        data = json.loads(memo_file(memo_dir, fingerprint).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return data.get("status") == "green" and data.get("fingerprint") == fingerprint.payload


def write_green_memo(memo_dir: Path, fingerprint: SuiteFingerprint, commands: Sequence[Sequence[str]]) -> Path:
    memo_dir.mkdir(parents=True, exist_ok=True)
    path = memo_file(memo_dir, fingerprint)
    temporary = path.with_suffix(".tmp")
    data = {
        "status": "green",
        "recorded_at": datetime.now(UTC).isoformat(),
        "fingerprint": fingerprint.payload,
        "commands": [list(command) for command in commands],
    }
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)
    return path


def affected_test_selection(repo_root: Path, base: str) -> dict[str, Any]:
    result = subprocess.run(
        [sys.executable, "-m", "scripts.affected_tests", "--python-only", "--base", base],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or "affected-test selection failed")
    try:
        selection = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError("affected-test selection returned invalid JSON") from exc
    if not isinstance(selection, dict):
        raise RuntimeError("affected-test selection returned an invalid report")
    gate = selection.get("python")
    if not isinstance(gate, dict) or gate.get("scope") not in {"none", "selected", "all"}:
        raise RuntimeError("affected-test selection returned an invalid Python gate")
    for field in ("tests", "changed"):
        names = gate.get(field)
        if not isinstance(names, list) or any(
            not isinstance(name, str)
            or not name.startswith("tests/")
            or ".." in Path(name.partition("::")[0]).parts
            or not (repo_root / name.partition("::")[0]).is_file()
            for name in names
        ):
            raise RuntimeError(f"affected-test selection returned invalid Python {field}")
    return selection


def group_collection_roots(selection: dict[str, Any] | None, group: Group) -> list[str]:
    """What `group` collects: everything without a selection; with one, the in-process group takes the selected
    files or the whole tree, and the real-process and timed groups only the tests named in `changed`."""
    if selection is None:
        return ["tests"]
    gate = selection["python"]
    if group != "in-process":
        return list(gate["changed"])
    return {"all": ["tests"], "selected": list(gate["tests"]), "none": []}[gate["scope"]]


def last_failed(repo_root: Path) -> list[str]:
    """The tests that failed in the checkout's last pytest runs and have not passed since, as pytest's cache holds
    them, whose files still exist."""
    try:
        failed = json.loads((repo_root / ".pytest_cache" / "v" / "cache" / "lastfailed").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []
    return sorted(test for test in failed if (repo_root / test.partition("::")[0]).is_file())


def quick_tier(selection: dict[str, Any] | None, record_path: Path, root: Path, base: str | None) -> list[str] | None:
    """The in-process tests an affected run from `base` that reaches the whole group leaves out, as
    `changed_names.left_out` says, keeping the tests the branch changed; None when the run leaves out nothing."""
    if selection is None or base is None or selection["python"]["scope"] != "all":
        return None
    record = test_costs.read(record_path)
    if record is None:
        print(f"No test cost record at {record_path}: running the whole in-process group.")
        return None
    out = changed_names.left_out(record, selection["python"]["changed"], root, base, None)
    print(
        f"Quick tier: leaving out {len(out)} in-process tests that cost over {test_costs.QUICK_SECONDS} processor"
        f" seconds at {record['head'][:9]}; `make test-all` runs them."
    )
    return out


def cost_order_arguments(record_path: Path, directory: Path) -> list[str]:
    """The pytest options that run the in-process tests costliest first, as `tests.support.cost_order` says, from a
    copy in `directory` of the costs in the record, so that every worker of a session orders the tests alike; none
    when there is no record."""
    record = test_costs.read(record_path)
    if record is None:
        return []
    listed = directory / "cost-order.json"
    listed.write_text(json.dumps(record["tests"]), encoding="utf-8")
    return ["-p", "tests.support.cost_order", f"--cost-order={listed}"]


def collects_tests(command: Sequence[str], *, cwd: Path) -> bool:
    """Whether a pytest command selects any test. Only a collection is run: it takes no machine lease, so a group of
    an affected run asks for its lease only when it has something to run."""
    collection = subprocess.run(
        [*command, "-n", "0", "--collect-only", "-qq"], cwd=cwd, capture_output=True, check=False, timeout=60
    )
    return collection.returncode != NO_TESTS_COLLECTED


def parse_args(argv: Sequence[str] | None) -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(
        description="Run the Feedbax pytest groups, whole or for the tests a change affects.",
        epilog=(
            f"Automatic workers default to admit.toml's want ({AUTO_WORKER_ENV} overrides); native pools default to "
            f"{DEFAULT_NATIVE_THREADS} thread per worker (FEEDBAX_TEST_NATIVE_THREADS)."
        ),
    )
    parser.add_argument("--profile-json", type=Path, help="Write local timing diagnostics of a whole run.")
    parser.add_argument(
        "--affected-base",
        help=(
            "Run the in-process tests when Python changed since this Git commit (the quick tier, count tests and changed"
            " tests; only the changed test files when nothing else changed), and the real-process and timed tests"
            " whose own code changed."
        ),
    )
    parser.add_argument(
        "--affected-tests",
        nargs="+",
        help="Run these test files or test node ids, in every group, without selecting.",
    )
    parser.add_argument(
        "--whole",
        action="store_true",
        help="With --affected-base, run the whole in-process group where it would run only its quick tier.",
    )
    parser.add_argument(
        "--failed",
        action="store_true",
        help="Run only the tests that failed in this checkout's last runs, in every group.",
    )
    parser.add_argument(
        "--include-optional", action="store_true", dest="optional", help="Also run the optional MJX tests."
    )
    namespace, pytest_args = parser.parse_known_args(argv)
    if pytest_args[:1] == ["--"]:
        pytest_args = pytest_args[1:]
    return namespace, pytest_args


def named_tests(text: str, root: Path) -> list[str]:
    """The test files and node ids in `text`, as `make test T=` gives them: a new one starts at each word that begins
    with a path under `root`, so an id whose parameters hold spaces or shell characters needs no quoting."""
    named: list[str] = []
    for word in text.split():
        if not named or (root / word.partition("::")[0]).exists():
            named.append(word)
        else:
            named[-1] += f" {word}"
    return named


def main(argv: Sequence[str] | None = None) -> int:
    args, passthrough = parse_args(argv)
    repo_root = repo_root_from(Path.cwd())
    configure_native_threads()

    if sum(map(bool, (args.affected_base, args.affected_tests, args.failed))) > 1:
        raise ValueError("use one of --affected-base, --affected-tests and --failed")
    selection = (
        affected_test_selection(repo_root, args.affected_base) if args.affected_base else None
    )
    named = (
        named_tests(" ".join(args.affected_tests), repo_root)
        if args.affected_tests
        else (last_failed(repo_root) if args.failed else None)
    )
    if args.failed and not named:
        print("No failed tests recorded")
        return 0
    if named:
        selection = {"python": {"scope": "selected", "tests": named, "reason": "", "changed": named}}
    leave_out = None if args.whole else quick_tier(selection, test_costs.RECORD, repo_root, args.affected_base)

    if selection is not None and args.profile_json:
        raise ValueError("--profile-json profiles a whole run, not an affected run")
    # A profile describes one pytest session, so a profiled run profiles every group but the timed one at once.
    planned: list[tuple[Group | None, list[str]]] = (
        [(None, ["tests"]), ("timed", ["tests"])]
        if args.profile_json
        else [(group, group_collection_roots(selection, group)) for group in GROUPS]
    )
    planned = [(group, roots) for group, roots in planned if roots]
    commands = [
        pytest_command(
            passthrough,
            optional=args.optional,
            collection_roots=roots,
            group=group,
            distribution=selection is None,
        )
        for group, roots in planned
    ]
    if selection is not None:
        kept = [
            index for index, (_, roots) in enumerate(planned)
            if roots == ["tests"] or collects_tests(commands[index], cwd=repo_root)
        ]
        planned = [planned[index] for index in kept]
        commands = [commands[index] for index in kept]
    if not commands:
        print("No affected Python tests")
        return 0
    if args.profile_json:
        commands[0].extend(["-p", "scripts.pytest_suite_profile"])
        context = {
            **environment(),
            "optional": args.optional,
            "selection_sha256": hashlib.sha256(json.dumps(passthrough, separators=(",", ":")).encode()).hexdigest(),
        }

    if selection is not None:
        for group, roots in planned:
            print(f"Running affected {group} tests: {' '.join(roots)}")
    started = time.perf_counter()
    returncode = 0
    root = lease_root()
    env = lease_environment(root, root)
    raw_profile = root / "profile.json"
    if args.profile_json:
        env["FEEDBAX_SUITE_PROFILE_RAW"] = str(raw_profile)
    if leave_out is not None:
        listed = root / "leave-out.json"
        listed.write_text(json.dumps(leave_out), encoding="utf-8")
        for (group, _), command in zip(planned, commands):
            if group == "in-process":
                command.extend(["-p", "tests.support.quick_tier", f"--leave-out={listed}"])
    for (group, _), command in zip(planned, commands):
        if group in (None, "in-process"):
            command.extend(cost_order_arguments(test_costs.RECORD, root))
        print("Running:", " ".join(command), flush=True)
        status = subprocess.run(command, cwd=repo_root, env=env, check=False).returncode
        if group is not None and status == NO_TESTS_COLLECTED:
            status = 0
        returncode = returncode or status
    if args.profile_json:
        profile_data = read_suite_profile(raw_profile)
        write_suite_profile(
            args.profile_json,
            profile_data,
            context,
            elapsed_seconds=time.perf_counter() - started,
            returncode=returncode,
        )
    return returncode


if __name__ == "__main__":
    raise SystemExit(main())
