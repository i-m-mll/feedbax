from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import secrets
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import tomllib
from typing import Any, Iterator, Literal, Sequence


SCHEMA_VERSION = 2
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
DEFAULT_AUTO_WORKERS = 12
SERIAL_FILE_LIMIT = 2
DEFAULT_NATIVE_THREADS = 1
TEMP_ROOT_MARKER = ".feedbax-full-suite-owner"
REQUIRED_FINGERPRINT_FIELDS = (
    "git_tree",
    "uv_lock_sha256",
    "python_version",
    "jax_version",
    "jaxlib_version",
)
EXECUTION_RELEVANT_UNTRACKED_PATHS = (
    "conftest.py",
    "feedbax/",
    "pyproject.toml",
    "pytest.ini",
    "scripts/",
    "setup.cfg",
    "tests/",
    "tox.ini",
    "uv.lock",
)
# A command-line `-m` overrides the deselection in `addopts`, so each expression states whether `distribution` runs:
# only a whole run of `make test-release` runs it. Every run runs each group as its own invocation, in the order of
# `GROUPS`, except that a profiled run profiles the in-process and real-process tests as one; tests/conftest.py caps
# and books the real-process invocation. The timed tests compare a measured time with a budget, so they run last,
# one at a time, with the machine's cores to themselves.
SUITE_MARKER_EXPRESSIONS = {
    "core": "not optional_mjx",
    "mjx": "optional_mjx or not optional_mjx",
    "all": "optional_mjx or not optional_mjx",
}


Group = Literal["in-process", "real-process", "timed"]
GROUPS: tuple[Group, ...] = ("in-process", "real-process", "timed")
PROCESS_MARKS = ("real_process", "timed")
"""The marks of the tests that may start real processes and read the real clock, each with one sentence."""
NO_TESTS_COLLECTED = 5


class TemporaryRootOwnershipError(RuntimeError):
    """Raised when suite ownership cannot be proved before cleanup."""


def _make_owned_tree_removable(root: Path) -> None:
    """Add only the owner permissions needed to remove entries at and below ``root``."""

    def add_owner_permissions(path: Path, permissions: int) -> None:
        status = path.lstat()
        if stat.S_ISLNK(status.st_mode):
            return
        mode = stat.S_IMODE(status.st_mode)
        if mode & permissions != permissions:
            path.chmod(mode | permissions, follow_symlinks=False)

    directory_permissions = stat.S_IRUSR | stat.S_IWUSR | stat.S_IXUSR
    add_owner_permissions(root, directory_permissions)
    for current, directories, files in os.walk(root, topdown=True, followlinks=False):
        current_path = Path(current)
        for directory in directories:
            add_owner_permissions(current_path / directory, directory_permissions)
        # POSIX unlink needs writable parent directories; changing a file's mode
        # also changes any hardlinked sealed-cache inode outside this owned tree.
        if os.name == "nt":
            for filename in files:
                add_owner_permissions(current_path / filename, stat.S_IWUSR)


@contextmanager
def owned_suite_temporary_root(
    environ: dict[str, str] | None = None,
) -> Iterator[Path]:
    """Yield one marked child beneath the caller-selected temporary directory."""
    env = dict(os.environ) if environ is None else environ
    caller_root = env.get("TMPDIR")
    parent = Path(caller_root).expanduser() if caller_root else Path(tempfile.gettempdir())
    path = Path(tempfile.mkdtemp(prefix="feedbax-full-suite.", dir=parent)).resolve()
    identity = path.stat().st_dev, path.stat().st_ino
    token = secrets.token_hex(32)
    marker = path / TEMP_ROOT_MARKER
    try:
        marker.write_text(token, encoding="utf-8")
    except BaseException:
        shutil.rmtree(path)
        raise

    try:
        yield path
    finally:
        try:
            path_status = path.lstat()
            marker_status = marker.lstat()
            marker_token = marker.read_text(encoding="utf-8")
        except OSError as error:
            raise TemporaryRootOwnershipError(
                f"refusing to remove unverified suite temporary root: {path}"
            ) from error

        if (
            not stat.S_ISDIR(path_status.st_mode)
            or (path_status.st_dev, path_status.st_ino) != identity
            or not stat.S_ISREG(marker_status.st_mode)
            or marker_token != token
        ):
            raise TemporaryRootOwnershipError(
                f"refusing to remove unverified suite temporary root: {path}"
            )
        _make_owned_tree_removable(path)
        shutil.rmtree(path)


@dataclass(frozen=True)
class SuiteFingerprint:
    payload: dict[str, Any]
    memo_allowed: bool
    refusal_reasons: tuple[str, ...] = ()

    @property
    def key(self) -> str:
        raw = json.dumps(self.payload, sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(raw).hexdigest()


def run_command(args: Sequence[str], *, cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(args, cwd=cwd, capture_output=True, text=True, check=False)


def sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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


def auto_worker_count(selection: Sequence[Path] | None = ()) -> int:
    """Workers Feedbax wants on an idle machine for a session, bounded independently of the core count.

    `selection` is the paths the session names (empty for the whole suite), or None for a session
    that runs no tests. A session of one or two test files runs in the pytest process: workers would
    each import the suite's dependencies for a few tests.
    """
    if selection is None:
        return 0
    if selection and len(set(selection)) <= SERIAL_FILE_LIMIT and all(path.is_file() for path in selection):
        return 0
    requested = int(os.environ.get(AUTO_WORKER_ENV, str(DEFAULT_AUTO_WORKERS)))
    if requested < 1:
        raise ValueError(f"{AUTO_WORKER_ENV} must be a positive integer")
    return min(requested, os.cpu_count() or 1)


def configure_native_threads() -> None:
    """Keep each worker's BLAS/OpenMP pool within the explicit test budget."""
    threads = int(os.environ.get("FEEDBAX_TEST_NATIVE_THREADS", str(DEFAULT_NATIVE_THREADS)))
    if threads < 1:
        raise ValueError("FEEDBAX_TEST_NATIVE_THREADS must be a positive integer")
    for name in NATIVE_THREAD_ENV_VARS:
        os.environ[name] = str(threads)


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
    fingerprint: SuiteFingerprint,
    *,
    elapsed_seconds: float,
    returncode: int,
    cleanup_complete: bool = True,
) -> None:
    """Write local diagnostics without exposing invocation paths or argument values."""
    if (data.get("schema_id"), data.get("schema_version")) != (
        PROFILE_SCHEMA_ID,
        PROFILE_SCHEMA_VERSION,
    ):
        raise ValueError("unsupported pytest diagnostic profile schema")
    public_fields = (
        "git_tree",
        "uv_lock_sha256",
        "python_version",
        "python_implementation",
        "jax_version",
        "jaxlib_version",
        "pytest_version",
        "pytest_xdist_version",
        "suite_profile",
        "execution_environment_sha256",
    )
    data = dict(data)
    if not cleanup_complete:
        data["complete"] = False
        data["incomplete_reason"] = "suite temporary-root cleanup has not completed"
    data["execution"] = {
        "elapsed_seconds": elapsed_seconds,
        "returncode": returncode,
        "cleanup_complete": cleanup_complete,
    }
    data["context"] = {
        **{key: fingerprint.payload.get(key) for key in public_fields},
        "selection_sha256": hashlib.sha256(
            json.dumps(fingerprint.payload.get("pytest_args", []), separators=(",", ":")).encode()
        ).hexdigest(),
        "memo_fingerprint_key": fingerprint.key,
        "auto_workers": auto_worker_count(),
        "native_threads": int(
            os.environ.get("FEEDBAX_TEST_NATIVE_THREADS", str(DEFAULT_NATIVE_THREADS))
        ),
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(destination)


def is_execution_relevant_untracked_path(path: str) -> bool:
    return any(
        path == relevant_path.rstrip("/") or path.startswith(relevant_path)
        for relevant_path in EXECUTION_RELEVANT_UNTRACKED_PATHS
    )


def has_memo_blocking_status(status_stdout: str) -> bool:
    for record in status_stdout.split("\0"):
        if not record:
            continue
        status_code = record[:2]
        if status_code != "??":
            return True
        if is_execution_relevant_untracked_path(record[3:]):
            return True
    return False


def clean_tree_hash(repo_root: Path) -> tuple[str | None, tuple[str, ...]]:
    status = run_command(
        ["git", "status", "--porcelain=v1", "-z", "--untracked-files=all"],
        cwd=repo_root,
    )
    if status.returncode != 0:
        return None, ("git status failed",)
    if has_memo_blocking_status(status.stdout):
        return None, ("git working tree is dirty",)

    result = run_command(["git", "rev-parse", "HEAD^{tree}"], cwd=repo_root)
    if result.returncode != 0:
        return None, ("git tree hash is unavailable",)
    return result.stdout.strip(), ()


def execution_environment_digest() -> str:
    """Fingerprint JAX/XLA behavior without putting environment values into reports."""
    relevant = {
        key: value
        for key, value in os.environ.items()
        if key.startswith(("JAX_", "XLA_"))
    }
    return hashlib.sha256(json.dumps(relevant, sort_keys=True).encode()).hexdigest()


def build_fingerprint(
    repo_root: Path,
    *,
    suite_profile: str = "core",
    pytest_args: Sequence[str] = (),
    runner_args: Sequence[str] = (),
    affected_selection: dict[str, Any] | None = None,
) -> SuiteFingerprint:
    tree_hash, git_refusals = clean_tree_hash(repo_root)
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "git_tree": tree_hash,
        "uv_lock_sha256": sha256_file(repo_root / "uv.lock"),
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "jax_version": distribution_version("jax"),
        "jaxlib_version": distribution_version("jaxlib"),
        "pytest_version": distribution_version("pytest"),
        "pytest_xdist_version": distribution_version("pytest-xdist"),
        "suite_profile": suite_profile,
        "pytest_args": list(pytest_args),
        "runner_args": list(runner_args),
        "execution_environment_sha256": execution_environment_digest(),
        "auto_workers": auto_worker_count(),
        "native_threads": int(
            os.environ.get("FEEDBAX_TEST_NATIVE_THREADS", str(DEFAULT_NATIVE_THREADS))
        ),
    }

    refusal_reasons = list(git_refusals)
    if affected_selection is not None:
        payload["affected_selection"] = affected_selection
        refusal_reasons.append("affected selection cannot certify the full reference gate")
    if os.environ.get("PYTEST_ADDOPTS"):
        refusal_reasons.append("PYTEST_ADDOPTS is nonempty")
    for field in REQUIRED_FINGERPRINT_FIELDS:
        if not payload.get(field):
            refusal_reasons.append(f"{field} is unavailable")

    return SuiteFingerprint(
        payload=payload,
        memo_allowed=not refusal_reasons,
        refusal_reasons=tuple(refusal_reasons),
    )


def memo_file(memo_dir: Path, fingerprint: SuiteFingerprint) -> Path:
    return memo_dir / f"{fingerprint.key}.json"


def has_green_memo(memo_dir: Path, fingerprint: SuiteFingerprint) -> bool:
    if not fingerprint.memo_allowed:
        return False
    path = memo_file(memo_dir, fingerprint)
    if not path.is_file():
        return False

    try:
        data = json.loads(path.read_text())
    except json.JSONDecodeError:
        return False
    return data.get("status") == "green" and data.get("fingerprint") == fingerprint.payload


def write_green_memo(
    memo_dir: Path,
    fingerprint: SuiteFingerprint,
    commands: Sequence[Sequence[str]],
) -> Path:
    memo_dir.mkdir(parents=True, exist_ok=True)
    path = memo_file(memo_dir, fingerprint)
    tmp_path = path.with_suffix(".tmp")
    data = {
        "status": "green",
        "recorded_at": datetime.now(UTC).isoformat(),
        "fingerprint": fingerprint.payload,
        "commands": [list(command) for command in commands],
    }
    tmp_path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    tmp_path.replace(path)
    return path


def xdist_args() -> list[str]:
    if os.environ.get("FEEDBAX_FULL_SUITE_DISABLE_XDIST") == "1":
        # Explicitly force serial. The pyproject addopts default enables
        # `-n auto`, so an empty runner list would still run in parallel; a
        # trailing `-n 0` overrides it (last `-n` wins) and keeps the serial
        # green-memo fingerprint honest about how the suite actually ran.
        return ["-n", "0"]
    if distribution_version("pytest-xdist") is None:
        return []
    return ["-n", os.environ.get("FEEDBAX_FULL_SUITE_XDIST_WORKERS", "auto"), "--dist=loadgroup"]


SIZE_UNITS = {"KiB": 1 << 10, "MiB": 1 << 20, "GiB": 1 << 30, "TiB": 1 << 40}


def parse_size(text: str) -> int:
    """Bytes in a size written as `admit` reads it, such as `4.5GiB`."""
    unit = next((unit for unit in SIZE_UNITS if text.endswith(unit)), None)
    return int(float(text.removesuffix(unit or "").removesuffix("B")) * SIZE_UNITS.get(unit, 1))


def booked_worker_memory(group: Group, repo_root: Path) -> int:
    """Bytes `admit` books for each worker of `group`: admit.toml's `mem_per_worker` for the in-process tests,
    tests/conftest.py's answer to `pytest_admit_cost` for the real-process and timed tests."""
    if group != "in-process":
        from tests.conftest import REAL_PROCESS_COST

        return parse_size(REAL_PROCESS_COST["mem_per_worker"])
    return parse_size(tomllib.loads((repo_root / "admit.toml").read_text(encoding="utf-8"))["mem_per_worker"])


def marker_expression(suite_profile: str, group: Group | None, *, distribution: bool = False) -> str:
    """The `-m` expression of a profile's group, or of all but its timed tests, with or without `distribution`."""
    terms = [SUITE_MARKER_EXPRESSIONS[suite_profile]]
    if not distribution:
        terms.append("not distribution")
    terms.append(
        {None: "not timed", "in-process": "not real_process and not timed", "real-process": "real_process", "timed": "timed"}[group]
    )
    return terms[0] if len(terms) == 1 else " and ".join([f"({terms[0]})", *terms[1:]])


def pytest_command(
    pytest_args: Sequence[str],
    *,
    suite_profile: str = "core",
    runner_args: Sequence[str] | None = None,
    collection_roots: Sequence[str] = ("tests",),
    group: Group | None = None,
    distribution: bool = False,
) -> list[str]:
    """The pytest command of a profile, or of one of its groups; see `marker_expression`. The timed group runs in
    the pytest process, one test at a time."""
    resolved_runner_args = (["-n", "0"] if group == "timed" else xdist_args()) if runner_args is None else runner_args
    return [
        sys.executable,
        "-m",
        "pytest",
        *collection_roots,
        *resolved_runner_args,
        "-m",
        marker_expression(suite_profile, group, distribution=distribution),
        *pytest_args,
    ]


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


def collects_tests(command: Sequence[str], *, cwd: Path) -> bool:
    """Whether a pytest command selects any test. Only a collection is run: it takes no machine lease, so a group of
    an affected run asks for its lease only when it has something to run."""
    collection = subprocess.run(
        [*command, "-n", "0", "--collect-only", "-qq"], cwd=cwd, capture_output=True, check=False, timeout=60
    )
    return collection.returncode != NO_TESTS_COLLECTED


def parse_args(argv: Sequence[str] | None) -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(
        description="Run the Feedbax full pytest suite with xdist, JAX cache, and green-tree memoization.",
        epilog=(
            f"Automatic workers default to {DEFAULT_AUTO_WORKERS} (FEEDBAX_TEST_AUTO_WORKERS overrides); "
            f"native pools default to {DEFAULT_NATIVE_THREADS} thread per worker (FEEDBAX_TEST_NATIVE_THREADS)."
        ),
    )
    parser.add_argument(
        "--force", action="store_true", help="Run even when a matching green memo exists."
    )
    parser.add_argument(
        "--profile-json",
        type=Path,
        help="Write local timing diagnostics; always execute without consulting or recording memos.",
    )
    parser.add_argument("--no-memo", action="store_true", help="Disable memo lookup and recording.")
    parser.add_argument(
        "--affected-base",
        help=(
            "Run the in-process tests when Python changed since this Git commit (only the changed test files when"
            " nothing else changed), and the real-process and timed tests whose own code changed."
        ),
    )
    parser.add_argument(
        "--affected-tests",
        nargs="+",
        help="Run these test files or test node ids, in every group, without selecting.",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Print the computed command and memo state."
    )
    parser.add_argument(
        "--print-fingerprint",
        action="store_true",
        help="Print the fail-closed memo fingerprint and exit.",
    )
    parser.add_argument(
        "--memo-dir",
        type=Path,
        default=None,
        help="Override the full-suite memo directory.",
    )
    profile = parser.add_mutually_exclusive_group()
    profile.add_argument(
        "--include-mjx",
        action="store_const",
        const="mjx",
        dest="suite_profile",
        help="Run the core suite plus optional MJX simulation tests.",
    )
    profile.add_argument(
        "--include-optional",
        action="store_const",
        const="all",
        dest="suite_profile",
        help="Run the core and MJX test tiers.",
    )
    parser.set_defaults(suite_profile="core")
    namespace, pytest_args = parser.parse_known_args(argv)
    if pytest_args[:1] == ["--"]:
        pytest_args = pytest_args[1:]
    return namespace, pytest_args


def main(argv: Sequence[str] | None = None) -> int:
    args, passthrough = parse_args(argv)
    repo_root = repo_root_from(Path.cwd())
    cache_root = shared_cache_root(repo_root)
    memo_dir = args.memo_dir or Path(
        os.environ.get("FEEDBAX_FULL_SUITE_MEMO_DIR", str(cache_root / "full_suite_memo"))
    )
    configure_native_threads()

    if args.affected_base and args.affected_tests:
        raise ValueError("use either --affected-base or --affected-tests")
    selection = (
        affected_test_selection(repo_root, args.affected_base) if args.affected_base else None
    )
    if args.affected_tests:
        selection = {
            "python": {
                "scope": "selected",
                "tests": args.affected_tests,
                "reason": "",
                "changed": args.affected_tests,
            }
        }
    if selection is not None:
        selection = {"base": args.affected_base, **selection}

    if selection is not None and args.profile_json:
        raise ValueError("--profile-json profiles a whole profile, not an affected run")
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
            suite_profile=args.suite_profile,
            collection_roots=roots,
            group=group,
            distribution=selection is None,
        )
        for group, roots in planned
    ]
    if selection is not None and not args.dry_run and not args.print_fingerprint:
        kept = [
            index for index, (_, roots) in enumerate(planned)
            if roots == ["tests"] or collects_tests(commands[index], cwd=repo_root)
        ]
        planned = [planned[index] for index in kept]
        commands = [commands[index] for index in kept]
    groups = [group for group, _ in planned]
    runner_args = xdist_args()
    if args.print_fingerprint:
        fingerprint = build_fingerprint(
            repo_root,
            suite_profile=args.suite_profile,
            pytest_args=passthrough,
            runner_args=runner_args,
            affected_selection=selection,
        )
        print(
            json.dumps(
                {
                    "key": fingerprint.key,
                    "memo_allowed": fingerprint.memo_allowed,
                    "refusal_reasons": fingerprint.refusal_reasons,
                    "fingerprint": fingerprint.payload,
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0

    if args.profile_json:
        commands[0].extend(["-p", "scripts.pytest_suite_profile"])

    if args.dry_run:
        fingerprint = build_fingerprint(
            repo_root,
            suite_profile=args.suite_profile,
            pytest_args=passthrough,
            runner_args=runner_args,
            affected_selection=selection,
        )
        would_skip = (
            not args.force
            and not args.no_memo
            and not args.profile_json
            and has_green_memo(memo_dir, fingerprint)
        )
        print(
            json.dumps(
                {
                    "commands": commands,
                    "memo_allowed": fingerprint.memo_allowed,
                    "memo_dir": str(memo_dir),
                    "refusal_reasons": fingerprint.refusal_reasons,
                    "would_skip": would_skip,
                    "affected_selection": selection,
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0

    if not commands:
        print("No affected Python tests")
        return 0

    fingerprint = build_fingerprint(
        repo_root,
        suite_profile=args.suite_profile,
        pytest_args=passthrough,
        runner_args=runner_args,
        affected_selection=selection,
    )
    would_skip = (
        not args.force
        and not args.no_memo
        and not args.profile_json
        and has_green_memo(memo_dir, fingerprint)
    )

    if fingerprint.refusal_reasons:
        reasons = "; ".join(fingerprint.refusal_reasons)
        print(f"Full-suite memo disabled: {reasons}", file=sys.stderr)

    if would_skip:
        print(f"Skipping full suite: green memo {memo_file(memo_dir, fingerprint)}")
        return 0

    if selection is not None:
        for group, roots in planned:
            print(f"Running affected {group} tests: {' '.join(roots)}")
    started = time.perf_counter()
    returncode = 0
    with owned_suite_temporary_root() as temporary_root:
        env = {**os.environ, "TMPDIR": str(temporary_root)}
        raw_profile = temporary_root / "profile.json"
        if args.profile_json:
            env["FEEDBAX_SUITE_PROFILE_RAW"] = str(raw_profile)
        for group, command in zip(groups, commands):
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
                fingerprint,
                elapsed_seconds=time.perf_counter() - started,
                returncode=returncode,
                cleanup_complete=False,
            )
    if args.profile_json:
        write_suite_profile(
            args.profile_json,
            profile_data,
            fingerprint,
            elapsed_seconds=time.perf_counter() - started,
            returncode=returncode,
        )
    if (
        returncode == 0
        and not args.no_memo
        and not args.profile_json
        and fingerprint.memo_allowed
    ):
        path = write_green_memo(memo_dir, fingerprint, commands)
        print(f"Recorded full-suite green memo: {path}")
    return returncode


if __name__ == "__main__":
    raise SystemExit(main())
