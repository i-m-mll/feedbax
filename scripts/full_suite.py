from __future__ import annotations

import argparse
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
import fcntl
import getpass
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import re
import secrets
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import time
from types import TracebackType
from typing import IO, Any, Callable, Iterator, Self, Sequence


SCHEMA_VERSION = 2
PROFILE_SCHEMA_ID = "feedbax.test-suite-profile"
PROFILE_SCHEMA_VERSION = 1
LOCK_PROTOCOL_VERSION = 1
LOCK_BUSY_EXIT = 75
LOCK_ENV_VAR = "FULL_SUITE_LOCK_DIR"
LOCK_FILENAME = "full-suite.lock"
LOCK_REPOSITORY = "feedbax"
NATIVE_THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
AUTO_WORKER_ENV = "FEEDBAX_TEST_AUTO_WORKERS"
DEFAULT_AUTO_WORKERS = 12
MINIMUM_ADMITTED_WORKERS = 4
SLOT_DIR_ENV = "FEEDBAX_TEST_SLOT_DIR"
ADMITTED_ENV = "FEEDBAX_TEST_ADMITTED_WORKERS"
SLOT_POLL_SECONDS = 0.25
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
# None of these expressions deselect `slow`, and that is deliberate. The
# per-iteration default gate deselects it through `addopts` in `pyproject.toml`
# because the `slow` tests build a real wheel and install it, which needs a
# clean Git checkout plus a network or warm `uv` cache — resources a gate that
# must pass on every invocation cannot promise. These expressions are passed on
# the command line, and a command-line `-m` overrides `addopts`, so the closeout
# bar this wrapper runs restores the `slow` tier every time. `test_full_suite_wrapper`
# pins both halves of that relationship.
SUITE_MARKER_EXPRESSIONS = {
    "core": "not optional_mjx",
    "mjx": "optional_mjx or not optional_mjx",
    "all": "optional_mjx or not optional_mjx",
}


class FullSuiteLockBusy(RuntimeError):
    """Raised when another repository-wide full-suite run owns the lock."""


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


class FullSuiteLock(AbstractContextManager["FullSuiteLock"]):
    """Hold the machine-wide advisory lock used by participating test suites."""

    def __init__(
        self,
        path: Path,
        *,
        repo_root: Path,
        repository: str = LOCK_REPOSITORY,
        command: Sequence[str] | None = None,
        wait: bool = False,
    ) -> None:
        self.path = path
        self.wait = wait
        self.repo_root = repo_root
        self.repository = repository
        self.command = list(sys.argv if command is None else command)
        self._handle: Any | None = None

    def _read_holder(self) -> str:
        assert self._handle is not None
        self._handle.seek(0)
        raw = self._handle.read().strip()
        if not raw:
            return "holder metadata unavailable"
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return f"unreadable holder metadata: {raw!r}"
        return ", ".join(
            f"{key}={data[key]}"
            for key in ("repository", "pid", "host", "started_at", "worktree", "command")
            if data.get(key) is not None
        )

    def _write_holder(self) -> None:
        assert self._handle is not None
        holder = {
            "schema_version": LOCK_PROTOCOL_VERSION,
            "protocol_version": LOCK_PROTOCOL_VERSION,
            "repository": self.repository,
            "pid": os.getpid(),
            "host": socket.gethostname(),
            "started_at": datetime.now(UTC).isoformat(),
            "worktree": str(self.repo_root),
            "command": self.command,
        }
        self._handle.seek(0)
        self._handle.truncate()
        json.dump(holder, self._handle, sort_keys=True)
        self._handle.write("\n")
        self._handle.flush()
        os.fsync(self._handle.fileno())

    def __enter__(self) -> Self:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = self.path.open("a+", encoding="utf-8")
        try:
            try:
                fcntl.flock(self._handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                busy = f"Full suite already running; active holder: {self._read_holder()}"
                if not self.wait:
                    raise FullSuiteLockBusy(busy) from exc
                print(f"{busy}. Waiting for it to finish.", file=sys.stderr, flush=True)
                fcntl.flock(self._handle, fcntl.LOCK_EX)
            self._write_holder()
            print(f"Acquired full-suite lock: {self.path}", file=sys.stderr, flush=True)
            return self
        except BaseException:
            self._handle.close()
            self._handle = None
            raise

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if self._handle is None:
            return
        try:
            fcntl.flock(self._handle, fcntl.LOCK_UN)
        finally:
            self._handle.close()
            self._handle = None


def full_suite_lock_dir(environ: dict[str, str] | None = None) -> Path:
    """Return the shared, user-scoped full-suite lock directory."""
    env = dict(os.environ) if environ is None else environ
    if override := env.get(LOCK_ENV_VAR):
        return Path(override).expanduser()
    try:
        user_token = str(os.getuid())
    except AttributeError:  # pragma: no cover - exercised only on platforms without getuid.
        user_token = re.sub(r"[^A-Za-z0-9_.-]", "_", getpass.getuser()) or "unknown"
    return Path(tempfile.gettempdir()) / f"full-suite-lock-{user_token}"


def full_suite_lock_path(environ: dict[str, str] | None = None) -> Path:
    """Return the shared lock-file path used across participating repositories."""
    return full_suite_lock_dir(environ) / LOCK_FILENAME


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


def auto_worker_cap() -> int:
    """Bound automatic process fanout independently of the machine's core count."""
    requested = int(os.environ.get(AUTO_WORKER_ENV, str(DEFAULT_AUTO_WORKERS)))
    if requested < 1:
        raise ValueError(f"{AUTO_WORKER_ENV} must be a positive integer")
    return min(requested, os.cpu_count() or 1)


def worker_slot_dir() -> Path:
    if override := os.environ.get(SLOT_DIR_ENV):
        return Path(override)
    return Path.home() / ".cache" / "feedbax-test-slots"


def _announce_wait(free: int) -> None:
    print(f"Waiting for test worker slots: {free} free", file=sys.stderr, flush=True)


def admit_workers(
    want: int,
    *,
    slots: int,
    directory: Path,
    minimum: int,
    on_wait: Callable[[int], None] = _announce_wait,
) -> tuple[IO[bytes], ...]:
    """Lock up to ``want`` of ``slots`` slot files, waiting while fewer than ``minimum`` are free.

    Like a make jobserver token, each slot is one core lent to one worker. The locks are
    ``flock`` locks, so the kernel frees a session's slots when its process exits.
    """
    directory.mkdir(parents=True, exist_ok=True)
    minimum = min(minimum, want)
    announced = False
    while True:
        held: list[IO[bytes]] = []
        for index in range(slots):
            if len(held) == want:
                break
            handle = (directory / f"slot-{index:03d}").open("ab")
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                handle.close()
                continue
            held.append(handle)
        if len(held) >= minimum:
            return tuple(held)
        for handle in held:
            handle.close()
        if not announced:
            on_wait(len(held))
            announced = True
        time.sleep(SLOT_POLL_SECONDS)


_ADMITTED: tuple[IO[bytes], ...] = ()


def auto_worker_count() -> int:
    """Admit this pytest session's automatic workers from the machine-wide slot pool.

    The slots stay held until the process exits. A session started inside an admitted
    session runs on its parent's slots, so it takes one worker without waiting.
    """
    global _ADMITTED
    if _ADMITTED:
        return len(_ADMITTED)
    if os.environ.get(ADMITTED_ENV):
        return 1
    _ADMITTED = admit_workers(
        auto_worker_cap(),
        slots=os.cpu_count() or 1,
        directory=worker_slot_dir(),
        minimum=MINIMUM_ADMITTED_WORKERS,
    )
    os.environ[ADMITTED_ENV] = str(len(_ADMITTED))
    return len(_ADMITTED)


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
        "auto_workers": auto_worker_cap(),
        "native_threads": int(
            os.environ.get("FEEDBAX_TEST_NATIVE_THREADS", str(DEFAULT_NATIVE_THREADS))
        ),
        "cache_disabled": os.environ.get("FEEDBAX_DISABLE_JAX_COMPILATION_CACHE") == "1",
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
        if key.startswith("JAX_")
        or key.startswith("XLA_")
        or key == "FEEDBAX_DISABLE_JAX_COMPILATION_CACHE"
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
        "auto_workers": auto_worker_cap(),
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
    command: Sequence[str],
) -> Path:
    memo_dir.mkdir(parents=True, exist_ok=True)
    path = memo_file(memo_dir, fingerprint)
    tmp_path = path.with_suffix(".tmp")
    data = {
        "status": "green",
        "recorded_at": datetime.now(UTC).isoformat(),
        "fingerprint": fingerprint.payload,
        "command": list(command),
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


def pytest_command(
    pytest_args: Sequence[str],
    *,
    suite_profile: str = "core",
    runner_args: Sequence[str] | None = None,
    collection_roots: Sequence[str] = ("tests",),
) -> list[str]:
    marker_expression = SUITE_MARKER_EXPRESSIONS[suite_profile]
    resolved_runner_args = xdist_args() if runner_args is None else runner_args
    return [
        sys.executable,
        "-m",
        "pytest",
        *collection_roots,
        *resolved_runner_args,
        "-m",
        marker_expression,
        *pytest_args,
    ]


def affected_test_selection(repo_root: Path, base: str) -> dict[str, Any]:
    result = subprocess.run(
        [sys.executable, "-m", "scripts.affected_tests", "--base", base],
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
    tests = gate.get("tests")
    if not isinstance(tests, list) or any(
        not isinstance(path, str)
        or not path.startswith("tests/")
        or ".." in Path(path).parts
        or not (repo_root / path).is_file()
        for path in tests
    ):
        raise RuntimeError("affected-test selection returned invalid Python tests")
    return selection


def parse_args(argv: Sequence[str] | None) -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(
        description="Run the Feedbax full pytest suite with xdist, JAX cache, and green-tree memoization.",
        epilog=(
            f"Automatic workers default to {DEFAULT_AUTO_WORKERS} (FEEDBAX_TEST_AUTO_WORKERS overrides), "
            f"drawn from a pool of one slot per core shared by all sessions on the machine; "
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
        help="Run Python test files affected since this Git commit.",
    )
    parser.add_argument(
        "--affected-tests",
        nargs="+",
        help="Run these already selected Python test files without selecting again.",
    )
    parser.add_argument(
        "--wait",
        action="store_true",
        help="Wait for another run's lock instead of exiting 75.",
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
        selection = {"python": {"scope": "selected", "tests": args.affected_tests, "reason": ""}}
    scope = selection["python"]["scope"] if selection is not None else "all"
    candidate = selection is not None and scope != "all"
    collection_roots = selection["python"]["tests"] if candidate else ["tests"]
    if selection is not None:
        selection = {"base": args.affected_base, **selection}

    runner_args = xdist_args()
    command = pytest_command(
        passthrough,
        suite_profile=args.suite_profile,
        runner_args=runner_args,
        collection_roots=collection_roots,
    )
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
        command.extend(["-p", "scripts.pytest_suite_profile"])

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
                    "command": command,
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

    if candidate and not collection_roots:
        print("No affected Python tests")
        return 0

    lock_path = full_suite_lock_path()
    try:
        with FullSuiteLock(lock_path, repo_root=repo_root, wait=args.wait):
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

            if candidate:
                print(f"Running affected Python suite: {len(collection_roots)} related test files")
            else:
                print("Running:", " ".join(command))
            started = time.perf_counter()
            with owned_suite_temporary_root() as temporary_root:
                env = {**os.environ, "TMPDIR": str(temporary_root)}
                raw_profile = temporary_root / "profile.json"
                if args.profile_json:
                    env["FEEDBAX_SUITE_PROFILE_RAW"] = str(raw_profile)
                result = subprocess.run(
                    command,
                    cwd=repo_root,
                    env=env,
                    check=False,
                )
                if args.profile_json:
                    profile_data = read_suite_profile(raw_profile)
                    write_suite_profile(
                        args.profile_json,
                        profile_data,
                        fingerprint,
                        elapsed_seconds=time.perf_counter() - started,
                        returncode=result.returncode,
                        cleanup_complete=False,
                    )
            if args.profile_json:
                write_suite_profile(
                    args.profile_json,
                    profile_data,
                    fingerprint,
                    elapsed_seconds=time.perf_counter() - started,
                    returncode=result.returncode,
                )
            if (
                result.returncode == 0
                and not args.no_memo
                and not args.profile_json
                and fingerprint.memo_allowed
            ):
                path = write_green_memo(memo_dir, fingerprint, command)
                print(f"Recorded full-suite green memo: {path}")
            return result.returncode
    except FullSuiteLockBusy as error:
        print(error, file=sys.stderr, flush=True)
        return LOCK_BUSY_EXIT


if __name__ == "__main__":
    raise SystemExit(main())
