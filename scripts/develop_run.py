"""The develop run: both test groups, whole, on the head of develop, and the merge that broke each failure.

It follows merges to develop as a job of `scripts.post_merge`: the post-merge entry `trigger` leaves a request
and starts `serve` at low CPU priority, and `serve` runs one develop run at a time, at develop's head, starting
another when a merge landed during it. Its state, lock, log and single checkout are under `STATE`; the deploy
does not wait for it.

One call of `develop_run` tests one commit, its run's commit. A commit whose tree already has a green memo (a record
that this tree passed both groups whole, with the same lock, environment and selection) is skipped. Otherwise both groups run whole in the job's private checkout, so no merge moves the tree under it. When tests fail, each is rerun alone, first on the head (a test that then passes
is reported as not reproduced), then on the first parent of each first-parent commit back to the last green one;
the commit whose first parent passes introduced the failure. Each such commit gets one urgent issue, linked to
the issues its merge request delivered, and its sessions get a message.

Run it as `python -m scripts.develop_run trigger|serve` from the repository; see `main`.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time
from typing import Any, Protocol

from ruamel.yaml import YAML

from scripts import post_merge
from scripts.post_merge import Job, Run

from scripts.full_suite import (
    GROUPS,
    NO_TESTS_COLLECTED,
    Group,
    configure_native_threads,
    environment,
    owned_suite_temporary_root,
    pytest_command,
)

PLUGIN_DIR = Path(__file__).resolve().parent / "develop_run_plugin"
PLUGIN = "develop_run_failures"
WALK_LIMIT = 30
MERGE_SUBJECT = re.compile(r"^Merge (\S+): ")
PYTEST_FINISHED = {0, 1, NO_TESTS_COLLECTED}
STATE = Path.home() / ".cache" / "feedbax-develop-run"
SERVE = ("/usr/bin/nice", "/bin/zsh", "-c", "exec uv run --offline python -m scripts.develop_run serve")
"""`serve` from the root checkout, niced so a concurrent deploy slows less. zsh reads the host's shell
environment, which admits each pytest run the develop run starts."""
JOB = Job("Develop run", STATE, SERVE)
MEMO_BLOCKING_UNTRACKED = ("conftest.py", "feedbax/", "pyproject.toml", "pytest.ini", "scripts/", "setup.cfg", "tests/", "tox.ini", "uv.lock")
"""Untracked paths that can change what a run tests, so a checkout holding one gets no green memo."""


@dataclass(frozen=True, order=True)
class Failure:
    group: Group
    nodeid: str


@dataclass(frozen=True)
class Commit:
    sha: str
    tree: str
    parents: tuple[str, ...]
    subject: str

    @property
    def short(self) -> str:
        return self.sha[:9]


@dataclass(frozen=True)
class Origin:
    """The issues a merge delivered and the agent refs of the sessions that held their work units."""

    issues: tuple[str, ...]
    sessions: tuple[str, ...]


class Ledger(Protocol):
    def origin(self, commit: Commit) -> Origin | None: ...
    def file_issue(self, title: str, body: str, caused_by: Sequence[str]) -> str: ...
    def comment(self, issue: str, body: str) -> None: ...
    def message(self, agent_ref: str, text: str) -> None: ...


def _mandible(*args: str) -> str:
    result = subprocess.run(["mandible", *args], capture_output=True, text=True, check=False, timeout=60)
    if result.returncode != 0:
        raise RuntimeError(f"mandible {' '.join(args[:3])} failed: {result.stderr.strip() or result.stdout.strip()}")
    return result.stdout


@dataclass(frozen=True)
class MandibleLedger:
    """Mandible reached through its CLI. A merge commit's subject names its branch; the branch's work units name
    their merge requests, and a request whose merge head is the commit's second parent is the commit's request."""

    project: str

    def origin(self, commit: Commit) -> Origin | None:
        match = MERGE_SUBJECT.match(commit.subject)
        if len(commit.parents) != 2 or match is None:
            return None
        units = json.loads(_mandible("work-unit", "find", "--repo", self.project, "--branch", match[1]))["work_units"]
        landed = [unit for unit in units if unit.get("request_id") and self._merge_head(unit["request_id"]) == commit.parents[1]]
        if not landed:
            return None
        return Origin(
            issues=tuple(dict.fromkeys(unit["issue_id"] for unit in landed)),
            sessions=tuple(dict.fromkeys(unit["responsibility_session_id"] for unit in landed if unit.get("responsibility_session_id"))),
        )

    def _merge_head(self, request_id: str) -> str | None:
        shown = json.loads(_mandible("request", "show", request_id, "--json"))
        return shown.get("request", shown).get("merge_head_sha")

    def file_issue(self, title: str, body: str, caused_by: Sequence[str]) -> str:
        created = json.loads(
            _mandible(
                "issue", "new", "--project", self.project, "--kind", "bug", "--priority", "urgent",
                "--tag", "test", "--title", title, "--message", body, "--json",
            )
        )
        issue_id = created["display_id"]
        if caused_by:
            _mandible("issue", "link", issue_id, *caused_by, "--type", "caused_by")
        return issue_id

    def comment(self, issue: str, body: str) -> None:
        _mandible("issue", "comment", "add", issue, "--message", body)

    def message(self, agent_ref: str, text: str) -> None:
        _mandible("message", "send", "--to", agent_ref, "--message", text)


Prepare = Callable[[Path], Path]


def declared_environment(checkout: Path) -> Path:
    """Run the checkout's own `.worktree.yaml` setup, which installs what a worktree of that commit has, and
    return the interpreter of its environment."""
    setup = YAML(typ="safe").load((checkout / ".worktree.yaml").read_text(encoding="utf-8"))["setup"]
    env = {key: value for key, value in os.environ.items() if key not in {"VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT"}}
    result = subprocess.run(
        ["bash", "-c", setup], cwd=checkout, env=env, capture_output=True, text=True, check=False, timeout=900,
    )
    if result.returncode != 0:
        raise RuntimeError(f"setup failed in {checkout}: {(result.stderr or result.stdout).strip()[-2000:]}")
    return checkout / ".venv" / "bin" / "python"


def _git(cwd: Path, *args: str) -> str:
    result = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=False, timeout=120)
    if result.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed in {cwd}: {result.stderr.strip()}")
    return result.stdout


def first_parent_history(repo: Path, head: str, limit: int) -> list[Commit]:
    out = _git(repo, "log", "--first-parent", f"-n{limit}", "--format=%H%x00%T%x00%P%x00%s%x1e", head)
    commits = []
    for record in out.split("\x1e"):
        if record.strip():
            sha, tree, parents, subject = record.strip("\n").split("\x00")
            commits.append(Commit(sha, tree, tuple(parents.split()), subject))
    return commits


def group_pytest_args(group: Group, roots: Sequence[str]) -> list[str]:
    """The arguments after the interpreter of the develop run's pytest session for `group` over `roots`."""
    return pytest_command(["--continue-on-collection-errors", "-p", PLUGIN], collection_roots=roots, group=group)[1:]


def _clean_tree(checkout: Path) -> str | None:
    """The checkout's tree, or None when it has a change that a run would test."""
    status = _git(checkout, "status", "--porcelain=v1", "-z", "--untracked-files=all")
    for record in filter(None, status.split("\0")):
        if record[:2] != "??" or any(
            record[3:] == path.rstrip("/") or record[3:].startswith(path) for path in MEMO_BLOCKING_UNTRACKED
        ):
            return None
    return _git(checkout, "rev-parse", "HEAD^{tree}").strip()


def fingerprint(checkout: Path) -> dict[str, Any] | None:
    """What a green memo of the checkout certifies: its tree, its lock, the environment and each group's pytest
    arguments (whose marker expressions say whether `optional_mjx` and `distribution` tests ran). None when a memo
    could not certify the run: the tree is dirty, PYTEST_ADDOPTS changes the selection, or a version is unknown."""
    tree = _clean_tree(checkout)
    lock = checkout / "uv.lock"
    if tree is None or os.environ.get("PYTEST_ADDOPTS") or not lock.is_file():
        return None
    payload = {
        "git_tree": tree,
        "uv_lock_sha256": hashlib.sha256(lock.read_bytes()).hexdigest(),
        **environment(),
        "groups": {group: group_pytest_args(group, ["tests"]) for group in GROUPS},
    }
    if not all(payload[key] for key in ("python_version", "jax_version", "jaxlib_version")):
        return None
    return payload


def _memo_path(memo_dir: Path, payload: dict[str, Any]) -> Path:
    key = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return memo_dir / f"{key}.json"


def has_green_memo(memo_dir: Path, payload: dict[str, Any]) -> bool:
    path = _memo_path(memo_dir, payload)
    try:
        return json.loads(path.read_text(encoding="utf-8"))["fingerprint"] == payload
    except (OSError, json.JSONDecodeError, KeyError):
        return False


def write_green_memo(memo_dir: Path, payload: dict[str, Any]) -> None:
    memo_dir.mkdir(parents=True, exist_ok=True)
    path = _memo_path(memo_dir, payload)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps({"recorded_at": datetime.now(UTC).isoformat(), "fingerprint": payload}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def green_trees(memo_dir: Path) -> set[str]:
    """Trees with a green memo."""
    trees = set()
    for path in memo_dir.glob("*.json"):
        try:
            trees.add(json.loads(path.read_text(encoding="utf-8"))["fingerprint"]["git_tree"])
        except (OSError, json.JSONDecodeError, KeyError):
            continue
    return trees


@dataclass
class Checkout:
    """The job's private checkout, which `Run.checkout` keeps; it reaches every commit of develop."""

    run: Run
    path: Path
    prepare: Prepare
    log: Path

    def at(self, sha: str) -> Path:
        """Check out `sha` with its own environment, and return that environment's interpreter."""
        replace(self.run, commit=sha).checkout(self.path)
        return self.prepare(self.path)

    def pytest(self, python: Path, group: Group, roots: Sequence[str], wanted: Iterable[str] | None) -> tuple[int, set[str]]:
        """Run `group` over `roots` (only the `wanted` node IDs, when given); its exit code and failed node IDs."""
        configure_native_threads()
        with owned_suite_temporary_root() as temporary_root:
            report = temporary_root / "failed.json"
            env = {
                **os.environ,
                "TMPDIR": str(temporary_root),
                "PYTHONPATH": os.pathsep.join(filter(None, [str(PLUGIN_DIR), os.environ.get("PYTHONPATH")])),
                "FEEDBAX_DEVELOP_RUN_REPORT": str(report),
            }
            if wanted is not None:
                wanted_path = temporary_root / "wanted.json"
                wanted_path.write_text(json.dumps(sorted(wanted)), encoding="utf-8")
                env["FEEDBAX_DEVELOP_RUN_WANTED"] = str(wanted_path)
            command = [str(python), *group_pytest_args(group, roots)]
            with self.log.open("a", encoding="utf-8") as log:
                log.write(f"\n$ {' '.join(command)}\n")
                log.flush()
                returncode = subprocess.run(command, cwd=self.path, env=env, stdout=log, stderr=subprocess.STDOUT, check=False).returncode
            failed = set(json.loads(report.read_text(encoding="utf-8"))) if report.exists() else set()
        return returncode, failed

    def failing(self, sha: str, failures: Iterable[Failure]) -> set[Failure]:
        """Which of `failures` fail at `sha`. A test absent at `sha` does not fail there."""
        python = self.at(sha)
        still = set()
        for group in GROUPS:
            wanted = {failure.nodeid for failure in failures if failure.group == group}
            roots = sorted({nodeid.split("::")[0] for nodeid in wanted if (self.path / nodeid.split("::")[0]).exists()})
            if not roots:
                continue
            returncode, failed = self.pytest(python, group, roots, wanted)
            hit = wanted if returncode not in PYTEST_FINISHED else wanted & failed
            still |= {Failure(group, nodeid) for nodeid in hit}
        return still


@dataclass
class Culprit:
    commit: str
    subject: str
    failures: list[Failure]
    origin: Origin | None
    issue: str | None = None
    messaged: list[str] = field(default_factory=list)


@dataclass
class RunRecord:
    head: str
    outcome: str
    started_at: str
    wall_seconds: float = 0.0
    last_green: str | None = None
    group_exit_codes: dict[str, int] = field(default_factory=dict)
    not_reproduced: list[Failure] = field(default_factory=list)
    culprits: list[Culprit] = field(default_factory=list)
    unattributed: list[Failure] = field(default_factory=list)
    unattributed_issue: str | None = None


def _test_lines(failures: Iterable[Failure]) -> str:
    return "\n".join(f"- `{failure.nodeid}` ({failure.group})" for failure in sorted(failures))


def _report_culprit(culprit: Culprit, head: Commit, ledger: Ledger, filed_dir: Path) -> None:
    """File the culprit's issue, or comment on the one already filed for it with any newly attributed tests,
    and message the sessions that held its work units."""
    record_path = filed_dir / f"{culprit.commit}.json"
    filed = json.loads(record_path.read_text(encoding="utf-8")) if record_path.exists() else None
    known = set(filed["tests"]) if filed else set()
    new = [failure for failure in culprit.failures if failure.nodeid not in known]
    if not new:
        culprit.issue = filed["issue"]
        return
    origin = culprit.origin
    delivered = ", ".join(f"[issue:{issue}]" for issue in origin.issues) if origin else None
    if filed is None:
        title = f"Merge {culprit.commit[:9]} broke {len(new)} test{'s' if len(new) != 1 else ''} on develop"
        body = (
            f"The develop run on {head.sha[:9]} found tests that fail on merge {culprit.commit} "
            f"(\"{culprit.subject}\") and pass on its first parent.\n\n{_test_lines(new)}\n\n"
            + (
                f"The merge delivered {delivered}. Its session repairs or reverts it before other work."
                if delivered
                else "Mandible has no merge request for this commit, so no session was messaged."
            )
        )
        culprit.issue = ledger.file_issue(title, body, origin.issues if origin else ())
    else:
        culprit.issue = filed["issue"]
        ledger.comment(culprit.issue, f"The develop run on {head.sha[:9]} attributes more failures to this merge:\n\n{_test_lines(new)}")
    record_path.parent.mkdir(parents=True, exist_ok=True)
    record_path.write_text(
        json.dumps({"issue": culprit.issue, "tests": sorted(known | {failure.nodeid for failure in new})}), encoding="utf-8"
    )
    for session in origin.sessions if origin else ():
        ledger.message(
            session,
            f"The develop run found that merge {culprit.commit[:9]} (\"{culprit.subject}\") broke {len(new)} test(s) "
            f"on develop: issue {culprit.issue}. Repair or revert it before other work.",
        )
        culprit.messaged.append(session)


def develop_run(
    run: Run,
    *,
    ledger: Ledger,
    prepare: Prepare = declared_environment,
) -> RunRecord:
    """Test `run`'s commit whole, and on failure attribute, file and message as the module says.

    State (the checkout, logs, run records, green memos, the issues filed per merge) lives in the job's state directory.
    """
    started = time.perf_counter()
    repo, state_dir, head_sha = run.root, run.job.state, run.commit
    memo_dir = state_dir / "green"
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_dir = state_dir / "runs" / f"{stamp}-{head_sha[:9]}"
    run_dir.mkdir(parents=True, exist_ok=True)
    checkout = Checkout(run, state_dir / "checkout", prepare, run_dir / "pytest.log")
    record = RunRecord(head=head_sha, outcome="green", started_at=stamp)

    python = checkout.at(head_sha)
    certified = fingerprint(checkout.path)
    if certified is not None and has_green_memo(memo_dir, certified):
        record.outcome = "skipped"
    else:
        failures: set[Failure] = set()
        for group in GROUPS:
            returncode, failed = checkout.pytest(python, group, ["tests"], None)
            record.group_exit_codes[group] = returncode
            failures |= {Failure(group, nodeid) for nodeid in failed}
            if returncode not in PYTEST_FINISHED and not failed:
                failures.add(Failure(group, f"<{group} session exited {returncode}>"))
        if not failures:
            if certified is not None:
                write_green_memo(memo_dir, certified)
        else:
            record.outcome = "red"
            _attribute(record, repo, checkout, failures, memo_dir, state_dir / "filed", ledger)
    record.wall_seconds = round(time.perf_counter() - started, 1)
    (run_dir / "record.json").write_text(json.dumps(asdict(record), indent=2) + "\n", encoding="utf-8")
    return record


def _attribute(
    record: RunRecord, repo: Path, checkout: Checkout, failures: set[Failure], memo_dir: Path, filed_dir: Path, ledger: Ledger
) -> None:
    history = first_parent_history(repo, record.head, WALK_LIMIT + 1)
    head = history[0]
    green = green_trees(memo_dir)
    green_index = next((i for i, commit in enumerate(history) if i > 0 and commit.tree in green), None)
    if green_index is not None:
        record.last_green = history[green_index].sha
    ended = {failure for failure in failures if failure.nodeid.startswith("<")}
    confirmed = ended | checkout.failing(head.sha, failures - ended)
    record.not_reproduced = sorted(failures - confirmed)
    pending = confirmed - ended
    blame: dict[str, list[Failure]] = {}
    candidates = history[: green_index if green_index is not None else WALK_LIMIT]
    for i, commit in enumerate(candidates):
        if not pending:
            break
        if i + 1 == green_index or len(commit.parents) == 0:
            still: set[Failure] = set()
        elif i + 1 < len(history):
            still = checkout.failing(history[i + 1].sha, pending)
        else:
            break
        if pending - still:
            blame[commit.sha] = sorted(pending - still)
        pending = still
    by_sha = {commit.sha: commit for commit in history}
    for sha, blamed in blame.items():
        commit = by_sha[sha]
        culprit = Culprit(sha, commit.subject, blamed, ledger.origin(commit))
        _report_culprit(culprit, head, ledger, filed_dir)
        record.culprits.append(culprit)
    record.unattributed = sorted(pending | ended)
    if record.unattributed:
        oldest = candidates[-1].sha[:9] if candidates else head.short
        record.unattributed_issue = ledger.file_issue(
            f"Develop fails {len(record.unattributed)} test(s) that no merge since {oldest} explains",
            f"The develop run on {head.sha[:9]} found failures that still fail on every first-parent commit back "
            f"to {oldest}, or a test session that ended without results.\n\n{_test_lines(record.unattributed)}",
            (),
        )


def serve(
    job: Job, root: Path, ledger: Ledger, *, prepare: Prepare = declared_environment,
) -> post_merge.Busy | post_merge.Unrequested | post_merge.Done | post_merge.Failed:
    """Run the develop run as `job` at develop's head in `root`, unless a run of it is already going."""
    return post_merge.serve(job, root, lambda run: _report(develop_run(run, ledger=ledger, prepare=prepare)))


def _report(record: RunRecord) -> None:
    print(json.dumps(asdict(record), indent=2), flush=True)


def main(argv: Sequence[str] | None = None) -> int:
    """`python -m scripts.develop_run trigger|serve [--project feedbax]`, from the repository.

    `trigger` is the post-merge entry: on the root checkout at develop it records the merge and starts `serve`.
    `serve` runs the develop run, printing its record; it exits 2 when pytest would not be admitted, 1 when the
    run itself failed (filed in the ledger), and 0 otherwise, red tests included, which it files itself.
    """
    parser = argparse.ArgumentParser(description="Run both test groups whole on the head of develop and attribute failures.")
    parser.add_argument("command", choices=("trigger", "serve"))
    parser.add_argument("--project", default="feedbax", help="The repository's Mandible project.")
    args = parser.parse_args(argv)
    if args.command == "trigger":
        post_merge.trigger(JOB, Path.cwd())
        return 0
    if "admit_pytest" not in os.environ.get("PYTEST_PLUGINS", "") and "ADMIT_LEASE" not in os.environ:
        print(f"develop run: pytest is not admitted; start it as {shlex.join(SERVE)}", file=sys.stderr)
        return 2
    result = serve(JOB, post_merge.repository(Path.cwd()), MandibleLedger(args.project))
    return 1 if isinstance(result, post_merge.Failed) else 0


if __name__ == "__main__":
    raise SystemExit(main())
