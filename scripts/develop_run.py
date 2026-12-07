"""The develop run: both test groups, whole, on the head of develop, and the merge that broke each failure.

One call of `develop_run` tests one commit, the branch's head when it is called. A head whose tree already has
a green memo is skipped. Otherwise both groups run whole in a clone of the repository that belongs to the run, so
no merge moves the tree under it. When tests fail, each is rerun alone, first on the head (a test that then passes
is reported as not reproduced), then on the first parent of each first-parent commit back to the last green one;
the commit whose first parent passes introduced the failure. Each such commit gets one urgent issue, linked to
the issues its merge request delivered, and its sessions get a message.

Run it as `python -m scripts.develop_run` from any checkout of the repository; see `main`.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Protocol

from ruamel.yaml import YAML

from scripts.full_suite import (
    GROUPS,
    NO_TESTS_COLLECTED,
    Group,
    build_fingerprint,
    configure_native_threads,
    has_green_memo,
    owned_suite_temporary_root,
    pytest_command,
    shared_cache_root,
    write_green_memo,
    xdist_args,
)

PLUGIN_DIR = Path(__file__).resolve().parent / "develop_run_plugin"
PLUGIN = "develop_run_failures"
WALK_LIMIT = 30
MERGE_SUBJECT = re.compile(r"^Merge (\S+): ")
PYTEST_FINISHED = {0, 1, NO_TESTS_COLLECTED}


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


def green_trees(memo_dir: Path) -> set[str]:
    """Trees with a green memo of a whole core run."""
    trees = set()
    for path in memo_dir.glob("*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        fingerprint = data.get("fingerprint", {})
        if (
            data.get("status") == "green"
            and fingerprint.get("suite_profile") == "core"
            and not fingerprint.get("pytest_args")
            and "affected_selection" not in fingerprint
        ):
            trees.add(fingerprint["git_tree"])
    return trees


@dataclass
class Checkout:
    """The run's own clone of `repo`. It shares the repository's objects, so any of its commits checks out
    without a fetch."""

    repo: Path
    path: Path
    prepare: Prepare
    log: Path

    def at(self, sha: str) -> Path:
        """Check out `sha` with its own environment, and return that environment's interpreter."""
        if not (self.path / ".git").exists():
            self.path.parent.mkdir(parents=True, exist_ok=True)
            _git(self.repo, "clone", "--quiet", "--shared", "--no-checkout", str(self.repo), str(self.path))
        _git(self.path, "checkout", "--quiet", "--detach", "--force", sha)
        _git(self.path, "clean", "-ffdq")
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
            command = [
                str(python),
                *pytest_command(["--continue-on-collection-errors", "-p", PLUGIN], collection_roots=roots, group=group)[1:],
            ]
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
    repo: Path,
    *,
    ledger: Ledger,
    branch: str = "develop",
    state_dir: Path | None = None,
    memo_dir: Path | None = None,
    prepare: Prepare = declared_environment,
) -> RunRecord:
    """Test the head of `branch` in `repo` whole, and on failure attribute, file and message as the module says.

    State (the clone, logs, run records, the issues filed per merge) lives in `state_dir`, by default beside the
    repository's other test caches; green memos are full_suite's.
    """
    started = time.perf_counter()
    cache = shared_cache_root(repo)
    state_dir = state_dir or cache / "develop_run"
    memo_dir = memo_dir or Path(os.environ.get("FEEDBAX_FULL_SUITE_MEMO_DIR", str(cache / "full_suite_memo")))
    head_sha = _git(repo, "rev-parse", "--verify", f"{branch}^{{commit}}").strip()
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_dir = state_dir / "runs" / f"{stamp}-{head_sha[:9]}"
    run_dir.mkdir(parents=True, exist_ok=True)
    checkout = Checkout(repo, state_dir / "checkout", prepare, run_dir / "pytest.log")
    record = RunRecord(head=head_sha, outcome="green", started_at=stamp)

    python = checkout.at(head_sha)
    fingerprint = build_fingerprint(checkout.path, suite_profile="core", runner_args=xdist_args())
    if has_green_memo(memo_dir, fingerprint):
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
            if fingerprint.memo_allowed:
                write_green_memo(memo_dir, fingerprint, [])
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


def main(argv: Sequence[str] | None = None) -> int:
    """`python -m scripts.develop_run [--repo PATH] [--branch develop] [--project feedbax]`.

    Exit status: 0 when the head is green or already had a green memo, 1 when tests fail.
    """
    parser = argparse.ArgumentParser(description="Run both test groups whole on the head of develop and attribute failures.")
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--branch", default="develop")
    parser.add_argument("--project", default="feedbax", help="The repository's Mandible project.")
    args = parser.parse_args(argv)
    if "admit_pytest" not in os.environ.get("PYTEST_PLUGINS", "") and "ADMIT_LEASE" not in os.environ:
        print("develop run: pytest is not admitted; run it from a shell that loads shell-env, or under `admit run`", file=sys.stderr)
        return 2
    repo = Path(_git(args.repo, "rev-parse", "--show-toplevel").strip())
    record = develop_run(repo, ledger=MandibleLedger(args.project), branch=args.branch)
    print(json.dumps(asdict(record), indent=2))
    return 1 if record.outcome == "red" else 0


if __name__ == "__main__":
    raise SystemExit(main())
