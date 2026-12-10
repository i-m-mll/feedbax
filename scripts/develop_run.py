"""The develop run: both test groups, whole, on the head of develop, and the merge that broke each failure.

It follows merges to develop as a job of `scripts.post_merge`: the post-merge entry `trigger` leaves a request
and starts `serve` at low CPU priority, and `serve` runs one develop run at a time, at develop's head, starting
another when a merge landed during it. Its state, lock, log and single checkout are under `STATE`; the deploy
does not wait for it.

One call of `develop_run` tests one commit, its run's commit. A commit whose tree already has a green memo is
skipped. Otherwise both groups and Studio's `bun run check` run whole in the job's private checkout, so no merge moves the tree under it. When tests fail, each is rerun alone, first on the head (a test that then passes
is reported as not reproduced), then on the first parent of each first-parent commit back to the last green one;
the commit whose first parent passes introduced the failure. A failing test with no open issue of the develop
run's gets one urgent issue per commit it blames, linked to the issues its merge request delivered, and that merge's
sessions get a message; a test whose open issue blamed another commit gets a comment there instead. An issue of the
develop run's is closed when all its tests pass on develop.

Run it as `python -m scripts.develop_run trigger|serve` from the repository; see `main`.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time
from typing import Literal, Protocol

from ruamel.yaml import YAML

from scripts import post_merge
from scripts.post_merge import Job, Run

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
STATE = Path.home() / ".cache" / "feedbax-develop-run"
SERVE = ("/usr/bin/nice", "/bin/zsh", "-c", "exec uv run --offline python -m scripts.develop_run serve")
"""`serve` from the root checkout, niced so a concurrent deploy slows less. zsh reads the host's shell
environment, which admits each pytest run the develop run starts."""
JOB = Job("Develop run", STATE, SERVE)
CHECK = "web: bun run check"
"""The test id of Studio's structural checks and type check, which the develop run runs as one test."""


@dataclass(frozen=True, order=True)
class Failure:
    group: Group | Literal["check"]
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
    def close(self, issue: str, body: str, commit: str) -> None: ...
    def is_open(self, issue: str) -> bool: ...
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

    def close(self, issue: str, body: str, commit: str) -> None:
        self.comment(issue, body)
        _mandible("issue", "close", issue, "--resolution", "delivered", "--commit", commit)

    def is_open(self, issue: str) -> bool:
        return json.loads(_mandible("issue", "show", issue, "--json"))["status"] == "open"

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

    def check(self) -> int:
        """Run Studio's `bun run check` in the checkout; its exit code."""
        with self.log.open("a", encoding="utf-8") as log:
            log.write("\n$ bun run check\n")
            log.flush()
            return subprocess.run(
                ["bun", "run", "check"], cwd=self.path / "web", stdout=log, stderr=subprocess.STDOUT, check=False, timeout=300,
            ).returncode

    def failing(self, sha: str, failures: Iterable[Failure]) -> set[Failure]:
        """Which of `failures` fail at `sha`. A test absent at `sha` does not fail there."""
        python = self.at(sha)
        still = {failure for failure in failures if failure.group == "check" and self.check()}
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
    issues: list[str] = field(default_factory=list)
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
    unattributed_issues: list[str] = field(default_factory=list)


def _test_lines(failures: Iterable[Failure]) -> str:
    return "\n".join(f"- `{failure.nodeid}` ({failure.group})" for failure in sorted(failures))


Filed = dict[str, dict[str, str]]
"""Each failing test id with an open issue of the develop run's: the issue, the test's group, and the commit the
issue blames for it (empty when no merge explains it)."""


def _read_filed(path: Path, ledger: Ledger) -> Filed:
    """The filed tests whose issues are still open; an issue someone else closed no longer receives failures."""
    filed: Filed = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    open_issues = {issue for issue in {entry["issue"] for entry in filed.values()} if ledger.is_open(issue)}
    return {nodeid: entry for nodeid, entry in filed.items() if entry["issue"] in open_issues}


def _report_failures(
    failures: Sequence[Failure],
    blame: str,
    where: str,
    head: str,
    ledger: Ledger,
    filed: Filed,
    describe: Callable[[list[Failure]], tuple[str, str, Sequence[str]]],
) -> tuple[list[str], list[Failure]]:
    """File one issue for the tests that have none, and comment on the open issue of each test it blamed on another
    commit. Returns the issues that hold `failures` and the tests that are news: filed or newly blamed."""
    new = [failure for failure in failures if failure.nodeid not in filed]
    moved: dict[str, list[Failure]] = {}
    for failure in failures:
        entry = filed.get(failure.nodeid)
        if entry is not None and entry["blame"] != blame:
            moved.setdefault(entry["issue"], []).append(failure)
            entry["blame"] = blame
    issues = {filed[failure.nodeid]["issue"] for failure in failures if failure.nodeid in filed}
    if new:
        issue = ledger.file_issue(*describe(new))
        issues.add(issue)
        filed.update({failure.nodeid: {"issue": issue, "group": failure.group, "blame": blame} for failure in new})
    for issue, tests in moved.items():
        ledger.comment(issue, f"The develop run on {head[:9]} finds these tests failing again, {where}:\n\n{_test_lines(tests)}")
    return sorted(issues), new + [failure for tests in moved.values() for failure in tests]


def _report_culprit(culprit: Culprit, head: str, ledger: Ledger, filed: Filed) -> None:
    """Report the culprit's failures, and message the sessions that held its work units when any is news."""
    origin = culprit.origin
    delivered = ", ".join(f"[issue:{issue}]" for issue in origin.issues) if origin else None

    def describe(new: list[Failure]) -> tuple[str, str, Sequence[str]]:
        title = f"Merge {culprit.commit[:9]} broke {len(new)} test{'s' if len(new) != 1 else ''} on develop"
        body = (
            f"The develop run on {head[:9]} found tests that fail on merge {culprit.commit} "
            f"(\"{culprit.subject}\") and pass on its first parent.\n\n{_test_lines(new)}\n\n"
            + (
                f"The merge delivered {delivered}. Its session repairs or reverts it before other work."
                if delivered
                else "Mandible has no merge request for this commit, so no session was messaged."
            )
        )
        return title, body, origin.issues if origin else ()

    where = f"broken by merge {culprit.commit[:9]} (\"{culprit.subject}\")"
    culprit.issues, news = _report_failures(culprit.failures, culprit.commit, where, head, ledger, filed, describe)
    if not news:
        return
    for session in origin.sessions if origin else ():
        ledger.message(
            session,
            f"The develop run found that merge {culprit.commit[:9]} (\"{culprit.subject}\") broke {len(news)} test(s) "
            f"on develop: issue {', '.join(culprit.issues)}. Repair or revert it before other work.",
        )
        culprit.messaged.append(session)


def _close_passing(filed: Filed, failures: set[Failure], finished: set[str], head: str, ledger: Ledger) -> None:
    """Close each issue of the develop run's whose tests all ran and passed at `head`."""
    failing = {failure.nodeid for failure in failures}
    passing = {nodeid for nodeid, entry in filed.items() if entry["group"] in finished and nodeid not in failing}
    still = {entry["issue"] for nodeid, entry in filed.items() if nodeid not in passing}
    for issue in sorted({filed[nodeid]["issue"] for nodeid in passing} - still):
        tests = sorted(nodeid for nodeid in passing if filed[nodeid]["issue"] == issue)
        ledger.close(issue, f"The develop run on {head[:9]} passes {', '.join(f'`{test}`' for test in tests)}.", head)
    for nodeid in passing:
        del filed[nodeid]


def develop_run(
    run: Run,
    *,
    ledger: Ledger,
    memo_dir: Path | None = None,
    prepare: Prepare = declared_environment,
) -> RunRecord:
    """Test `run`'s commit whole, and on failure attribute, file and message as the module says.

    State (the checkout, logs, run records, the open issues it filed per test) lives in the job's state directory;
    green memos are full_suite's.
    """
    started = time.perf_counter()
    repo, state_dir, head_sha = run.root, run.job.state, run.commit
    memo_dir = memo_dir or Path(
        os.environ.get("FEEDBAX_FULL_SUITE_MEMO_DIR", str(shared_cache_root(repo) / "full_suite_memo"))
    )
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_dir = state_dir / "runs" / f"{stamp}-{head_sha[:9]}"
    run_dir.mkdir(parents=True, exist_ok=True)
    checkout = Checkout(run, state_dir / "checkout", prepare, run_dir / "pytest.log")
    record = RunRecord(head=head_sha, outcome="green", started_at=stamp)

    filed_path = state_dir / "filed.json"
    filed = _read_filed(filed_path, ledger)
    python = checkout.at(head_sha)
    fingerprint = build_fingerprint(checkout.path, suite_profile="core", runner_args=xdist_args())
    failures: set[Failure] = set()
    if has_green_memo(memo_dir, fingerprint):
        record.outcome = "skipped"
    else:
        for group in GROUPS:
            returncode, failed = checkout.pytest(python, group, ["tests"], None)
            record.group_exit_codes[group] = returncode
            failures |= {Failure(group, nodeid) for nodeid in failed}
            if returncode not in PYTEST_FINISHED and not failed:
                failures.add(Failure(group, f"<{group} session exited {returncode}>"))
        record.group_exit_codes["check"] = 1 if checkout.check() else 0
        if record.group_exit_codes["check"]:
            failures.add(Failure("check", CHECK))
        if not failures:
            if fingerprint.memo_allowed:
                write_green_memo(memo_dir, fingerprint, [])
        else:
            record.outcome = "red"
            _attribute(record, repo, checkout, failures, memo_dir, filed, ledger)
    finished = {group for group in (*GROUPS, "check") if record.group_exit_codes.get(group, 0) in PYTEST_FINISHED}
    _close_passing(filed, failures, finished, head_sha, ledger)
    filed_path.parent.mkdir(parents=True, exist_ok=True)
    filed_path.write_text(json.dumps(filed, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    record.wall_seconds = round(time.perf_counter() - started, 1)
    (run_dir / "record.json").write_text(json.dumps(asdict(record), indent=2) + "\n", encoding="utf-8")
    return record


def _attribute(
    record: RunRecord, repo: Path, checkout: Checkout, failures: set[Failure], memo_dir: Path, filed: Filed, ledger: Ledger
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
        _report_culprit(culprit, head.sha, ledger, filed)
        record.culprits.append(culprit)
    record.unattributed = sorted(pending | ended)
    if record.unattributed:
        oldest = candidates[-1].sha[:9] if candidates else head.short

        def describe(new: list[Failure]) -> tuple[str, str, Sequence[str]]:
            return (
                f"Develop fails {len(new)} test(s) that no merge since {oldest} explains",
                f"The develop run on {head.sha[:9]} found failures that still fail on every first-parent commit back "
                f"to {oldest}, or a test session that ended without results.\n\n{_test_lines(new)}",
                (),
            )

        where = f"with no merge since {oldest} that explains them"
        record.unattributed_issues, _ = _report_failures(record.unattributed, "", where, head.sha, ledger, filed, describe)


def serve(
    job: Job, root: Path, ledger: Ledger, *, memo_dir: Path | None = None, prepare: Prepare = declared_environment,
) -> post_merge.Busy | post_merge.Unrequested | post_merge.Done | post_merge.Failed:
    """Run the develop run as `job` at develop's head in `root`, unless a run of it is already going."""
    return post_merge.serve(job, root, lambda run: _report(develop_run(run, ledger=ledger, memo_dir=memo_dir, prepare=prepare)))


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
