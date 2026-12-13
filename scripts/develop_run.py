"""The develop run: both test groups, whole, on the head of develop, and one open issue for each cause of failure.

It follows merges to develop as a job of `scripts.post_merge`: the post-merge entry `trigger` leaves a request
and starts `serve` at low CPU priority, and `serve` runs one develop run at a time, at develop's head, starting
another when a merge landed during it. Its state, lock, log, single checkout and findings are under `STATE`; the
deploy does not wait for it.

One call of `develop_run` tests one commit, its run's commit. A commit whose tree already has a green memo is
skipped. Otherwise both groups run whole in the job's private checkout, so no merge moves the tree under it.

The run keeps findings: a finding is one cause, its tests, one issue, and the session that answers for it. A
cause is a merge (tests that fail on it and pass on its first parent), unexplained (tests that first failed
together and that no merge in the walk explains, or a test session that ended without results), or one flaky test
(it failed in the whole run and passed alone). Each run drops the findings whose issues were closed, removes from
merge and unexplained findings the tests that passed in a finished group, and closes the issues left with none.
A failing test that an open finding knows is not rerun; each other one is rerun alone on the head, and bisected
over the first parent of each first-parent commit back to the last green one when it fails again.

A merge finding is sent to the session that answers for the merge's request. A session is started for a finding
nobody answers for: no request, a message that reached no session or is still undelivered at a later run, or a
flaky test that failed again.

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
import shutil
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
KEPT_RUNS = 30
"""Run folders kept, newest first: about two days of merges, enough to read the log of the run that filed a
finding still open."""
MERGE_SUBJECT = re.compile(r"^Merge (\S+): ")
PYTEST_FINISHED = {0, 1, NO_TESTS_COLLECTED}
STATE = Path.home() / ".cache" / "feedbax-develop-run"
SERVE = ("/usr/bin/nice", "/bin/zsh", "-c", "exec uv run --offline python -m scripts.develop_run serve")
"""`serve` from the root checkout, niced so a concurrent deploy slows less. zsh reads the host's shell
environment, which admits each pytest run the develop run starts."""
JOB = Job("Develop run", STATE, SERVE)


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
    """The issues a merge delivered and its merge request."""

    issues: tuple[str, ...]
    request: str | None


@dataclass(frozen=True)
class Told:
    """A message sent to the session that answers for a request: its id, the ref it resolved to, and its reach."""

    message: str
    recipient: str
    reach: str


@dataclass(frozen=True)
class Unanswered:
    """No session answers for the request a message was addressed to."""


@dataclass(frozen=True)
class Started:
    """A session started for a finding, by its agent ref."""

    ref: str


@dataclass(frozen=True)
class Refused:
    """A session start that `agent-spawn` refused, with what it said; no session was started."""

    reason: str


Priority = Literal["high", "urgent"]
UNREACHED = {"ended", "unknown"}
"""Reaches of a message that no session will read unless something resumes it."""


class Ledger(Protocol):
    """Mandible, and the sessions the develop run starts."""

    def origin(self, commit: Commit) -> Origin | None: ...
    def file_issue(self, title: str, body: str, priority: Priority, caused_by: Sequence[str]) -> str: ...
    def comment(self, issue: str, body: str) -> None: ...
    def is_open(self, issue: str) -> bool: ...
    def close(self, issue: str, body: str) -> None: ...
    def tell(self, request: str, text: str) -> Told | Unanswered: ...
    def reach(self, message: str) -> str: ...
    def start_session(self, label: str, prompt: str) -> Started | Refused: ...


def _run(*args: str, timeout: float = 60) -> subprocess.CompletedProcess[str]:
    return subprocess.run(list(args), capture_output=True, text=True, check=False, timeout=timeout)


def _failure(args: Sequence[str], result: subprocess.CompletedProcess[str]) -> str:
    return f"{' '.join(args[:4])} failed: {result.stderr.strip() or result.stdout.strip()}"


def _mandible(*args: str) -> str:
    result = _run("mandible", *args)
    if result.returncode != 0:
        raise RuntimeError(_failure(["mandible", *args], result))
    return result.stdout


@dataclass(frozen=True)
class MandibleLedger:
    """Mandible reached through its CLI. A merge commit's subject names its branch; the branch's work units name
    their merge requests, and a request whose merge head is the commit's second parent is the commit's request.
    Sessions are started in the Claude desktop app with `agent-spawn`, in `repository`."""

    project: str
    repository: Path

    def origin(self, commit: Commit) -> Origin | None:
        match = MERGE_SUBJECT.match(commit.subject)
        if len(commit.parents) != 2 or match is None:
            return None
        units = json.loads(_mandible("work-unit", "find", "--repo", self.project, "--branch", match[1]))["work_units"]
        landed = [unit for unit in units if unit.get("request_id") and self._merge_head(unit["request_id"]) == commit.parents[1]]
        if not landed:
            return None
        return Origin(issues=tuple(dict.fromkeys(unit["issue_id"] for unit in landed)), request=landed[0]["request_id"])

    def _merge_head(self, request_id: str) -> str | None:
        shown = json.loads(_mandible("request", "show", request_id, "--json"))
        return shown.get("request", shown).get("merge_head_sha")

    def file_issue(self, title: str, body: str, priority: Priority, caused_by: Sequence[str]) -> str:
        created = json.loads(
            _mandible(
                "issue", "new", "--project", self.project, "--kind", "bug", "--priority", priority,
                "--tag", "develop-run", "--title", title, "--message", body, "--json",
            )
        )
        issue_id = created["display_id"]
        if caused_by:
            _mandible("issue", "link", issue_id, *caused_by, "--type", "caused_by")
        return issue_id

    def comment(self, issue: str, body: str) -> None:
        _mandible("issue", "comment", "add", issue, "--message", body)

    def is_open(self, issue: str) -> bool:
        return json.loads(_mandible("issue", "show", issue, "--json"))["status"] == "open"

    def close(self, issue: str, body: str) -> None:
        self.comment(issue, body)
        _mandible("issue", "close", issue, "--resolution", "delivered")

    def tell(self, request: str, text: str) -> Told | Unanswered:
        args = ("mandible", "message", "send", "--to", f"request:{request}", "--message", text, "--json")
        result = _run(*args)
        if result.returncode != 0:
            if "code=unanswered_request" in result.stderr:
                return Unanswered()
            raise RuntimeError(_failure(args, result))
        sent = json.loads(result.stdout)["message"]
        return Told(sent["short_id"], sent["recipient_agent_ref"], sent["reach"]["kind"])

    def reach(self, message: str) -> str:
        return json.loads(_mandible("message", "status", message, "--json"))["message"]["reach"]["kind"]

    def start_session(self, label: str, prompt: str) -> Started | Refused:
        args = (
            "agent-spawn", "create", "--surface", "app", "--provider", "claude", "--agent", "coordinator",
            "--cwd", str(self.repository), "--label", label, prompt,
        )
        result = _run(*args, timeout=180)
        if result.returncode != 0:
            return Refused(result.stderr.strip() or result.stdout.strip())
        refs = [line.split(":", 1)[1].strip() for line in result.stdout.splitlines() if line.startswith("ref:")]
        if len(refs) != 1:
            raise RuntimeError(f"agent-spawn create printed no single ref: line: {result.stdout.strip()}")
        return Started(refs[0])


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


@dataclass(frozen=True)
class Merge:
    """Tests that fail on `commit` and pass on its first parent."""

    commit: str
    subject: str
    request: str | None


@dataclass(frozen=True)
class Unexplained:
    """Tests that first failed together on `head` and that no merge in the walk explains."""

    head: str


@dataclass(frozen=True)
class Flaky:
    """One test that failed in the whole run and passed alone on the same commit."""


Cause = Merge | Unexplained | Flaky


@dataclass
class Finding:
    """One cause, its tests, its issue, and whom the develop run told: the message sent to the merge's request,
    whether it was delivered, and the session it started, at most one."""

    cause: Cause
    issue: str
    tests: list[Failure]
    message: str | None = None
    delivered: bool = False
    session: str | None = None

    def to_json(self) -> dict:
        kind = {Merge: "merge", Unexplained: "unexplained", Flaky: "flaky"}[type(self.cause)]
        return {
            "cause": {"kind": kind, **asdict(self.cause)},
            "issue": self.issue,
            "tests": [asdict(test) for test in sorted(self.tests)],
            "message": self.message,
            "delivered": self.delivered,
            "session": self.session,
        }

    @classmethod
    def from_json(cls, data: dict) -> Finding:
        fields = dict(data["cause"])
        cause = {"merge": Merge, "unexplained": Unexplained, "flaky": Flaky}[fields.pop("kind")](**fields)
        tests = [Failure(test["group"], test["nodeid"]) for test in data["tests"]]
        return cls(cause, data["issue"], tests, data["message"], data["delivered"], data["session"])


@dataclass
class Findings:
    """The findings whose issues the develop run last saw open, kept in the job's state directory."""

    path: Path
    open: list[Finding]

    @classmethod
    def load(cls, path: Path) -> Findings:
        data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
        return cls(path, [Finding.from_json(item) for item in data])

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps([finding.to_json() for finding in self.open], indent=2) + "\n", encoding="utf-8")
        temporary.replace(self.path)

    def known(self) -> set[Failure]:
        return {test for finding in self.open for test in finding.tests}


@dataclass
class RunRecord:
    head: str
    outcome: str
    started_at: str
    wall_seconds: float = 0.0
    last_green: str | None = None
    group_exit_codes: dict[str, int] = field(default_factory=dict)
    known: list[Failure] = field(default_factory=list)
    not_reproduced: list[Failure] = field(default_factory=list)
    blamed: dict[str, list[Failure]] = field(default_factory=dict)
    unattributed: list[Failure] = field(default_factory=list)
    filed: list[str] = field(default_factory=list)
    closed: list[str] = field(default_factory=list)
    sessions: dict[str, str] = field(default_factory=dict)


def _test_lines(failures: Iterable[Failure]) -> str:
    return "\n".join(f"- `{failure.nodeid}` ({failure.group})" for failure in sorted(failures))


def _ended(group: Group) -> Failure:
    return Failure(group, f"<{group} session ended without results>")


def develop_run(
    run: Run,
    *,
    ledger: Ledger,
    memo_dir: Path | None = None,
    prepare: Prepare = declared_environment,
) -> RunRecord:
    """Test `run`'s commit whole, and reconcile the findings with what it observed, as the module says.

    State (the checkout, logs, run records, the findings) lives in the job's state directory; green memos are
    full_suite's.
    """
    started = time.perf_counter()
    repo, state_dir, head_sha = run.root, run.job.state, run.commit
    memo_dir = memo_dir or Path(
        os.environ.get("FEEDBAX_FULL_SUITE_MEMO_DIR", str(shared_cache_root(repo) / "full_suite_memo"))
    )
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_dir = new_run_folder(state_dir / "runs", f"{stamp}-{head_sha[:9]}")
    checkout = Checkout(run, state_dir / "checkout", prepare, run_dir / "pytest.log")
    record = RunRecord(head=head_sha, outcome="green", started_at=stamp)
    findings = Findings.load(state_dir / "findings.json")
    findings.open = [finding for finding in findings.open if ledger.is_open(finding.issue)]
    findings.save()

    python = checkout.at(head_sha)
    fingerprint = build_fingerprint(checkout.path, suite_profile="core", runner_args=xdist_args())
    failures: set[Failure] = set()
    finished: set[Group]
    if has_green_memo(memo_dir, fingerprint):
        record.outcome = "skipped"
        finished = set(GROUPS)
    else:
        for group in GROUPS:
            returncode, failed = checkout.pytest(python, group, ["tests"], None)
            record.group_exit_codes[group] = returncode
            failures |= {Failure(group, nodeid) for nodeid in failed}
            if returncode not in PYTEST_FINISHED and not failed:
                failures.add(_ended(group))
        finished = {group for group in GROUPS if record.group_exit_codes[group] in PYTEST_FINISHED}
        if failures:
            record.outcome = "red"
        elif fingerprint.memo_allowed:
            write_green_memo(memo_dir, fingerprint, [])
    _leave_passing(findings, failures, finished, head_sha, ledger, record)
    if failures:
        _follow_up(findings, failures, head_sha, ledger, record)
        unknown = failures - findings.known()
        record.known = sorted(failures - unknown)
        if unknown:
            _attribute(record, repo, checkout, unknown, memo_dir, findings, ledger)
    record.wall_seconds = round(time.perf_counter() - started, 1)
    (run_dir / "record.json").write_text(json.dumps(asdict(record), indent=2) + "\n", encoding="utf-8")
    return record


def new_run_folder(runs: Path, name: str) -> Path:
    """Make run folder `name`, whose names sort by start time, and remove all but the newest `KEPT_RUNS`."""
    folder = runs / name
    folder.mkdir(parents=True, exist_ok=True)
    for old in sorted(runs.iterdir(), reverse=True)[KEPT_RUNS:]:
        shutil.rmtree(old)
    return folder


def _leave_passing(
    findings: Findings, failures: set[Failure], finished: set[Group], head: str, ledger: Ledger, record: RunRecord
) -> None:
    """Remove from each merge or unexplained finding the tests that passed in a finished group, and close the
    findings left with none."""
    for finding in list(findings.open):
        if isinstance(finding.cause, Flaky):
            continue
        finding.tests = [test for test in finding.tests if test in failures or test.group not in finished]
        if not finding.tests:
            ledger.close(finding.issue, f"The develop run passed this issue's tests on {head}.")
            findings.open.remove(finding)
            record.closed.append(finding.issue)
        findings.save()


def _follow_up(findings: Findings, failures: set[Failure], head: str, ledger: Ledger, record: RunRecord) -> None:
    """Note a flaky test's later occurrence, and start a session for a finding whose message is still undelivered,
    whose flaky test failed again, or that nobody answers for and whose session did not start when it was filed."""
    for finding in findings.open:
        match finding.cause:
            case Flaky():
                if set(finding.tests) & failures:
                    ledger.comment(finding.issue, f"The develop run on {head} failed this test again in the whole run.")
                    _start_session(finding, ledger, record)
            case _ if finding.session is not None or finding.delivered:
                pass
            case Merge(request=str() as request) as cause:
                if finding.message is None:
                    _tell(finding, cause, request, ledger, record)
                elif ledger.reach(finding.message) == "delivered":
                    finding.delivered = True
                else:
                    _start_session(finding, ledger, record)
            case _:
                _start_session(finding, ledger, record)
        findings.save()


def _start_session(finding: Finding, ledger: Ledger, record: RunRecord) -> None:
    if finding.session is not None:
        return
    match finding.cause:
        case Merge(commit=commit, request=request):
            repair = (
                f"Repair the tests, or revert merge {commit}"
                + (f" (request:{request})" if request else "")
                + " if that is the better fix"
            )
        case _:
            repair = "Repair the tests"
    prompt = (
        f"The develop run filed issue {finding.issue} for tests that fail on develop, and no session answers for it. "
        f"Read it with `mandible issue report {finding.issue}`. {repair}, before other work. "
        "Record on the issue what you could not do."
    )
    match ledger.start_session(f"develop-run {finding.issue}", prompt):
        case Started(ref=ref):
            finding.session = record.sessions[finding.issue] = ref
            ledger.comment(finding.issue, f"The develop run started session `{ref}` for this issue.")
        case Refused(reason=reason):
            ledger.comment(finding.issue, f"The develop run could not start a session for this issue; the next run retries:\n\n```\n{reason}\n```")


def _file(findings: Findings, finding: Finding, record: RunRecord) -> None:
    findings.open.append(finding)
    findings.save()
    record.filed.append(finding.issue)


def _attribute(
    record: RunRecord,
    repo: Path,
    checkout: Checkout,
    failures: set[Failure],
    memo_dir: Path,
    findings: Findings,
    ledger: Ledger,
) -> None:
    """Rerun `failures`, which no open finding knows, alone on the head; file each that passes as flaky, bisect
    the rest, and file or extend a finding for each cause."""
    history = first_parent_history(repo, record.head, WALK_LIMIT + 1)
    head = history[0]
    green = green_trees(memo_dir)
    green_index = next((i for i, commit in enumerate(history) if i > 0 and commit.tree in green), None)
    if green_index is not None:
        record.last_green = history[green_index].sha
    ended = {failure for failure in failures if failure.nodeid.startswith("<")}
    confirmed = ended | checkout.failing(head.sha, failures - ended)
    record.not_reproduced = sorted(failures - confirmed)
    for test in record.not_reproduced:
        issue = ledger.file_issue(
            f"`{test.nodeid}` fails in the whole develop run and passes alone",
            f"The develop run on {head.sha} failed this test in the whole {test.group} group, and it passed when "
            "rerun alone on the same commit. Whoever fixes the test closes this issue; each later failure is "
            "commented here.",
            "high",
            (),
        )
        _file(findings, Finding(Flaky(), issue, [test]), record)
    pending = confirmed - ended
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
            record.blamed[commit.sha] = sorted(pending - still)
            _blame(commit, pending - still, head, findings, ledger, record)
        pending = still
    record.unattributed = sorted(pending | ended)
    if record.unattributed:
        oldest = candidates[-1].sha[:9] if candidates else head.short
        named = record.unattributed[0].nodeid if len(record.unattributed) == 1 else None
        title = (
            f"Develop fails `{named}`, which no merge since {oldest} explains"
            if named is not None and not named.startswith("<")
            else f"Develop fails tests that no merge since {oldest} explains"
        )
        issue = ledger.file_issue(
            title,
            f"The develop run on {head.sha} found failures that still fail on every first-parent commit back to "
            f"{oldest}, or a test session that ended without results.\n\n{_test_lines(record.unattributed)}",
            "urgent",
            (),
        )
        finding = Finding(Unexplained(head.sha), issue, list(record.unattributed))
        _file(findings, finding, record)
        _start_session(finding, ledger, record)
        findings.save()


def _blame(commit: Commit, tests: set[Failure], head: Commit, findings: Findings, ledger: Ledger, record: RunRecord) -> None:
    """Add `tests` to the open finding of `commit`, or file one and tell the session that answers for it."""
    existing = next((f for f in findings.open if isinstance(f.cause, Merge) and f.cause.commit == commit.sha), None)
    if existing is not None:
        existing.tests = sorted(set(existing.tests) | tests)
        findings.save()
        ledger.comment(existing.issue, f"The develop run on {head.sha} attributes more failures to this merge:\n\n{_test_lines(tests)}")
        return
    origin = ledger.origin(commit)
    delivered = ", ".join(f"[issue:{issue}]" for issue in origin.issues) if origin else None
    issue = ledger.file_issue(
        f"Merge {commit.short} (\"{commit.subject}\") breaks tests on develop",
        f"The develop run on {head.sha} found tests that fail on merge {commit.sha} (\"{commit.subject}\") and "
        f"pass on its first parent.\n\n{_test_lines(tests)}\n\n"
        + (f"The merge delivered {delivered}. " if delivered else "")
        + "The session that answers for the merge repairs or reverts it before other work.",
        "urgent",
        origin.issues if origin else (),
    )
    cause = Merge(commit.sha, commit.subject, origin.request if origin else None)
    finding = Finding(cause, issue, sorted(tests))
    _file(findings, finding, record)
    if cause.request is None:
        ledger.comment(issue, "Mandible has no merge request for this commit.")
        _start_session(finding, ledger, record)
    else:
        _tell(finding, cause, cause.request, ledger, record)
    findings.save()


def _tell(finding: Finding, cause: Merge, request: str, ledger: Ledger, record: RunRecord) -> None:
    """Send the finding to the session that answers for its merge's request, and start a session when the message
    reached none."""
    match ledger.tell(
        request,
        f"The develop run found that merge {cause.commit[:9]} (\"{cause.subject}\") breaks tests on develop: "
        f"issue {finding.issue}. Repair or revert it before other work, and record on the issue what you could not do.",
    ):
        case Told() as told:
            finding.message, finding.delivered = told.message, told.reach == "delivered"
            ledger.comment(
                finding.issue,
                f"The develop run told `{told.recipient}`, which answers for [request:{request}]; reach: {told.reach}.",
            )
            if told.reach in UNREACHED:
                _start_session(finding, ledger, record)
        case Unanswered():
            ledger.comment(finding.issue, f"No session answers for [request:{request}].")
            _start_session(finding, ledger, record)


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
    run itself failed (filed in the ledger), and 0 otherwise, red tests included, which it reconciles itself.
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
    result = serve(JOB, post_merge.repository(Path.cwd()), MandibleLedger(args.project, post_merge.repository(Path.cwd())))
    return 1 if isinstance(result, post_merge.Failed) else 0


if __name__ == "__main__":
    raise SystemExit(main())
