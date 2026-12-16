"""Run jobs after merges to develop: one at a time, newest request wins, failures and missed triggers filed."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import pytest
from scripts import post_merge
from tests.support.git_fixtures import git_repository, isolate_git
from tests.support.hang import HANG_SECONDS
from tests.support.host import wait_until
from tests.support.process_groups import group_with_an_unreaped_member

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="kqueue process and directory events")

REPOSITORY = Path(__file__).resolve().parents[1]


@dataclass
class Ledger:
    filed: list[tuple[str, str]] = field(default_factory=list)

    def file(self, title: str, body: str) -> None:
        self.filed.append((title, body))


def run_git(root: Path, *args: str, date: float | None = None) -> str:
    env = {"GIT_COMMITTER_DATE": f"@{int(date)} +0000", "GIT_AUTHOR_DATE": f"@{int(date)} +0000"} if date is not None else {}
    return subprocess.run(
        ["git", *args], cwd=root, env=os.environ | env,
        check=True, capture_output=True, text=True, timeout=HANG_SECONDS,
    ).stdout.strip()


def merge(root: Path, name: str, date: float | None = None) -> str:
    """Land a one-file branch on develop as a merge commit and return the merge."""
    run_git(root, "checkout", "-q", "-b", name)
    (root / f"{name}.txt").write_text(name)
    run_git(root, "add", "-A")
    run_git(root, "commit", "-qm", name, date=date)
    run_git(root, "checkout", "-q", "develop")
    run_git(root, "merge", "-q", "--no-ff", "-m", f"Merge {name}", name, date=date)
    return run_git(root, "rev-parse", "HEAD")


@pytest.fixture
def root(tmp_path, monkeypatch):
    """A repository on develop; this test's Git, and Git in every process it starts, read no host configuration."""
    isolate_git(monkeypatch, tmp_path / "home")
    root = tmp_path / "repo"
    git_repository(root, {"base.txt": "base"}, branch="develop", message="base")
    return root


def job(tmp_path: Path, ledger: Ledger, command: tuple[str, ...] = ("/usr/bin/true",)) -> post_merge.Job:
    return post_merge.Job("Test job", tmp_path / "state", command, ledger, tmp_path / "hooks.jsonl")


def test_a_request_reaches_the_running_job_and_a_second_serve_runs_nothing(root, tmp_path):
    test_job = job(tmp_path, Ledger())
    waiting, wakes, seconds = threading.Event(), [], []

    def work(run):
        waiting.set()
        wakes.append(run.wait(HANG_SECONDS))

    def second(run):
        seconds.append(run.commit)

    running = threading.Thread(target=post_merge.serve, args=(test_job, root, work))
    running.start()
    assert waiting.wait(HANG_SECONDS)
    assert post_merge.serve(test_job, root, second) == post_merge.Busy()
    test_job.request.touch()
    running.join(HANG_SECONDS)
    assert wakes == [post_merge.Wake.REQUEST] and seconds == []


def test_a_trigger_outside_the_root_on_develop_does_nothing(root, tmp_path):
    test_job = job(tmp_path, Ledger())
    run_git(root, "checkout", "-q", "-b", "other")
    assert not post_merge.trigger(test_job, root)
    run_git(root, "checkout", "-q", "develop")
    run_git(root, "worktree", "add", "-q", str(tmp_path / "worktree"), "-b", "worktree")
    run_git(tmp_path / "worktree", "checkout", "-q", "--detach")
    assert not post_merge.trigger(test_job, tmp_path / "worktree")
    assert not post_merge.record(tmp_path / "worktree", test_job.hooks)
    assert not test_job.state.exists()


def test_a_job_that_raises_is_filed_under_its_title_and_the_next_run_proceeds(root, tmp_path):
    ledger = Ledger()
    test_job = job(tmp_path, ledger)

    def broken(run):
        raise RuntimeError("the build broke")

    failed = post_merge.serve(test_job, root, broken)
    assert isinstance(failed, post_merge.Failed)
    assert [title for title, _ in ledger.filed] == ["Test job failed"]
    assert "the build broke" in ledger.filed[0][1]
    head = run_git(root, "rev-parse", "HEAD")
    assert post_merge.serve(test_job, root, lambda run: None) == post_merge.Done(head)
    assert len(ledger.filed) == 1


def test_more_moves_of_develop_than_hook_runs_is_filed_once(root, tmp_path):
    ledger = Ledger()
    test_job = job(tmp_path, ledger)
    post_merge.serve(test_job, root, lambda run: None)
    now = time.time() + 7200
    base = run_git(root, "rev-parse", "HEAD")
    recorded = merge(root, "recorded", now - 3600)
    missing = merge(root, "missing", now - 1800)
    recent = merge(root, "recent", now - 10)
    test_job.hooks.write_text(f'{{"time": {now - 3597}, "commit": "{recorded}"}}\n')

    for _ in range(2):
        post_merge.serve(test_job, root, lambda run: None, now=lambda: now)
    assert ledger.filed == [(
        "Test job was not triggered by a merge to develop",
        f"develop moved 2 times in {base[:9]}..{missing[:9]}, and the post-merge hook recorded 1 runs for them.",
    )]
    with test_job.hooks.open("a") as hooks:
        hooks.write(f'{{"time": {now + 5}, "commit": "{recent}"}}\n')
    post_merge.serve(test_job, root, lambda run: None, now=lambda: now + post_merge.RECORD_GRACE_SECONDS)
    assert len(ledger.filed) == 1


def test_moves_within_one_second_of_each_other_are_matched_to_their_own_hook_runs():
    first, _, third, _ = moves = [post_merge.Movement(name, at) for name, at in zip("abcd", (100, 100, 101, 102))]
    assert post_merge.missed(moves, ["a", "b", "c"], first, 103) == (None, third)
    assert post_merge.missed(moves, ["a", "c"], first, 103) == (post_merge.Missed(first, third, 2, 1), third)


def test_the_private_checkout_is_at_the_run_commit_and_the_root_is_untouched(root, tmp_path):
    module = tmp_path / "module"
    git_repository(module, {"shell.txt": "one"}, message="module")
    run_git(root, "-c", "protocol.file.allow=always", "submodule", "add", "-q", str(module), "vendor/module")
    run_git(root, "commit", "-qm", "add module")
    first = merge(root, "first")
    (root / "scratch.txt").write_text("uncommitted")
    before = (run_git(root, "rev-parse", "HEAD"), run_git(root, "status", "--porcelain"))

    checkout = tmp_path / "checkout"
    test_job = job(tmp_path, Ledger())
    post_merge.Run(test_job, root, first).checkout(checkout)
    assert run_git(checkout, "rev-parse", "HEAD") == first
    assert (checkout / "first.txt").is_file() and (checkout / "vendor" / "module" / "shell.txt").is_file()
    assert (run_git(root, "rev-parse", "HEAD"), run_git(root, "status", "--porcelain")) == before

    (root / "scratch.txt").unlink()
    (checkout / "first.txt").write_text("edited")
    second = merge(root, "second")
    post_merge.Run(test_job, root, second).checkout(checkout)
    assert run_git(checkout, "rev-parse", "HEAD") == second
    assert run_git(checkout, "status", "--porcelain") == ""


@pytest.mark.real_process("A command and the child it starts must really be ended when a request arrives.")
def test_a_command_ends_with_its_children_when_a_request_arrives(root, tmp_path):
    test_job = job(tmp_path, Ledger())
    test_job.state.mkdir()
    child = tmp_path / "child"
    results = []

    def run():
        results.append(post_merge.Run(test_job, root, "unused").command(
            ["/bin/sh", "-c", f"/bin/sleep {HANG_SECONDS} & echo $! > {child}.tmp; mv {child}.tmp {child}; wait"],
        ))

    thread = threading.Thread(target=run)
    thread.start()
    wait_until(child.exists)
    pid = int(child.read_text())
    test_job.request.touch()
    thread.join(HANG_SECONDS)
    assert results == [post_merge.Superseded()]
    wait_until(lambda: not _alive(pid))


@pytest.mark.real_process("macOS itself must refuse to signal a group that holds only an exited, unreaped process.")
def test_a_group_whose_last_process_has_exited_and_is_not_reaped_has_ended():
    """Caught: a run that a later request replaced ended on the refusal ([issue:41a717d])."""
    with group_with_an_unreaped_member() as leader:
        post_merge._end_group(leader)
        assert leader.returncode == -signal.SIGTERM


JOB_SCRIPT = """
import sys
from pathlib import Path
sys.path.insert(0, {repository!r})
from scripts import post_merge

state = Path(sys.argv[1])
events = state / "events"

def note(line):
    with events.open("a") as output:
        output.write(line + "\\n")

class Ledger:
    def file(self, title, body):
        note("filed " + title)

job = post_merge.Job(
    "Test job", state, (sys.executable, str(Path(__file__)), str(state)), Ledger(), state / "hooks.jsonl",
)

def work(run):
    note("start " + run.commit)
    first = events.read_text().count("start ") == 1
    wake = run.wait({hang}) if first else post_merge.Wake.EXIT
    note("end " + wake.value)

post_merge.serve(job, Path.cwd(), work)
"""


@pytest.mark.real_process(
    "Triggers really start detached processes, and the one holding the lock must see a later trigger's request."
)
def test_a_second_trigger_starts_no_second_job_and_the_newest_commit_runs_next(root, tmp_path):
    script = tmp_path / "job.py"
    script.write_text(JOB_SCRIPT.format(repository=str(REPOSITORY), hang=HANG_SECONDS))
    state = tmp_path / "state"
    test_job = post_merge.Job(
        "Test job", state, (sys.executable, str(script), str(state)), Ledger(), state / "hooks.jsonl",
    )
    events = state / "events"

    first = merge(root, "first")
    assert post_merge.trigger(test_job, root)
    wait_until(lambda: events.exists() and "start" in events.read_text())
    second = merge(root, "second")
    assert post_merge.trigger(test_job, root)
    wait_until(lambda: events.read_text().count("end ") == 2)
    wait_until(lambda: subprocess.run(["pgrep", "-f", str(script)], capture_output=True).returncode == 1)
    assert events.read_text().splitlines() == [
        f"start {first}", "end request", f"start {second}", "end exit",
    ]



def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True
